import argparse
from datetime import datetime
import json
import sqlite3
import math
import os
from logging.config import dictConfig
from pathlib import Path

import dotenv
from flask import Flask, render_template, request
from flask_cors import CORS
from flask_httpauth import HTTPTokenAuth

try:
    from . import predict as prediction_models
except ImportError:
    import predict as prediction_models


PROJECT_ROOT = Path(__file__).resolve().parent.parent

dictConfig(
    {
        "version": 1,
        "formatters": {
            "default": {
                "format": "[%(asctime)s] %(levelname)s in %(module)s: %(message)s",
            }
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "stream": "ext://sys.stdout",
                "formatter": "default",
            },
            "file": {
                "class": "logging.FileHandler",
                "filename": str(PROJECT_ROOT / "service" / "flask.log"),
                "encoding": "utf-8",
                "formatter": "default",
            },
        },
        "root": {"level": "DEBUG", "handlers": ["console", "file"]},
    }
)

app = Flask(__name__)

config = {
    **dotenv.dotenv_values(PROJECT_ROOT / ".env.example", encoding="utf-8-sig"),
    **{
        k: v
        for k, v in dotenv.dotenv_values(PROJECT_ROOT / ".env", encoding="utf-8-sig").items()
        if v is not None
    },
    **os.environ,
}

cors = CORS(app, resources={r"/api/*": {"origins": config.get("ORIGIN", "http://localhost:5000")}})

auth = HTTPTokenAuth(scheme='Bearer')
if not config.get("APP_TOKEN"):
    raise RuntimeError("Задайте APP_TOKEN в .env или переменных окружения.")
tokens = {config["APP_TOKEN"]: "user1"}


@auth.verify_token
def verify_token(token):
    if token in tokens:
        return tokens[token]


@auth.error_handler
def auth_error(status):
    return {"status": "error", "data": "Отсутствует или неверно указан токен."}, status


# Модель по умолчанию задаётся в .env
MODEL_NAME = config.get("MODEL_NAME", "baseline_const")


def load_predictor(name):
    return prediction_models.load_predictor(name, config)


app.config["predict"] = None
app.config["model_name"] = MODEL_NAME


def parse_features(data):
    if not isinstance(data, dict):
        raise ValueError("Ожидается JSON-объект с характеристиками квартиры.")
    features = {}
    for name in prediction_models.FEATURES:
        if name not in data or isinstance(data[name], bool):
            raise ValueError(f"Не указано число в поле {name}.")
        try:
            value = float(data[name])
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"В поле {name} требуется число.") from exc
        if not math.isfinite(value):
            raise ValueError(f"В поле {name} требуется конечное число.")
        if name != "area" and not value.is_integer():
            raise ValueError(f"В поле {name} требуется целое число.")
        features[name] = value if name == "area" else int(value)
    if features["area"] <= 0 or features["rooms"] < 0:
        raise ValueError("Площадь должна быть положительной, количество комнат — не меньше нуля.")
    if not 1 <= features["floor"] <= features["total_floors"]:
        raise ValueError("Этаж должен быть от 1 до количества этажей в доме.")
    return features


# Маршрут для отображения формы
@app.route("/")
def index():
    return render_template("index.html")


# Маршрут для обработки данных формы
@app.route("/api/numbers", methods=["POST"])
@auth.login_required
def process_numbers():
    if not request.is_json:
        return {"status": "error", "data": "Требуется Content-Type: application/json."}, 415
    try:
        features = parse_features(request.get_json(silent=True))
    except ValueError as exc:
        return {"status": "error", "data": str(exc)}, 400

    row = [features[name] for name in prediction_models.FEATURES]
    try:
        if app.config["predict"] is None:
            app.config["predict"] = load_predictor(app.config["model_name"])
        price = float(app.config["predict"]([row])[0])
        if not math.isfinite(price) or price < 1:
            raise ValueError("Модель вернула некорректную цену.")
        price = int(round(price))
    except Exception:
        app.logger.exception("Не удалось получить предсказание модели.")
        return {
            "status": "error",
            "data": "Не удалось получить прогноз. Проверьте модель и доступность MLflow.",
        }, 503

    return {"status": "success", "data": price}


DB_PATH = str(PROJECT_ROOT / "service" / "predictions.db")


def get_db_connection() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Создает таблицу логов предсказаний в SQLite, если её еще нет."""
    with get_db_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                model TEXT NOT NULL,
                status TEXT NOT NULL,
                raw_input TEXT NOT NULL,
                features TEXT,
                prediction INTEGER,
                error TEXT
            )
            """
        )
        conn.commit()


def log_prediction(
    raw_input: dict,
    features: dict | None,
    output_price: int | None,
    status: str,
    error: str | None = None,
):
    """Записывает вход и выход модели в SQLite."""
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO prediction_logs (timestamp, model, status, raw_input, features, prediction, error)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                app.config.get("model_name", MODEL_NAME),
                status,
                json.dumps(raw_input, ensure_ascii=False),
                json.dumps(features, ensure_ascii=False) if features else None,
                output_price,
                error,
            ),
        )
        conn.commit()


def get_dashboard_data(limit: int = 100) -> tuple[list[dict], dict]:
    """Возвращает последние записи и агрегированную статистику из SQLite."""
    with get_db_connection() as conn:
        stats_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END) AS ok_count,
                AVG(CASE WHEN status = 'success' THEN prediction END) AS avg_price
            FROM prediction_logs
            """
        ).fetchone()

        rows = conn.execute(
            """
            SELECT id, timestamp, model, status, raw_input, features, prediction, error
            FROM prediction_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    records = []
    for r in rows:
        records.append({
            "id": r["id"],
            "timestamp": r["timestamp"],
            "model": r["model"],
            "status": r["status"],
            "raw_input": json.loads(r["raw_input"]) if r["raw_input"] else {},
            "features": json.loads(r["features"]) if r["features"] else None,
            "prediction": r["prediction"],
            "error": r["error"],
        })

    stats = {
        "total": stats_row["total"] or 0,
        "ok_count": stats_row["ok_count"] or 0,
        "avg_price": stats_row["avg_price"] or 0,
    }
    return records, stats


@app.route("/dashboard")
def dashboard():
    records, stats = get_dashboard_data(limit=100)
    return render_template(
        "dash.html",
        records=records,
        stats=stats,
        db_path=DB_PATH,
        active_model=app.config.get("model_name", MODEL_NAME),
    )


init_db()


@app.after_request
def record_prediction(response):
    """Записывает результат API, сохраняя проверку входа и загрузчик лабораторной 3."""
    if request.path != "/api/numbers" or response.status_code == 401:
        return response
    raw_input = request.get_json(silent=True)
    if not isinstance(raw_input, dict):
        raw_input = {}
    try:
        features = parse_features(raw_input)
    except ValueError:
        features = None
    body = response.get_json(silent=True) or {}
    success = response.status_code == 200 and body.get("status") == "success"
    log_prediction(
        raw_input=raw_input,
        features=features,
        output_price=body.get("data") if success else None,
        status="success" if success else "error",
        error=None if success else str(body.get("data", response.status)),
    )
    return response


# Настройки RAG читаются модулями преподавателя через os.environ.
for _key in ("OLLAMA_URL", "OLLAMA_EMBED_MODEL", "OLLAMA_LLM_MODEL", "LISTINGS_DB_PATH", "RAG_TOP_K"):
    if config.get(_key):
        os.environ[_key] = config[_key]

try:
    try:
        from . import llm_chat
    except ImportError:
        import llm_chat
    LLM_IMPORT_ERROR = None
except ImportError as exc:
    llm_chat = None
    LLM_IMPORT_ERROR = str(exc)


@app.route("/api/chat", methods=["POST"])
@auth.login_required
def chat():
    """RAG-чат: подбор квартир по описанию объявлений (Ollama + Haystack)."""
    data = request.get_json(silent=True) or {}
    question = str(data.get("question") or data.get("message") or "").strip()

    if not question:
        return {"status": "error", "data": "Пустой вопрос"}, 400
    if llm_chat is None:
        return {"status": "error", "data": f"RAG-модуль недоступен: {LLM_IMPORT_ERROR}"}, 503

    try:
        result = llm_chat.ask(question)
    except llm_chat.ChatError as exc:
        app.logger.warning(f"Chat error: {exc}")
        return {"status": "error", "data": str(exc)}, 503
    except Exception as exc:
        app.logger.exception("Chat failed")
        return {"status": "error", "data": f"Ошибка чата: {exc}"}, 500

    app.logger.info(f"Chat question: {question} | docs: {len(result['documents'])}")
    return {"status": "success", "data": result}


if __name__ == "__main__":
    """Parse arguments and run lifecycle steps"""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-m",
        "--model",
        help="baseline_const, lin_reg, models:/имя@алиас, models:/имя/версия, runs:/run_id/model",
        default=MODEL_NAME,
    )
    parser.add_argument("--port", type=int, default=5000, help="Порт веб-приложения")
    args = parser.parse_args()

    app.config["model_name"] = args.model
    try:
        app.config["predict"] = load_predictor(args.model)
    except Exception as exc:
        parser.exit(2, f"Не удалось загрузить модель {args.model}: {exc}\n")
    app.logger.info(f"Use model: {args.model}")
    app.run(debug=True, port=args.port)
