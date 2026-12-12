import argparse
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


if __name__ == "__main__":
    """Parse arguments and run lifecycle steps"""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-m",
        "--model",
        help="baseline_const, lin_reg или MLflow URI: models:/имя@алиас, models:/имя/версия, runs:/run_id/model",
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
