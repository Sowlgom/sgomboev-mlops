"""Загрузка моделей третьей лабораторной и предсказание цены в рублях."""

import os
from functools import lru_cache

import numpy as np
import pandas as pd


# Порядок признаков соответствует train.py третьей лабораторной.
FEATURES = ("rooms", "area", "floor", "total_floors")


def baseline_const(X):
    return [10_000_000 for _ in X]


def lin_reg(X):
    """Совместимое имя для модели, выбранной через MLflow Registry."""
    return load_predictor("lin_reg")(X)


@lru_cache(maxsize=8)
def _load_mlflow_predictor(model_uri, tracking_uri):
    import mlflow
    import mlflow.sklearn
    from mlflow import MlflowClient
    from sklearn.compose import TransformedTargetRegressor

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    # Фиксируем версию алиаса, чтобы модель и параметры относились к одному run.
    if model_uri.startswith("models:/") and "@" in model_uri:
        model_name, alias = model_uri[len("models:/"):].rsplit("@", 1)
        version = client.get_model_version_by_alias(model_name, alias)
        model_uri = f"models:/{model_name}/{version.version}"

    info = mlflow.models.get_model_info(model_uri)
    model = mlflow.sklearn.load_model(model_uri)
    columns = tuple(getattr(model, "feature_names_in_", FEATURES))
    if len(columns) != len(FEATURES) or set(columns) != set(FEATURES):
        raise ValueError(
            f"Модель ожидает признаки {columns}, а сервис третьей лабораторной — {FEATURES}."
        )

    # В train.py семинара 3 логарифмирование цели выполняется вне pipeline.
    # Параметр берем из выбранного run, а не из текущей версии train.py.
    log_target = False
    if not isinstance(model, TransformedTargetRegressor):
        if not info.run_id:
            raise ValueError("У модели не указан исходный MLflow run.")
        params = client.get_run(info.run_id).data.params
        target_setting = str(params.get("log_target", "")).lower()
        if target_setting not in ("true", "false"):
            raise ValueError("В исходном run модели не указан параметр log_target.")
        log_target = target_setting == "true"

    def predictor(X):
        frame = pd.DataFrame(X, columns=FEATURES)
        frame = frame.astype({
            "rooms": "int64",
            "area": "float64",
            "floor": "int64",
            "total_floors": "int64",
        })
        prices = model.predict(frame.loc[:, list(columns)])
        if log_target:
            with np.errstate(over="raise", invalid="raise"):
                prices = np.expm1(prices)
        return prices

    return predictor


def load_predictor(name, settings=None):
    """Поддерживает baseline_const, lin_reg и URI models:/... или runs:/...."""
    settings = os.environ if settings is None else settings
    if name in MODELS and name != "lin_reg":
        return MODELS[name]
    if name == "lin_reg":
        model_name = settings.get("MLFLOW_MODEL_NAME", "linear_chamipon")
        alias = settings.get("MLFLOW_MODEL_ALIAS", "champion")
        name = f"models:/{model_name}@{alias}"
    if not name.startswith(("models:/", "runs:/")):
        raise ValueError("Укажите baseline_const, lin_reg или URI модели models:/... / runs:/....")
    tracking_uri = settings.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001")
    return _load_mlflow_predictor(name, tracking_uri)


MODELS = {
    "baseline_const": baseline_const,
    "lin_reg": lin_reg,
}


def predict(model_name, X):
    return load_predictor(model_name)(X)
