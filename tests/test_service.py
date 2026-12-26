"""Скопировать в tests/test_service.py проекта после применения lab4-dashboard.patch."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from service import app as service_app
from service import predict


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(service_app, "DB_PATH", str(tmp_path / "predictions.db"))
    monkeypatch.setitem(service_app.tokens, "test-ci-token", "ci_user")
    service_app.init_db()
    X = pd.DataFrame(
        [[1, 35.0, 1, 9], [2, 54.0, 5, 12], [3, 78.0, 17, 17], [0, 25.0, 2, 5]],
        columns=predict.FEATURES,
    )
    model = Ridge(alpha=1.0).fit(X, [9_500_000, 14_200_000, 21_000_000, 7_000_000])

    def predictor(rows):
        return model.predict(pd.DataFrame(rows, columns=predict.FEATURES))

    monkeypatch.setitem(service_app.app.config, "predict", predictor)
    monkeypatch.setitem(service_app.app.config, "model_name", "ci_four_features")
    monkeypatch.setitem(service_app.app.config, "TESTING", True)
    with service_app.app.test_client() as test_client:
        yield test_client


def test_baseline_contract():
    assert predict.FEATURES == ("rooms", "area", "floor", "total_floors")
    prices = predict.load_predictor("baseline_const")([[2, 50.0, 4, 9]])
    assert len(prices) == 1 and np.isfinite(prices[0]) and prices[0] > 0


def test_form_auth_prediction_and_dashboard(client):
    assert client.get("/").status_code == 200
    payload = {"rooms": "2", "area": "56.0", "floor": "5", "total_floors": "9"}
    assert client.post("/api/numbers", json=payload).status_code == 401
    _, stats = service_app.get_dashboard_data()
    assert stats["total"] == 0

    response = client.post(
        "/api/numbers", json=payload, headers={"Authorization": "Bearer test-ci-token"}
    )
    assert response.status_code == 200
    assert response.json["status"] == "success"
    assert isinstance(response.json["data"], int) and response.json["data"] > 0
    records, stats = service_app.get_dashboard_data()
    assert stats["total"] == stats["ok_count"] == 1
    assert records[0]["features"] == {"rooms": 2, "area": 56.0, "floor": 5, "total_floors": 9}
    assert records[0]["prediction"] == response.json["data"]
    assert "ci_four_features" in client.get("/dashboard").get_data(as_text=True)


@pytest.mark.parametrize("field,value", [("area", 0), ("area", "nan"), ("rooms", 1.5), ("floor", 10)])
def test_invalid_input_is_logged(client, field, value):
    payload = {"rooms": 2, "area": 56, "floor": 5, "total_floors": 9, field: value}
    response = client.post(
        "/api/numbers", json=payload, headers={"Authorization": "Bearer test-ci-token"}
    )
    assert response.status_code == 400
    records, stats = service_app.get_dashboard_data()
    assert stats["total"] == 1 and stats["ok_count"] == 0
    assert records[0]["status"] == "error" and records[0]["prediction"] is None


def test_model_failure_returns_503_and_is_logged(client, monkeypatch):
    def unavailable(rows):
        raise RuntimeError("Model unavailable in test")

    monkeypatch.setitem(service_app.app.config, "predict", unavailable)
    response = client.post(
        "/api/numbers",
        json={"rooms": 2, "area": 56, "floor": 5, "total_floors": 9},
        headers={"Authorization": "Bearer test-ci-token"},
    )
    assert response.status_code == 503
    records, stats = service_app.get_dashboard_data()
    assert stats["total"] == 1 and stats["ok_count"] == 0
    assert records[0]["error"] == response.json["data"]
