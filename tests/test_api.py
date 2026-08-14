from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "vllm" in body
    assert "redis" in body


def test_ocr_requires_image(client):
    r = client.post("/ocr", json={})
    assert r.status_code == 400


def test_ocr_batch_rejects_empty(client):
    r = client.post("/ocr/batch", json={"images": []})
    assert r.status_code == 400


def test_openapi_schema_advertises_ocr(client):
    r = client.get("/openapi.json")
    assert r.status_code == 200
    schema = r.json()
    assert "OCRResponse" in schema["components"]["schemas"]