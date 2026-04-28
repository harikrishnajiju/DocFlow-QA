from fastapi.testclient import TestClient
from main import app
import pytest
from config.settings import settings

client = TestClient(app)

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "embedding_model" in data

def test_unauthorized_access():
    # secured routes should fail without X-API-Key
    response = client.get("/api/v1/ingest")
    assert response.status_code == 401

def test_authorized_access_invalid_key():
    response = client.get("/api/v1/ingest", headers={"X-API-Key": "wrong-key"})
    assert response.status_code == 401
