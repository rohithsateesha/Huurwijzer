from fastapi.testclient import TestClient

from app.main import app

test_client = TestClient(app)


def test_chat_echoes_message() -> None:
    response = test_client.post("/chat", json={"message": "Mijn verwarming is kapot"})

    assert response.status_code == 200
    assert response.json() == {"reply": "Mijn verwarming is kapot"}


def test_chat_rejects_empty_message() -> None:
    response = test_client.post("/chat", json={"message": ""})

    assert response.status_code == 422


def test_chat_rejects_missing_message() -> None:
    response = test_client.post("/chat", json={})

    assert response.status_code == 422


def test_root_serves_chat_page() -> None:
    response = test_client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert 'id="chat-form"' in response.text
    assert 'id="upload-form"' in response.text
