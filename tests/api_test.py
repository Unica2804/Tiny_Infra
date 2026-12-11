import os

import pytest
import torch
from fastapi.testclient import TestClient

from tinyinfra.api.server import app
from tinyinfra.api.security import RateLimiter
from tinyinfra.engine.scheduler import BackpressureError

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.fixture(scope="module")
def client():
    saved = dict(os.environ)
    os.environ.update(
        TINYINFRA_MODEL="weights/qwen",
        TINYINFRA_WARMUP="0",
        TINYINFRA_MAX_SEQ_LEN="256",
        TINYINFRA_MAX_QUEUE="2",
        TINYINFRA_RATE_LIMIT="0",
        TINYINFRA_CUDA_GRAPHS="0",
    )
    os.environ.pop("TINYINFRA_API_KEY", None)
    os.environ.pop("TINYINFRA_GPU_LAYERS", None)
    try:
        with TestClient(app) as c:
            yield c
    finally:
        os.environ.clear()
        os.environ.update(saved)


def _chat(stream: bool = False, max_tokens: int = 2):
    return {
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": stream,
    }


def test_health_ready_info_and_request_id(client):
    assert client.get("/healthz").status_code == 200
    assert client.get("/readyz").status_code == 200
    r = client.get("/info")
    assert r.status_code == 200 and r.json()["model_name"] == "qwen"
    assert r.headers["x-request-id"]


def test_models_and_metrics(client):
    r = client.get("/v1/models")
    assert r.status_code == 200 and r.json()["data"][0]["id"] == "qwen"
    text = client.get("/metrics").text
    assert "tinyinfra_requests_total" in text
    assert "tinyinfra_active_sequences" in text


def test_generate_nonstream(client):
    r = client.post("/generate", json={
        "messages": [{"role": "user", "content": "Hi"}],
        "max_new_tokens": 2, "temperature": 0, "stream": False,
    })
    assert r.status_code == 200
    body = r.json()
    assert body["tokens_generated"] == 2
    assert body["finish_reason"] == "length"


def test_openai_chat_nonstream(client):
    r = client.post("/v1/chat/completions", json=_chat())
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert body["usage"]["completion_tokens"] == 2


def test_openai_chat_stream(client):
    with client.stream("POST", "/v1/chat/completions", json=_chat(stream=True)) as r:
        assert r.status_code == 200
        lines = [line for line in r.iter_lines() if line.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    assert any('"content"' in line for line in lines)


def test_auth_when_key_set(client, monkeypatch):
    monkeypatch.setenv("TINYINFRA_API_KEY", "secret")
    assert client.get("/v1/models").status_code == 401
    ok = client.get("/v1/models", headers={"Authorization": "Bearer secret"})
    assert ok.status_code == 200
    assert client.get("/healthz").status_code == 200


def test_rate_limit(client):
    app.state.rate_limiter = RateLimiter(1)
    try:
        assert client.get("/v1/models").status_code == 200
        assert client.get("/v1/models").status_code == 429
    finally:
        app.state.rate_limiter = None


def test_draining_backpressure(client):
    sched = app.state.scheduler
    sched.draining = True
    try:
        r = client.post("/generate", json={
            "messages": [{"role": "user", "content": "Hi"}], "max_new_tokens": 1,
        })
        assert r.status_code == 503
        assert client.get("/readyz").status_code == 503
    finally:
        sched.draining = False


def test_queue_full_maps_to_429(client, monkeypatch):
    sched = app.state.scheduler
    assert sched.max_queue_size == 2

    def full():
        raise BackpressureError("Request queue is full")

    monkeypatch.setattr(sched, "check_admission", full)
    r = client.post("/generate", json={
        "messages": [{"role": "user", "content": "Hi"}], "max_new_tokens": 1,
    })
    assert r.status_code == 429 and r.headers["retry-after"] == "1"
