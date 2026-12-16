"""Qwen decision model (`--decider qwen-decision`), decide/qwen.py."""

import asyncio
import json
from contextlib import contextmanager
from unittest.mock import patch

import httpx
import pytest

from freefall.cli import _key_vendor
from freefall.config import Config
from freefall.decide import get_decider
from freefall.decide.base import MalformedDecision, Question
from freefall.decide.qwen import BASE_URL, MODEL, QwenDecider
from freefall.providers.base import Frame

FRAME = Frame(b"abc", 2, 1, 0)
QUESTIONS = [
    Question("done", "predicate", "Open?"),
    Question("target", "choice", "Which?", ["a", "b"]),
    Question("risk", "score", "Risk?", levels=3),
]
KEY = "sk-" + "qwen" * 6  # built at runtime: not a real key

GOOD = {
    "model": MODEL,
    "answers": {
        "done": {"type": "noul", "noul": 0.9},
        "target": {"type": "choice", "choice": "b", "probabilities": {"a": 0.2, "b": 0.8}},
        "risk": {"type": "score", "score": 0.4, "confidence": 0.7},
    },
}


@contextmanager
def mock_http(handler):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    with patch("freefall.decide.qwen.client", return_value=client):
        yield


def run(coro):
    return asyncio.run(coro)


def test_request_and_answers():
    seen = []

    def handle(request):
        seen.append(request)
        return httpx.Response(200, json=GOOD)

    with mock_http(handle):
        result = run(QwenDecider(api_key=KEY).decide(QUESTIONS, text="hi", images=[FRAME]))
    (request,) = seen
    assert str(request.url) == BASE_URL + "/systemone"
    assert request.headers["authorization"] == f"Bearer {KEY}"
    body = json.loads(request.content)
    assert body["model"] == MODEL
    assert body["state"] == {"text": "hi", "context": {}}
    assert "assets" not in body  # text only: frames never leave
    assert body["questions"]["done"]["type"] == "noul"
    assert body["questions"]["target"]["criteria"] == {"a": "a", "b": "b"}
    assert len(body["questions"]["risk"]["criteria"]) == 3
    assert (result[0].probability, result[1].choice, result[2].score) == (0.9, "b", 0.4)
    assert result[1].probabilities == {"a": 0.2, "b": 0.8}
    assert result[2].confidence == 0.7
    assert result[0].backend == f"qwen-decision:{MODEL}"


def test_retries_rate_limits():
    statuses = iter([429, 529, 200])

    def handle(request):
        status = next(statuses)
        return httpx.Response(status, json=GOOD if status == 200 else {"error": "busy"})

    with mock_http(handle), patch("freefall.decide.qwen.RETRY_DELAYS", (0, 0)):
        result = run(QwenDecider(api_key=KEY).decide(QUESTIONS, text="hi"))
    assert result[0].probability == 0.9


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(401, json={"error": KEY}),
        httpx.Response(429, json={}),
        httpx.Response(200, text="not json"),
        httpx.Response(200, json={"answers": {"done": {"type": "noul", "noul": 0.9}}}),  # incomplete
        httpx.Response(200, json={"answers": {**GOOD["answers"], "target": {"type": "choice", "choice": "z"}}}),
    ],
)
def test_bad_replies_fail_closed(response):
    with mock_http(lambda request: response), patch("freefall.decide.qwen.RETRY_DELAYS", (0, 0)):
        with pytest.raises(MalformedDecision) as info:
            run(QwenDecider(api_key=KEY).decide(QUESTIONS, text="hi"))
    assert KEY not in str(info.value)


def test_refuses_a_screenshot_alone_and_a_missing_key():
    with pytest.raises(ValueError):
        run(QwenDecider(api_key=KEY).decide(QUESTIONS[:1], images=[FRAME]))
    with pytest.raises(ValueError):
        run(QwenDecider(api_key=None).decide(QUESTIONS[:1], text="hi"))


def test_spec_key_and_base_url():
    env = {"QWEN_DECISION_API_KEY": KEY, "FREEFALL_QWEN_DECISION_BASE_URL": "https://decide.example.com/v1/"}
    with patch.dict("os.environ", env, clear=False):
        d = get_decider("qwen-decision:my-model", Config())
    assert (d.model, d.api_key, d.base_url) == ("my-model", KEY, "https://decide.example.com/v1")
    assert d.text_only is True

    with patch.dict("os.environ", {"DECISION_API_KEY": KEY}, clear=True):
        d = get_decider("qianwen", Config())
    assert (d.model, d.api_key, d.base_url) == (MODEL, KEY, BASE_URL)

    assert _key_vendor("qwen-decision") == "qwen-decision"
    assert _key_vendor("qianwen") == "qwen-decision"
