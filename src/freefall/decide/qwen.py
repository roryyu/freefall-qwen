"""Qwen (千问) decision model through Alibaba's System One endpoint (`qwen-decision[:<model>]`).

The same System One request as Jev and Nemotron (POST <base>/systemone, with
`state` and a `questions` table of noul / choice / score), sent to the Qwen
token-plan endpoint with a Bearer key:

- key: QWEN_DECISION_API_KEY, then DECISION_API_KEY (`--key-env
  qwen-decision=NAME` picks another variable). Never written anywhere.
- endpoint: https://token-plan.maas.qianwenaiapi.com/compatible-mode/v1 by
  default; FREEFALL_QWEN_DECISION_BASE_URL or `base_urls.qwen-decision` in
  the user config overrides it.
- model: `decision-model` unless the spec names one (`qwen-decision:<model>`).

Text only: the reference client sends no images, so frames are never sent. A
screenshot question is judged from the text that comes with it (task, plan,
accessibility state), and `text_only` makes the safety gate keep its offline
check as a floor. A question with nothing but a screenshot fails.

Rate limits (HTTP 429 / 529) are retried twice with backoff. Any other error
status, or a reply that is not a complete, well-formed answer set, raises
MalformedDecision, so the safety gate asks instead of reading it as "no
risk". Errors never echo the reply body, the URL or the key.
"""

import asyncio
from time import perf_counter

from ..providers._http import client
from .base import MalformedDecision
from .jev import systemone_answers, systemone_questions
from .structured import validate

MODEL = "decision-model"
BASE_URL = "https://token-plan.maas.qianwenaiapi.com/compatible-mode/v1"
RETRY_STATUS = frozenset({429, 529})
RETRY_DELAYS = (0.5, 1.5)  # seconds before the second and third attempt
TIMEOUT = 30.0


class QwenDecider:
    text_only = True

    def __init__(self, model=MODEL, *, api_key=None, base_url=BASE_URL):
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.name = f"qwen-decision:{model}"

    async def decide(self, questions, *, text="", images=(), state=None):
        if not questions:
            return []
        validate(questions)
        if images and not text and not state:
            raise ValueError("Qwen decision model reads text only and got only a screenshot")
        if not self.api_key:
            raise ValueError("No key for the Qwen decision model; set QWEN_DECISION_API_KEY")
        start = perf_counter()
        body = {
            "model": self.model,
            "state": {"text": text, "context": state or {}},
            "questions": systemone_questions(questions),
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        http = client(self.base_url)
        for attempt in range(len(RETRY_DELAYS) + 1):
            if attempt:
                await asyncio.sleep(RETRY_DELAYS[attempt - 1])
            response = await http.post(f"{self.base_url}/systemone", json=body, headers=headers, timeout=TIMEOUT)
            if response.status_code not in RETRY_STATUS:
                break
        if response.status_code >= 400:
            raise MalformedDecision(f"Qwen decision model answered HTTP {response.status_code}")
        try:
            return systemone_answers(questions, response.json(), self.name, start)
        except (ValueError, RecursionError):
            # JSONDecodeError is a ValueError; so is every shape check.
            raise MalformedDecision("Qwen decision model sent no usable answers") from None


def create(model, config):
    return QwenDecider(
        model or MODEL,
        api_key=config.api_key("qwen-decision"),
        base_url=config.base_url("qwen-decision") or BASE_URL,
    )
