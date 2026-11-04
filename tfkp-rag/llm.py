"""Клиент OpenAI-совместимого Chat Completions API с жёстким учётом лимитов на вопрос."""
from __future__ import annotations

import time

import requests

from common import TokenCounter, env


class BudgetExceeded(Exception):
    pass


class QuestionBudget:
    """Лимиты на один вопрос (п. 4 задания). Проверяются ДО отправки запроса."""

    def __init__(self, limits: dict):
        self.max_calls = limits["max_calls"]
        self.max_in = limits["max_input_total"]
        self.max_out = limits["max_output_total"]
        self.max_req = limits["max_request_total"]
        self.calls = self.inp = self.out = 0

    def max_tokens_for(self, est_in: int, wanted: int, margin: int) -> int:
        """Сколько выходных токенов можно запросить, не нарушив ни один лимит."""
        if self.calls >= self.max_calls:
            return 0
        if self.inp + est_in + margin > self.max_in:
            return 0
        return max(0, min(wanted, self.max_out - self.out, self.max_req - est_in - margin))

    def can_call(self) -> bool:
        return self.calls < self.max_calls and self.out < self.max_out - 256


class LLMClient:
    def __init__(self, cfg: dict, counter: TokenCounter):
        self.cfg = cfg["llm"]
        self.gen = dict(self.cfg.get("generation", {}))
        self.counter = counter
        self.base = (env("LLM_BASE_URL") or "").rstrip("/")
        self.model = env("LLM_MODEL")
        self.key = env("LLM_API_KEY", "EMPTY")
        self.sub_id = env("SUBMISSION_ID", "local")
        self.session = requests.Session()

    def _url(self) -> str:
        return self.base if self.base.endswith("/chat/completions") else self.base + "/chat/completions"

    def chat(self, qid: str, messages: list[dict], budget: QuestionBudget,
             wanted_out: int | None = None) -> dict:
        """Один вызов LLM. Возвращает {"text", "in", "out"}; бросает BudgetExceeded,
        если вызов не помещается в лимиты (тогда запрос не отправляется)."""
        margin = self.cfg.get("token_margin", 96)
        est_in = self.counter.count_messages(messages)
        max_tokens = budget.max_tokens_for(est_in, wanted_out or self.cfg["max_tokens_per_call"], margin)
        if max_tokens < self.cfg.get("min_tokens_per_call", 256):
            raise BudgetExceeded(f"est_in={est_in}, used={budget.inp}/{budget.out}, calls={budget.calls}")

        body = {"model": self.model, "messages": messages, **self.gen, "max_tokens": max_tokens}
        headers = {"Authorization": f"Bearer {self.key}", "X-Question-ID": qid,
                   "X-Submission-ID": self.sub_id, "Content-Type": "application/json"}
        # вызов считается сразу: даже упавший запрос мог дойти до endpoint
        budget.calls += 1
        try:
            r = self.session.post(self._url(), json=body, headers=headers,
                                  timeout=self.cfg.get("timeout_s", 180))
            r.raise_for_status()
            data = r.json()
        except Exception:
            # консервативно: считаем, что вход и весь допустимый выход израсходованы
            budget.inp += est_in
            budget.out += max_tokens
            raise
        usage = data.get("usage") or {}
        tin = int(usage.get("prompt_tokens") or est_in)
        tout = int(usage.get("completion_tokens") or max_tokens)
        budget.inp += tin
        budget.out += tout
        msg = data["choices"][0]["message"]
        return {"text": msg.get("content") or "", "in": tin, "out": tout,
                "finish": data["choices"][0].get("finish_reason")}


def wait_backoff(attempt: int) -> None:
    time.sleep(min(2 ** attempt, 10))
