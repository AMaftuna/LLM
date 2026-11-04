"""Общие утилиты: конфиг, ввод-вывод JSONL, подсчёт токенов Qwen."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def deep_update(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path, preset: str | None = None) -> dict:
    """config.json; при preset — накладываем cfg["presets"][preset] поверх."""
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    if preset:
        cfg = deep_update(cfg, cfg["presets"][preset])
        cfg["_preset"] = preset
    # параметры генерации — только из runtime.json (одинаковы во всех экспериментах)
    rt_path = Path(path).resolve().parent / cfg.get("runtime", "runtime.json")
    if rt_path.exists():
        rt = json.loads(rt_path.read_text(encoding="utf-8"))
        cfg["llm"]["generation"] = rt["generation"]
        cfg["llm"]["timeout_s"] = rt.get("resources", {}).get("llm_timeout_s", cfg["llm"].get("timeout_s", 180))
    else:
        raise FileNotFoundError(f"не найден {rt_path}")
    return cfg


class TokenCounter:
    """Считает токены токенизатором Qwen (tokenizer.json лежит в индексе).

    Нужен только для того, чтобы ЗАРАНЕЕ не превысить лимиты; в trace пишутся
    значения usage, которые вернул endpoint.
    """

    # служебные токены chat-шаблона Qwen: <|im_start|>role\n ... <|im_end|>\n
    PER_MESSAGE = 6
    PER_REQUEST = 12  # <|im_start|>assistant\n + возможный пустой <think></think>

    def __init__(self, index_dir: str | Path):
        self.tok = None
        p = Path(index_dir) / "qwen_tokenizer.json"
        if p.exists():
            try:
                from tokenizers import Tokenizer
                self.tok = Tokenizer.from_file(str(p))
            except Exception:  # noqa: BLE001
                self.tok = None

    def count(self, text: str) -> int:
        if self.tok is not None:
            return len(self.tok.encode(text).ids)
        # запасная оценка с запасом: для русского+LaTeX ~2.3 символа на токен
        return int(len(text) / 2.3) + 1

    def count_messages(self, messages: list[dict]) -> int:
        return self.PER_REQUEST + sum(self.PER_MESSAGE + self.count(m["content"]) for m in messages)


def env(name: str, default: str | None = None) -> str | None:
    v = os.environ.get(name)
    return v if v not in (None, "") else default
