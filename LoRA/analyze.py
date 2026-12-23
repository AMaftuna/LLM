"""Статистика открытых выборок в токенах Qwen. Не читает test."""

from collections import Counter
from math import ceil

from score import norm_calls
from src.common import compact, dump, read, tokenizer
from src.data import augment, examples, histogram
from src.prompts import encode, prompt


def quantiles(xs):
    xs = sorted(xs)
    return {f"p{q}": xs[ceil(q * len(xs) / 100) - 1] for q in (50, 90, 95, 99, 100)}


def analyze(rows, tok):
    lengths = []
    types = Counter()
    for r in rows:
        names = {t["name"] for t in r["tools"]}
        if (
            not r["query"].strip()
            or not names
            or len(names) != len(r["tools"])
            or norm_calls(r["answers"]) is None
            or any(c["name"] not in names for c in r["answers"])
            or any(not isinstance(t["parameters"], dict) for t in r["tools"])
        ):
            raise ValueError(f"Некорректная запись {r['id']}")
        types.update(type(v).__name__ for c in r["answers"] for v in c["arguments"].values())
        ids, labels = encode(tok, r, tok.model_max_length)
        p = labels.count(-100)
        lengths.append(
            (len(tok.encode(r["query"], add_special_tokens=False)), p, len(ids) - p - 1, len(ids))
        )
    return {
        "n": len(rows),
        "duplicate_queries": len(rows) - len({r["query"] for r in rows}),
        "tools": histogram(len(r["tools"]) for r in rows),
        "calls": histogram(len(r["answers"]) for r in rows),
        "types": types,
        "tokens": dict(
            zip(["query", "prompt", "answer", "total_with_eos"], map(quantiles, zip(*lengths)))
        ),
    }


def main():
    tok = tokenizer()
    train, dev = read("data/train.jsonl"), read("data/dev.jsonl")
    neg = [r for r in augment(train) if not r["answers"]]
    stats = {k: analyze(rows, tok) for k, rows in [("train", train), ("dev", dev), ("added", neg)]}
    stats["query_overlap"] = len({r["query"] for r in train} & {r["query"] for r in dev})
    stats["few_shot_prompt"] = quantiles(
        [len(tok.encode(prompt(tok, r, examples(train)), add_special_tokens=False)) for r in dev]
    )
    print(compact(stats))
    dump("eda.json", stats)


if __name__ == "__main__":
    main()
