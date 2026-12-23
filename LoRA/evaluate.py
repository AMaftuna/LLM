"""Оценка только на dev через неизменённый score.py."""

import argparse
from pathlib import Path

from predict import generate
from score import score
from src.common import dump, read, tokenizer, write_rows
from src.data import examples
from src.modeling import inference_model, seed_all


def evaluate(adapter, path, few=False, smoke=False):
    seed_all()
    rows = read("data/dev.jsonl")
    if smoke:
        rows = [next(r for r in rows if bool(r["answers"]) == b) for b in (True, False)]
    elif len(rows) != 300:
        raise ValueError("Нужен полный dev")
    demos = examples(read("data/train.jsonl")) if few else ()
    predictions, timing = generate(
        inference_model(adapter),
        tokenizer(),
        rows,
        demos,
        progress=path / "dev.partial",
        adapter=adapter,
    )
    write_rows(path / "dev_answers.jsonl", predictions)
    metrics = score(predictions, rows)
    errors = [
        {
            "id": r["id"],
            "query": r["query"],
            "reason": d["reason"],
            "expected": r["answers"],
            "got": p["calls"],
            "tools": [t["name"] for t in r["tools"]],
        }
        for r, p, d in zip(rows, predictions, metrics["details"])
        if not d["correct"]
    ]
    write_rows(path / "errors.jsonl", errors)
    result = dict(
        dev_accuracy=metrics["accuracy"],
        name_accuracy=metrics["name_accuracy"],
        valid_share=metrics["valid_share"],
        positive=metrics["by_group"]["с инструментом"][0],
        negative=metrics["by_group"]["без инструмента"][0],
        n=len(rows),
        **timing,
    )
    dump(path / "metrics.json", result)
    print(result)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", default="none")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--few", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    evaluate(args.adapter, args.out, args.few, args.smoke)
