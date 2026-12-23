"""Резервный замер базы на Apple Silicon. Без обучения."""
import os
import time
from pathlib import Path

import torch
import predict
from score import score


def main():
    if os.getenv("LOCAL_MODEL"):
        predict.MODEL = os.environ["LOCAL_MODEL"]
    tok = predict.tokenizer()
    model = predict.load(device="mps")
    refs = predict.read("data/dev.jsonl")
    path = Path("work/mps_dev.jsonl")
    rows = predict.read(path) if path.exists() else []
    assert [r["id"] for r in rows] == [r["id"] for r in refs[:len(rows)]]
    start = time.monotonic()
    for batch in predict.batches(model, tok, refs[len(rows):], 8):
        torch.mps.synchronize()
        duration = time.monotonic()-start
        for item in batch:
            item.update(seconds=duration/len(batch), driver_bytes=torch.mps.driver_allocated_memory())
        rows.extend(batch)
        predict.write_rows(path, rows)
        print(len(rows), score(rows, refs[:len(rows)])["accuracy"], duration, flush=True)
        start = time.monotonic()
    predict.write_rows("dev_answers_mps.jsonl", predict.public(rows))


if __name__ == "__main__":
    main()
