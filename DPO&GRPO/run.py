"""Запуск по этапам. Повторный запуск продолжает сохранённую сессию."""
import argparse
import gc
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import torch

from fetch_data import fetch
from predict import BATCH, batches, load, public, read, save, tokenizer, write_rows
from results import summarize

NAMES = ("base", "dpo", "grpo", "dpo_beta")
STAGES = ("pilot", "pairs", "dpo", "grpo", "dpo_beta", "dev", "test")


def snapshot():
    summarize()
    paths = [Path("experiments.csv"), Path("reward_curve.png"), Path("report.md"),
             Path("metrics.json"), Path("reward_history.csv"), *Path(".").glob("*_answers_*.jsonl")]
    with zipfile.ZipFile("HW04.tmp", "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for p in paths + list(Path("work").glob("*.json*")):
            if p.is_file():
                z.write(p)
        for name in NAMES[1:]:
            for f in ("adapter_config.json", "adapter_model.safetensors"):
                path = Path("adapters", name, f)
                if path.exists():
                    z.write(path, compress_type=zipfile.ZIP_STORED)
    Path("HW04.tmp").replace("HW04.zip")


def evaluate(name, split, stop=None):
    source = "dev" if split == "dev" else "test_inputs"
    refs = read(f"data/{source}.jsonl")
    path = Path(f"work/{split}_{name}.jsonl")
    rows = read(path) if path.exists() else []
    assert [x["id"] for x in rows] == [r["id"] for r in refs[:len(rows)]]
    pending = refs[len(rows):stop]
    if pending:
        torch.cuda.reset_peak_memory_stats()
        model, tok = load("none" if name == "base" else f"adapters/{name}"), tokenizer()
        t = time.monotonic()
        for batch in batches(model, tok, pending):
            seconds = time.monotonic() - t
            for x in batch:
                x["seconds"] = seconds / len(batch)
                x["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
            rows.extend(batch)
            write_rows(path, rows)
            print(split, name, len(rows), "/", len(refs), "format",
                  round(sum(r["answer"] is not None for r in rows)/len(rows), 4), flush=True)
            if len(rows) % (BATCH*3) == 0:
                snapshot()
            t = time.monotonic()
        del model
        gc.collect()
        torch.cuda.empty_cache()
    if len(rows) == len(refs):
        write_rows(f"{split}_answers_{name}.jsonl", public(rows))
    snapshot()


def main(stage):
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Выберите одну GPU T4 в Colab")
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    fetch()
    Path("work").mkdir(exist_ok=True)
    for step in STAGES if stage == "all" else [stage]:
        print("\n==", step, "==", flush=True)
        if step == "pilot":
            evaluate("base", "dev", BATCH)
        elif step in ("dev", "test"):
            for name in NAMES if step == "dev" else NAMES[:3]:
                evaluate(name, step)
        else:
            if not Path(f"work/{step}.json").exists():
                subprocess.run([sys.executable, "-u", "train.py", step], check=True)
            snapshot()
            if step != "pairs":
                evaluate(step, "dev", BATCH)
        print(Path("experiments.csv").read_text(), "Сохранён HW04.zip", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["all", *STAGES], default="all", nargs="?")
    main(parser.parse_args().stage)
