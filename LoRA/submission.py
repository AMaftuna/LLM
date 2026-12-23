"""Финальный инференс и проверка воспроизводимости. Не используется при обучении."""

import argparse
import random
from pathlib import Path

from run_experiments import run
from src.common import SEED, read, write_rows

INPUT = Path("data/test_inputs.jsonl")
ADAPTER = Path("runs/adapter")
BASE = Path("test_answers_base.jsonl")
FINAL = Path("test_answers.jsonl")
REPEAT = Path("runs/repeat.jsonl")


def predict(adapter, path, output):
    run("predict.py", "--adapter", adapter, "--input", path, "--output", output, "--resume")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("base", "final", "check", "all"))
    stage = ap.parse_args().stage
    if (
        not (ADAPTER / "adapter_model.safetensors").exists()
        or not Path("runs/final/result.json").exists()
    ):
        raise SystemExit("Сначала завершите итоговое обучение и оценку на dev.")
    run("fetch_data.py", "--test")
    inputs = read(INPUT)
    if len(inputs) != 500 or any("answers" in r for r in inputs):
        raise ValueError("Ожидается 500 уникальных входов без эталонов")
    if stage in ("base", "all"):
        predict("none", INPUT, BASE)
    if stage in ("final", "all"):
        predict(ADAPTER, INPUT, FINAL)
    if stage in ("check", "all"):
        subset = Path("runs/repeat_inputs.jsonl")
        write_rows(subset, random.Random(SEED).sample(inputs, 50))
        predict(ADAPTER, subset, REPEAT)
        run(
            "validate_predictions.py",
            "--input",
            INPUT,
            "--expected",
            500,
            "--pred",
            BASE,
            "--minimum",
            0,
        )
        run(
            "validate_predictions.py",
            "--input",
            INPUT,
            "--expected",
            500,
            "--pred",
            FINAL,
            "--repeat",
            REPEAT,
        )


if __name__ == "__main__":
    main()
