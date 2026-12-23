"""Оркестратор. Каждый запуск модели идёт в новом процессе и освобождает CUDA при выходе."""

import argparse
import csv
import io
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

from src.common import dump, save
from src.recovery import wait_power

VARIANTS = ("A", "B", "C", "D")
NAMES = ("zero", "few", *VARIANTS, "C_plain", "final")
COLUMNS = ["name", "trainable_params", "train_minutes", "peak_memory_gb", "dev_accuracy"]
DETAILS = [
    "variant",
    "step",
    "trainable_fraction",
    "train_loss",
    "name_accuracy",
    "positive",
    "negative",
    "valid_share",
    "infer_minutes",
    "infer_peak_gb",
    "driver_peak_gb",
    "infer_driver_gb",
    "infer_batch",
    "infer_device",
    "device",
    "n",
]


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def run(*args):
    command = [sys.executable, "-u", *map(str, args)]
    if args[0] == "train.py" and os.environ.get("LORA_SESSION_MINUTES"):
        command.extend(["--session-minutes", os.environ["LORA_SESSION_MINUTES"]])
    managed = os.environ.get("LORA_MANAGED") == "1"
    lock = os.environ.get("LORA_LOCK_FD")
    attempts = 0
    while True:
        wait_power()
        try:
            if managed:
                import collections

                tail = collections.deque(maxlen=50)
                with subprocess.Popen(
                    command,
                    pass_fds=(int(lock),) if lock else (),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    errors="replace",
                ) as job:
                    for line in job.stdout:
                        print(line, end="", flush=True)
                        tail.append(line)
                    code = job.wait()
            else:
                code = subprocess.run(command).returncode
            if args[0] == "train.py" and code == 75:
                print("Продолжаю со следующего шага в новом процессе", flush=True)
                continue
            if code == 76 and managed:
                raise SystemExit(76)
            if code:
                raise subprocess.CalledProcessError(code, command)
            return
        except subprocess.CalledProcessError as exc:
            if not managed or args[0] not in {"train.py", "evaluate.py", "predict.py", "fetch_data.py"}:
                raise
            message = "".join(tail).lower()
            transient = exc.returncode in {-9, -6, -11} or any(
                t in message
                for t in (
                    "out of memory",
                    "cannot allocate memory",
                    "неустойчивый backward",
                    "неконечный forward",
                    "timed out",
                    "connection reset",
                    "temporarily unavailable",
                    "http error 50",
                    "connection aborted",
                    "command buffer exited",
                )
            )
            if not transient or attempts >= 2:
                raise
            traceback.print_exc()
            attempts += 1
            print(
                f"Временная ошибка, повтор {attempts}/2 из checkpoint через {attempts * 60} с",
                flush=True,
            )
            time.sleep(attempts * 60)


def results(root):
    return {n: load(root / n / "result.json") for n in NAMES if (root / n / "result.json").exists()}


def tables(root, smoke=False):
    rows = results(root)
    for file, fields in [("experiments.csv", COLUMNS), ("diagnostics.csv", COLUMNS + DETAILS)]:
        out = io.StringIO()
        writer = csv.DictWriter(out, fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows.values())
        save((root if smoke else Path(".")) / file, out.getvalue())
        print(out.getvalue())


def choose(root):
    rows = results(root)
    if not set(VARIANTS).issubset(rows):
        raise ValueError("Для выбора победителя нужны A, B, C и D")
    controls = []
    for name in VARIANTS:
        cfg = load(root / name / "train.json")["config"]
        if cfg["variant"] != name or cfg["smoke"] or rows[name]["n"] != 300:
            raise ValueError(f"Неполный эксперимент {name}")
        controls.append({key: value for key, value in cfg.items() if key != "variant"})
    if any(control != controls[0] for control in controls[1:]):
        raise ValueError("Разные данные, устройства или настройки в A–D. Проверьте train.json.")
    return max(
        VARIANTS,
        key=lambda n: (
            rows[n]["dev_accuracy"],
            -rows[n]["trainable_params"],
            -rows[n]["peak_memory_gb"],
        ),
    )


def execute(name, root, smoke, checkpointing):
    path = root / name
    if (path / "result.json").exists():
        print(f"{name} уже завершён в {path}")
        return
    flags = ["--smoke"] if smoke else []
    if name in ("zero", "few"):
        run("evaluate.py", "--out", path, *flags, *(["--few"] if name == "few" else []))
        row = dict(name=name, trainable_params=0, train_minutes=0, **load(path / "metrics.json"))
        row["peak_memory_gb"] = row["infer_peak_gb"]
        row["device"] = row["infer_device"]
    else:
        final = name == "final"
        variant = ("A" if smoke else choose(root)) if final else name[0]
        if not (path / "train.json").exists():
            run(
                "train.py",
                "--variant",
                variant,
                "--out",
                path,
                *flags,
                *(["--full"] if final else []),
                *(["--no-aug"] if name == "C_plain" else []),
                *(["--checkpointing"] if checkpointing else []),
            )
        training = load(path / "train.json")
        cfg = training["config"]
        if cfg["variant"] != variant or cfg["smoke"] != smoke or cfg.get("pilot"):
            raise ValueError("Несовместимые файлы запуска")
        candidates = []
        for step in training["checkpoints"]:
            adapter, dev = path / f"step-{step}", path / f"dev-{step}"
            if not (dev / "metrics.json").exists():
                run("evaluate.py", "--adapter", adapter, "--out", dev, *flags)
            candidates.append(
                dict(
                    name=name,
                    variant=variant,
                    device=cfg["device"],
                    trainable_params=training["trainable_params"],
                    trainable_fraction=training["trainable_fraction"],
                    **load(path / f"stats-{step}.json"),
                    **load(dev / "metrics.json"),
                )
            )
        row = max(candidates, key=lambda x: x["dev_accuracy"])
        if final:
            dump(path / "checkpoints.json", candidates)
            shutil.copytree(path / f"step-{row['step']}", root / "adapter", dirs_exist_ok=True)
            for file in ("dev_answers.jsonl", "errors.jsonl"):
                shutil.copyfile(path / f"dev-{row['step']}" / file, path / file)
    dump(path / "result.json", row)
    print(row, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name", choices=[*NAMES, "all", "table"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--checkpointing", action="store_true")
    args = ap.parse_args()
    root = Path("smoke" if args.smoke else "runs")
    names = ["zero", "few", "A", "final"] if args.smoke else [n for n in NAMES if n != "C_plain"]
    if args.name == "table":
        tables(root, args.smoke)
        return
    for name in names if args.name == "all" else [args.name]:
        execute(name, root, args.smoke, args.checkpointing)
        tables(root, args.smoke)


if __name__ == "__main__":
    main()
