"""Полная локальная серия. Успешные этапы переиспользуются при повторном запуске."""

import argparse
import csv
import fcntl
import io
import json
import math
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path

from run_experiments import VARIANTS, load, run
from src.common import dump, save

LOGS = Path("local_logs")
PILOTS = Path("pilots")


def status(stage, **details):
    record = dict(stage=stage, date=datetime.now().astimezone().isoformat(), pid=os.getpid(), **details)
    print(record, flush=True)
    dump(LOGS / "status.json", record)


def pilot_table():
    records = []
    controls = set()
    for name in VARIANTS:
        path = PILOTS / name
        if not (path / "train.json").exists():
            continue
        training = load(path / "train.json")
        cfg = training["config"]
        step = cfg["steps"]
        stats = load(path / f"stats-{step}.json")
        if (
            not cfg["pilot"]
            or cfg["variant"] != name
            or cfg["train_rows"] != 40
            or not math.isfinite(stats["train_loss"])
            or not (path / f"step-{step}/adapter_model.safetensors").exists()
        ):
            raise RuntimeError(f"Недостоверный пилот {name}")
        controls.add((cfg["input_hash"], cfg["device"], cfg["seed"], cfg["effective"], cfg["lr"]))
        seconds = stats["train_minutes"] * 60 / cfg["train_rows"]
        records.append(
            dict(
                name=name,
                device=cfg["device"],
                trainable_params=training["trainable_params"],
                train_rows=cfg["train_rows"],
                **stats,
                seconds_per_row=seconds,
                estimated_comparison_hours=seconds * 1250 / 3600,
                estimated_final_hours=seconds * 6250 / 3600,
            )
        )
    if len(controls) > 1:
        raise RuntimeError("Пилоты запущены в разных условиях")
    if records:
        out = io.StringIO()
        writer = csv.DictWriter(out, list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
        save("pilot_results.csv", out.getvalue())
        print(out.getvalue(), flush=True)
    if len(records) == len(VARIANTS):
        compare = sum(row["estimated_comparison_hours"] for row in records)
        finals = [row["estimated_final_hours"] for row in records]
        estimate = dict(
            training_hours_min=compare + min(finals),
            training_hours_max=compare + max(finals),
            max_observed_gb=max(row["peak_memory_gb"] for row in records),
        )
        dump(LOGS / "forecast.json", estimate)
        print("Экстраполяция без инференса", estimate, flush=True)
    return records


def show_status():
    state_file = LOGS / "status.json"
    if state_file.exists():
        state = load(state_file)
        print("Этап", state["stage"], state.get("variant", ""), state["date"])
        if state["stage"] == "error":
            print(state["message"])
        elif state["stage"] == "waiting_for_charge":
            try:
                os.kill(state["pid"], 0)
            except ProcessLookupError:
                print("После выключения компьютера возобновите серию командой local_run.py.")
            except PermissionError:
                print("Последнее состояние — ожидание зарядки. Из песочницы PID недоступен.")
            else:
                print("Ожидание зарядки, автоматическое продолжение с шага", state["checkpoint"])
        elif state["stage"] not in {"done", "pilots_done", "paused"}:
            with (LOGS / "local.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    print("Процесс не держит блокировку. Для продолжения запустите local_run.py.")
                except BlockingIOError:
                    print("Процесс запущен, PID", state["pid"])
    for root in (PILOTS, Path("runs")):
        for folder in sorted(root.glob("*")):
            if (folder / "checkpoint.json").is_file() and not (folder / "train.json").exists():
                print(folder, "сохранён шаг", load(folder / "checkpoint.json")["step"])
            log = folder / "log.jsonl"
            if log.is_file():
                events = log.read_text().splitlines()
                if events:
                    try:
                        last = json.loads(events[-1])
                    except json.JSONDecodeError:
                        continue
                    print(
                        folder,
                        f"шаг {last['step']}/{last['steps']}, loss {last['loss']:.4f}, {last['minutes']:.1f} мин",
                    )
    for p in sorted(Path("runs").rglob("*.partial")) + sorted(Path(".").glob("test_answers*.partial")):
        data = load(p)
        n = len(data["predictions"])
        done = data["offset"]
        left = data["elapsed"] * (n - done) / max(done, 1)
        print(p, f"{done}/{n}, осталось примерно {left / 60:.1f} мин на эту выборку")
    if Path("experiments.csv").is_file():
        print(Path("experiments.csv").read_text())


def series(pilots_only):
    os.environ.setdefault("LORA_SESSION_MINUTES", "100")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    if Path(".local/hub/models--Qwen--Qwen3.5-0.8B/snapshots").exists():
        os.environ.setdefault("HF_HOME", str(Path(".local").resolve()))
    status("data")
    run("fetch_data.py")
    for name in VARIANTS:
        if not (PILOTS / name / "train.json").exists():
            status("pilot", variant=name)
            run("train.py", "--pilot", "--variant", name, "--out", PILOTS / name)
    pilot_table()
    if pilots_only:
        status("pilots_done")
        return
    for name in ("zero", "few", *VARIANTS, "final"):
        if (Path("runs") / name / "result.json").exists():
            continue
        if name == "final":
            run("verify_series.py", "selection")
        status("experiment", variant=name)
        run("run_experiments.py", name)
        run("make_report.py")
    status("score")
    run(
        "score.py",
        "--pred",
        "runs/final/dev_answers.jsonl",
        "--ref",
        "data/dev.jsonl",
        "--errors",
        "runs/final/official_errors.jsonl",
    )
    for stage in ("base", "final", "check"):
        status("submission", variant=stage)
        run("submission.py", stage)
    status("archive")
    run("verify_series.py", "release")
    run("package_project.py", "--submit")
    status("done")
    (LOGS / "completed").touch()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pilots-only", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()
    LOGS.mkdir(exist_ok=True)
    if args.status:
        show_status()
        sys.exit()
    if args.summary:
        pilot_table()
        sys.exit()
    with (LOGS / "local.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Локальная серия уже выполняется") from None
        os.environ["LORA_MANAGED"] = "1"
        os.environ["LORA_LOCK_FD"] = str(lock.fileno())
        try:
            series(args.pilots_only)
        except SystemExit as exc:
            if exc.code != 76:
                raise
            status("paused")
        except Exception as exc:
            status("error", message=str(exc), traceback=traceback.format_exc())
            raise
