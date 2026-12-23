"""Архив с явным перечнем файлов. По умолчанию собирает исходный комплект."""

import argparse
import zipfile
from pathlib import Path

from run_experiments import results, run

FILES = [
    ".gitignore",
    "README.md",
    "requirements.txt",
    "requirements-mac.txt",
    "MAC.md",
    "COLAB.md",
    "train.ipynb",
    "report.md",
    "experiments.csv",
    "diagnostics.csv",
    "eda.json",
    "CHECKLIST.md",
    "GRADING.md",
    "DEFENSE.md",
    "BASELINE_AUDIT.md",
]
SCRIPTS = [
    "analyze",
    "audit_dev",
    "verify_series",
    "mac_service",
    "evaluate",
    "fetch_data",
    "make_report",
    "local_run",
    "package_project",
    "predict",
    "run_experiments",
    "score",
    "submission",
    "train",
    "validate_predictions",
]
FILES += [s + ".py" for s in SCRIPTS]
FILES += [
    "src/" + s + ".py"
    for s in ("__init__", "common", "data", "modeling", "prompts", "runtime", "recovery")
]
FILES += ["tests/test_project.py", "tests/test_runtime.py"]


def package(submit):
    files = list(FILES)
    if Path("pilot_results.csv").is_file():
        files.append("pilot_results.csv")
    if submit:
        if not {"zero", "few", "A", "B", "C", "D", "final"} <= results(Path("runs")).keys():
            raise SystemExit("Не все обязательные замеры готовы")
        run("run_experiments.py", "table")
        run("make_report.py")
        run(
            "validate_predictions.py",
            "--input",
            "data/test_inputs.jsonl",
            "--expected",
            500,
            "--pred",
            "test_answers_base.jsonl",
            "--minimum",
            0,
        )
        run(
            "validate_predictions.py",
            "--input",
            "data/test_inputs.jsonl",
            "--expected",
            500,
            "--pred",
            "test_answers.jsonl",
            "--repeat",
            "runs/repeat.jsonl",
        )
        files.extend(["test_answers_base.jsonl", "test_answers.jsonl"])
    if submit:
        run("verify_series.py", "status")
    name = "submission.zip" if submit else "LoRA.zip"
    with zipfile.ZipFile(name, "w", zipfile.ZIP_DEFLATED) as z:
        for path in files:
            z.write(path)
    with zipfile.ZipFile(name) as z:
        assert z.testzip() is None
    print(name, len(files), "файлов")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--submit", action="store_true")
    package(ap.parse_args().submit)
