"""Прогон трёх конфигураций и двух абляций на открытом наборе -> experiments.csv.

python run_experiments.py --corpus data/corpus.jsonl --questions data/dev_questions.jsonl \
    --gold data/dev_gold.jsonl --config config.json [--c-ref 5000] [--only final,single]

Индексы кладутся в ./work/index_*, ответы — в ./work/runs/<name>/.
Итоговый прогон (final) дополнительно копируется в dev_answers.jsonl / dev_trace.jsonl.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

from common import load_config, read_jsonl
from evaluate import evaluate

# имя в CSV -> (preset или None для итоговой конфигурации)
EXPERIMENTS = [
    ("no_context", "no_context"),
    ("rag_single", "single"),
    ("final", None),
    ("ablation_no_formula_norm", "abl_no_math"),
    ("ablation_no_reranker", "abl_no_rerank"),
]
COLS = ["name", "answer_accuracy", "Q", "mean_input_tokens", "mean_output_tokens",
        "mean_llm_calls", "mean_cost", "median_latency_ms"]


def run(cmd: list[str]) -> None:
    print("$", " ".join(cmd), file=sys.stderr)
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--workdir", default="work")
    ap.add_argument("--c-ref", type=float, default=None,
                    help="по умолчанию — mean_cost прогона rag_single (простой baseline)")
    ap.add_argument("--only", default=None)
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()

    work = Path(a.workdir)
    py = sys.executable
    only = set(a.only.split(",")) if a.only else None
    rows = []
    c_ref = a.c_ref
    for name, preset in EXPERIMENTS:
        if only and name not in only:
            continue
        cfg = load_config(a.config, preset)
        idx = work / ("index_main" if cfg["index"]["math_norm"] else "index_nomath")
        if a.rebuild or not (idx / "meta.json").exists():
            run([py, "build_index.py", "--corpus", a.corpus, "--output", str(idx),
                 "--config", a.config] + (["--preset", preset] if preset else []))
        out = work / "runs" / name
        out.mkdir(parents=True, exist_ok=True)
        run([py, "predict.py", "--index", str(idx), "--questions", a.questions,
             "--output", str(out / "answers.jsonl"), "--trace", str(out / "trace.jsonl"),
             "--config", a.config] + (["--preset", preset] if preset else []))
        res = evaluate(read_jsonl(out / "answers.jsonl"), read_jsonl(a.gold),
                       read_jsonl(a.questions), read_jsonl(out / "trace.jsonl"), c_ref,
                       no_context=(preset == "no_context"))
        (out / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
        row = {"name": name, **{k: res.get(k) for k in COLS[1:]}}
        if preset == "no_context":
            row["Q"] = ""
        rows.append(row)
        # выданного baseline нет: C_ref = средняя стоимость «RAG: один поиск + один вызов»
        if name == "rag_single" and c_ref is None:
            c_ref = res["mean_cost"]
            print(f"C_ref = {c_ref} (из rag_single)", file=sys.stderr)
        print(json.dumps(row, ensure_ascii=False), file=sys.stderr)
        if preset is None:
            shutil.copy(out / "answers.jsonl", "dev_answers.jsonl")
            shutil.copy(out / "trace.jsonl", "dev_trace.jsonl")

    exist = []
    if only and Path("experiments.csv").exists():  # дописываем к старым строкам
        with open("experiments.csv", encoding="utf-8") as f:
            exist = [r for r in csv.DictReader(f) if r["name"] not in {x["name"] for x in rows}]
    with open("experiments.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        order = [n for n, _ in EXPERIMENTS]
        for r in sorted(exist + rows, key=lambda r: order.index(r["name"])):
            w.writerow(r)
    print("experiments.csv записан", file=sys.stderr)


if __name__ == "__main__":
    main()
