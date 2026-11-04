"""Сравнение прогонов с baseline: Q, recall эталонных блоков в контексте, стоимость, итоговый балл.

python scripts/compare_runs.py --gold data/dev_gold.jsonl --questions data/dev_questions.jsonl \
    --baseline work/runs/base_dev work/runs/it1_dev [ ... ]

Каждый каталог содержит answers.jsonl и trace.jsonl. C_ref = mean_cost baseline на том же наборе.
recall — доля блоков лучшего эталонного набора среди retrieved_block_ids (по разрешимым вопросам).
"""
from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import read_jsonl  # noqa: E402
from evaluate import citation_sets, evaluate  # noqa: E402


def recall(trace: list[dict], gold: list[dict]) -> float:
    tr = {t["id"]: set(t["retrieved_block_ids"]) for t in trace}
    rs = []
    for g in gold:
        sets = citation_sets(g)
        if sets:
            ret = tr.get(g["id"], set())
            rs.append(max(len(s & ret) / len(s) for s in sets))
    return statistics.mean(rs) if rs else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("runs", nargs="*")
    a = ap.parse_args()
    gold, qs = read_jsonl(a.gold), read_jsonl(a.questions)

    def load(d):
        d = Path(d)
        return read_jsonl(d / "answers.jsonl"), read_jsonl(d / "trace.jsonl")

    bans, btr = load(a.baseline)
    c_ref = evaluate(bans, gold, qs, btr, None)["mean_cost"]
    print(f"C_ref = {c_ref}")
    print(f"{'run':28s} {'acc':>5s} {'Q':>6s} {'recall':>6s} {'cost':>7s} {'cost/C':>6s} {'E':>5s} {'score':>6s}  per-category")
    for d in [a.baseline] + a.runs:
        ans, tr = load(d)
        r = evaluate(ans, gold, qs, tr, c_ref)
        errs = "  FORMAT_ERR" if r["format_errors"] else ""
        viol = "  LIMIT_VIOL" if r["limit_violations"] else ""
        cats = " ".join(f"{k[:6]}={v:.2f}" for k, v in r["per_category"].items())
        print(f"{Path(d).name:28s} {r['answer_accuracy']:5.2f} {r['Q']:6.3f} {recall(tr, gold):6.3f} "
              f"{r['mean_cost']:7.0f} {r['mean_cost'] / c_ref:6.2f} {r['E']:5.2f} {r['final_score']:6.1f}  {cats}{errs}{viol}")


if __name__ == "__main__":
    main()
