"""Проверка формата и оценка по правилам задания (п. 5).

python evaluate.py --answers dev_answers.jsonl --gold dev_gold.jsonl \
                   --questions dev_questions.jsonl --trace dev_trace.jsonl [--c-ref 5000]

Формат dev_gold.jsonl заранее не известен: имена полей подбираются из нескольких
вариантов (см. GOLD_KEYS). Если поле не нашлось — скрипт скажет какое.
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict

from common import read_jsonl

GOLD_KEYS = {
    "answers": ["answer_ids", "answers", "correct_ids", "correct", "answer"],
    "abstain": ["abstain", "is_abstain", "insufficient"],
    "cit_sets": ["citation_sets", "evidence_sets", "allowed_citation_sets", "allowed_citations",
                 "gold_citations", "citations", "evidence", "sources"],
    "category": ["category", "type", "question_type", "kind"],
}
ABSTAIN_CATS = {"insufficient", "недостаточность", "недостаточность источника",
                "недостаточность данных", "abstain", "unanswerable"}


def g(d: dict, kind: str, default=None):
    for k in GOLD_KEYS[kind]:
        if k in d:
            return d[k]
    return default


def citation_sets(gold: dict) -> list[set[str]]:
    v = g(gold, "cit_sets", [])
    if not v:
        return []
    if isinstance(v, list) and v and isinstance(v[0], str):
        return [set(v)]
    out = []
    for s in v:
        if isinstance(s, dict):
            s = s.get("block_ids") or s.get("citations") or []
        out.append(set(s))
    return out


def f1(pred: set, gold: set) -> float:
    if not pred or not gold:
        return 0.0
    tp = len(pred & gold)
    if tp == 0:
        return 0.0
    p, r = tp / len(pred), tp / len(gold)
    return 2 * p * r / (p + r)


def check_record(r: dict, q: dict | None) -> list[str]:
    err = []
    if not isinstance(r.get("abstain"), bool):
        err.append("abstain не bool")
    a, c = r.get("answer_ids"), r.get("citations")
    if not isinstance(a, list) or not isinstance(c, list):
        return err + ["answer_ids/citations не списки"]
    if len(set(a)) != len(a) or len(set(c)) != len(c):
        err.append("дубли")
    if r.get("abstain") is True and (a or c):
        err.append("при отказе списки должны быть пусты")
    if r.get("abstain") is False and (not a or not c):
        err.append("без отказа списки должны быть непусты")
    if len(c) > 4:
        err.append(">4 ссылок")
    rat = r.get("rationale")
    if not isinstance(rat, str) or not rat.strip() or len(rat) > 1200:
        err.append("rationale пуст или >1200")
    if q is not None:
        ids = {o["id"] for o in q["options"]}
        if any(x not in ids for x in a):
            err.append("неизвестный id варианта")
    return err


def evaluate(answers: list[dict], gold: list[dict], questions: list[dict] | None,
             trace: list[dict] | None, c_ref: float | None, no_context: bool = False) -> dict:
    qmap = {q["id"]: q for q in questions} if questions else {}
    amap = {}
    fmt_errors = {}
    for r in answers:
        if r["id"] in amap:
            fmt_errors[r["id"]] = ["дубль id"]
        amap[r["id"]] = r
    extra = set(amap) - {x["id"] for x in gold}
    per_cat: dict[str, list[float]] = defaultdict(list)
    acc, rows = [], []
    for gd in gold:
        qid = gd["id"]
        r = amap.get(qid)
        g_abst = bool(g(gd, "abstain", False))
        cat = str(g(gd, "category", "all"))
        if cat.lower() in ABSTAIN_CATS:
            g_abst = True
        if r is None:
            fmt_errors[qid] = ["нет ответа"]
            s, a_ok = 0.0, 0
        else:
            errs = check_record(r, qmap.get(qid))
            if no_context:  # без контекста ссылок нет — проверяем только варианты
                errs = [e for e in errs if "списки должны быть непусты" not in e]
            if errs:
                fmt_errors[qid] = errs
            if g_abst:
                a_ok = int(r.get("abstain") is True)
                s = float(a_ok)
            else:
                gold_ans = set(g(gd, "answers", []) or [])
                a_ok = int(r.get("abstain") is False and set(r.get("answer_ids", [])) == gold_ans)
                F = max([f1(set(r.get("citations", [])), cs) for cs in citation_sets(gd)] or [0.0])
                s = a_ok * (0.8 + 0.2 * F)
            if errs and not no_context:
                s = 0.0
        acc.append(a_ok)
        per_cat[cat].append(s)
        rows.append({"id": qid, "category": cat, "score": round(s, 3), "answer_ok": a_ok})
    Q = statistics.mean(statistics.mean(v) for v in per_cat.values()) if per_cat else 0.0
    res = {"n": len(gold), "answer_accuracy": round(statistics.mean(acc), 4) if acc else 0,
           "Q": None if no_context else round(Q, 4),
           "per_category": {k: round(statistics.mean(v), 4) for k, v in per_cat.items()},
           "format_errors": fmt_errors, "extra_ids": sorted(extra), "rows": rows}
    if trace:
        tin = [t["input_tokens"] for t in trace]
        tout = [t["output_tokens"] for t in trace]
        calls = [t["llm_calls"] for t in trace]
        cost = [i + 4 * o + 256 * c for i, o, c in zip(tin, tout, calls)]
        res.update({"mean_input_tokens": round(statistics.mean(tin), 1),
                    "mean_output_tokens": round(statistics.mean(tout), 1),
                    "mean_llm_calls": round(statistics.mean(calls), 3),
                    "mean_cost": round(statistics.mean(cost), 1),
                    "median_latency_ms": statistics.median(t["elapsed_ms"] for t in trace),
                    "limit_violations": [t["id"] for t in trace if t["llm_calls"] > 4
                                         or t["input_tokens"] > 16384 or t["output_tokens"] > 4096]})
        if c_ref and not no_context:
            E = min(1.0, c_ref / max(res["mean_cost"], 1))
            if res["limit_violations"]:
                E = 0.0
            res["E"] = round(E, 4)
            res["final_score"] = round(75 * Q + 25 * Q * E, 2)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--questions")
    ap.add_argument("--trace")
    ap.add_argument("--c-ref", type=float, default=None)
    ap.add_argument("--no-context", action="store_true")
    ap.add_argument("--show-rows", action="store_true")
    a = ap.parse_args()
    gold = read_jsonl(a.gold)
    if gold and g(gold[0], "answers") is None and g(gold[0], "abstain") is None:
        print("WARNING: не нашёл поле ответа в gold; ключи:", list(gold[0]))
    res = evaluate(read_jsonl(a.answers), gold, read_jsonl(a.questions) if a.questions else None,
                   read_jsonl(a.trace) if a.trace else None, a.c_ref, a.no_context)
    if not a.show_rows:
        res.pop("rows")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
