"""Качество поиска без LLM: попадают ли эталонные блоки в контекст, который увидит модель.

python scripts/retrieval_recall.py --index ./index --questions data/dev_questions.jsonl \
    --gold data/dev_gold.jsonl --config config.json [--preset NAME] [-v]

Для каждого разрешимого вопроса: recall@ctx = доля блоков лучшего эталонного набора,
попавших в контекст первого раунда (ranked -> expand -> бюджет не учитывается),
и ранги эталонных блоков в общем ранжировании.
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from common import load_config, read_jsonl  # noqa: E402
from evaluate import citation_sets  # noqa: E402
from retriever import Retriever  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--preset", default=None)
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config, a.preset)
    r = Retriever(a.index, cfg)
    gold = {g["id"]: g for g in read_jsonl(a.gold)}
    rec_ctx, rec_any = [], []
    for q in read_jsonl(a.questions):
        g = gold[q["id"]]
        sets = citation_sets(g)
        if not sets:
            continue
        ranked, _ = r.search(q["question"], q["options"])
        chosen = r.expand(ranked, cfg["retrieval"]["ctx_blocks"])
        ids_ctx = {r.blocks[i]["block_id"] for i in chosen}
        rank = {r.blocks[i]["block_id"]: k + 1 for k, i in enumerate(ranked)}
        best = max(sets, key=lambda s: len(s & ids_ctx) / len(s))
        rc = len(best & ids_ctx) / len(best)
        rec_ctx.append(rc)
        rec_any.append(float(bool(best & ids_ctx)))
        ranks = {b: rank.get(b, "-") for b in sorted(best)}
        print(f"{q['id']} recall@ctx={rc:.2f} ranks={ranks}")
        if a.v:
            print("   ctx:", [r.blocks[i]["block_id"] for i in chosen])
    print(f"mean recall@ctx={statistics.mean(rec_ctx):.3f}  hit@ctx={statistics.mean(rec_any):.3f}  "
          f"(n={len(rec_ctx)})")


if __name__ == "__main__":
    main()
