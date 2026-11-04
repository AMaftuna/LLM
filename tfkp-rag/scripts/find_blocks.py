"""Поиск блоков корпуса по запросу — чтобы заполнить citation_sets в own_gold.jsonl
и разбирать ошибки для отчёта.

python scripts/find_blocks.py ./index "теорема Руше число нулей" [-k 8]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402

import textnorm  # noqa: E402
from retriever import BM25  # noqa: E402,F401  (нужен для unpickle)

ap = argparse.ArgumentParser()
ap.add_argument("index")
ap.add_argument("query")
ap.add_argument("-k", type=int, default=8)
a = ap.parse_args()

import json  # noqa: E402
import pickle  # noqa: E402

idx = Path(a.index)
blocks = json.loads((idx / "blocks.json").read_text(encoding="utf-8"))
math_norm = json.loads((idx / "meta.json").read_text(encoding="utf-8"))["math_norm"]
bm25 = pickle.load(open(idx / "bm25.pkl", "rb"))
s = bm25.scores(textnorm.bm25_tokens(a.query, math_norm))
for i in np.argsort(-s)[: a.k]:
    b = blocks[i]
    print(f"{b['block_id']}  p.{b['page']}  score={s[i]:.2f}  {b['section'][:50]}")
    print("    " + b["text"][:300].replace("\n", " "))
