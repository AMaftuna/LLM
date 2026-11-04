"""Проверка ограничения «≤1 млрд параметров» для embedding/reranker (для отчёта).

python scripts/count_params.py config.json ./index
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from retriever import load_embedder, load_reranker  # noqa: E402

cfg = json.load(open(sys.argv[1], encoding="utf-8"))
cache = sys.argv[2] + "/hf_cache"
emb = load_embedder(cfg["models"]["embedding"], cache)
print("embedding params:", sum(p.numel() for p in emb.parameters()))
rr = load_reranker(cfg["models"]["reranker"], cache)
print("reranker params:", sum(p.numel() for p in rr.model.parameters()))
