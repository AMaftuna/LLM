"""Поиск: BM25 (слова + мат-токены) + dense (e5) → RRF → cross-encoder rerank
→ отбор контекста с соседями и блоками, на которые есть ссылки (теорема 5.3, формула (5.2)).
"""
from __future__ import annotations

import json
import math
import re
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import textnorm


# --------------------------------------------------------------------------- #
# BM25 (собственная реализация, без внешних зависимостей)
# --------------------------------------------------------------------------- #
class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b

    def fit(self, docs: list[list[str]]) -> "BM25":
        self.n = len(docs)
        self.doclen = np.array([len(d) for d in docs], dtype=np.float32)
        self.avgdl = float(self.doclen.mean()) if self.n else 1.0
        post: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, d in enumerate(docs):
            for t, c in Counter(d).items():
                post[t].append((i, c))
        self.post = {t: (np.array([p[0] for p in ps], dtype=np.int32),
                         np.array([p[1] for p in ps], dtype=np.float32)) for t, ps in post.items()}
        self.idf = {t: math.log(1 + (self.n - len(ps[0]) + 0.5) / (len(ps[0]) + 0.5))
                    for t, ps in self.post.items()}
        return self

    def scores(self, query: list[str]) -> np.ndarray:
        s = np.zeros(self.n, dtype=np.float32)
        norm = self.k1 * (1 - self.b + self.b * self.doclen / self.avgdl)
        for t, qtf in Counter(query).items():
            if t not in self.post:
                continue
            ids, tf = self.post[t]
            s[ids] += self.idf[t] * tf * (self.k1 + 1) / (tf + norm[ids]) * (1 + 0.2 * (qtf - 1))
        return s


# --------------------------------------------------------------------------- #
# Модели (ленивая загрузка; веса — в index/hf_cache)
# --------------------------------------------------------------------------- #
def load_embedder(mcfg: dict, cache_dir: str):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(mcfg["name"], revision=mcfg["revision"], device="cpu",
                            cache_folder=cache_dir)
    m.max_seq_length = mcfg.get("max_seq_length", 512)
    return m


def load_reranker(mcfg: dict, cache_dir: str):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(mcfg["name"], revision=mcfg["revision"], device="cpu",
                        max_length=mcfg.get("max_length", 512), cache_folder=cache_dir)


_STATEMENT_RE = re.compile(r"^\s*(Теорема|Лемма|Определение|Следствие|Замечание|Предложение|Утверждение)"
                           r"(\s+\d+(\.\d+)?|\s*\(|\.)")


def block_kind(text: str) -> str:
    if _STATEMENT_RE.match(text):
        return "statement"
    if text.lstrip().startswith("Доказательство"):
        return "proof"
    return "other"


# --------------------------------------------------------------------------- #
class Retriever:
    def __init__(self, index_dir: str | Path, cfg: dict):
        self.dir = Path(index_dir)
        self.cfg = cfg
        self.rcfg = cfg["retrieval"]
        meta = json.loads((self.dir / "meta.json").read_text(encoding="utf-8"))
        self.math_norm = meta["math_norm"]
        self.blocks = json.loads((self.dir / "blocks.json").read_text(encoding="utf-8"))
        self.id2idx = {b["block_id"]: i for i, b in enumerate(self.blocks)}
        # тип блока: формулировка (теорема/определение/следствие/…), доказательство, прочее
        self.kind = [block_kind(b["text"]) for b in self.blocks]
        refs = json.loads((self.dir / "refs.json").read_text(encoding="utf-8"))
        self.defs: dict[str, int] = refs["defs"]          # ref_teorema_5_3 -> block idx
        self.mentions: dict[str, list[str]] = refs["mentions"]  # block idx -> refs
        with open(self.dir / "bm25.pkl", "rb") as f:
            self.bm25: BM25 = pickle.load(f)
        self.emb = None
        self.embedder = None
        self.reranker = None
        ecfg = cfg["models"]["embedding"]
        if self.rcfg.get("use_dense", True) and ecfg.get("enabled") and (self.dir / "emb.npy").exists():
            self.emb = np.load(self.dir / "emb.npy")
            self.embedder = load_embedder(ecfg, str(self.dir / "hf_cache"))
        rr = cfg["models"]["reranker"]
        if self.rcfg.get("use_reranker", True) and rr.get("enabled"):
            self.reranker = load_reranker(rr, str(self.dir / "hf_cache"))

    # ---------------- запросы ---------------- #
    def build_queries(self, question: str, options: list[dict], extra: str | None = None) -> list[str]:
        qs = [question]
        if self.rcfg.get("option_queries", True):
            qs += [f"{question}\n{o['text']}" for o in options]
            qs.append("\n".join(o["text"] for o in options))
        if extra:
            qs = [extra, f"{extra}\n{question}"]
        return qs

    def _rank_lists(self, queries: list[str]) -> list[np.ndarray]:
        k = self.rcfg["topk_per_query"]
        lists = []
        for q in queries:
            s = self.bm25.scores(textnorm.bm25_tokens(q, self.math_norm))
            if s.max() > 0:
                lists.append(("bm25", np.argsort(-s)[:k]))
        if self.embedder is not None:
            pref = self.cfg["models"]["embedding"].get("query_prefix", "")
            qv = self.embedder.encode([pref + textnorm.dense_text(q, self.math_norm) for q in queries],
                                      normalize_embeddings=True, convert_to_numpy=True)
            sims = qv @ self.emb.T
            for row in sims:
                lists.append(("dense", np.argsort(-row)[:k]))
        return lists

    def search(self, question: str, options: list[dict], extra_query: str | None = None,
               exclude: set[int] | None = None) -> tuple[list[int], dict]:
        """Возвращает индексы блоков по убыванию релевантности и отладочную информацию."""
        queries = self.build_queries(question, options, extra_query)
        rrf_k = self.rcfg["rrf_k"]
        w = {"bm25": self.rcfg.get("w_bm25", 1.0), "dense": self.rcfg.get("w_dense", 1.0)}
        fused: dict[int, float] = defaultdict(float)
        for kind, ranking in self._rank_lists(queries):
            for r, idx in enumerate(ranking):
                fused[int(idx)] += w[kind] / (rrf_k + r + 1)

        # явные ссылки в вопросе: «теорема 5.4», «формула (5.2)»
        qrefs = textnorm.ref_tokens(question + " " + " ".join(o["text"] for o in options)
                                    + " " + (extra_query or ""))
        forced = [self.defs[r] for r in qrefs if r in self.defs]
        for idx in forced:
            fused[idx] += 1.0

        # априорный вес типа блока: эталонные ссылки — формулировки, а не доказательства
        kb = {"statement": self.rcfg.get("statement_boost", 0.0),
              "proof": -self.rcfg.get("proof_penalty", 0.0), "other": 0.0}
        for idx in fused:
            fused[idx] *= 1.0 + kb[self.kind[idx]]
        if exclude:
            for idx in list(fused):
                if idx in exclude:
                    del fused[idx]
        cand = sorted(fused, key=lambda i: -fused[i])
        debug = {"n_queries": len(queries), "forced_refs": qrefs}

        if self.reranker is not None and cand:
            top = cand[: self.rcfg["rerank_top"]]
            rq = extra_query or (question + "\n" + "\n".join(f"{o['id']}. {o['text']}" for o in options))
            pairs = [(rq, self.blocks[i]["text"][:1500]) for i in top]
            sc = self.reranker.predict(pairs, batch_size=8, show_progress_bar=False)
            # итог: rerank + небольшой вклад RRF, чтобы не терять блоки, найденные многими запросами
            mix = {i: float(s) + 5.0 * fused[i] + self.rcfg.get("rerank_kind_weight", 0.0) * kb[self.kind[i]]
                   for i, s in zip(top, sc)}
            for i in forced:
                if i in mix:
                    mix[i] += 1.0
            cand = sorted(top, key=lambda i: -mix[i]) + cand[len(top):]
            debug["rerank_top"] = [[self.blocks[i]["block_id"], round(mix[i], 3)] for i in cand[:8]]
        return cand, debug

    # ---------------- контекст ---------------- #
    def expand(self, ranked: list[int], n_main: int) -> list[int]:
        """Берём n_main лучших блоков, добавляем соседей для самых лучших
        и блоки-определения объектов, на которые они ссылаются."""
        main = ranked[:n_main]
        chosen = list(main)
        seen = set(chosen)
        if self.rcfg.get("ref_expansion", True):
            added = 0
            for i in main[:3]:
                for r in self.mentions.get(str(i), []):
                    j = self.defs.get(r)
                    if j is not None and j not in seen and added < self.rcfg["max_ref_blocks"]:
                        chosen.append(j)
                        seen.add(j)
                        added += 1
        for i in main[: self.rcfg.get("neighbors_for_top", 0)]:
            for j in (i - 1, i + 1):
                if 0 <= j < len(self.blocks) and j not in seen \
                        and self.blocks[j]["section"] == self.blocks[i]["section"]:
                    chosen.append(j)
                    seen.add(j)
        return chosen  # порядок = приоритет при обрезке по бюджету
