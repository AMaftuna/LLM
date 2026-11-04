"""Сборка индекса.

python build_index.py --corpus corpus.jsonl --output ./index --config config.json

Создаёт в --output:
  blocks.json         исходные блоки (block_id, page, section, text) в порядке корпуса
  bm25.pkl            BM25 по словам + мат-токенам (+ ссылки на теоремы/формулы)
  emb.npy             dense-эмбеддинги (если включены)
  refs.json           где определена «Теорема 5.3», «(5.2)» и на что ссылается блок
  qwen_tokenizer.json токенизатор Qwen для предварительного контроля лимитов
  hf_cache/           веса embedding/reranker моделей (скачиваются здесь, до прогона)
  meta.json, build_stats.json
LLM при сборке не вызывается.
"""
from __future__ import annotations

import argparse
import json
import pickle
import resource
import shutil
import sys
import time
from pathlib import Path

import numpy as np

import textnorm
from common import load_config, read_jsonl
from retriever import BM25, load_embedder, load_reranker


def window_text(blocks: list[dict], i: int, min_chars: int, max_chars: int) -> str:
    """Текст для индексации блока i: заголовок раздела + блок + (если блок короткий)
    следующие блоки того же раздела. Ответ всё равно цитирует исходный block_id i."""
    b = blocks[i]
    parts = [b["text"]]
    total = len(b["text"])
    j = i + 1
    while total < min_chars and j < len(blocks) and blocks[j]["section"] == b["section"]:
        t = blocks[j]["text"]
        if total + len(t) > max_chars:
            t = t[: max_chars - total]
        parts.append(t)
        total += len(t)
        j += 1
    return f"{b['section']}\n" + "\n".join(parts)


def dir_size(p: Path) -> int:
    # симлинки HF-кэша (snapshots -> blobs) не считаем, иначе веса учитываются дважды
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file() and not f.is_symlink())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--preset", default=None, help="набор переопределений из config.presets")
    args = ap.parse_args()

    t0 = time.time()
    cfg = load_config(args.config, args.preset)
    icfg = cfg["index"]
    math_norm = icfg["math_norm"]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    raw = read_jsonl(args.corpus)
    blocks = [{"block_id": str(r["block_id"]), "page": r.get("page"),
               "section": str(r.get("section") or ""), "text": str(r.get("text") or "")}
              for r in raw]
    print(f"[build] блоков: {len(blocks)}", file=sys.stderr)

    # --- тексты для индексации
    win = [window_text(blocks, i, icfg["window_min_chars"], icfg["window_max_chars"])
           for i in range(len(blocks))]

    # --- ссылки: где определён объект и на что ссылается блок
    defs: dict[str, int] = {}
    mentions: dict[str, list[str]] = {}
    for i, b in enumerate(blocks):
        for lab in textnorm.definition_labels(b["text"]):
            defs.setdefault(lab, i)
    for i, b in enumerate(blocks):
        ms = [r for r in dict.fromkeys(textnorm.ref_tokens(b["text"])) if defs.get(r) != i]
        if ms:
            mentions[str(i)] = ms
    print(f"[build] найдено определений: {len(defs)}", file=sys.stderr)

    # --- BM25
    docs = [textnorm.bm25_tokens(t, math_norm) for t in win]
    bm25 = BM25(cfg["retrieval"]["bm25_k1"], cfg["retrieval"]["bm25_b"]).fit(docs)
    with open(out / "bm25.pkl", "wb") as f:
        pickle.dump(bm25, f)

    cache = str(out / "hf_cache")
    # --- dense
    ecfg = cfg["models"]["embedding"]
    if ecfg.get("enabled"):
        model = load_embedder(ecfg, cache)
        texts = [ecfg.get("passage_prefix", "") + textnorm.dense_text(t, math_norm) for t in win]
        emb = model.encode(texts, batch_size=ecfg.get("batch_size", 32), normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=True).astype(np.float32)
        np.save(out / "emb.npy", emb)
        del model
    # --- reranker: только скачиваем веса в кэш индекса
    rcfg = cfg["models"]["reranker"]
    if rcfg.get("enabled"):
        load_reranker(rcfg, cache)

    # --- токенизатор Qwen (для контроля лимитов до отправки запроса)
    tcfg = cfg["models"]["tokenizer"]
    try:
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(tcfg["name"], "tokenizer.json", revision=tcfg["revision"],
                            cache_dir=cache)
        dst = out / "qwen_tokenizer.json"
        dst.unlink(missing_ok=True)       # в HF-кэше файл только для чтения: copyfile без прав
        shutil.copyfile(p, dst)
    except Exception as e:  # noqa: BLE001
        print(f"[build] WARNING: токенизатор не скачан ({e}); будет оценка по символам",
              file=sys.stderr)

    (out / "blocks.json").write_text(json.dumps(blocks, ensure_ascii=False), encoding="utf-8")
    (out / "refs.json").write_text(json.dumps({"defs": defs, "mentions": mentions},
                                              ensure_ascii=False), encoding="utf-8")
    (out / "meta.json").write_text(json.dumps({
        "math_norm": math_norm, "n_blocks": len(blocks),
        "embedding": ecfg if ecfg.get("enabled") else None,
        "reranker": rcfg if rcfg.get("enabled") else None,
        "index_cfg": icfg}, ensure_ascii=False, indent=2), encoding="utf-8")

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # Linux: КиБ, macOS: байты
    peak_mb = rss / 2**20 if sys.platform == "darwin" else rss / 1024
    stats = {"build_seconds": round(time.time() - t0, 1), "peak_rss_mb": round(peak_mb, 1),
             "index_mb_without_weights": round((dir_size(out) - dir_size(Path(cache))
                                                if Path(cache).exists() else dir_size(out)) / 2**20, 2),
             "index_mb_total": round(dir_size(out) / 2**20, 1)}
    (out / "build_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[build] готово: {stats}", file=sys.stderr)


if __name__ == "__main__":
    main()
