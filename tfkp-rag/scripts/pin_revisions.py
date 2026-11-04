"""Закрепляет ревизии (commit sha) всех моделей из config.json.

python scripts/pin_revisions.py config.json
Запускать один раз при разработке (нужен доступ к huggingface.co).
"""
import json
import sys

from huggingface_hub import HfApi

path = sys.argv[1] if len(sys.argv) > 1 else "config.json"
cfg = json.load(open(path, encoding="utf-8"))
api = HfApi()
for key in ("embedding", "reranker", "tokenizer"):
    m = cfg["models"][key]
    if m.get("revision") in (None, "", "PIN_ME", "main"):
        sha = api.model_info(m["name"]).sha
        m["revision"] = sha
        print(f"{key}: {m['name']} -> {sha}")
json.dump(cfg, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

# ревизия генеративной модели — в runtime.json (та же, что у токенизатора)
from pathlib import Path  # noqa: E402
rt_path = Path(path).resolve().parent / cfg.get("runtime", "runtime.json")
rt = json.load(open(rt_path, encoding="utf-8"))
rt["model"]["revision"] = cfg["models"]["tokenizer"]["revision"]
sv = rt.get("serving", {})
if sv.get("gguf_repo") and sv.get("gguf_revision") in (None, "", "PIN_ME", "main"):
    sv["gguf_revision"] = api.model_info(sv["gguf_repo"]).sha
    print("runtime.json serving.gguf_revision ->", sv["gguf_revision"])
json.dump(rt, open(rt_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("runtime.json model.revision ->", rt["model"]["revision"])
