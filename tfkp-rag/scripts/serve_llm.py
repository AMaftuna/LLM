"""Локальный запуск Qwen3.5-4B через llama.cpp (llama-server, OpenAI-совместимый API).

python scripts/serve_llm.py            # скачать закреплённый GGUF и запустить сервер
python scripts/serve_llm.py --check    # только проверить, что сервер отвечает

Всё берётся из runtime.json → serving: репозиторий GGUF, ревизия, квантизация, порт, контекст.
Ключ — из LLM_API_KEY (если не задан — сервер без ключа). Лог — logs/llama-server.log.
Нужен llama-server: $LLAMA_SERVER, PATH (macOS: brew install llama.cpp) или распакованный
релиз github.com/ggml-org/llama.cpp в tools/llama.cpp/<build>/ (так сделано здесь: b12098 macos-arm64).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent


def gguf_path(sv: dict) -> str:
    from huggingface_hub import hf_hub_download, list_repo_files
    rev = sv.get("gguf_revision") or "main"
    files = [f for f in list_repo_files(sv["gguf_repo"], revision=rev)
             if f.endswith(".gguf") and "mmproj" not in f.lower()
             and sv["quantization"].lower() in f.lower()]
    if not files:
        sys.exit(f"в {sv['gguf_repo']}@{rev} нет GGUF с квантизацией {sv['quantization']}")
    files.sort(key=len)
    print(f"[serve] {sv['gguf_repo']}@{rev}: {files[0]}")
    return hf_hub_download(sv["gguf_repo"], files[0], revision=rev)


def check(base: str, key: str | None, model: str) -> bool:
    h = {"Authorization": f"Bearer {key}"} if key else {}
    try:
        r = requests.post(f"{base}/chat/completions", headers=h, timeout=120, json={
            "model": model, "max_tokens": 32, "temperature": 0,
            "messages": [{"role": "user", "content": "Сколько будет 2+2? Ответь числом."}],
            "chat_template_kwargs": {"enable_thinking": False}})
        r.raise_for_status()
        d = r.json()
        print("[serve] ответ:", d["choices"][0]["message"].get("content", "").strip()[:80],
              "| usage:", d.get("usage"))
        return True
    except Exception as e:  # noqa: BLE001
        print("[serve] нет ответа:", e)
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    rt = json.loads((ROOT / "runtime.json").read_text(encoding="utf-8"))
    sv = rt["serving"]
    base = os.environ.get("LLM_BASE_URL") or sv["base_url"]
    key = os.environ.get("LLM_API_KEY")
    model = rt["model"]["served_model_name"]
    if a.check:
        sys.exit(0 if check(base, key, model) else 1)

    # llama-server: $LLAMA_SERVER, PATH (brew) или готовый релиз в tools/llama.cpp/<build>/
    exe = os.environ.get("LLAMA_SERVER") or shutil.which("llama-server") \
        or next((str(p) for p in sorted((ROOT / "tools" / "llama.cpp").glob("*/llama-server"))), None)
    if not exe:
        sys.exit("llama-server не найден: macOS — brew install llama.cpp; "
                 "Linux/Windows — релиз с github.com/ggml-org/llama.cpp")
    ver = subprocess.run([exe, "--version"], capture_output=True, text=True)
    print("[serve]", (ver.stdout + ver.stderr).strip().splitlines()[-1] if (ver.stdout + ver.stderr).strip() else "")
    cmd = [exe, "-m", gguf_path(sv), "--alias", model, "--jinja",
           "-c", str(sv["ctx_size"]), "--port", str(sv["port"]), "--host", "127.0.0.1",
           "-ngl", str(sv.get("gpu_layers", 99)), "--parallel", "1",
           "--chat-template-kwargs", json.dumps({"enable_thinking": rt.get("thinking", False)})]
    if key:
        cmd += ["--api-key", key]
    (ROOT / "logs").mkdir(exist_ok=True)
    log = open(ROOT / "logs" / "llama-server.log", "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    print(f"[serve] pid={proc.pid}, лог logs/llama-server.log; жду готовности…")
    for _ in range(120):
        if proc.poll() is not None:
            sys.exit("llama-server завершился, см. logs/llama-server.log")
        try:
            if requests.get(base.replace("/v1", "") + "/health", timeout=2).ok:
                break
        except Exception:  # noqa: BLE001
            pass
        time.sleep(2)
    if check(base, key, model):
        print(f"[serve] готово. export LLM_BASE_URL={base} LLM_MODEL={model}")
    print("[serve] остановить: kill", proc.pid)


if __name__ == "__main__":
    main()
