"""Жадная генерация. Для CLI нужны только входной JSONL, Qwen и при необходимости адаптер."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from score import norm_calls
from src.common import REVISION, compact, dump, read, reject, tokenizer, write_rows
from src.modeling import inference_model, seed_all
from src.prompts import prompt
from src.recovery import wait_power
from src.runtime import Peak, device_name, precision, sync


def parse(text):
    try:
        calls = json.loads(text, parse_constant=reject)
        compact(calls).encode("utf-8")  # Отсекаем infinity и одиночные суррогаты Unicode.
        return calls if norm_calls(calls) is not None else None
    except (ValueError, RecursionError, OverflowError):
        return None


def adapter_key(adapter):
    if str(adapter) == "none":
        return "none"
    weights = Path(adapter) / "adapter_model.safetensors"
    if not weights.is_file():
        return str(adapter)
    with weights.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@torch.inference_mode()
def generate(
    model, tok, rows, demos=(), batch_size=None, max_new_tokens=320, progress=None, adapter="none"
):
    device = model.device.type
    if batch_size is None:
        batch_size = {"mps": 4, "cuda": 8, "cpu": 4}[device]
    if batch_size < 1:
        raise ValueError("batch_size должен быть положительным")
    sync(device)
    monitor = Peak(device)
    elapsed, offset = 0.0, 0
    start = time.perf_counter()
    prompts = [prompt(tok, r, demos) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: len(prompts[i]))
    predictions = [None] * len(rows)
    stops = sorted({tok.eos_token_id, tok.pad_token_id, model.config.eos_token_id})
    raw = [None] * len(rows)
    if progress:
        progress = Path(progress)
        signature = hashlib.sha256(
            compact(
                [
                    REVISION,
                    prompts,
                    [r["id"] for r in rows],
                    batch_size,
                    max_new_tokens,
                    device,
                    str(torch.__version__),
                    adapter_key(adapter),
                ]
            ).encode()
        ).hexdigest()
        if progress.exists():
            state = json.loads(progress.read_text())
            if state["signature"] != signature:
                raise ValueError(f"Изменилась модель или входы для {progress}")
            predictions = state["predictions"]
            offset = state["offset"]
            raw = state.get("raw", raw)
            if not (len(raw) == len(predictions) == len(rows) and 0 <= offset <= len(rows)):
                raise ValueError(f"Повреждено состояние {progress}")
            elapsed = state["elapsed"]
            monitor.allocated, monitor.driver = state["peak"], state["driver"]
    for i in range(offset, len(rows), batch_size):
        if progress:
            wait_power()
        indices = order[i : i + batch_size]
        batch = tok(
            [prompts[j] for j in indices],
            padding=True,
            add_special_tokens=False,
            return_tensors="pt",
            return_token_type_ids=False,
        ).to(model.device)
        width = batch.input_ids.shape[1]
        with precision(device):
            output = model.generate(
                **batch,
                use_cache=True,
                do_sample=False,
                num_beams=1,
                eos_token_id=stops,
                pad_token_id=tok.pad_token_id,
                max_new_tokens=max_new_tokens,
            )
        for j, tokens in zip(indices, output[:, width:].tolist()):
            end = next((k for k, token in enumerate(tokens) if token in stops), len(tokens))
            text = tok.decode(tokens[:end], skip_special_tokens=False)
            predictions[j] = {"id": rows[j]["id"], "calls": parse(text)}
            if progress:
                raw[j] = {
                    "id": rows[j]["id"],
                    "text": text,
                    "token_count": end,
                    "stop_id": tokens[end] if end < len(tokens) else None,
                    "limit": end == max_new_tokens,
                    "valid": predictions[j]["calls"] is not None,
                }
        done = min(i + batch_size, len(rows))
        if (
            device == "mps"
            and torch.mps.driver_allocated_memory() > 0.83 * torch.mps.recommended_max_memory()
        ):
            torch.mps.empty_cache()
        if progress or i % (batch_size * 10) == 0:
            sync(device)
            seconds = elapsed + time.perf_counter() - start
            if progress:
                dump(
                    progress,
                    {
                        "signature": signature,
                        "offset": done,
                        "predictions": predictions,
                        "raw": raw,
                        "elapsed": seconds,
                        "peak": monitor.update(),
                        "driver": monitor.driver,
                    },
                )
            print(f"Готово {done}/{len(rows)}, {seconds / 60:.2f} мин", flush=True)
    sync(device)
    peak = monitor.close()
    if progress and any(r is not None for r in raw):
        write_rows(progress.with_suffix(".raw.jsonl"), [r for r in raw if r is not None])
    return predictions, {
        "infer_minutes": (elapsed + time.perf_counter() - start) / 60,
        "infer_peak_gb": peak / 1e9,
        "infer_driver_gb": monitor.driver / 1e9 if device == "mps" else None,
        "infer_device": device_name(device),
        "infer_batch": batch_size,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--resume", action="store_true", help="Продолжать с готового батча")
    args = ap.parse_args()
    seed_all()
    rows = read(args.input)
    pred, metrics = generate(
        inference_model(args.adapter),
        tokenizer(),
        rows,
        batch_size=args.batch_size,
        progress=args.output + ".partial" if args.resume else None,
        adapter=args.adapter,
    )
    write_rows(args.output, pred)
    if args.resume:
        dump(args.output + ".metrics.json", metrics)
    print(metrics)


if __name__ == "__main__":
    main()
