"""Проверки на CPU без загрузки весов модели и повторной генерации."""

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
from safetensors import safe_open

from predict import parse
from score import score
from src.common import MODEL, REVISION, SEED, compact, dump, read, tokenizer
from src.data import augment, examples
from src.prompts import SYSTEM, encode, prompt, user_message
from train import batches


def check_adapter(folder, base):
    cfg = json.loads((folder / "adapter_config.json").read_text())
    meta = json.loads((folder / "inference.json").read_text())
    assert cfg["base_model_name_or_path"] == MODEL and meta["revision"] == REVISION
    assert cfg["peft_type"] == "LORA" and meta["nf4"] == (meta["variant"] == "D")
    targets = json.loads((folder.parent / "targets.json").read_text())
    assert all(
        any(name == t or name.endswith("." + t) for t in cfg["target_modules"]) for name in targets
    )
    shapes = {}
    with safe_open(str(base), framework="numpy") as weights:
        for name in targets:
            key = name.replace("model.", "model.language_model.", 1) + ".weight"
            out_dim, in_dim = weights.get_slice(key).get_shape()
            prefix = "base_model.model." + name
            shapes[prefix + ".lora_A.weight"] = (cfg["r"], in_dim)
            shapes[prefix + ".lora_B.weight"] = (out_dim, cfg["r"])
    with safe_open(str(folder / "adapter_model.safetensors"), framework="numpy") as f:
        assert set(f.keys()) == shapes.keys()
        updated = 0
        for key in f.keys():
            t = f.get_tensor(key)
            assert t.shape == shapes[key] and t.dtype == np.float32 and np.isfinite(t).all()
            updated += int(key.endswith(".lora_B.weight") and np.any(t))
    assert updated > 0
    return dict(targets=len(targets), tensors=len(shapes), updated_B=updated, rank=cfg["r"])


def inspect_data(t, train, dev):
    result = {}
    for size in (1000, 5000):
        source = random.Random(SEED).sample(train, size) if size == 1000 else train
        rows = augment(source)
        by_id = {r["id"]: r for r in source}
        data = []
        lengths = []
        for r in rows:
            if not r["answers"]:
                original = by_id[r["id"].removesuffix("_neg")]
                names = {x["name"] for x in r["tools"]}
                assert len(names) == len(original["tools"]) and original["query"] == r["query"]
                assert not names.intersection(x["name"] for x in original["answers"])
            ids, y = encode(t, r, 1024)
            prefix = t.encode(prompt(t, r), add_special_tokens=False)
            k = len(prefix)
            assert ids[:k] == prefix and y == [-100] * k + ids[k:]
            assert ids[-1] == t.eos_token_id and t.decode(ids[k:-1]) == compact(r["answers"])
            lengths.append(len(ids) - k)
            data.append((ids, y))
        info = dict(
            n=len(data),
            max_total=max(len(x) for x, _ in data),
            max_target_eos=max(lengths),
            negatives=sum(not r["answers"] for r in rows),
        )
        if size == 1000:
            info["input_hash"] = hashlib.sha256(compact(data).encode()).hexdigest()
            info["step34_lengths"] = [len(data[i][0]) for i in batches(data, 16)[33]]
        result[size] = info
    for r in dev:
        answer = compact(r["answers"])
        assert parse(answer) == r["answers"]
        p = prompt(t, r)
        assert p.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        full = t.apply_chat_template(
            [
                dict(role="system", content=SYSTEM),
                user_message(r),
                dict(role="assistant", content=answer),
            ],
            tokenize=False,
            enable_thinking=False,
        )
        assert full == p + answer + t.eos_token + "\n"
        assert p == prompt(t, dict(r, answers=None))
    result["dev_max_target_eos"] = max(
        len(t.encode(compact(r["answers"]), add_special_tokens=False)) + 1 for r in dev
    )
    return result


def inspect_answers(t, train, dev, name):
    folder = Path("runs") / name
    saved = json.loads((folder / "dev.partial").read_text())
    preds = read(folder / "dev_answers.jsonl")
    assert saved["offset"] == len(dev) == 300 and saved["predictions"] == preds
    assert [r["id"] for r in preds] == [r["id"] for r in dev]
    demos = examples(train) if name == "few" else ()
    cfg = json.loads(Path("pilots/A/train.json").read_text())["config"]
    signature = [
        REVISION,
        [prompt(t, r, demos) for r in dev],
        [r["id"] for r in dev],
        4,
        320,
        "mps",
        cfg["torch"],
        "none",
    ]
    assert hashlib.sha256(compact(signature).encode()).hexdigest() == saved["signature"]
    metrics = score(preds, dev)
    details = metrics.pop("details")
    invalid = {r["id"] for r in preds if r["calls"] is None}
    correct = {d["id"] for d in details if d["correct"]}
    metrics["reasons"] = Counter(d["reason"] for d in details if not d["correct"])
    metrics["invalid_ids"] = sorted(invalid)
    metrics["strata"] = {}
    for group in ["array", "other_positive", 0, 1, 2, 3]:
        ids = set()
        for r in dev:
            arrays = any(isinstance(v, list) for c in r["answers"] for v in c["arguments"].values())
            if (
                group == len(r["answers"])
                or (group == "array" and arrays)
                or (group == "other_positive" and r["answers"] and not arrays)
            ):
                ids.add(r["id"])
        metrics["strata"][group] = [len(ids), len(ids & invalid), len(ids & correct)]
    lengths = []
    fewer = 0
    for p, r in zip(preds, dev, strict=True):
        if p["calls"] is not None:
            answer = compact(p["calls"])
            assert parse(answer) == p["calls"]
            lengths.append(len(t.encode(answer, add_special_tokens=False)))
            fewer += int(0 < len(p["calls"]) < len(r["answers"]))
    metrics.update(max_compact_tokens=max(lengths), fewer_nonempty=fewer)
    return metrics, invalid, correct


def main():
    t = tokenizer()
    train, dev = read("data/train.jsonl"), read("data/dev.jsonl")
    zero, zi, zc = inspect_answers(t, train, dev, "zero")
    few, fi, fc = inspect_answers(t, train, dev, "few")
    out = dict(
        zero=zero,
        few=few,
        recovered=len(zi - fi),
        recovered_correct=len(zi & fc),
        only_few=len(fc - zc),
        only_zero=len(zc - fc),
        eos=t.eos_token_id,
        pad=t.pad_token_id,
    )
    out["data"] = inspect_data(t, train, dev)
    base = next(Path(".local/model").glob("*.safetensors"))
    out["pilots"] = {n: check_adapter(Path("pilots") / n / "step-3", base) for n in "ABCD"}
    dump("local_logs/audit.json", out)
    print("Проверены train, dev, обе базовые выдачи и пилотные адаптеры")


if __name__ == "__main__":
    main()
