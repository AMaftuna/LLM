"""Проверить собственный HW04.zip и добавить готовые материалы в папку ДЗ."""
import argparse
import csv
import io
import json
import math
import random
import zipfile
from pathlib import Path

from fetch_data import fetch
from audit import collect
from score import score
from verify import check, read


def restore(path):
    fetch()
    dev = read("data/dev.jsonl")
    test = read("data/test_inputs.jsonl")
    train = random.Random(42).sample(read("data/train.jsonl"), 24)
    ids = {r["id"] for r in train}
    target = Path("work/colab")
    writes = {}
    with zipfile.ZipFile(path) as archive:
        if len(archive.namelist()) != len(set(archive.namelist())):
            raise ValueError("В архиве есть дубликаты файлов")
        if sum(i.file_size for i in archive.infolist()) > 150 * 1024**2:
            raise ValueError("Архив больше ожидаемого размера")
        def get(key):
            return archive.read(key)
        def records(key):
            return [json.loads(s) for s in get(key).decode().split("\n") if s.strip()]
        table = list(csv.DictReader(io.StringIO(get("experiments.csv").decode())))
        metrics = json.loads(get("metrics.json"))
        expected = {"base", "dpo", "grpo", "dpo_beta"}
        if not set(metrics) <= expected or len(table) != len(metrics):
            raise ValueError("Неверный набор прогонов")
        previous = target/"metrics.json"
        if previous.exists():
            for name, data in json.loads(previous.read_text()).items():
                if metrics.get(name, {}).get("n", -1) < data["n"]:
                    raise ValueError("Уже есть более полная выгрузка")
        for name, meta in metrics.items():
            row = next(r for r in table if r["name"] in (name, name+"_dev"+str(meta["n"])))
            if name != "base":
                if int(row["generations"]) != 96 or meta["generations"] != 96:
                    raise ValueError("Неверный бюджет")
                for f in ("adapter_config.json", "adapter_model.safetensors"):
                    key = f"adapters/{name}/{f}"
                    blob = get(key)
                    if f.endswith("json"):
                        cfg = json.loads(blob)
                        if cfg.get("peft_type") != "LORA" or cfg.get("base_model_name_or_path") != "Qwen/Qwen3.5-0.8B":
                            raise ValueError("Неизвестный адаптер")
                    else:
                        size = int.from_bytes(blob[:8], "little")
                        info = json.loads(blob[8:8+size])
                        if not any("lora_B" in k for k in info):
                            raise ValueError("Не найдены веса LoRA")
                    writes[Path(key)] = blob
            for split, refs in [("dev", dev), ("test", test)]:
                key = f"work/{split}_{name}.jsonl"
                if key not in archive.namelist():
                    if split == "dev" and meta["n"]:
                        raise ValueError(f"Нет {key}")
                    continue
                rows = records(key)
                share = check(rows, refs, prefix=True)
                n = len(rows)
                print(split, name, n, "/", len(refs), f"формат {share:.2%}")
                if split == "dev":
                    acc = score(rows, refs[:n])["accuracy"]
                    if n != meta["n"] or not math.isclose(acc, float(row["dev_accuracy"]), abs_tol=1e-7):
                        raise ValueError(f"Не совпадает точность {name}")
                    avg = sum(r["tokens"] for r in rows) / n
                    if not math.isclose(avg, float(row["mean_answer_tokens"]), abs_tol=1e-5):
                        raise ValueError(f"Не совпадает длина {name}")
                if n == len(refs):
                    clean = [{k:r[k] for k in ("id","text","answer")} for r in rows]
                    writes[Path(f"{split}_answers_{name}.jsonl")] = "".join(
                        json.dumps(r,ensure_ascii=False)+"\n" for r in clean).encode()
                else:
                    old = target/key
                    if old.exists() and len(read(old)) > n:
                        raise ValueError("Предыдущий архив содержит больше ответов")
                    writes[old] = get(key)
        if "grpo" in metrics:
            history = json.loads(get("work/rewards.json"))
            counts = [i for h in history for i in h["ids"]]
            if len(history) != 12 or set(counts) != ids or any(counts.count(i) != 4 for i in ids):
                raise ValueError("Состав групп GRPO не совпадает с train")
            for f in ("reward_history.csv", "reward_curve.png"):
                writes[Path(f)] = get(f)
            writes[Path("grpo_steps.json")] = get("work/rewards.json")
        if "work/samples.jsonl" in archive.namelist():
            samples = records("work/samples.jsonl")
            if {x["id"] for x in samples} != ids or len(samples) != 24 or any(len(x["texts"]) != 4 for x in samples):
                raise ValueError("Неверный состав DPO")
        for f in ("experiments.csv", "report.md", "metrics.json"):
            writes[target/f] = get(f)
        writes[Path("metrics.json")] = get("metrics.json")
        for name in expected:
            key = f"work/dev_{name}.jsonl"
            if key in archive.namelist() and metrics[name]["n"] < len(dev):
                writes[Path("pilots", f"colab_{name}.jsonl")] = get(key)
    for filename, blob in writes.items():
        filename.parent.mkdir(parents=True, exist_ok=True)
        tmp = filename.with_suffix(filename.suffix+".tmp")
        tmp.write_bytes(blob)
        tmp.replace(filename)
    if all(f"test_answers_{name}.jsonl" in {str(p) for p in writes} for name in ("base","dpo","grpo")):
        Path("experiments.csv").write_bytes(writes[target/"experiments.csv"])
        collect(path)
    print("Материалы проверены и добавлены. Адаптеры исключены из Git.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path, nargs="?", default=Path("HW04.zip"))
    restore(p.parse_args().archive)
