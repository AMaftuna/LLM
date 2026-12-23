"""Пересчёт измерений из сохранённых генераций без GPU и библиотек обучения."""
import csv
import json
from pathlib import Path
from statistics import mean

from score import is_correct, score
from verify import check, read


def main():
    refs = read("data/dev.jsonl")
    with open("pilots/experiments.csv", encoding="utf8") as f:
        table = {r["name"]:r for r in csv.DictReader(f)}
    files = ["equations","steps","mps","limit80","mini_dpo","mini_grpo"]
    for name in files:
        path = Path(f"pilots/{name}.jsonl")
        if not path.exists():
            print("Отсутствует",path)
            continue
        rows = read(path)
        part = refs[:len(rows)]
        share = check(rows, part)
        row = table[f"{name}_dev{len(rows)}"]
        acc = score(rows, part)["accuracy"]
        tokens = mean(r["tokens"] for r in rows)
        assert abs(acc-float(row["dev_accuracy"])) < 1e-7
        assert abs(tokens-float(row["mean_answer_tokens"])) < 1e-5
        print(name, len(rows), f"точность {acc:.4f}, формат {share:.4f}, токены {tokens:.3f}")
    for name, row in table.items():
        if name.startswith("mini_base_dev"):
            n = int(name.split("dev")[-1])
            rows = read("pilots/mps.jsonl")[:n]
            assert abs(float(row["dev_accuracy"]) - score(rows,refs[:n])["accuracy"]) < 1e-7
            assert abs(float(row["mean_answer_tokens"]) - mean(x["tokens"] for x in rows)) < 1e-5
    if Path("pilots/mini_samples.jsonl").is_file():
        train = {r["id"]: r["answer"] for r in read("data/train.jsonl")}
        info = json.loads(Path("pilots/mini_pairs.json").read_text())
        samples = read("pilots/mini_samples.jsonl")
        assert len(samples)==4
        for s in samples:
            key = s["id"]
            rewards = [int(is_correct(t,train[key])) for t in s["texts"]]
            assert len(rewards)==4 and info["scores"][key]==rewards
        if Path("pilots/mini_grpo.json").exists():
            grpo = json.loads(Path("pilots/mini_grpo.json").read_text())
            assert sum(len(x["rewards"]) for x in grpo["rewards"]) == info["generations"] == 16
            print("Равный бюджет генераций подтверждён")
    report = Path("report.md").read_text()
    assert len(report.split()) <= 1500 and "{" not in report and "}" not in report


if __name__ == "__main__":
    main()
