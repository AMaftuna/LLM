"""Проверка результатов T4 без обучения. Передайте HW04.zip для сверки с первоисточником."""
import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

from score import ANSWER_RE, compare, is_correct, score
from verify import check, read


def digest(data):
    return hashlib.sha256(data).hexdigest()


def collect(archive):
    """Не публикуем вопросы, train, закрытые ключи или веса."""
    train = random.Random(42).sample(read("data/train.jsonl"), 24)
    ids = [r["id"] for r in train]
    with ZipFile(archive) as z:
        assert z.testzip() is None
        def rows(key):
            return [json.loads(s) for s in z.read(key).decode().split("\n") if s.strip()]

        samples = rows("work/samples.jsonl")
        assert [r["id"] for r in samples] == ids
        pairs = {r["id"]:r for r in rows("work/pairs.jsonl")}
        groups = {}
        for sample, ref in zip(samples, train, strict=True):
            texts = sample["texts"]
            assert len(texts) == 4
            flags = [int(is_correct(t, ref["answer"])) for t in texts]
            key = ref["id"]
            groups[key] = flags
            assert (0 < sum(flags) < 4) == (key in pairs)
            if key in pairs:
                pair = pairs[key]
                assert ref["question"] in pair["prompt"]
                for field, target in (("chosen", 1), ("rejected", 0)):
                    assert pair[field] in texts and is_correct(pair[field], ref["answer"]) == target
        assert len(pairs) == json.loads(z.read("work/pairs.json"))["pairs"] == 15
        result = {"dpo_rewards":groups, "files":{}, "adapters":{}}
        for name in ("base","dpo","grpo","dpo_beta"):
            if name != "base":
                result["adapters"][name] = {f:digest(z.read(f"adapters/{name}/{f}"))
                      for f in ("adapter_model.safetensors","adapter_config.json")}
                log = json.loads(z.read(f"work/{name}_log.json"))
                assert log[-1]["step"] == (12 if name == "grpo" else 8)
                if name == "grpo":
                    assert [h["reward"] for h in log[:-1]] == [mean(h["rewards"]) for h in json.loads(z.read("work/rewards.json"))]
            for split in ("dev","test"):
                if split == "test" and name == "dpo_beta":
                    continue
                file = f"{split}_answers_{name}.jsonl"
                assert z.read(file) == Path(file).read_bytes()
                raw = rows(f"work/{split}_{name}.jsonl")
                assert [{k:r[k] for k in ("id","text","answer")} for r in raw] == read(file)
                result["files"][file] = dict(sha256=digest(z.read(file)),
                    tokens=[r["tokens"] for r in raw], seconds=sum(r["seconds"] for r in raw),
                    peak_gib=max(r["peak_gib"] for r in raw))
        assert json.loads(z.read("work/rewards.json")) == json.loads(Path("grpo_steps.json").read_text())
        assert z.read("experiments.csv") == Path("experiments.csv").read_bytes()
    Path("diagnostics.json").write_text(json.dumps(result,ensure_ascii=False)+"\n")


def audit():
    meta = json.loads(Path("diagnostics.json").read_text())
    metrics = json.loads(Path("metrics.json").read_text())
    refs = read("data/dev.jsonl")
    test = read("data/test_inputs.jsonl")
    assert len(refs) == 300 and len(test) == 1319
    with open("experiments.csv", encoding="utf8") as f:
        runs = {r["name"]:r for r in csv.DictReader(f)}
    assert set(runs) == {"base","dpo","grpo","dpo_beta"} == set(metrics)
    for name, hashes in meta["adapters"].items():
        for file, checksum in hashes.items():
            path = Path("adapters", name, file)
            if path.exists():
                assert digest(path.read_bytes()) == checksum, path
    history = json.loads(Path("grpo_steps.json").read_text())
    train = random.Random(42).sample(read("data/train.jsonl"), 24)
    assert set(meta["dpo_rewards"]) == {r["id"] for r in train}
    assert sum(len(x) for x in meta["dpo_rewards"].values()) == 96
    assert Counter(i for h in history for i in h["ids"]) == Counter({r["id"]:4 for r in train})
    assert not {r["question"] for r in train} & {r["question"] for r in test+refs}
    with open("reward_history.csv", encoding="utf8") as f:
        curve = list(csv.DictReader(f))
    assert len(history) == len(curve) == 12
    for i,(h,row) in enumerate(zip(history,curve),1):
        assert h["step"] == i == int(row["step"])
        assert len(h["rewards"]) == len(h["ids"]) == 8 and set(h["rewards"]) <= {0,1}
        assert mean(h["rewards"]) == float(row["reward"])
    scores = {}
    for name, run in runs.items():
        assert int(run["generations"]) == (0 if name == "base" else 96)
        assert abs(float(run["train_minutes"])-metrics[name]["train_minutes"]) < 1e-5
        for split, reference in (("dev",refs),("test",test)):
            if name=="dpo_beta" and split=="test":
                continue
            path = Path(f"{split}_answers_{name}.jsonl")
            details = meta["files"][str(path)]
            assert digest(path.read_bytes()) == details["sha256"]
            rows = read(path)
            assert all(set(r) == {"id","text","answer"} and r["text"].strip() for r in rows)
            share = check(rows, reference, prefix=True)
            assert len(rows) == len(reference) == len(details["tokens"])
            assert all(0 < n <= 160 for n in details["tokens"])
            missing = [n for r,n in zip(rows,details["tokens"]) if r["answer"] is None]
            bare = sum(bool(m) and not r["text"][:m.start()].strip()
                       for r in rows for m in [ANSWER_RE.search(r["text"])])
            multiple = sum(len(ANSWER_RE.findall(r["text"]))>1 for r in rows)
            print(path, len(rows), f"формат {share:.2%}, без числа {len(missing)}, из них на лимите {missing.count(160)}, без пояснения {bare}, повторов {multiple}")
            if split == "dev":
                sc = scores[name] = score(rows,refs)
                assert sc["correct"] == metrics[name]["correct"]
                assert abs(sc["accuracy"] - float(run["dev_accuracy"])) < 1e-7
                assert abs(mean(details["tokens"]) - float(run["mean_answer_tokens"])) < 1e-5
    for a,b in [("dpo","base"),("grpo","base"),("grpo","dpo"),("dpo_beta","dpo")]:
        assert dict(compare(scores[a],scores[b]),n=len(refs)) == metrics[a]["vs_"+b]
    assert len(Path("report.md").read_text().split()) <= 1500
    print("Проверка целостности пройдена. Порог формата проверяется отдельно через verify.py.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive")
    args = parser.parse_args()
    if args.archive:
        collect(args.archive)
    audit()
