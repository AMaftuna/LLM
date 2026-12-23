"""Проверка полных файлов перед сдачей, включая официальный разбор числа."""
import argparse
from pathlib import Path

from score import extract_answer, read_jsonl, same_number, score


def read(path):
    rows, bad = read_jsonl(path)
    if bad or not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Проверьте JSONL и уникальность id в {path}")
    return rows


def check(rows, refs, *, prefix=False):
    ids = [r["id"] for r in rows]
    expected = [r["id"] for r in refs]
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError("Пустая выдача или повторные id")
    if prefix:
        if ids != expected[:len(ids)]:
            raise ValueError("Порядок или состав id префикса не совпал")
    elif set(ids) != set(expected):
        raise ValueError(f"Неверный набор id, ожидалось {len(refs)}, получено {len(rows)}")
    for row in rows:
        if (not isinstance(row["text"], str) or row["answer"] != extract_answer(row["text"])):
            raise ValueError(f"Поле answer не соответствует text у {row['id']}")
    return sum(r["answer"] is not None for r in rows) / len(rows)


def agreement(subset, full):
    by_id = {r["id"]: r["answer"] for r in full}
    return sum(same_number(r["answer"], by_id[r["id"]]) for r in subset) / len(subset)


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("--repeat", nargs=2, metavar=("SUBSET", "ORIGINAL"))
    arg.add_argument("--partial", action="store_true")
    args = arg.parse_args()
    if args.repeat:
        subset, full = map(read, args.repeat)
        refs = read("data/test_inputs.jsonl")
        check(full, refs)
        check(subset, [r for r in refs if r["id"] in {s["id"] for s in subset}])
        fraction = agreement(subset, full)
        print(f"Совпавшие числовые ответы {fraction:.2%} на {len(subset)} задачах")
        if fraction < .90:
            raise SystemExit("Менее 90% совпадений")
        return

    missing, low = [], []
    for split, ref in [("dev", "dev"), ("test", "test_inputs")]:
        refs = read(f"data/{ref}.jsonl")
        for name in ("base", "dpo", "grpo", "dpo_beta", "mps") if split == "dev" else ("base", "dpo", "grpo"):
            path = Path(f"{split}_answers_{name}.jsonl")
            if not path.exists():
                if name != "mps":
                    missing.append(str(path))
                continue
            rows = read(path)
            share = check(rows, refs)
            print(path, len(rows), f"формат {share:.2%}", end=" ")
            if split == "test" and name != "base" and share < .95:
                low.append(name)
            if split == "dev":
                print(f"accuracy {score(rows, refs)['accuracy']:.4f}", end="")
            print()
    if missing:
        print("Пока отсутствуют", *missing)
    if low:
        print("Ниже порога 95% формата", *low)
    if not args.partial and (low or missing):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
