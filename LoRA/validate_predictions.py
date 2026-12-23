"""Проверка формата, полноты, доли разобранных ответов и повторного запуска."""

import argparse

from score import norm_calls
from src.common import read


def validate(inputs, predictions, expected=None, minimum=0.95):
    ids = {x["id"] for x in inputs}
    if expected is not None and len(ids) != expected:
        raise ValueError(f"Ожидалось {expected} уникальных входов")
    if len(predictions) != len(ids) or {r["id"] for r in predictions} != ids:
        raise ValueError("Повтор, лишний или пропущенный id")
    results = {}
    for p in predictions:
        if set(p) != {"id", "calls"}:
            raise ValueError(f"Лишние или пропущенные ключи для {p['id']}")
        value = norm_calls(p["calls"])
        if value is None and p["calls"] is not None:
            raise ValueError(f"Неверный формат calls для {p['id']}")
        results[p["id"]] = value
    ratio = sum(v is not None for v in results.values()) / len(ids)
    print(f"{len(ids)} id, доля разобранных ответов {ratio:.2%}")
    if ratio < minimum:
        raise ValueError("Доля ответов ниже порога")
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--expected", type=int)
    ap.add_argument("--minimum", type=float, default=0.95)
    ap.add_argument("--repeat", help="Файл повторного запуска на всём наборе или подмножестве")
    args = ap.parse_args()
    inputs = read(args.input)
    first = validate(inputs, read(args.pred), args.expected, args.minimum)
    if args.repeat:
        repeat = read(args.repeat)
        ids = {p["id"] for p in repeat}
        second = validate([r for r in inputs if r["id"] in ids], repeat, minimum=0)
        same = sum(first[k] == v and v is not None for k, v in second.items()) / len(second)
        print(f"Совпадение повторного запуска {same:.2%}")
        if same < 0.9:
            raise ValueError("Совпало меньше 90%")


if __name__ == "__main__":
    main()
