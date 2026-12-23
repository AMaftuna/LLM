"""Аугментация работает только внутри переданного поднабора train."""

import random
import re
from collections import Counter
from functools import lru_cache

from src.common import SEED

STOP = set(
    """the and are given get find from for with into that this can what how does
returns return retrieves retrieve fetches fetch calculate calculates computes compute
specified using based list input value values number numbers string information data
provided user about search searches details specific two checks check whether""".split()
)


@lru_cache(maxsize=50000)
def terms(text):
    words = re.findall(r"[a-z]{3,}", re.sub(r"([a-z])([A-Z])", r"\1 \2", text).lower())
    return {w.rstrip("s") for w in words if w not in STOP}


def keywords(tool):
    return terms(tool["name"] + " " + tool["description"])


def consider(tool, names, forbidden, keep):
    if tool["name"] not in names and not forbidden.intersection(keywords(tool)):
        keep.append(tool)
        names.add(tool["name"])


def augment(rows, seed=SEED):
    """Сохраняем положительные, добавляем по одному отрицательному на четыре исходных."""
    rng = random.Random(seed)
    pool = [t for row in rows for t in row["tools"]]
    result = list(rows)
    for row in rng.sample(rows, len(rows) // 4):
        used = {c["name"] for c in row["answers"]}
        forbidden = set(terms(row["query"]))
        for t in row["tools"]:
            if t["name"] in used:
                forbidden.update(keywords(t))
        # Удаляем все вызванные функции, включая повторные вызовы одной функции.
        names = set(used)
        keep = []

        for t in row["tools"]:
            consider(t, names, forbidden, keep)
        # Восстанавливаем исходное число инструментов. Не добавляем пустые списки.
        for _ in range(500):
            if len(keep) == len(row["tools"]):
                break
            consider(rng.choice(pool), names, forbidden, keep)
        if not used or len(keep) != len(row["tools"]):
            raise ValueError(f"Недостаточно отвлекающих инструментов для {row['id']}")
        rng.shuffle(keep)
        result.append(dict(row, id=row["id"] + "_neg", tools=keep, answers=[]))
    rng.shuffle(result)
    return result


def examples(rows):
    by_id = {r["id"]: r for r in rows}
    one, two, source = (by_id[k] for k in ("tr_1753", "tr_3523", "tr_0001"))
    neg = dict(source, tools=[t for t in source["tools"] if t["name"] != "time_zone_api"], answers=[])
    if not neg["tools"]:
        raise ValueError("Изменились примеры train")
    return [one, neg, two]


def histogram(values):
    return dict(sorted(Counter(values).items()))
