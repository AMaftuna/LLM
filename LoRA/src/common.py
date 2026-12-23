import json
from pathlib import Path

MODEL = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
SEED = 42


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def reject(value):
    raise ValueError(f"Недопустимое число {value}")


def read(path):
    rows, seen = [], set()
    with open(path, encoding="utf8") as f:
        for i, line in enumerate(f, 1):
            row = json.loads(line, parse_constant=reject)
            if not isinstance(row, dict) or not isinstance(row.get("id"), str) or row["id"] in seen:
                raise ValueError(f"{path}, строка {i} — некорректный или повторный id")
            rows.append(row)
            seen.add(row["id"])
    if not rows:
        raise ValueError(f"Нет записей в {path}")
    return rows


def save(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf8")
    tmp.replace(path)


def dump(path, obj):
    save(path, json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_rows(path, rows):
    save(path, "".join(compact(r) + "\n" for r in rows))


def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
