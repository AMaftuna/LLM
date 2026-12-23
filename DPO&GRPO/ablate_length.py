"""Длина вывода при жадном декодировании. Использует сохранённый префикс."""
import os
from pathlib import Path

import predict
from score import compare, score


def truncate(row, tok, limit=80):
    if row["tokens"] <= limit:
        return dict(row)
    ids = tok.encode(row["text"], add_special_tokens=False)
    # В сохранённой длине учтён EOS, если он был сгенерирован.
    if len(ids) not in (row["tokens"], row["tokens"] - 1):
        raise ValueError(f"Нельзя однозначно восстановить токены {row['id']}")
    decode = lambda xs: tok.decode(xs, clean_up_tokenization_spaces=False, skip_special_tokens=True)
    if decode(ids) != row["text"]:
        raise ValueError(f"Не совпал обратный проход токенизатора {row['id']}")
    text = decode(ids[:limit])
    return dict(id=row["id"], text=text, answer=predict.extract_answer(text), tokens=limit)


def main():
    if os.environ.get("LOCAL_MODEL"):
        predict.MODEL = os.environ["LOCAL_MODEL"]
    tok = predict.tokenizer()
    path = Path("work/mps_dev.jsonl")
    full = predict.read(path if path.exists() else "pilots/mps.jsonl")
    refs = predict.read("data/dev.jsonl")[:len(full)]
    short = [truncate(r, tok) for r in full]
    out = [{k:r[k] for k in ("id","text","answer","tokens")} for r in short]
    predict.write_rows("pilots/limit80.jsonl", out)
    print(compare(score(full, refs), score(out, refs)))


if __name__ == "__main__":
    main()
