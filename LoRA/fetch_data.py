"""Загрузка закреплённой версии данных курса. Тест загружается отдельно."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

REV = "1347d27bbeef34551cee8e9ac4983541487af2f4"
URL = f"https://raw.githubusercontent.com/Dustin-RS/LLM_MIPT/{REV}/homeworks/hw03_lora_tools/data/"
HASH = {
    "train": "57690995b6177670a1ad524a2a8b8d0f0a6db6ad58d401b0c92ed262c6c32c1b",
    "dev": "a602738888273e8690a75e2e3427a115d45112cad1800374749c568d78b905db",
}


def fetch(split):
    path = Path(f"data/{split}.jsonl")
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(URL + path.name, timeout=120) as response:
            data = response.read()
    if split in HASH and hashlib.sha256(data).hexdigest() != HASH[split]:
        raise ValueError(f"Контрольная сумма {path} не совпала")
    if not path.exists():
        path.write_bytes(data)
    print(path, len(data), "байт")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="Только для финального инференса")
    for name in ["test_inputs"] if ap.parse_args().test else ["train", "dev"]:
        fetch(name)
