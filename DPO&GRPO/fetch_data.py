"""Загрузка только трёх официальных сплитов с проверкой контрольных сумм."""
import hashlib
import time
from pathlib import Path
from urllib.request import urlopen

URL = "https://raw.githubusercontent.com/Dustin-RS/LLM_MIPT/mipt_26f/homeworks/hw04_dpo_grpo/data/"
DIGEST = {
    "dev": "6e81b459044e220ed198f35a109005287dcd5d8f1b9f67e339e012f072fcabe2",
    "test_inputs": "4a21b4eb450162769fca6a3ca9d366a3139f14f082785a5410be3b59f680fc08",
    "train": "580526f3e24eb925a5eeae0211ce9df3a201b21cb924e1f3195b24030736849d",
}


def fetch():
    Path("data").mkdir(exist_ok=True)
    for name, digest in DIGEST.items():
        p = Path("data", name + ".jsonl")
        if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == digest:
            continue
        for attempt in range(4):
            try:
                with urlopen(URL + p.name, timeout=45) as response:
                    data = response.read()
                if hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError(f"Изменились данные курса ({name})")
                p.write_bytes(data)
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)


if __name__ == "__main__":
    fetch()
