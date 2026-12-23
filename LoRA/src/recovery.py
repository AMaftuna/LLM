"""Cooperative pause and single-writer locks for local training."""

import fcntl
import os
import re
import subprocess
import sys
import time
from pathlib import Path


def exclusive(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    file = path.open("a")
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        file.close()
        raise SystemExit(f"Уже выполняется процесс с блокировкой {path}") from None
    return file


def paused():
    return os.environ.get("LORA_MANAGED") == "1" and Path("local_logs/STOP").exists()


def battery():
    if sys.platform != "darwin" or os.environ.get("LORA_MANAGED") != "1":
        return False
    result = subprocess.run(["/usr/bin/pmset", "-g", "batt"], capture_output=True, text=True)
    level = re.search(r"(\d+)%", result.stdout)
    return "Battery Power" in result.stdout.partition("\n")[0] and (not level or int(level[1]) <= 20)


def wait_power():
    waiting = False
    while True:
        if paused():
            raise SystemExit(76)
        if not battery():
            return
        if not waiting:
            print("Пауза до подключения питания", flush=True)
            waiting = True
        time.sleep(15)
