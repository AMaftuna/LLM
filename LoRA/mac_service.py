"""Пользовательская служба macOS для одной локальной серии, без публикации."""

import argparse
import os
import plistlib
import subprocess
import sys
from pathlib import Path

from src.recovery import exclusive

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "local_logs"
STOP = LOGS / "STOP"
LABEL = "local.mipt.lora.series"
PLIST = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
DOMAIN = f"gui/{os.getuid()}"
PYTHON = ROOT / ".venv-mac/bin/python"


def launch(*args, check=True):
    return subprocess.run(["/bin/launchctl", *args], check=check, capture_output=True, text=True)


def main(action):
    LOGS.mkdir(exist_ok=True)
    if action == "stop":
        STOP.touch()
        print("Запрошена остановка после текущего шага или батча")
        return
    if action == "status":
        subprocess.run([str(PYTHON), "local_run.py", "--status"], cwd=ROOT, check=True)
        print("Запрошена пауза" if STOP.exists() else "Пауза не запрошена")
        return
    if action == "worker":
        if STOP.exists() or (LOGS / "completed").exists():
            return
        os.chdir(ROOT)
        with (LOGS / "series.log").open("a") as out:
            os.dup2(out.fileno(), 1)
            os.dup2(out.fileno(), 2)
        os.environ.update(
            HF_HOME=str(ROOT / ".local"),
            HF_HUB_OFFLINE="1",
            LORA_DEVICE="mps",
            TOKENIZERS_PARALLELISM="false",
            PYTHONFAULTHANDLER="1",
            PYTHONUNBUFFERED="1",
        )
        os.execv("/usr/bin/caffeinate", ["caffeinate", "-s", str(PYTHON), "-u", "local_run.py"])
    with exclusive(LOGS / "local.lock"), exclusive(LOGS / "training.lock"):
        if action == "disable":
            STOP.touch()
        else:
            STOP.unlink(missing_ok=True)
    target = f"{DOMAIN}/{LABEL}"
    loaded = launch("print", target, check=False).returncode == 0
    if action == "disable":
        if loaded:
            launch("bootout", target)
        if PLIST.exists() and plistlib.loads(PLIST.read_bytes()).get("ProgramArguments", [None])[
            0
        ] == str(PYTHON):
            PLIST.unlink()
        return
    if loaded:
        launch("kickstart", target)
    else:
        PLIST.parent.mkdir(exist_ok=True)
        spec = dict(
            Label=LABEL,
            ProgramArguments=[str(PYTHON), "-u", str(ROOT / "mac_service.py"), "worker"],
            RunAtLoad=True,
            StandardOutPath=str(Path.home() / "Library/Logs/local.mipt.lora.log"),
            StandardErrorPath=str(Path.home() / "Library/Logs/local.mipt.lora.log"),
            ProcessType="Standard",
        )
        if PLIST.exists() and plistlib.loads(PLIST.read_bytes()).get("ProgramArguments", [None])[
            0
        ] != str(PYTHON):
            raise SystemExit("Этот идентификатор службы уже занят")
        PLIST.write_bytes(plistlib.dumps(spec))
        job = launch("bootstrap", DOMAIN, str(PLIST), check=False)
        if job.returncode:
            sys.exit(job.stderr)
    print("Служба запрошена", LABEL, LOGS / "series.log")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["start", "worker", "status", "stop", "disable"])
    main(parser.parse_args().action)
