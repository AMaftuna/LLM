"""Выбор ускорителя и измерения в байтах. Для MPS отдельно учитываем кэш драйвера."""

import os
import platform
import resource
import subprocess
import threading
from contextlib import nullcontext

import torch


def select_device(request=None):
    request = request or os.environ.get("LORA_DEVICE", "auto")
    if request not in {"auto", "cpu", "mps", "cuda"}:
        raise ValueError(f"Неизвестное устройство {request}")
    if request in {"auto", "cuda"} and torch.cuda.is_available():
        return "cuda"
    if request in {"auto", "mps"} and torch.backends.mps.is_available():
        return "mps"
    if request in {"auto", "cpu"}:
        return "cpu"
    raise RuntimeError(f"Устройство {request} недоступно")


def device_name(device):
    if device == "cuda":
        return torch.cuda.get_device_name()
    if device == "mps":
        info = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        )
        return "MPS " + (info.stdout.strip() or platform.machine())
    return "CPU " + platform.machine()


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def precision(device):
    return torch.autocast("cuda", dtype=torch.float16) if device == "cuda" else nullcontext()


class Peak:
    """На Metal нет аналога max_memory_allocated, поэтому опрашиваем счётчики каждые 50 мс."""

    def __init__(self, device):
        self.device = device
        self.allocated = self.driver = 0
        self.stop = threading.Event()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        if device == "mps":
            self.thread = threading.Thread(target=self._sample, daemon=True)
            self.thread.start()
        self.update()

    def _sample(self):
        while not self.stop.wait(0.05):
            self.update()

    def update(self):
        if self.device == "cuda":
            value = torch.cuda.max_memory_allocated()
        elif self.device == "mps":
            value = torch.mps.current_allocated_memory()
            self.driver = max(self.driver, torch.mps.driver_allocated_memory())
        else:
            value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if platform.system() != "Darwin":
                value *= 1024
        self.allocated = max(self.allocated, value)
        return self.allocated

    def close(self):
        self.stop.set()
        if self.device == "mps":
            self.thread.join()
        return self.update()
