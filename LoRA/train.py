"""Обучение одного варианта с возобновлением с границы шага оптимизатора."""

import argparse
import hashlib
import json
import math
import os
import random
import resource
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from transformers import get_cosine_schedule_with_warmup

from src.common import REVISION, SEED, compact, dump, read, tokenizer
from src.data import augment
from src.modeling import CONFIGS, attach, load_base, seed_all
from src.prompts import encode
from src.recovery import battery, exclusive, paused
from src.runtime import Peak, device_name, precision, select_device, sync

LIMIT = 1024
LR = 2e-4


def replay_cpu(model, variant, items, micro, pad, nt, step):
    """Recompute one failed MPS backward in FP32, keeping the only optimizer on MPS."""
    if CONFIGS[variant][2]:
        raise FloatingPointError("Для NF4 требуется исходное квантованное представление")
    import gc

    torch.mps.synchronize()
    torch.mps.empty_cache()
    rng = torch.get_rng_state()
    print("Повтор одного шага на CPU в FP32", step, len(items), nt, flush=True)
    cpu_model, _ = attach(load_base(device="cpu"), variant)
    cpu_model.config.use_cache = False
    cpu_model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    cpu_model.train()
    cpu_model.requires_grad_(False)
    master = {k: v for k, v in model.named_parameters() if v.requires_grad}
    replica = {k: v for k, v in cpu_model.named_parameters() if k in master}
    if master.keys() != replica.keys():
        raise ValueError("Разные матрицы адаптера при повторе")
    for k, tensor in replica.items():
        tensor.data.copy_(master[k].detach().cpu())
        tensor.requires_grad_(True)
    torch.set_rng_state(rng)
    total = 0.0
    for i in range(0, len(items), micro):
        batch = collate(items[i : i + micro], pad)
        part = loss_sum(cpu_model, *batch) / nt
        part.backward()
        total += part.item()
        print("CPU backward", step, i + len(batch[0]), "/", len(items), part.item(), flush=True)
        del part, batch
    if not math.isfinite(total) or not all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in replica.values()
    ):
        raise FloatingPointError(f"Неконечный backward на CPU, шаг {step}")
    for k, tensor in replica.items():
        master[k].grad = tensor.grad.to(master[k].device)
    del replica, cpu_model, tensor
    gc.collect()
    return torch.tensor(total, device=model.device)


def collate(items, pad):
    width = max(len(ids) for ids, _ in items)
    ids, mask, labels = [], [], []
    for x, y in items:
        n = width - len(x)
        ids.append(x + [pad] * n)
        mask.append([1] * len(x) + [0] * n)
        labels.append(y + [-100] * n)
    return tuple(torch.tensor(a, dtype=torch.long) for a in (ids, mask, labels))


def loss_sum(model, ids, mask, labels):
    # LoRA уже встроена в линейные слои. Не материализуем логиты словаря для промпта.
    base = model.get_base_model()
    hidden = base.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    y = labels[:, 1:]
    valid = y != -100
    logits = base.lm_head(hidden[:, :-1][valid])
    return F.cross_entropy(logits.float(), y[valid], reduction="sum")


def batches(data, effective):
    # Сходные длины внутри шага. Сами шаги перемешаны.
    indices = sorted(range(len(data)), key=lambda i: len(data[i][0]))
    groups = [indices[i : i + effective] for i in range(0, len(data), effective)]
    random.Random(SEED).shuffle(groups)
    return groups


def save_adapter(model, path, variant):
    model.save_pretrained(path, safe_serialization=True, save_embedding_layers=False)
    dump(path / "inference.json", {"variant": variant, "nf4": CONFIGS[variant][2], "revision": REVISION})


def restore_state(file, cfg, expected):
    def checked(path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["config"] != cfg:
            raise ValueError("Конфигурация checkpoint отличается")
        if expected.keys() != state["adapter"].keys() or any(
            t.shape != expected[k].shape or not torch.isfinite(t).all()
            for k, t in state["adapter"].items()
        ):
            raise RuntimeError("Повреждён адаптер checkpoint")
        step, minutes, peak, total, tokens = state["progress"]
        adam = state["optimizer"]["state"]
        if (
            state["scheduler"]["last_epoch"] != step
            or not 0 < step < cfg["steps"]
            or not all(math.isfinite(x) and x >= 0 for x in (minutes, peak, total, tokens))
            or len(adam) != len(expected)
            or any(
                v["step"].item() != step or not torch.isfinite(v[k]).all()
                for v in adam.values()
                for k in ("exp_avg", "exp_avg_sq")
            )
        ):
            raise RuntimeError("Повреждено состояние оптимизатора или расписания")
        return state

    try:
        return checked(file)
    except ValueError:
        raise
    except Exception:
        import traceback

        traceback.print_exc()
        previous = file.with_name("resume.prev.pt")
        if not previous.exists():
            raise
        state = checked(previous)
        print("Резервная копия проверена", previous, state["progress"][0], flush=True)
        if file.exists():
            file.replace(file.with_name(f"resume.damaged-{time.time_ns()}.pt"))
        if cfg.get("backend") == "cuda":
            shutil.copyfile(previous, file)
        else:
            os.link(previous, file)
        return state


def train(
    variant,
    path,
    full=False,
    smoke=False,
    no_aug=False,
    checkpointing=False,
    pilot=False,
    session_minutes=0,
):
    seed_all()
    device = select_device()
    cuda = device == "cuda"
    if device != "cuda":
        checkpointing = True
    if sum((smoke, pilot)) > 1 or (pilot and (full or no_aug)):
        raise ValueError("Для пилота нужны 32 исходных примера с аугментацией")
    tok = tokenizer()
    rows = read("data/train.jsonl")
    if len(rows) != 5000 or any(not r["answers"] for r in rows):
        raise ValueError("Ожидается исходный train курса")
    if smoke or not full:
        rows = random.Random(SEED).sample(rows, 8 if smoke else (32 if pilot else 1000))
    if not no_aug:
        rows = augment(rows)
    data = [encode(tok, r, LIMIT) for r in rows]
    effective = 5 if smoke else 16
    groups = batches(data, effective)
    steps = len(groups)
    cfg = {
        "variant": variant,
        "seed": SEED,
        "revision": REVISION,
        "train_rows": len(rows),
        "steps": steps,
        "lr": LR,
        "effective": effective,
        "checkpointing": checkpointing,
        "smoke": smoke,
        "input_hash": hashlib.sha256(compact(data).encode()).hexdigest(),
        "device": device_name(device),
        "backend": device,
        "pilot": pilot,
        "micro_tokens": 2048 if cuda else 768,
        "micro_max": {"cuda": 4, "mps": 2, "cpu": 1}[device],
        "torch": str(torch.__version__),
    }
    expected_hash = os.environ.get("LORA_FINAL_INPUT_HASH")
    if full and expected_hash and cfg["input_hash"] != expected_hash:
        raise ValueError("Различаются токены полного train и маски loss. Проверьте версии и данные.")
    save_every = int(os.environ.get("LORA_CUDA_SAVE_STEPS", "50")) if cuda else 1
    if save_every < 1:
        raise ValueError("Интервал сохранения должен быть положительным")
    path.mkdir(parents=True, exist_ok=True)
    file = path / "train.json"
    if file.exists():
        saved = json.loads(file.read_text())
        if saved["config"] != cfg:
            raise ValueError("Изменились параметры. Используйте новую папку запуска.")
        return saved
    model, modules = attach(load_base(CONFIGS[variant][2]), variant)
    model.config.use_cache = False
    if checkpointing:
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    count, total = model.get_nb_trainable_parameters()
    dump(path / "targets.json", modules)
    print(cfg, "LoRA", count, "матриц", len(modules), flush=True)
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, math.ceil(steps * 0.03), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda, init_scale=1024)
    state_file = path / "resume.pt"
    done, elapsed, peak, loss_total, tokens = 0, 0.0, 0, 0.0, 0
    previous_driver = 0
    if state_file.exists() or state_file.with_name("resume.prev.pt").exists():
        expected = get_peft_model_state_dict(model, save_embedding_layers=False)
        state = restore_state(state_file, cfg, expected)
        del expected
        print("Проверен checkpoint", state_file, state["progress"][:2], flush=True)
        set_peft_model_state_dict(model, state["adapter"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng"])
        if cuda:
            torch.cuda.set_rng_state(state["cuda_rng"])
        elif device == "mps":
            torch.mps.set_rng_state(state["mps_rng"])
        done, elapsed, peak, loss_total, tokens = state["progress"]
        previous_driver = state.get("driver", 0)
        del state
    monitor = Peak(device)
    sync(device)
    monitor.driver = max(previous_driver, monitor.driver)
    start = time.perf_counter()
    milestones = {steps}
    if full:
        milestones.add(round(0.75 * steps) if steps > 2 else 1)
    for step, indices in enumerate(groups, 1):
        if step <= done:
            continue
        items = [data[i] for i in indices]
        nt = sum(len(y) - y.count(-100) for _, y in items)
        micro = max(1, min(cfg["micro_max"], cfg["micro_tokens"] // max(len(x) for x, _ in items)))
        # Повторяем тот же шаг при переполнении fp16, не сдвигая расписание.
        if device == "mps":
            cpu_rng, metal_rng = torch.get_rng_state(), torch.mps.get_rng_state()
        plan = [(1.0, "default"), (1.0 / 16, "scaled"), (1.0, "cpu_fp32")]
        mode = "default"
        factor = 1.0
        for attempt in range(10):
            if device == "mps":
                factor, mode = plan[attempt]
            if device == "mps" and attempt:
                torch.set_rng_state(cpu_rng)
                torch.mps.set_rng_state(metal_rng)
            opt.zero_grad(set_to_none=True)
            if mode == "cpu_fp32":
                loss = replay_cpu(model, variant, items, micro, tok.pad_token_id, nt, step)
            else:
                loss = torch.zeros((), device=model.device)
                for i in range(0, len(items), micro):
                    batch = [v.to(model.device) for v in collate(items[i : i + micro], tok.pad_token_id)]
                    with precision(device):
                        part = loss_sum(model, *batch) / nt
                    scaler.scale(part if factor == 1 else part * factor).backward()
                    loss += part.detach()
                    if device == "mps" and attempt:
                        if not torch.isfinite(params[-1].grad).all().item():
                            print(
                                "Первый сбой последней проекции",
                                step,
                                mode,
                                [
                                    (rows[indices[j]]["id"], len(items[j][0]))
                                    for j in range(i, min(i + micro, len(items)))
                                ],
                                flush=True,
                            )
                            break
                    if device == "mps":
                        monitor.update()
                        if (
                            torch.mps.driver_allocated_memory()
                            > 0.83 * torch.mps.recommended_max_memory()
                        ):
                            sync(device)
                            torch.mps.empty_cache()
                    if pilot:
                        print(
                            f"шаг {step}/{steps}, микробатч {i // micro + 1}/{math.ceil(len(items) / micro)}",
                            flush=True,
                        )
            if device == "mps" and attempt == 0:
                next_metal_rng = torch.mps.get_rng_state()
            if mode == "cpu_fp32":
                torch.mps.set_rng_state(next_metal_rng)
            scaler.unscale_(opt)
            if device == "mps":
                # Уменьшаем амплитуду только при backward, восстанавливаем FP32 до clipping.
                if factor != 1:
                    for param in params:
                        if param.grad is not None:
                            param.grad.div_(factor)
                if not math.isfinite(loss.item()):
                    if attempt + 1 < len(plan):
                        print(f"Неконечный forward, шаг {step}, режим {mode}, повтор", flush=True)
                        continue
                    raise FloatingPointError(f"Неконечный forward на шаге {step}")
                try:
                    torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                except RuntimeError as err:
                    if "non-finite" not in str(err):
                        raise
                    print(
                        f"step={step} loss={loss.item()} non-finite norm scale={factor}, "
                        f"повтор с тем же RNG, без обновления AdamW",
                        flush=True,
                    )
                    bad = [
                        name
                        for name, p in model.named_parameters()
                        if p.grad is not None and not torch.isfinite(p.grad).all().item()
                    ]
                    print(
                        "Нефинитные градиенты", len(bad), bad[:1], bad[-1:], "micro", micro, flush=True
                    )
                    if attempt + 1 >= len(plan):
                        raise FloatingPointError(f"Неустойчивый backward на шаге {step}") from err
                    print("Повтор шага, scale и режим", plan[attempt + 1], flush=True)
                    continue
            else:
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=not cuda)
            scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= scale:
                break
        else:
            raise FloatingPointError(f"Неустойчивый шаг {step}")
        sched.step()
        value = loss.item()
        if not math.isfinite(value):
            raise FloatingPointError("Неконечный loss")
        loss_total += value * nt
        tokens += nt
        sync(device)
        if pilot or device != "cuda" or step == 1 or step % 10 == 0 or step in milestones:
            event = {
                "step": step,
                "steps": steps,
                "examples": len(items),
                "micro_batch": micro,
                "backward_mode": mode,
                "peak_gb": max(peak, monitor.update()) / 1e9,
                "driver_gb": monitor.driver / 1e9,
                "loss": value,
                "lr_next": sched.get_last_lr()[0],
                "minutes": round(elapsed + (time.perf_counter() - start) / 60, 3),
                "scale": factor if device == "mps" else scaler.get_scale(),
                "rss_max_native": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            }
            if cuda:
                event["eta_minutes"] = round(event["minutes"] * (steps - step) / step, 1)
            print(event, flush=True)
            with (path / "log.jsonl").open("a") as log:
                log.write(compact(event) + "\n")
        pause = (
            session_minutes > 0 and time.perf_counter() - start >= session_minutes * 60 and step < steps
        )
        pause = pause or (step < steps and (paused() or battery()))
        if step in milestones or step % save_every == 0 or smoke or pilot or pause:
            sync(device)
            minutes = elapsed + (time.perf_counter() - start) / 60
            peak = max(peak, monitor.update())
            if step in milestones:
                save_adapter(model, path / f"step-{step}", variant)
                dump(
                    path / f"stats-{step}.json",
                    {
                        "step": step,
                        "train_minutes": minutes,
                        "peak_memory_gb": peak / 1e9,
                        "driver_peak_gb": monitor.driver / 1e9 if device == "mps" else None,
                        "train_loss": loss_total / tokens,
                    },
                )
            if step < steps:
                tmp = path / "resume.tmp"
                torch.save(
                    {
                        "config": cfg,
                        "adapter": get_peft_model_state_dict(model, save_embedding_layers=False),
                        "optimizer": opt.state_dict(),
                        "scheduler": sched.state_dict(),
                        "scaler": scaler.state_dict(),
                        "rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state() if cuda else None,
                        "mps_rng": torch.mps.get_rng_state() if device == "mps" else None,
                        "driver": monitor.driver,
                        "progress": (step, minutes, peak, loss_total, tokens),
                    },
                    tmp,
                )
                if device == "mps":
                    with tmp.open("rb") as stream:
                        os.fsync(stream.fileno())
                if device == "mps" and state_file.exists():
                    prev = path / "resume.prev.tmp"
                    prev.unlink(missing_ok=True)
                    os.link(state_file, prev)
                    prev.replace(path / "resume.prev.pt")
                if cuda and state_file.exists():
                    # DriveFS не поддерживает жёсткие ссылки. Предыдущий файл остаётся доступен.
                    state_file.replace(path / "resume.prev.pt")
                tmp.replace(state_file)
                dump(path / "checkpoint.json", {"step": step, "minutes": minutes})
                if pause:
                    monitor.close()
                    print("Сессия завершена, checkpoint записан", flush=True)
                    raise SystemExit(75)
    monitor.close()
    result = {
        "config": cfg,
        "trainable_params": count,
        "trainable_fraction": count / total,
        "checkpoints": sorted(milestones),
    }
    dump(file, result)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", choices=CONFIGS, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--checkpointing", action="store_true")
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--session-minutes", type=float, default=0)
    args = ap.parse_args()
    lock_path = (
        Path("local_logs/training.lock")
        if sys.platform == "darwin"
        else Path(
            "/tmp",
            f"mipt-lora-{os.getuid()}-{hashlib.sha256(str(Path.cwd()).encode()).hexdigest()}.lock",
        )
    )
    training_lock = exclusive(lock_path)
    train(
        args.variant,
        args.out,
        args.full,
        args.smoke,
        args.no_aug,
        args.checkpointing,
        args.pilot,
        args.session_minutes,
    )
