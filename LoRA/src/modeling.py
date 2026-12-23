"""Одна текстовая архитектура при обучении и генерации."""

import json
import os
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import RemoteEntryNotFoundError
from peft import LoraConfig, PeftConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

from src.common import MODEL, REVISION, SEED
from src.runtime import select_device

# rank, все линейные слои, NF4. alpha = 2 * rank.
CONFIGS = {
    "A": (8, False, False),
    "B": (16, False, False),
    "C": (16, True, False),
    "D": (16, True, True),
}
ATTENTION = {
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "out_proj",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
}
MLP = {"gate_proj", "up_proj", "down_proj"}


def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(SEED)


def load_base(quantized=False, device=None):
    device = select_device(device)
    if device == "mps":
        # В PyTorch 2.14.1 конкурентное преобразование BF16 → FP16 зависает в Metal.
        os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"
    kwargs = {
        "revision": REVISION,
        "dtype": torch.float16 if device == "mps" else torch.float32,
        "device_map": {"": "cuda:0" if device == "cuda" else device},
    }
    if quantized:
        if device == "cpu":
            raise RuntimeError("Конфигурация D требует CUDA или MPS")
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
    model = AutoModelForCausalLM.from_pretrained(MODEL, **kwargs)
    if type(model).__name__ != "Qwen3_5ForCausalLM":
        raise TypeError(type(model))
    model.requires_grad_(False)
    if quantized:
        # Одинаковая точность неквантованных слоёв в обучении и при загрузке D.
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
        layer = model.model.layers[0].mlp.gate_proj
        if not layer.weight.quant_state.nested or layer.weight.quant_state.quant_type != "nf4":
            raise RuntimeError("Не включены NF4 и двойная квантизация")
    return model


def targets(base, all_linear):
    available = {
        name
        for name, layer in base.named_modules()
        if name.startswith("model.layers.") and isinstance(layer, torch.nn.Linear)
    }
    expected = Counter({k: 18 if k.startswith("in_") or k == "out_proj" else 6 for k in ATTENTION})
    expected.update({k: 24 for k in MLP})
    counts = Counter(k.split(".")[-1] for k in available)
    if counts != expected:
        raise ValueError(f"Изменилась архитектура Qwen: {counts}")
    return sorted(n for n in available if all_linear or n.split(".")[-1] in ATTENTION)


def attach(base, variant):
    rank, all_linear, quantized = CONFIGS[variant]
    modules = targets(base, all_linear)
    if quantized:
        for name in modules:
            weight = base.get_submodule(name).weight
            state = getattr(weight, "quant_state", None)
            if state is None or state.quant_type != "nf4" or not state.nested:
                raise RuntimeError(f"Проверьте NF4 и двойную квантизацию в {name}")
        print(f"NF4 с двойной квантизацией проверена для {len(modules)} проекций", flush=True)
    config = LoraConfig(
        r=rank,
        lora_alpha=2 * rank,
        lora_dropout=0.05,
        bias="none",
        target_modules=modules,
        task_type="CAUSAL_LM",
        revision=REVISION,
    )
    model = get_peft_model(base, config)
    actual = sorted(n for n, m in model.get_base_model().named_modules() if hasattr(m, "lora_A"))
    if actual != modules or any(
        p.requires_grad and ".lora_" not in k for k, p in model.named_parameters()
    ):
        raise RuntimeError("Нарушена изоляция LoRA")
    return model, actual


def inference_model(adapter):
    if adapter == "none":
        model = load_base()
    else:
        cfg = PeftConfig.from_pretrained(str(adapter))
        if cfg.base_model_name_or_path != MODEL:
            raise ValueError(f"Ожидался адаптер {MODEL}")
        filename = "inference.json"
        if Path(adapter).is_dir():
            meta = Path(adapter) / filename
        else:
            try:
                meta = Path(hf_hub_download(str(adapter), filename))
            except RemoteEntryNotFoundError:
                meta = None
        quantized = bool(meta and meta.exists() and json.loads(meta.read_text())["nf4"])
        model = PeftModel.from_pretrained(load_base(quantized), str(adapter), is_trainable=False)
    model.config.use_cache = True
    return model.eval()
