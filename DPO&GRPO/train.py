"""Одинаковые train, промпт и бюджет сэмплирования для DPO и GRPO."""
import argparse
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import set_seed
from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer

from predict import LIMIT, REVISION, SEED, generate, load, prompt, read, save, tokenizer, write_rows
from score import extract_answer, is_correct

N, K, EFFECTIVE = 24, 4, 8
BUDGET = N * K
BETAS = {"dpo": 0.1, "dpo_beta": 0.5, "grpo": 0.0}


def dump(path, obj):
    save(path, json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))


def selection():
    return random.Random(SEED).sample(read("data/train.jsonl"), N)


def pairs_from(samples, refs, tok):
    pairs = []
    for sample, ref in zip(samples, refs, strict=True):
        assert sample["id"] == ref["id"] and len(sample["texts"]) == K
        good, bad = [], []
        for text in sample["texts"]:
            (good if is_correct(text, ref["answer"]) else bad).append(text)
        if good and bad:
            # Предпочитаем содержательные пары с двумя числовыми ответами.
            chosen = max(good, key=lambda t: bool(t.split("####")[0].strip()))
            rejected = max(bad, key=lambda t: (extract_answer(t) is not None, bool(t.strip())))
            pairs.append(dict(id=ref["id"], prompt=prompt(tok, ref["question"]),
                              chosen=chosen, rejected=rejected))
    return pairs


def collect(tok):
    path = Path("work/samples.jsonl")
    rows = selection()
    samples = read(path) if path.exists() else []
    model = load() if len(samples) < N else None
    for i in range(len(samples), N, 6):
        set_seed(SEED + i)
        group = rows[i:i+6]
        start = time.monotonic()
        outputs = generate(model, tok, [prompt(tok, r["question"]) for r in group], K)
        elapsed = time.monotonic() - start
        for j, row in enumerate(group):
            texts = [t for t, _ in outputs[j*K:(j+1)*K]]
            samples.append(dict(id=row["id"], texts=texts, seconds=elapsed / len(group)))
        write_rows(path, samples)
        print("DPO samples", len(samples) * K, "/", BUDGET, flush=True)
    pairs = pairs_from(samples, rows, tok)
    if not pairs:
        raise ValueError("Нет смешанных групп. Невозможно обучить DPO на этих сэмплах.")
    write_rows("work/pairs.jsonl", pairs)
    dump("work/pairs.json", dict(generations=len(samples)*K, pairs=len(pairs),
                                 seconds=sum(s["seconds"] for s in samples),
                                 peak_gib=torch.cuda.max_memory_allocated()/2**30))
    print("DPO pairs", len(pairs), flush=True)


def reward(completions, answer, **kwargs):
    return [float(is_correct(t, a)) for t, a in zip(completions, answer, strict=True)]


def make_trainer(name, model, tok, dataset, history, cuda=True):
    config = LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16, lora_dropout=0.0,
                        target_modules=["q_proj", "v_proj", "in_proj_qkv"], bias="none",
                        revision=REVISION)
    common = dict(output_dir=f"work/{name}_trainer", fp16=cuda, bf16=False,
                  use_cpu=not cuda, activation_checkpointing=False,
                  optim="adamw_torch", seed=SEED, data_seed=SEED, logging_steps=1,
                  report_to="none", save_strategy="no", beta=BETAS[name],
                  lr_scheduler_type="constant", per_device_train_batch_size=2)
    init = dict(model=model, processing_class=tok, train_dataset=dataset, peft_config=config)
    if name != "grpo":
        args = DPOConfig(**common, learning_rate=5e-5, num_train_epochs=1,
                         gradient_accumulation_steps=1, max_length=None)
        return DPOTrainer(**init, args=args)

    def accuracy(completions, answer, sample_id, trainer_state, **kwargs):
        scores = reward(completions, answer)
        history.append(dict(step=trainer_state.global_step+1, ids=sample_id, rewards=scores))
        dump("work/rewards.json", history)
        print("GRPO", history[-1]["step"], "reward", sum(scores)/len(scores), flush=True)
        return scores

    args = GRPOConfig(**common, learning_rate=1e-5, num_generations=K, loss_type="grpo",
                      max_steps=BUDGET // EFFECTIVE, gradient_accumulation_steps=EFFECTIVE // 2,
                      max_completion_length=LIMIT, temperature=0.9, top_p=0.95, top_k=50,
                      generation_kwargs={"use_cache": True}, remove_unused_columns=False)
    return GRPOTrainer(**init, args=args, reward_funcs=accuracy)


def train(name, tok):
    if name == "grpo":
        rows = [dict(sample_id=r["id"], prompt=prompt(tok, r["question"]), answer=r["answer"])
                for r in selection()]
    else:
        rows = [{k: r[k] for k in ("prompt", "chosen", "rejected")}
                for r in read("work/pairs.jsonl")]
    history = []
    model = load(training=True)
    start = time.monotonic()
    trainer = make_trainer(name, model, tok, Dataset.from_list(rows), history)
    trainer.train()
    torch.cuda.synchronize()
    seconds = time.monotonic() - start
    if name == "grpo":
        counts = Counter(i for h in history for i in h["ids"])
        assert counts == Counter({r["sample_id"]: K for r in rows}), counts
        total = sum(len(h["rewards"]) for h in history)
    else:
        total = json.loads(Path("work/pairs.json").read_text())["generations"]
    assert total == BUDGET
    tuned = [(n, p) for n, p in trainer.model.named_parameters() if p.requires_grad]
    assert tuned and all("lora_" in n and torch.isfinite(p).all() for n, p in tuned)
    changed = any(p.count_nonzero().item() for n, p in tuned if "lora_B" in n)
    if not changed:
        raise RuntimeError("Адаптер не изменился. Проверьте награды и пропуски шагов fp16.")
    trainer.model.save_pretrained(f"adapters/{name}", save_embedding_layers=False)
    dump(f"work/{name}.json", dict(generations=total, seconds=seconds,
         peak_gib=torch.cuda.max_memory_allocated()/2**30, steps=trainer.state.global_step,
         trainable=sum(p.numel() for _, p in tuned), beta=BETAS[name],
         hardware=torch.cuda.get_device_name(), torch=str(torch.__version__)))
    # GradScaler может пропустить шаг при переполнении FP16.
    # Не теряем уже сохранённую модель из-за inf в диагностическом логе.
    history_clean = [{k: (str(v) if isinstance(v, float) and not math.isfinite(v) else v)
                      for k, v in step.items()} for step in trainer.state.log_history]
    dump(f"work/{name}_log.json", history_clean)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pairs", *BETAS])
    stage = parser.parse_args().stage
    set_seed(SEED)
    if stage == "pairs":
        collect(tokenizer())
    else:
        train(stage, tokenizer())
