"""Короткая независимая проверка обоих методов на реальной Qwen. Один процесс на этап."""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path("work/mini")
REPORT = Path("pilots")
TRAIN_LIMIT = 112


def main(stage):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import set_seed
    from trl import DPOTrainer, DPOConfig, GRPOTrainer, GRPOConfig

    import predict as p
    from train import dump, pairs_from, reward, selection
    from score import is_correct, score

    ROOT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "mps"
    if device == "mps":
        assert torch.backends.mps.is_available()
    set_seed(p.SEED)
    public_id = p.MODEL
    p.MODEL = os.environ.get("LOCAL_MODEL", p.MODEL)
    tok = p.tokenizer()
    model = p.load(device=device)
    refs = sorted((r for r in selection() if r["id"] != "tr_1906"),
                  key=lambda r: len(r["question"]))[:4]
    print(device, stage, [r["id"] for r in refs], flush=True)

    def memory():
        if device == "cuda":
            torch.cuda.synchronize()
            return torch.cuda.max_memory_allocated()/2**30
        torch.mps.synchronize()
        return torch.mps.driver_allocated_memory()/2**30

    start = time.monotonic()
    if stage == "pairs":
        samples = []
        for i in range(0, 4, 2):
            group = refs[i:i+2]
            result = p.generate(model, tok, [p.prompt(tok,r["question"]) for r in group], 4, TRAIN_LIMIT)
            for j, r in enumerate(group):
                samples.append(dict(id=r["id"], texts=[x[0] for x in result[j*4:j*4+4]]))
            p.write_rows(ROOT/"samples.jsonl", samples)
            print("generated", len(samples)*4, flush=True)
        pairs = pairs_from(samples, refs, tok)
        p.write_rows(ROOT/"pairs.jsonl", pairs)
        scores = {r["id"]:[int(is_correct(t, r["answer"])) for t in s["texts"]]
                  for s,r in zip(samples, refs)}
        meta = dict(generations=16, pairs=len(pairs), scores=scores, gib=memory(), seconds=time.monotonic()-start)
        dump(REPORT/"mini_pairs.json", meta)
        # В Git идут только сгенерированные продолжения с id, без текстов задач и разметки.
        p.write_rows(REPORT/"mini_samples.jsonl", samples)
        print(meta)
        return
    if stage.startswith(("eval_", "extend_")):
        name = stage.split("_", 1)[1]
        model = PeftModel.from_pretrained(model, f"adapters/mini_{name}").merge_and_unload().eval()
        extend = stage.startswith("extend_")
        dev = p.read("data/dev.jsonl")[:48 if extend else 16]
        rows = p.read(ROOT/f"dev_{name}.jsonl") if extend else []
        assert [r["id"] for r in rows] == [r["id"] for r in dev[:len(rows)]]
        for batch in p.batches(model,tok,dev[len(rows):],8):
            rows.extend(batch)
            p.write_rows(ROOT/f"dev_{name}.jsonl", rows)
            print(name, len(rows), "dev",flush=True)
        if not extend:
            p.write_rows(REPORT/f"mini_{name}.jsonl", rows)
        print(score(rows,dev), statistics.mean(r["tokens"] for r in rows), memory())
        return

    lora = LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16, bias="none",
                      target_modules=["q_proj","v_proj"], layers_to_transform=[15,19,23],
                      revision=p.REVISION)
    common = dict(output_dir=str(ROOT/stage), seed=p.SEED, data_seed=p.SEED,
                  activation_checkpointing=False, bf16=False, fp16=False, optim="adamw_torch",
                  per_device_train_batch_size=1, lr_scheduler_type="constant", logging_steps=1,
                  report_to="none", save_strategy="no", dataloader_pin_memory=False)
    init = dict(model=model, peft_config=lora, processing_class=tok)
    hist = []
    if stage == "dpo":
        pairs = pairs_from(p.read(ROOT/"samples.jsonl"), refs, tok)
        if not pairs:
            raise ValueError("Нет пар, DPO пропущен")
        dataset = Dataset.from_list([{k: r[k] for k in ("prompt","chosen","rejected")} for r in pairs])
        args = DPOConfig(**common, num_train_epochs=1, beta=.1, max_length=None, learning_rate=2e-4)
        trainer = DPOTrainer(**init, train_dataset=dataset, args=args)
    else:
        def acc(completions, answer, sample_id, trainer_state, **kwargs):
            rewards = reward(completions, answer)
            hist.append(dict(step=trainer_state.global_step+1, ids=sample_id, rewards=rewards))
            dump(ROOT/"rewards.json", hist)
            print(hist[-1],flush=True)
            return rewards

        dataset = Dataset.from_list([dict(sample_id=r["id"], prompt=p.prompt(tok, r["question"]),
                                          answer=r["answer"]) for r in refs])
        args = GRPOConfig(**common, max_steps=2, gradient_accumulation_steps=8, num_generations=4,
                          beta=0., loss_type="grpo", learning_rate=1e-4, remove_unused_columns=False,
                          max_completion_length=TRAIN_LIMIT, temperature=.9, top_p=.95, top_k=50,
                          generation_kwargs={"use_cache":True})
        trainer = GRPOTrainer(**init, train_dataset=dataset, args=args, reward_funcs=acc)
    trainer.train()
    gib = memory()
    seconds = time.monotonic()-start
    if stage == "grpo":
        assert Counter(i for h in hist for i in h["ids"]) == Counter({r["id"]:4 for r in refs})
    tuned = [(n,t) for n,t in trainer.model.named_parameters() if t.requires_grad]
    assert tuned and all("lora_" in n and torch.isfinite(t).all() for n,t in tuned)
    changed = sum(t.count_nonzero().item() for n,t in tuned if "lora_B" in n)
    meta = dict(device=device, generations=16, steps=trainer.state.global_step, seconds=seconds, gib=gib,
                trainable=sum(t.numel() for _,t in tuned), nonzero_B=changed, rewards=hist,
                logs=trainer.state.log_history)
    print(meta,flush=True)
    trainer.model.peft_config["default"].base_model_name_or_path = public_id
    trainer.model.save_pretrained(f"adapters/mini_{stage}", save_embedding_layers=False)
    dump(REPORT/f"mini_{stage}.json", meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pairs", "dpo", "grpo", "eval_dpo", "eval_grpo", "extend_dpo", "extend_grpo"])
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        main(args.stage)
    else:
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        subprocess.run([sys.executable, "-u", __file__, args.stage, "--worker"],
                       check=True, timeout=120)
