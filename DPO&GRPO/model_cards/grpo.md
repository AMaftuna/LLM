---
base_model: Qwen/Qwen3.5-0.8B
base_model_relation: adapter
library_name: peft
pipeline_tag: text-generation
language:
- en
datasets:
- openai/gsm8k
tags:
- lora
- trl
- grpo
- math
license: apache-2.0
---

# Qwen3.5-0.8B · GRPO · MIPT HW04

LoRA adapter for English arithmetic word problems by Maftuna Abdulloeva. This is the main GRPO run on a Tesla T4. Load it with the text-only `AutoModelForCausalLM` base at revision `2fc06364715b967f1860aea9cf38778875588b17`. The repository contains adapter weights only.

## Training

Only the [course training split](https://github.com/Dustin-RS/LLM_MIPT/tree/mipt_26f/homeworks/hw04_dpo_grpo) derived from GSM8K was used. Seed 42, LoRA rank 8, alpha 16, dropout 0, targets `q_proj`, `v_proj`, `in_proj_qkv`. Trainable parameters 1,351,680. The frozen base used FP32 with FP16 mixed precision. Sampling used temperature 0.9, top-p 0.95, top-k 50 and at most 160 new tokens.

GRPOTrainer sampled 4 completions per training question for 24 questions (96 completions, 12 steps). Each step used 8 completions with microbatch size 2 and gradient accumulation 4. Reward was 1 for the correct numeric answer after #### and 0 otherwise. β = 0, learning rate 1e-5. Mean sampled reward was 0.21875.

## Evaluation and limits

On 300 course dev questions, the model solved **121/300 (40.33%)**. The base solved 128/300 (42.67%). On the unlabeled test split, 1202/1319 (91.13%) completions contained a parseable number after `####`. This is format coverage. Test accuracy is unknown. The small training sample, possible truncation, copying from the prompt and incorrect calculations limit generalization. Check the arithmetic independently.

## Reproduction

From the [homework directory](https://github.com/AMaftuna/LLM/tree/main/DPO%26GRPO) with a CUDA GPU and PyTorch installed, run

```bash
python -m pip install -r requirements.txt
python fetch_data.py
python predict.py --adapter Maftuna09/qwen3.5-0.8b-grpo --input data/test_inputs.jsonl --output repeat_grpo.jsonl
```

The script uses the same one-shot prompt for every model, disables thinking, merges LoRA into the FP32 base and evaluates in FP16 with greedy decoding. See the [report](https://github.com/AMaftuna/LLM/blob/main/DPO%26GRPO/report.md) for paired comparisons and limitations.
