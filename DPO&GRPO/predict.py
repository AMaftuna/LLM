"""Общий генератор для dev, test и сбора DPO-пар."""
import argparse
import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from score import extract_answer

MODEL = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
SEED, LIMIT, BATCH = 42, 160, 48
INSTRUCTION = """Solve the problem step by step. Use brief sentences with calculations.
Always end with a new line containing #### and the numeric answer only. No LaTeX."""
# Пример формата по tr_1906 из train.
EXAMPLE = "James adopts a puppy. The fee is $200. His friend pays 25% of it. How much does James pay?"
SOLUTION = "His friend pays 200 * 0.25 = 50 dollars.\nJames pays 200 - 50 = 150 dollars.\n#### 150"


def read(path):
    # В tr_4994 внутри вопроса встречается U+2028. Разделитель JSONL — только LF.
    lines = Path(path).read_text(encoding="utf8").split("\n")
    rows = [json.loads(line) for line in lines if line.strip()]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Пустой файл или повтор id в {path}")
    return rows


def save(path, text):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(text, encoding="utf8")
    tmp.replace(p)


def write_rows(path, rows):
    save(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def prompt(tok, question):
    return tok.apply_chat_template(
        [{"role": "system", "content": INSTRUCTION},
         {"role": "user", "content": EXAMPLE}, {"role": "assistant", "content": SOLUTION},
         {"role": "user", "content": question}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def tokenizer():
    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")


def load(adapter="none", training=False, device="cuda"):
    if device == "mps":
        os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"
    dtype = torch.float32 if training or device == "cpu" or adapter != "none" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=dtype, device_map={"": device},
    )
    if adapter != "none":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
        if device != "cpu":
            model.half()
    return model.eval()


@torch.inference_mode()
def generate(model, tok, prompts, k=1, limit=LIMIT):
    inputs = tok(prompts, padding=True, add_special_tokens=False,
                 return_tensors="pt", return_token_type_ids=False).to(model.device)
    options = dict(temperature=0.9, top_p=0.95, top_k=50) if k > 1 else {}
    config = GenerationConfig(
        do_sample=k > 1, num_beams=1, num_return_sequences=k, max_new_tokens=limit,
        use_cache=True, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
        disable_compile=True, **options,
    )
    ids = model.generate(**inputs, generation_config=config)[:, inputs.input_ids.size(1):].cpu()
    texts = tok.batch_decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    lengths = (ids != tok.pad_token_id).sum(1).tolist()
    return list(zip(texts, lengths))


def batches(model, tok, rows, batch_size=BATCH):
    i = 0
    while i < len(rows):
        group = rows[i:i+batch_size]
        try:
            result = generate(model, tok, [prompt(tok, r["question"]) for r in group])
        except torch.cuda.OutOfMemoryError:
            if batch_size == 1:
                raise
            batch_size //= 2
            torch.cuda.empty_cache()
            continue
        yield [dict(id=r["id"], text=t, answer=extract_answer(t), tokens=n)
               for r, (t, n) in zip(group, result, strict=True)]
        i += len(group)


def public(rows):
    return [{key: r[key] for key in ("id", "text", "answer")} for r in rows]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=BATCH)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    rows = read(args.input)
    model, tok = load(args.adapter), tokenizer()
    predictions = []
    for batch in batches(model, tok, rows, args.batch_size):
        predictions.extend(batch)
        write_rows(args.output + ".part", public(predictions))
        print(len(predictions), "/", len(rows), flush=True)
    Path(args.output + ".part").replace(args.output)


if __name__ == "__main__":
    main()
