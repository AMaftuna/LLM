"""Повтор начального сравнения формата на первых 16 задачах dev через MPS."""
import os
import time

import predict as p
from score import score

EQUATIONS = """Solve the math word problem. Write only short arithmetic equations, one per step.
End with a separate line: #### followed by the final number only. No prose or LaTeX.
Example format:
200 * 0.25 = 50
200 - 50 = 150
#### 150"""


def main():
    p.MODEL = os.environ.get("LOCAL_MODEL", p.MODEL)
    tok, model = p.tokenizer(), p.load(device="mps")
    refs = p.read("data/dev.jsonl")[:16]
    for name, batch_size, limit in (("equations", 4, 128), ("steps", 8, 160)):
        rows = []
        start = time.monotonic()
        for i in range(0,16,batch_size):
            group = refs[i:i+batch_size]
            if name == "equations":
                prompts = [tok.apply_chat_template(
                    [{"role":"system","content":EQUATIONS},{"role":"user","content":r["question"]}],
                    tokenize=False,add_generation_prompt=True,enable_thinking=False) for r in group]
            else:
                prompts = [p.prompt(tok,r["question"]) for r in group]
            output = p.generate(model,tok,prompts,limit=limit)
            rows.extend(dict(id=r["id"],text=t,answer=p.extract_answer(t),tokens=n)
                        for r,(t,n) in zip(group,output))
        p.write_rows(f"work/repeat_{name}.jsonl", rows)
        print(name, time.monotonic()-start, score(rows,refs))


if __name__ == "__main__":
    main()
