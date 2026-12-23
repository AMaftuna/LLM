"""Быстрые проверки без загрузки весов, сети и изменения результатов."""
import contextlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from build_colab import FILES
from fetch_data import DIGEST
from score import compare, extract_answer, is_correct, score
from verify import check, read

ROOT = Path(__file__).resolve().parent


class Tests(unittest.TestCase):
    def test_metric(self):
        self.assertEqual(extract_answer("#### nope #### $-1,000.50 #### 7"), "-1000.50")
        self.assertTrue(is_correct("#### 18.0", "18"))
        self.assertFalse(is_correct("18", "18"))
        self.assertFalse(is_correct("#### 8 #### 7", "7"))

    def test_input(self):
        import hashlib
        for name, digest in DIGEST.items():
            p = ROOT / "data" / (name + ".jsonl")
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), digest)
        from train import selection
        rows = selection()
        self.assertEqual(len(rows), 24)
        forbidden = {r["question"] for s in ("dev", "test_inputs") for r in read(ROOT / f"data/{s}.jsonl")}
        self.assertFalse({r["question"] for r in rows} & forbidden)

    def test_jsonl_unicode(self):
        from predict import read as read_inputs
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.jsonl"
            rows = [{"id":"one","question":"A\u2028B\u2029C"}, {"id":"two","question":"D"}]
            path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
            self.assertEqual(read_inputs(path), rows)
            self.assertEqual(read(path), rows)

    def test_pairs(self):
        from train import pairs_from, reward
        samples = [dict(id="a", texts=["3", "#### 4", "#### 3", "solution\n#### 3.0"]),
                   dict(id="b", texts=["#### 3"]*4)]
        refs = [dict(id=x, answer="3", question=x) for x in "ab"]
        with patch("train.prompt", lambda tok,q:q):
            pairs = pairs_from(samples, refs, None)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(reward([pairs[0]["chosen"], pairs[0]["rejected"]], ["3","3"]), [1.,0.])
        self.assertEqual(pairs[0]["rejected"], "#### 4")

    def test_exports(self):
        refs = read(ROOT / "data/dev.jsonl")
        a,b = [read(ROOT / f"pilots/{k}.jsonl") for k in ("equations","steps")]
        for sample in (a,b):
            check(sample, refs, prefix=True)
        self.assertEqual(compare(score(b,refs[:16]), score(a,refs[:16]))["delta"], .25)
        with self.assertRaises(ValueError):
            check(a, refs)
        with self.assertRaises(ValueError):
            check(a + a, refs, prefix=True)
        with self.assertRaises(ValueError):
            check([dict(a[0], answer="bad")], refs[:1])

    def test_notebook(self):
        cells = json.loads((ROOT / "HW04_T4.ipynb").read_text())["cells"]
        code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
        for src in code:
            compile(src, "notebook", "exec")
        with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
            for name, src in zip(FILES, code[1:1+len(FILES)], strict=True):
                exec(src, {"Path": Path})
                self.assertEqual(Path(name).read_bytes(), (ROOT / name).read_bytes())

    def test_trl(self):
        import torch
        from datasets import Dataset
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast, Qwen3_5TextConfig, Qwen3_5ForCausalLM
        import train
        torch.set_num_threads(2)
        tk = Tokenizer(models.WordLevel({"[UNK]":0,"[EOS]":1,"[PAD]":2,"a":3,"b":4,"c":5,"d":6},unk_token="[UNK]"))
        tk.pre_tokenizer = pre_tokenizers.Whitespace()
        tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", eos_token="[EOS]",
                                      pad_token="[PAD]", padding_side="left")
        cfg = Qwen3_5TextConfig(vocab_size=32, hidden_size=32, num_hidden_layers=2,
               layer_types=["linear_attention","full_attention"], num_attention_heads=2,
               num_key_value_heads=1, head_dim=16, linear_key_head_dim=16, linear_value_head_dim=16,
               linear_num_key_heads=2, linear_num_value_heads=2, intermediate_size=64,
               eos_token_id=1, pad_token_id=2)
        with (tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp),
              patch.object(train,"LIMIT",4), patch.object(train,"BUDGET",16)):
            for name in ["dpo", "grpo"]:
                if name == "dpo":
                    data = [dict(prompt="a b ",chosen="c",rejected="d") for _ in range(4)]
                else:
                    data = [dict(sample_id=str(i),prompt="a b ",answer="1") for i in range(4)]
                hist = []
                trainer = train.make_trainer(name, Qwen3_5ForCausalLM(cfg), tok,
                                             Dataset.from_list(data), hist, cuda=False)
                self.assertEqual(trainer.train().global_step, 2)
                self.assertTrue(all("lora_" in n for n,p in trainer.model.named_parameters() if p.requires_grad))
                self.assertEqual(len(hist), 2 if name=="grpo" else 0)
                if name=="grpo":
                    ids = [i for h in hist for i in h["ids"]]
                    self.assertEqual(sorted(ids), sorted(["0","1","2","3"]*4))


if __name__ == "__main__":
    unittest.main()
