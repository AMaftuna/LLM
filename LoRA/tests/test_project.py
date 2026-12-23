import copy
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from peft import PeftModel
from transformers import AutoConfig, AutoModelForCausalLM

from make_report import diagnose
from predict import generate, parse
from score import norm_calls, score
from src.common import MODEL, REVISION, compact, read, tokenizer
from src.data import augment, examples
from src.modeling import attach, seed_all
from src.prompts import encode, prompt
from train import collate, loss_sum, save_adapter
from validate_predictions import validate


class Formats(unittest.TestCase):
    def test_strict_json(self):
        for value in [
            "",
            "null",
            "[] extra",
            "[][]",
            "[1]",
            "{}",
            "```json\n[]\n```",
            '[{"name":"f","arguments":[]}]',
            '[{"name":"f","arguments":{"v":NaN}}]',
        ]:
            self.assertIsNone(parse(value))
        self.assertEqual(parse(" []\n"), [])
        self.assertEqual(
            parse('[{"name":"f","arguments":{"a":[true,null]}}]')[0]["arguments"]["a"], [True, None]
        )

    def test_score(self):
        def call(x):
            return {"name": "f", "arguments": {"a": x}}

        self.assertEqual(norm_calls([call(1), call("b")]), norm_calls([call("b"), call(1.0)]))
        for x, y in [(1, True), (5, "5"), ([1, 2], [2, 1])]:
            self.assertNotEqual(norm_calls([call(x)]), norm_calls([call(y)]))
        self.assertEqual(
            score([{"id": "a", "calls": None}], [{"id": "a", "answers": []}])["accuracy"], 0
        )

    def test_error_types(self):
        def call(value):
            return {"name": "f", "arguments": {"a": [value]}}

        cases = [
            ([], [call(1)], "Лишний вызов"),
            ([call(1)], None, "Формат"),
            ([call(1)], [], "Число вызовов"),
            ([call(2)], [call("2")], "Тип"),
            ([call(1), call(2)], [call(2), call(3)], "Значение"),
            ([call(1)], [{"name": "g"}], "Функция"),
            ([call(1)], [{"name": "f"}], "Ключи"),
        ]
        for gold, pred, kind in cases:
            self.assertEqual(diagnose({"expected": gold, "got": pred})[0], kind)

    def test_validate(self):
        inputs = [{"id": "a"}, {"id": "b"}]
        good = [dict(r, calls=[]) for r in inputs]
        validate(inputs, good, 2)
        for bad in [
            good[:1],
            good + good,
            [good[0], {"id": "c", "calls": []}],
            [good[0], {"id": "b", "calls": None}],
        ]:
            with self.assertRaises(ValueError):
                validate(inputs, bad)
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder) / "rows"
            f.write_text('{"id":"a"}\n{"id":"a"}\n')
            with self.assertRaises(ValueError):
                read(f)


@unittest.skipUnless(Path("data/train.jsonl").exists(), "Загрузите train и dev")
class Data(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read("data/train.jsonl")
        cls.tok = tokenizer()

    def test_augmentation(self):
        rows = copy.deepcopy(self.rows)
        original = {r["id"]: r for r in rows}
        augmented = augment(rows)
        self.assertEqual(augmented, augment(rows))
        self.assertEqual(self.rows, rows)
        self.assertEqual(len(augmented), 6250)
        self.assertEqual(len({r["id"] for r in augmented}), 6250)
        self.assertEqual({r["id"]: r for r in augmented if r["answers"]}, original)
        self.assertFalse({r["query"] for r in augmented} & {r["query"] for r in read("data/dev.jsonl")})
        for r in augmented:
            if not r["answers"]:
                source = original[r["id"].removesuffix("_neg")]
                tools = {t["name"] for t in r["tools"]}
                self.assertEqual(len(tools), len(source["tools"]))
                self.assertFalse(tools.intersection(c["name"] for c in source["answers"]))

    def test_lengths(self):
        for rows in [self.rows, random.Random(42).sample(self.rows, 1000)]:
            for r in augment(rows):
                encode(self.tok, r, 1024)

    def test_mask(self):
        tok = self.tok
        rows = examples(self.rows)
        data = [encode(tok, r, 1024) for r in rows]
        x, mask, labels = collate(data, tok.pad_token_id)
        self.assertTrue((labels[mask == 0] == -100).all())
        for i, row in enumerate(rows):
            prefix = tok.encode(prompt(tok, row), add_special_tokens=False)
            self.assertEqual(x[i, : len(prefix)].tolist(), prefix)
            self.assertTrue((labels[i, : len(prefix)] == -100).all())
            answer = labels[i][labels[i] != -100].tolist()
            self.assertEqual(answer[-1], tok.eos_token_id)
            self.assertEqual(tok.decode(answer[:-1]), compact(row["answers"]))
            self.assertEqual(prompt(tok, row), prompt(tok, dict(row, answers=None)))
        self.assertEqual(prompt(tok, rows[0], rows).count("<|im_start|>user"), 4)
        with self.assertRaises(ValueError):
            encode(tok, rows[0], 10)

    def test_batched_decode(self):
        tok = self.tok
        rows = examples(self.rows)

        class Stub:
            device = torch.device("cpu")
            config = SimpleNamespace(eos_token_id=tok.pad_token_id)

            def generate(stub, input_ids, attention_mask, **kwargs):
                self.assertFalse(kwargs["do_sample"])
                self.assertEqual(kwargs["num_beams"], 1)
                self.assertTrue(torch.all(attention_mask[:, -1] == 1))
                self.assertTrue(torch.any(attention_mask[:, 0] == 0))
                tail = torch.tensor(
                    [tok.encode("[]", add_special_tokens=False) + [tok.eos_token_id, tok.pad_token_id]]
                    * len(input_ids)
                )
                return torch.cat([input_ids, tail], dim=1)

        pred, _ = generate(Stub(), tok, rows)
        self.assertEqual(pred, [{"id": r["id"], "calls": []} for r in rows])

    def test_real_architecture(self):
        for variant, count, size in [("A", 114, 2757120), ("B", 114, 5514240), ("C", 186, 10822656)]:
            with torch.device("meta"):
                base = AutoModelForCausalLM.from_config(
                    AutoConfig.from_pretrained(MODEL, revision=REVISION)
                )
                model, modules = attach(base, variant)
            self.assertEqual(len(modules), count)
            self.assertEqual(model.get_nb_trainable_parameters()[0], size)
            self.assertTrue(all(k.startswith("model.layers.") for k in modules))

    def test_loss_and_roundtrip(self):
        # Уменьшенная конфигурация Qwen только для теста арифметики на CPU.
        config = AutoConfig.from_pretrained(MODEL, revision=REVISION).text_config
        config.hidden_size, config.intermediate_size = 32, 64
        config.num_attention_heads, config.num_key_value_heads, config.head_dim = 2, 1, 16
        config.linear_num_key_heads = config.linear_num_value_heads = 1
        config.linear_key_head_dim = config.linear_value_head_dim = 16
        config.vocab_size = 256
        config.rope_parameters["partial_rotary_factor"] = 1.0

        def fresh():
            seed_all()
            return AutoModelForCausalLM.from_config(config)

        model, _ = attach(fresh(), "A")
        model.eval()
        ids, labels = encode(self.tok, examples(self.rows)[0], 1024)
        # Сокращаем словарь и контекст лишь для численного теста.
        x = torch.tensor([ids[-24:]]) % 256
        y = torch.tensor([labels[-24:]])
        y = torch.where(y == -100, y, y % 256)
        mask = torch.ones_like(x)
        reference = model(input_ids=x, attention_mask=mask, labels=y, use_cache=False).loss.detach()
        actual = loss_sum(model, x, mask, y) / (y[:, 1:] != -100).sum()
        torch.testing.assert_close(actual, reference)
        actual.backward()
        torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=0.01).step()
        with tempfile.TemporaryDirectory() as folder:
            save_adapter(model, Path(folder), "A")
            restored = PeftModel.from_pretrained(fresh(), folder).eval()
            torch.testing.assert_close(loss_sum(model, x, mask, y), loss_sum(restored, x, mask, y))
            self.assertTrue((Path(folder) / "adapter_model.safetensors").exists())
            self.assertFalse((Path(folder) / "model.safetensors").exists())


if __name__ == "__main__":
    unittest.main()
