import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from predict import generate
from src.common import tokenizer
from src.recovery import battery, exclusive
from src.runtime import select_device
from train import batches, restore_state


class PlatformTests(unittest.TestCase):
    def test_priority(self):
        for cuda, mps, expected in [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")]:
            with (
                patch("torch.cuda.is_available", return_value=cuda),
                patch("torch.backends.mps.is_available", return_value=mps),
            ):
                self.assertEqual(select_device("auto"), expected)
                self.assertEqual(select_device("cpu"), "cpu")
                if not mps:
                    with self.assertRaises(RuntimeError):
                        select_device("mps")

    def test_steps(self):
        for n, steps in [(40, 3), (1250, 79), (6250, 391)]:
            plan = batches([([1], [1])] * n, 16)
            self.assertEqual(len(plan), steps)
            self.assertEqual(sorted(i for batch in plan for i in batch), list(range(n)))

    def test_inference_resume(self):
        tok = tokenizer()
        rows = [dict(id=str(n), tools=[], query="q" * (3 - n)) for n in range(3)]

        class Generator:
            device = torch.device("cpu")
            config = type("Config", (), {"eos_token_id": tok.eos_token_id})
            calls = 0

            def generate(self, input_ids, **kwargs):
                self.calls += 1
                if self.calls == 2:
                    raise InterruptedError()
                tail = torch.tensor(
                    [tok.encode("[]", add_special_tokens=False) + [tok.eos_token_id]] * len(input_ids)
                )
                return torch.cat((input_ids, tail), dim=1)

        model = Generator()
        with tempfile.TemporaryDirectory() as folder:
            state = Path(folder) / "resume.partial"
            with self.assertRaises(InterruptedError):
                generate(model, tok, rows, batch_size=2, progress=state)
            pred, _ = generate(model, tok, rows, batch_size=2, progress=state)
            self.assertEqual(model.calls, 3)
            raw = [json.loads(line) for line in state.with_suffix(".raw.jsonl").read_text().splitlines()]
            self.assertEqual([r["id"] for r in raw], [r["id"] for r in rows])
            self.assertTrue(
                all(
                    r["stop_id"] == tok.eos_token_id
                    and not r["limit"]
                    and r["text"] == "[]"
                    and r["valid"]
                    for r in raw
                )
            )
            self.assertEqual(pred, [{"id": r["id"], "calls": []} for r in rows])
            with self.assertRaises(ValueError):
                generate(model, tok, rows[::-1], batch_size=2, progress=state)

    def test_lock(self):
        with tempfile.TemporaryDirectory() as folder:
            lock = Path(folder) / "test.lock"
            with exclusive(lock), self.assertRaises(SystemExit):
                exclusive(lock)
            with exclusive(lock):
                pass

    def test_battery(self):
        with (
            patch("src.recovery.sys.platform", "darwin"),
            patch.dict("os.environ", {"LORA_MANAGED": "1"}),
            patch("src.recovery.subprocess.run") as run,
        ):
            for source, charge, want in (
                ("Battery", 89, False),
                ("Battery", 20, True),
                ("AC", 5, False),
            ):
                run.return_value.stdout = f"Now drawing from '{source} Power'\n {charge}%"
                self.assertEqual(battery(), want)

    def test_recovery(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "resume.pt"
            cfg = {"steps": 3}
            expected = {"a": torch.ones(3)}
            adam = {"step": torch.tensor(1), "exp_avg": torch.ones(3), "exp_avg_sq": torch.ones(3)}
            state = dict(
                config=cfg,
                adapter=expected,
                progress=(1, 1, 1, 1, 1),
                scheduler={"last_epoch": 1},
                optimizer={"state": {0: adam}},
            )
            torch.save(state, path.with_name("resume.prev.pt"))
            path.write_bytes(b"broken")
            with patch("traceback.print_exc"):
                recovered = restore_state(path, cfg, expected)
            self.assertEqual(recovered["progress"][0], 1)
            with self.assertRaises(ValueError):
                restore_state(path, {"steps": 4}, expected)
