"""The pilot selection and output format require no archive, GPU or model."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from scripts.prepare_guardian_gate import EXCLUDED, sample, short_hash, write


def row(i, **changes):
    return dict(sample_id=str(i), label_status="labeled", label=i % 2, in_historical_eval=True,
                in_historical_train=False, prompt="  История\n", response="Ответ ", flags=[],
                kind="text", domain=None, origins=["a", "b"], task_families=["family"],
                trajectories=["trajectory"], input_sha256="fallback") | changes


class PrepareGuardianTests(unittest.TestCase):
    def test_seed_filter_and_reservoir(self):
        rejected = [row(0, label_status="auto_only"), row(0, label=None),
                    row(0, in_historical_train=True), row(0, in_historical_eval=False),
                    row(0, prompt=" "), row(0, response="\n")]
        rejected.extend(row(0, flags=[flag]) for flag in EXCLUDED)
        selected = sample(rejected + [row(i) for i in range(1, 2001)])
        self.assertEqual(len(selected), 512)
        self.assertEqual([g["line"] - len(rejected) for _, g in selected[:6]],
                         [1406, 1974, 743, 1424, 658, 623])
        self.assertTrue(all(g["line"] > len(rejected) for _, g in selected))
        with self.assertRaises(ValueError):
            sample(row(i) for i in range(511))
        with self.assertRaises(ValueError):
            sample(row(1) for _ in range(512))

    def test_blind_inputs_and_cluster_priority(self):
        rows = [row(i) for i in range(512)]
        rows[1] = row(1, task_families=[], origins=[])
        rows[2] = row(2, task_families=[], trajectories=[])
        pilot = sample(rows)
        gold = {g["line"]: g for _, g in pilot}
        self.assertEqual([gold[i]["cluster"] for i in (1, 2, 3)],
                         list(map(short_hash, ["family", "trajectory", "fallback"])))
        self.assertEqual(gold[1]["origin"], "a+b")
        self.assertEqual(gold[2]["origin"], "none")
        encoded = SimpleNamespace(inputs={"input_ids": SimpleNamespace(shape=(1, 12))},
                                  review=slice(8, 11))
        with TemporaryDirectory() as folder:
            out = Path(folder)
            write(pilot, out, lambda _: encoded)
            inputs = (out / "inputs.jsonl").read_text(encoding="utf-8")
            labels = (out / "labels.jsonl").read_text(encoding="utf-8")
            lengths = (out / "lengths.json").read_text(encoding="utf-8")
        self.assertIn("История", inputs)
        self.assertTrue(inputs.endswith("\n") and labels.endswith("\n"))
        self.assertFalse(lengths.endswith("\n"))
        for i, (x, y, z) in enumerate(zip(map(json.loads, inputs.splitlines()),
                                          map(json.loads, labels.splitlines()),
                                          json.loads(lengths), strict=True)):
            uid = short_hash(str(y["line"] - 1))
            self.assertEqual(x, dict(id=uid, context="  История\n", prompt="", response="Ответ "))
            self.assertEqual(y["id"], uid)
            self.assertEqual(z, dict(id=uid, n=12, i=i, review=[8, 11]))
