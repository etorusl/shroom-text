"""CPU checks for complete E4B Echo sequences, offset integrity and source pins."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from scripts import e4b_tokens as t
from shroom.e4b import MODEL, REVISION


class Tokenizer:
    is_fast = True

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping):
        if text != "\nёж." or add_special_tokens or not return_offsets_mapping:
            raise AssertionError("Unexpected review text or options")
        return {"input_ids": [1,2,3], "offset_mapping": [(0,1), (1,2), (2,4)]}


class Processor:
    tokenizer = Tokenizer()

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        text = messages[0]["content"][0]["text"]
        if tokenize or add_generation_prompt or text.count("ёж.") != 2:
            raise AssertionError("Expected unmodified Echo prompt")
        return text

    def __call__(self, *, text, images, return_tensors, truncation):
        if images is not None or truncation or return_tensors != "pt":
            raise AssertionError("Expected complete text-only input")
        n = int(text.splitlines()[1])
        ids = torch.zeros(1, n, dtype=torch.long)
        ids[0, -3:] = torch.tensor([1,2,3])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


class E4BTokensTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.src = Path(temp.name)
        self.out = self.src/"out"
        hashes = {}
        self.expected = {}
        for part in t.SOURCES:
            path = self.src/f"{part}.jsonl"
            rows = []
            for name in t.mix.DATASETS:
                for positive in (True, False):
                    uid = f"{part}-{name}-{positive}"
                    meta = dict(dataset=name)
                    if part == "dev" and name in t.mix.DATASETS[2:]:
                        meta.update(units=[[0,3]])
                    labels = [dict(start=0, end=3, label=None)] if positive else []
                    rows.append(dict(id=uid, prompt="?", context="8", response="ёж.",
                                     meta=meta, labels=labels))
            rows[0]["context"] = "131072"
            self.expected[part] = [r["id"] for r in rows]
            if part == "train":
                rows.insert(3, dict(rows[0], id="too-long", context="131073"))
            path.write_text("".join(json.dumps(r)+"\n" for r in rows))
            hashes[part] = t.mix.sha(path)
        patcher = patch.object(t, "SOURCES", hashes)
        patcher.start()
        self.addCleanup(patcher.stop)
        original = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, original)

    def test_round_trip_complete_sequences(self):
        original = t.mix.MODEL, t.mix.REVISION, t.mix.LIMITS, t.mix.processor
        with patch("builtins.print"):
            manifest = t.cache(self.src, self.out, 1, Processor())
        self.assertEqual(original, (t.mix.MODEL, t.mix.REVISION, t.mix.LIMITS, t.mix.processor))
        self.assertEqual((manifest["model"], manifest["revision"]), (MODEL, REVISION))
        self.assertEqual(manifest["splits"]["train"]["dropped"], {"over_limit": 1})
        ids, sets = t.read_data(self.out)
        self.assertFalse(ids.flags.writeable)
        for part, rows in sets.items():
            self.assertEqual([r["id"] for r in rows], self.expected[part])
            self.assertEqual(rows[0]["n"], 131072)
            for r in rows:
                a = r["offset"] + r["start"]
                self.assertEqual(ids[a:a+2].tolist(), [2,3])
                self.assertEqual(r["offsets"], [[0,1],[1,3]])
        (self.out/"dev.excluded.json").write_text("[{}]")
        with self.assertRaisesRegex(ValueError, "checksum"):
            t.read_data(self.out)

    def test_input_and_processor_validation(self):
        with self.assertRaisesRegex(ValueError, "jobs"):
            t.cache(self.src, self.out, 0, Processor())
        self.assertIsNone(t.mix.processor)
        (self.src/"train.jsonl").write_text("")
        with self.assertRaisesRegex(ValueError, "Unexpected mixed train"):
            t.cache(self.src, self.out, 1, Processor())
        (self.src/"tokenizer.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Unexpected local E4B tokenizer"):
            t.build(self.src, self.src, self.out)

    def test_reject_stale_cache(self):
        with patch("builtins.print"):
            manifest = t.cache(self.src, self.out, 1, Processor())
        manifest["revision"] = "other"
        (self.out/"ready.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "Unexpected E4B"):
            t.read_data(self.out)
        manifest["revision"] = REVISION
        (self.out/"ready.json").write_text(json.dumps(manifest))
        with (self.out/"ids.bin").open("ab") as f:
            f.write(b"more")
        with self.assertRaisesRegex(ValueError, "Token checksum"):
            t.read_data(self.out)


if __name__ == "__main__":
    unittest.main()
