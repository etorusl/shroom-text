"""Echo cache alignment, untyped spans and per-source accounting."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts import rag_mix_tokens as tokens
from shroom.backbone import Prepared


def sample(uid, dataset="cuad", positive=True):
    return json.dumps(dict(id=uid, context="ctx", prompt="question", response=" ёж. ",
        labels=[dict(start=1, end=4, label=None)] if positive else [],
        meta=dict(dataset=dataset, units=[dict(start=1, end=4)])))


def prepare(proc, x, directory, single, no_image):
    n = 12 if x["id"].endswith("long") else 8
    inputs = dict(input_ids=torch.arange(n)[None], attention_mask=torch.ones(1, n))
    return Prepared(inputs, slice(3, 6), [(1, 2), (1, 2), (2, 4)])


class MixTokensTest(unittest.TestCase):
    def test_blind_echo_and_unicode_offsets(self):
        with patch.object(tokens, "prepare", side_effect=prepare) as mocked:
            m, reason, raw = tokens.encode(sample("ex"))
        _, x, directory, single, no_image = mocked.call_args.args
        self.assertEqual(set(x), {"id", "prompt", "response", "context"})
        self.assertEqual((directory, single, no_image), (None, False, False))
        self.assertIsNone(reason)
        self.assertEqual(m["offsets"], [(1, 2), (1, 2), (2, 4)])
        self.assertEqual(m["labels"], [dict(start=1, end=4, label=None)])
        self.assertEqual(m["units"], [dict(start=1, end=4)])
        self.assertEqual(np.frombuffer(raw, dtype="<i4").tolist(), list(range(8)))

    def test_alignment_failures_are_explicit(self):
        p = prepare(None, {"id":"ex"}, None, False, False)
        with patch.object(tokens, "prepare", return_value=p):
            p.offsets[-1] = (3, 4)
            self.assertEqual(tokens.encode(sample("ex"))[1], "uncovered_characters")
            p.offsets[-1] = (2, 6)
            self.assertEqual(tokens.encode(sample("ex"))[1], "invalid_offsets")
            p.offsets.pop()
            self.assertEqual(tokens.encode(sample("ex"))[1], "invalid_review")
            p.inputs["attention_mask"][0, 0] = 0
            self.assertEqual(tokens.encode(sample("ex"))[1], "invalid_mask")
        with patch.object(tokens, "prepare", side_effect=ValueError("Review tokens not found")):
            self.assertEqual(tokens.encode(sample("ex"))[1], "unmatched_review")
        row = json.loads(sample("ex"))
        row["labels"][0]["end"] = 20
        with self.assertRaises(ValueError):
            tokens.encode(json.dumps(row))

    def test_complete_sequences_only_and_contiguous_offsets(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(tokens, "prepare", side_effect=prepare), \
                patch.object(tokens, "LIMITS", {"dev":12, "train":8}), patch("builtins.print"):
            src = Path(folder)
            out = src/"cache"
            for part in ("dev", "train"):
                with (src/f"{part}.jsonl").open("w") as f:
                    for ds in tokens.DATASETS:
                        f.write(sample(part+ds+"1", ds)+"\n")
                        f.write(sample(part+ds+"0", ds, False)+"\n")
                        f.write(sample(part+ds+"long", ds)+"\n")
            manifest = tokens.cache(src, out, 1)
            self.assertEqual(manifest, json.loads((out/"ready.json").read_text()))
            self.assertEqual(manifest["splits"]["dev"]["n"], 15)
            train = manifest["splits"]["train"]
            self.assertEqual((train["n"], train["positive"]), (10, 5))
            self.assertEqual(train["dropped"], {"over_limit":5})
            self.assertEqual(train["datasets"]["techqa"]["dropped_positive"], 1)
            ids = np.fromfile(out/"ids.bin", dtype="<i4")
            offset = 0
            for part in ("dev", "train"):
                for r in json.loads((out/f"{part}.json").read_text()):
                    self.assertEqual(offset, r["offset"])
                    self.assertEqual(ids[offset:offset+r["n"]].tolist(), list(range(r["n"])))
                    offset += r["n"]
            self.assertEqual(offset, len(ids))
            self.assertEqual(manifest["ids"], tokens.sha(out/"ids.bin"))
            with self.assertRaises(FileExistsError):
                tokens.cache(src, out, 1)
