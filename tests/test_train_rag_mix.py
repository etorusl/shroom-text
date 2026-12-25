import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts import train_rag_mix as mix
from shroom.locator import Locator
from shroom.train import load, save


def examples(part):
    records = []
    for ds in mix.SOURCES:
        for i in range(2):
            s = [dict(start=5, end=9, label=None)] if i else []
            records.append(dict(id=part+ds+str(i), dataset=ds, labels=s, response="Yes. Nope",
                                units=[[0,4], [5,9]] if ds in mix.SENTENCES else [],
                                n=12, start=3, end=6, offsets=[[0,4],[4,5],[5,9]]))
    return records


class Tiny:
    device = torch.device("cpu")

    def __init__(self):
        self.x = torch.nn.Parameter(torch.randn(3,4,8))

    def weights(self):
        return {"lora": self.x}


class MixedTest(unittest.TestCase):
    def test_sentences_and_spans(self):
        dev = examples("dev")
        pred = [dict(id=r["id"], g=.8 if r["labels"] else .1,
                     labels=[dict(start=0, end=6)] if r["labels"] else []) for r in dev]
        result = mix.summarize(dev, pred)
        for k,r in result["datasets"].items():
            self.assertEqual(r["gate"]["f1"], 1.)
            self.assertEqual(r["response"]["f1"], 1.)
            self.assertEqual(r["localization"]["recall"], 1.)
            self.assertEqual(r["localization"]["precision"], .5 if k in mix.SENTENCES else 1.)
            self.assertAlmostEqual(r["char"]["f1"], .2)
            self.assertEqual(r["char"]["highlighted_fraction"], 1/3)
        self.assertAlmostEqual(result["macro_localization_f1"], .8)
        self.assertEqual(mix.overlap(dev[-1], [dict(start=4,end=5)])["pred"], 0)
        with self.assertRaises(ValueError):
            mix.summarize(dev, pred[::-1])

    def test_cache_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            raw = root/"ids.bin"
            manifest = dict(model=mix.MODEL,revision=mix.REVISION,echo=True,splits={})
            n = 0
            for part in ("dev","train"):
                rows = examples(part)
                for row in rows:
                    row["offset"] = n
                    n += row["n"]
                path = root/f"{part}.json"
                path.write_text(json.dumps(rows))
                manifest["splits"][part] = dict(n=len(rows),sha256=mix.digest(path))
            np.arange(n,dtype="<i4").tofile(raw)
            manifest["ids"] = mix.digest(raw)
            (root/"ready.json").write_text(json.dumps(manifest))
            ids,sets = mix.read_data(root)
            self.assertEqual(len(ids), n)
            self.assertEqual(len(sets["train"]), 10)
            (root/"train.json").write_text("[]")
            with self.assertRaises(ValueError):
                mix.read_data(root)

    def test_smoke_checks_longest_and_boundary(self):
        rows = examples("train")
        for i,n in enumerate([mix.OFFLOAD_ABOVE, mix.OFFLOAD_ABOVE+20, 100]):
            rows.append(dict(rows[0], n=n, response="X"*(100+i)))
        chosen = mix.tiny(rows)
        self.assertEqual({r["dataset"] for r in chosen[:2]}, {"cuad","techqa"})
        self.assertTrue(all(r["labels"] for r in chosen[:2]))
        self.assertTrue(all(r in chosen for r in rows[-3:]))

    @patch.object(mix,"features",side_effect=lambda bb,x,s:bb.x)
    def test_untyped_gradient(self, _):
        torch.manual_seed(1)
        bb = Tiny()
        head = Locator(hidden_size=8,dim=8,n_types=2)
        group = [dict(r,offset=0) for r in mix.tiny(examples("train"))[:2]]
        opt = torch.optim.AdamW(list(head.parameters())+[bb.x])
        frozen = mix.fingerprint(head.types.state_dict())
        with patch.object(mix, "OFFLOAD_ABOVE", 10):
            vals = mix.backward_group(bb,head,np.arange(12),group)
        self.assertTrue(vals["gate"] > 0 and vals["bio"] > 0)
        self.assertEqual(len(mix.gradient_norms(bb,head)),10)
        before = bb.x.grad.clone()
        opt.zero_grad(set_to_none=True)
        for r in group:
            r["labels"][0]["label"] = "contradiction"
        torch.manual_seed(123)
        mix.backward_group(bb,head,np.arange(12),group)
        # Compare equal random draws in the ranking loss for both label variants.
        typed = bb.x.grad.clone()
        opt.zero_grad(set_to_none=True)
        for r in group:
            r["labels"][0]["label"] = None
        torch.manual_seed(123)
        mix.backward_group(bb,head,np.arange(12),group)
        self.assertTrue(before.norm() > 0)
        torch.testing.assert_close(bb.x.grad,typed)
        opt.step()
        self.assertEqual(mix.fingerprint(head.types.state_dict()),frozen)
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d)/"roundtrip.pt"
            save(dest, dict(locator=head.state_dict(), lora=bb.weights(), opt=opt.state_dict()))
            head.load_state_dict(load(dest)["locator"])
            self.assertEqual(mix.fingerprint(head.types.state_dict()),frozen)


if __name__ == "__main__":
    unittest.main()
