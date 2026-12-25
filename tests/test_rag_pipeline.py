"""Offline RAG integration with the same Gemma architecture and no image input."""
import tempfile
import unittest
from pathlib import Path

import torch

from shroom.backbone import prepare
from shroom.evaluation import evaluate, context_control
from shroom.rag_data import validate_rag
from shroom.train import Recipe, fit, load, restore
from tests.tiny import make_fixture


def examples(prefix, n):
    samples = []
    for i in range(n):
        context = "There are two dots." if i % 2 else "There are three dots."
        answer = "I see two dots." if i % 3 else "I see red dots."
        labels = []
        if not i % 3 or not i % 2:
            label = "contradiction" if i % 3 else "unsupported"
            labels.append(dict(start=6, end=9, text=answer[6:9], label=label, prob=1.0))
        uid = f"{prefix}{i}"
        samples.append(dict(id=uid, prompt="What do you see?", context=context, response=answer,
                            labels=labels, meta=dict(source_id=uid)))
    return validate_rag(samples)


class RagPipelineTests(unittest.TestCase):
    def test_text_pipeline(self):
        old = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old)
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fixture(root)
            train, dev = examples("a",12), examples("b",6)
            cfg = Recipe(model=str(root / "model"), task="rag", taps=(0,1,2,3),
                         rank=2, dim=32, accum=3)
            args = (cfg, train, dev, None, root / "run", torch.device("cpu"))
            fit(*args, epochs=1)
            fit(*args, epochs=2, resume=True)
            state = load(root / "run" / "last.pt")
            self.assertTrue(any(v.count_nonzero() for k,v in state["lora"].items() if k.endswith(".up")))
            bb, head, mlp = restore(state, torch.device("cpu"))
            self.assertEqual(head.types.out_features, 2)
            self.assertEqual(mlp[-1].out_features, 2)
            x = prepare(bb.processor, dev[0], None, False, False)
            y = prepare(bb.processor, dict(dev[0], labels=[], meta={}), None, False, False)
            self.assertNotIn("pixel_values", x.inputs)
            self.assertTrue(torch.equal(x.inputs["input_ids"], y.inputs["input_ids"]))
            z = prepare(bb.processor, dict(dev[0], context=dev[1]["context"]), None, False, False)
            self.assertFalse(torch.equal(x.inputs["input_ids"], z.inputs["input_ids"]))
            self.assertEqual(x.offsets, z.offsets)
            # Exercise relabel even if the tiny trained locator would reject every response.
            with torch.no_grad():
                head.bio.weight.zero_()
                head.bio.bias.copy_(torch.tensor([0.,0.,99.]))
            gates = dict(tau=0., g_thr=0.)
            report = evaluate(bb, head, mlp, dev, None, gates, root / "eval")
            self.assertEqual(report["types_on_gold_spans"]["n"], 4)
            self.assertEqual(report["rag"]["response"]["tp"], 4)
            self.assertEqual(report["rag"]["response"]["fp"], 2)
            self.assertTrue(all(m.enabled for m in bb.adapters.values()))
            self.assertTrue(all(r["context"] != s["context"] for r,s in
                                zip(dev, context_control(dev, "shuffled", 13))))
            self.assertTrue(all(not r["context"] for r in context_control(dev, "no_context", 13)))
