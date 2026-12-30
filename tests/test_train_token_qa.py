"""Small CPU checks of the training recipe and dev-only decision."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from scripts import train_token_qa as t


def entry(uid, n):
    return t.bk.Entry(uid, torch.arange(n), slice(n-2,n), [(0,1),(1,2)])


class TrainTokenQA(unittest.TestCase):
    def test_microbatches_keep_all_rows_and_cap_right_padding(self):
        rows = [entry(str(i),n) for i,n in enumerate([8,17,1,16,24,7,9,10])]
        batches = list(t.bk.batches(rows, 48))
        self.assertEqual([x.n for b in batches for x in b], [24,17,16,10,9,8,7,1])
        self.assertTrue(all(t.bk.width(b) % 8 == 0 and t.bk.width(b)*len(b)<=48 for b in batches))
        self.assertEqual(len(list(t.bk.batches(rows, 1))), len(rows))

    def test_dev_decision_and_ties(self):
        rows = [entry("a",8),entry("b",14)]
        items = [dict(id="a",response="ab",labels=[dict(start=0,end=1)]),
                 dict(id="b",response="xy",labels=[])]
        scores = {"a":[.51,.12],"b":[.25,.25]}
        choice, table = t.choose(items,rows,scores)
        self.assertEqual(len(table), 99)
        self.assertEqual(choice["threshold"], .26)
        self.assertEqual(choice["dev_iou"], 1.)
        self.assertEqual(choice["dirty_hits"], 1)
        with self.assertRaises(ValueError):
            list(t.predictions(items[::-1],rows,scores,.26))

    def test_microbatch_normalization_and_oom_replay(self):
        rows = [entry("a",12),entry("b",12),entry("c",12)]
        gold = {"a":torch.tensor([1.,0.]),"b":torch.tensor([0.,-1.]),"c":torch.tensor([1.,1.])}
        data = {"a":[1.,2.], "b":[2.,-3.], "c":[-4.,1.]}
        calls, log = [], []
        def feature(bb, group, checkpointing):
            calls.append([x.uid for x in group])
            if len(calls)==2:
                raise torch.cuda.OutOfMemoryError("Simulated OOM after partial backward")
            return [torch.tensor(data[x.uid]) for x in group]
        class Head(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.tensor(.2))
            def forward(self, x):
                return x*self.w
        head, ref = Head(), Head()
        loss = sum(t.token_loss(ref(torch.tensor(data[e.uid])),gold[e.uid]) for e in rows)
        (loss/len(rows)).backward()
        torch.nn.utils.clip_grad_norm_(ref.parameters(), 1.)
        torch.optim.SGD(ref.parameters(), lr=.1).step()
        with patch.object(t.bk,"upper",feature), patch.object(torch.cuda,"get_rng_state"), \
                patch.object(torch.cuda,"set_rng_state") as restore, patch.object(torch.cuda,"empty_cache"):
            total, budget = t.step(None,head,torch.optim.SGD(head.parameters(), lr=.1),rows,gold,
                                   True,32,lambda **kw:log.append(kw))
        self.assertEqual(budget,16)
        self.assertEqual(log,[dict(phase="retry", budget=16)])
        self.assertEqual(calls,[["a","b"],["c"],["a"],["b"],["c"]])
        self.assertAlmostEqual(total, loss.item(), places=5)
        torch.testing.assert_close(head.w,ref.w)
        restore.assert_called_once()

    def test_save_qa_predictions(self):
        with tempfile.TemporaryDirectory() as work:
            path=Path(work)/"predictions.jsonl"
            t.write(path, (dict(id=i,labels=[]) for i in ("1","2")),lines=True)
            self.assertEqual([json.loads(x)["id"] for x in path.read_text().splitlines()], ["1","2"])
            with self.assertRaises(ValueError):
                t.write(path, dict(score=float("nan")))
            self.assertEqual(len(path.read_text().splitlines()),2)


if __name__ == "__main__":
    unittest.main()
