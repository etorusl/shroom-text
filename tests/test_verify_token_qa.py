import json
from pathlib import Path
import tempfile
import unittest

from scripts.verify_token_qa import audit, replay, selection

RUN = Path("output/analysis/rag-datasets/token-qa")


class VerifyTokenQA(unittest.TestCase):
    @unittest.skipUnless((RUN/"ranking.json").is_file() and Path("data/ragtruth-qa/test.jsonl").is_file(),
                         "Requires the archived QA outputs and the original QA test set")
    def test_published_results(self):
        rank, sizes = audit(RUN)
        self.assertEqual(rank, json.loads((RUN/"ranking.json").read_text()))
        self.assertEqual(sizes, json.loads((RUN/"false_alarm_sizes.json").read_text()))

        def by_id(path):
            return {r["id"]:r["labels"] for r in map(json.loads,Path(path).read_text().splitlines())}
        gold = by_id("data/ragtruth-qa/test.jsonl")
        def covered(path):
            pred = by_id(path)
            return {(uid, a["start"], a["end"]) for uid, labels in gold.items() for a in labels
                    if any(max(b["start"]-a["end"], a["start"]-b["end"]) <= 10 for b in pred[uid])}
        old = covered("runs/ragtruth-echo/test/predictions.jsonl")
        new = covered(RUN/"test/predictions.jsonl")
        self.assertEqual((len(old & new), len(old-new), len(new-old)), (175, 12, 12))

    def test_strict_ids_and_whitespace(self):
        items = [dict(id="a",response=" a",labels=[dict(start=1,end=2)]),
                 dict(id="b",response=" b",labels=[])]
        rows = [dict(id=x,offsets=[[0,1],[1,2]],scores=[p,q])
                for x,p,q in [("a",.01,.5),("b",.99,.1)]]
        predictions, rank = replay(items,rows,.5)
        self.assertEqual(predictions,[dict(id=x["id"],labels=x["labels"]) for x in items])
        self.assertEqual(rank["auroc"],1.)
        with self.assertRaises(ValueError):
            replay(items,rows[::-1],.5)

    def test_dev_tie_breaks(self):
        with tempfile.TemporaryDirectory() as work:
            run=Path(work)
            hist=[]
            for e in range(1,6):
                grid=[dict(threshold=i/100, dev_iou=.7 if i<10 else .8) for i in range(1,100)]
                (run/f"dev-{e}.json").write_text(json.dumps(grid))
                hist.append(dict(epoch=e,**grid[9]))
            (run/"history.json").write_text(json.dumps(hist))
            (run/"selection.json").write_text(json.dumps(dict(**hist[0],history=hist)))
            self.assertEqual(selection(run)["epoch"],1)
            (run/"selection.json").write_text(json.dumps(dict(**hist[2],history=hist)))
            with self.assertRaises(ValueError):
                selection(run)
