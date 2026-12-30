"""Parity of decoder metrics with prior transfer and relocation reports."""
import json
from pathlib import Path
import unittest

from scripts.decoder_metrics import aggregate, relocation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/analysis/rag-datasets"


def span(a,b):
    return {"start":a,"end":b}


def sample(story="a:b"):
    ref, pred = [], []
    for v in range(4):
        gold = [span(0,3)] * bool(v & 1) + [span(9,11)] * bool(v & 2)
        key = f"{story}:{v}"
        ref.append(dict(id=key, response="a ъ  bc  😅!",labels=gold,
                        meta=dict(gold=int(bool(gold)), units=[[0,3],[5,7],[9,11]])))
        pred.append(dict(id=key, labels=list(gold)))
    return ref,pred


class DecoderMetrics(unittest.TestCase):
    def test_micro_union_and_projection(self):
        rows,preds = sample()
        preds[0]["labels"] = [span(3,5)]
        preds[1]["labels"] = [span(0,2),span(0,1)]
        preds[2]["labels"] = [span(5,6)]
        preds[3]["labels"] = [span(2,11)]
        info = aggregate(rows,preds[::-1])
        self.assertEqual(info["n"],4)
        self.assertEqual(info["response"]["fp"],1)
        self.assertEqual(info["response"]["tp"],3)
        local = info["localization"]
        self.assertEqual((local["tp"],local["fp"],local["fn"]),(3,2,1))
        self.assertEqual(local["answer_hits"],2)
        self.assertEqual(local["partial_answers"],3)
        chars = info["char"]
        self.assertEqual((chars["tp"],chars["predicted"],chars["gold"]),(5,14,10))
        self.assertAlmostEqual(chars["f1"],10/24)
        json.dumps(info,allow_nan=False)

    def test_relocation(self):
        rows,preds = sample()
        x,y = sample("c")
        y[1]["labels"].append(span(5,6))
        info = relocation(rows+x,y+preds)
        self.assertEqual(info,dict(n=2, move=1, hit_both=2, target_move=2,
                                   clean=2,dual=2,all_four=1,exact=3,hit=4,empty=0,extra=1))
        preds[1]["labels"] = [span(0,11)]
        self.assertEqual(relocation(rows,preds)["target_move"],0)
        preds[2]["labels"] = []
        self.assertEqual(relocation(rows,preds)["hit_both"],0)

    def test_reject_invalid_measurements(self):
        rows,preds = sample()
        for bad in (dict(labels=[span(3,2)]),dict(labels=[span(0,13)]),dict(truncated=True),
                    dict(g=float("nan")),dict(topk=2),dict(id="missing")):
            with self.assertRaises(ValueError):
                aggregate(rows,[preds[0]|bad,*preds[1:]])
        for units in ([],[[0,3]],[[0,3],[5,11],[9,11]],[[0,3],[9,11]]):
            with self.assertRaises(ValueError):
                aggregate([rows[0]|dict(meta=dict(units=units,gold=0))],preds[:1])
        with self.assertRaises(ValueError):
            aggregate(rows,preds+preds[:1])
        with self.assertRaises(ValueError):
            relocation(rows[:-1],preds[:-1])
        with self.assertRaises(ValueError):
            relocation([rows[0]|dict(response="b ъ  bc  😅!"),*rows[1:]],preds)
        with self.assertRaises(ValueError):
            relocation([*rows[:3],rows[3]|dict(labels=rows[1]["labels"])],preds)

    def test_frozen_transfer_if_installed(self):
        root=ROOT/".scratch"
        for dataset in ("cuad","trivia","techqa"):
            src=root/"transfer_data"/(dataset+".jsonl")
            if not src.exists():
                self.skipTest("Test corpus not installed")
            refs=list(map(json.loads,src.read_text().splitlines()))
            for model,directory in (("base","baseline"),("mixed","mixed-test")):
                path=root/"rag-mix-eval"/model/dataset/"predictions.jsonl"
                if not path.exists():
                    self.skipTest("Transfer predictions not installed")
                preds=list(map(json.loads,path.read_text().splitlines()))
                actual=aggregate(refs,preds)
                expected=json.loads((OUT/directory/(dataset+".json")).read_text())["overall"]
                self.assertEqual(actual["n"],expected["n"])
                for key in ("response","localization","char"):
                    for name,v in expected[key].items():
                        self.assertEqual(actual[key][name],v,(dataset,model,key,name))

    def test_replay_move(self):
        self.replay("move",OUT/"move/cases.json")

    def test_replay_natural_if_installed(self):
        self.replay("natural",ROOT/".scratch/natural/cases.json")

    def replay(self,dataset,path):
        if not path.exists():
            self.skipTest("Case file not installed")
        refs=[]
        for c in json.loads(path.read_text()):
            if dataset=="move":
                text=" ".join(c["claims"])
                n=len(c["claims"][0])
                units,targets=[[0,n],[n+1,len(text)]],[0,1]
            else:
                text,units,targets=c["response"],c["units"],c["target"]
            for v in range(4):
                gold=[span(*units[t]) for i,t in enumerate(targets) if v & (1<<i)]
                refs.append(dict(id=f"{c['id']}:{v}",response=text,labels=gold,
                                 meta=dict(units=units,gold=int(bool(gold)))))
        root=OUT/dataset
        expected=json.loads((root/"metrics.json").read_text())["slices"]["all"]
        for model in ("base","mixed"):
            preds=list(map(json.loads,(root/model/"predictions.jsonl").read_text().splitlines()))
            info=relocation(refs,preds)
            self.assertEqual(info.pop("n"),expected["n"])
            for name,count in info.items():
                if name in expected[model]:
                    self.assertEqual(count,expected[model][name]["count"],(model,name))


if __name__=="__main__":
    unittest.main()
