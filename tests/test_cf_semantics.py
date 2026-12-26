"""Integrity of lexical controls, case inputs and real published predictions."""
from collections import Counter
import csv
import json
from pathlib import Path
import unittest

import numpy as np

from scripts import cf_links, cf_roles
from scripts import prepare_cf_semantics as design
from scripts import report_cf_semantics as stats
from scripts import report_cf_lexical as lexical

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/analysis/rag-datasets/cf-semantic"
DOCS = ROOT / "docs/rag-mix"


class ControlledInputs(unittest.TestCase):
    def test_synthetic_and_blind_inputs(self):
        cases = cf_roles.build(ROOT) + cf_links.build(ROOT)
        stats.validate_design(cases, full=False)
        self.assertEqual(len(cases),50)
        rows = design.inputs(cases)
        self.assertEqual(rows,design.inputs(cases))
        self.assertEqual(len({r["id"] for r in rows}),600)
        for r in rows:
            self.assertEqual(set(r),{"id","response","prompt","context"})
        index = {x["id"]:x for x in rows}
        for c in cases:
            ctx = c["contexts"]
            self.assertTrue(all(Counter(t)==Counter(ctx[0]) for t in ctx))
            for v,a in stats.CELLS:
                row = index[stats.uid(c,v,a)]
                self.assertEqual(row["response"], c["answers"][a])
                self.assertEqual(row["prompt"], c["paraphrase" if v>=4 else "prompt"])
                self.assertEqual(row["context"],ctx[v%4])
            if c["family"]=="links":
                fixed = [blocks[0] for blocks in zip(*(t.split("\n\n") for t in ctx))
                         if len(set(blocks))==1]
                self.assertEqual(len(fixed),1)
                self.assertTrue(all(a.casefold() in fixed[0].casefold() for a in c["answers"]))
        cases[0]["contexts"][1]+=" artifact"
        with self.assertRaises(ValueError):
            stats.validate_design(cases, full=False)

    def test_lexical_controls_and_auc(self):
        left = lexical.risks("Kim met Jim in the park.", "Who arrived?", "Kim met Jim")
        right = lexical.risks("Jim met Kim in the park.", "Who arrived?", "Kim met Jim")
        self.assertEqual(left["bag"],right["bag"])
        self.assertLess(left["phrase"],right["phrase"])
        self.assertLess(left["a2"],right["a2"])
        self.assertLess(left["a3"],right["a3"])
        self.assertEqual(lexical.features("Ada","2"),Counter())
        x=np.array([[.4,.9,.8,.2],[.4,.6,.4,.7]])
        self.assertEqual(lexical.rank_counts(x),
                         dict(wins=2,ties=1,losses=1,both=1,score=.625))
        good,bad = x[:,[0,3]].ravel(),x[:,[1,2]].ravel()
        ref = np.mean([float(a>b)+.5*float(a==b) for a in bad for b in good])
        self.assertEqual(lexical.auc_matrix(x).mean(),ref)
        self.assertEqual(lexical.auc_matrix(np.ones((2,4))).mean(),.5)

    def test_source_freeze_when_available(self):
        if not (ROOT/".scratch/transfer_data/trivia.jsonl").exists():
            self.skipTest("Original TRIVIA+ corpus not installed")
        import hashlib
        frozen = design.build(ROOT)
        raw = (json.dumps(frozen,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), stats.read(OUT/"run.json")["spec"]["cases_sha256"])
        with (OUT/"cases.csv").open(newline="",encoding="utf-8") as f:
            data = {(r["id"],r["model"]):r for r in csv.DictReader(f)}
        expected = stats.read(OUT/"lexical.json")
        for key in ("csv_sha256","plan_sha256"):
            expected.pop(key)
        new = lexical.evaluate([c for c in frozen if c["family"]!="demo"], data)
        self.assertEqual(lexical.markdown(new),lexical.markdown(expected))


class PublishedResults(unittest.TestCase):
    def test_crosscheck_predictions(self):
        run=stats.read(OUT/"run.json")
        result=stats.read(OUT/"metrics.json")
        self.assertEqual(run["status"],"complete")
        self.assertEqual(run["spec"]["cases_sha256"],result["plan_sha256"])
        with (OUT/"cases.csv").open(newline="",encoding="utf-8") as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),202)
        for m,source in (("base","baseline"),("mixed","mixed-test")):
            orig = stats.read(OUT.parent/source/"run.json")
            self.assertEqual(run["spec"][m],orig["spec"]["checkpoint"])
            self.assertEqual(run["control"][m],dict(n=2,max_delta=0.,spans_match=True))
            self.assertEqual(run["smoke"][m]["longest"],run["completed"][m]["longest"])
            self.assertEqual(run["completed"][m],stats.read(OUT/m/"complete.json"))
            path=OUT/m/"predictions.jsonl"
            self.assertEqual(stats.sha(path),result["predictions_sha256"][m])
            self.assertEqual(stats.sha(path),run["completed"][m]["sha256"])
            pred = {r["id"]:r for r in map(json.loads,path.read_text().splitlines())}
            self.assertEqual(len(pred),1212)
            pair_count, strict_count = 0,0
            for row in rows:
                if row["model"]!=m:
                    continue
                lengths = set()
                flags = []
                for v,a in stats.CELLS:
                    x=pred[f"{row['id']}:{v}:{a}"]
                    self.assertFalse(x["truncated"])
                    lengths.add(x["context_tokens"])
                    self.assertEqual(x["g"],float(row[f"g_{v}{a}"]))
                    self.assertEqual(x["topk"],float(row[f"topk_{v}{a}"]))
                    flags.append(bool(x["labels"]))
                    self.assertEqual(flags[-1],int(row[f"flag_{v}{a}"]))
                self.assertEqual(len(lengths),1)
                if row["id"]!=stats.DEMO:
                    pair_count += int(not flags[0] and flags[2])+int(flags[1] and not flags[3])
                    strict_count += int(flags[:8]==[False,True,True,False]*2)
            summary=result["slices"]["all"]["final"][m]
            self.assertEqual(summary["pairs"]["count"],pair_count)
            self.assertEqual(summary["strict_neutral"]["count"],strict_count)

    def test_published_tables(self):
        main=stats.read(OUT/"metrics.json")
        lex=stats.read(OUT/"lexical.json")
        self.assertEqual(main["plan_sha256"],lex["plan_sha256"])
        self.assertEqual(lex["csv_sha256"],stats.sha(OUT/"cases.csv"))
        self.assertEqual(stats.markdown(main),(DOCS/"SEMANTICS_TABLES.md").read_text())
        self.assertEqual(lexical.markdown(lex),(DOCS/"SEMANTICS_LEXICAL.md").read_text())
        for name,s in lex["slices"].items():
            self.assertEqual(s["n"],main["slices"][name]["n"])
            self.assertEqual(s["ranks"]["bag"]["ties"],2*s["n"])
            for m in stats.MODELS:
                self.assertEqual(s["ranks"][m]["wins"],main["slices"][name]["scores"][m]["higher"]["count"])
            for rule in s["ranks"].values():
                self.assertEqual(rule["wins"]+rule["ties"]+rule["losses"],2*s["n"])
                self.assertAlmostEqual(rule["score"],(rule["wins"]+.5*rule["ties"])/(2*s["n"]))


if __name__=="__main__":
    unittest.main()
