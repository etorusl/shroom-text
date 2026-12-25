"""Offline checks for Gate, mention hits, sentence projection and paired accuracy."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from scripts.report_rag_transfer import report, save


def span(a,b,kind="unsupported"):
    return dict(start=a, end=b, label=kind)


def row(uid, correct, units=True, group="g"):
    return dict(id=uid, prompt="Q", context="Doc", response="abc.  def.",
                labels=[] if correct else [span(6,10,None if units else "contradiction")],
                meta=dict(group=group, generator=uid, source="test", position=None if units else -1,
                          gold=int(not correct), units=[[0,4],[6,10]] if units else []))


def pred(uid, g, labels, n=4096):
    return dict(id=uid,g=g,labels=labels,context_tokens=n,tokens=n+20)


class TransferReportTest(unittest.TestCase):
    def test_sentences_and_independent_gate(self):
        rows = [row("low",True),row("high",False),row("high2",False,group="g2")]
        preds = [pred("high2",.8,[],8192),pred("high",.5,[span(1,8)]),pred("low",.2,[],4095)]
        r = report(rows,preds)
        all_rows = r["overall"]
        self.assertEqual(all_rows["gate"]["f1"],1.)
        self.assertEqual(all_rows["gate"]["false_positive_rate"],0.)
        self.assertEqual(all_rows["response"]["recall"],.5)
        loc = all_rows["localization"]
        self.assertEqual((loc["predicted"],loc["gold"],loc["hit_predicted"]),(2,2,1))
        self.assertEqual(loc["f1"],.5)
        self.assertEqual(loc["partial_answers"],2)
        self.assertEqual(all_rows["char"]["highlighted_fraction"],7/30)
        self.assertIsNone(all_rows["type_on_hits"])
        self.assertEqual(r["bootstrap"]["n_clusters"],2)
        self.assertEqual(r["pairs"]["n"],1)
        self.assertEqual(r["pairs"]["both_correct"],1)
        self.assertEqual(r["pairs"]["ranking_accuracy"],1.)
        self.assertNotIn("by_position",r)
        self.assertEqual(list(r["by_context_tokens"]),["<4096","4096-8191","8192-16383"])
        self.assertEqual(r["by_answer_shape"]["partial"]["n"],2)
        self.assertIsNone(r["by_generator"]["high"]["gate"]["auroc"])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            save(path,r)
            self.assertEqual(json.loads((path/"metrics.json").read_text()),r)
            with (path/"summary.csv").open(encoding="utf-8-sig") as file:
                record = next(csv.DictReader(file))
                self.assertEqual(record["localization_mode"],"sentence")
                self.assertEqual(float(record["response_recall"]),.5)

    def test_wrong_sentence_tie_and_whitespace(self):
        rows = [row("bad",False),row("clean",True)]
        r = report(rows,[pred("bad",.5,[span(1,6)]),pred("clean",.5,[span(4,6)])])
        self.assertEqual(r["pairs"]["ties"],1)
        self.assertEqual(r["pairs"]["ranking_accuracy"],.5)
        self.assertEqual(r["pairs"]["both_correct"],0)
        self.assertEqual(r["overall"]["gate"]["false_positive_rate"],1.)
        self.assertEqual(r["overall"]["response"]["tp"],1)
        self.assertEqual(r["overall"]["localization"]["predicted"],1)
        self.assertEqual(r["overall"]["localization"]["hit_gold"],0)
        rows[0]["context"]="another document"
        self.assertEqual(report(rows,[pred("bad",.9,[]),pred("clean",.2,[])])["pairs"]["n"],0)

    def test_span_hits_and_type_conditioning(self):
        rows = [row("a",False,False),row("b",False,False),row("c",True,False)]
        rows[0]["labels"].append(span(1,3))
        rows[0]["labels"].append(span(1,3))  # repeated gold coordinates
        preds = [pred("a",.8,[span(1,8),span(7,10,"contradiction")]),
                 pred("b",.4,[]),pred("c",.7,[span(0,2)])]
        r = report(rows,preds)
        all_rows = r["overall"]
        self.assertEqual(r["by_position"]["-1"]["n"],3)
        self.assertEqual(all_rows["localization"]["mode"],"span")
        self.assertEqual(all_rows["localization"]["precision"],2/3)
        self.assertEqual(all_rows["localization"]["recall"],2/3)
        self.assertEqual(all_rows["char"]["predicted"],11)
        self.assertEqual(all_rows["char"]["hit_predicted"],6)
        self.assertAlmostEqual(all_rows["char"]["f1"],12/21)
        types = all_rows["type_on_hits"]
        self.assertEqual(types["accuracy"],1.)
        self.assertEqual(types["end_to_end_recall"]["contradiction"],.5)
        preds[0]["labels"][1]["label"] = "unsupported"
        altered = report(rows,preds)["overall"]["type_on_hits"]
        self.assertEqual(altered["accuracy"],.5)
        self.assertEqual(altered["confusion"]["contradiction"]["unsupported"],1)

    def test_inputs(self):
        row1 = row("a",False)
        p = pred("a",.5,[span(0,2)])
        for records,outputs in (
            ([],[]),([row1],[p,p]),([row1,row1],[p]),([row1],[]),
            ([row1],[dict(p,g=float("nan"))]),([row1],[dict(p,truncated=True)]),
            ([row1],[dict(p,labels=[span(1,12)])]),
            ([dict(row1,labels=[])],[p]),
        ):
            with self.assertRaises(ValueError):
                report(records,outputs)
