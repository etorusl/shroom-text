"""Ensure that new labels come from document changes alone."""
from collections import Counter
import json
import unittest

from scripts import prepare_natural as design


class NaturalDesign(unittest.TestCase):
    def test_controlled_edits(self):
        text="Ann paid 50. Ed paid 70. Kim paid 90."
        edits=[[("50","65")],[("70","75")]]
        self.assertEqual(design.versions(text,edits),
            [text,text.replace("50","65"),text.replace("70","75"),"Ann paid 65. Ed paid 75. Kim paid 90."])
        with self.assertRaises(ValueError):
            design.versions(text,[edits[0],edits[0]])
        with self.assertRaises(ValueError):
            design.edit(text,[("paid","gave")])

    def test_sentence_alignment(self):
        x="   A speaks.\n C answers.   "
        units=design.units_from_starts(x,[0,13])
        self.assertEqual(units,[[3,12],[14,24]])
        self.assertEqual(design.locate(x,units,"answers"),1)
        with self.assertRaises(ValueError):
            design.locate(x,units,"speaks.\n C")

    def test_exact_replay_on_inputs(self):
        if any(not (design.ROOT/p).exists() for p,_ in design.FILES.values()):
            self.skipTest("Original test corpora not installed")
        design_rows=design.build()
        self.assertEqual(Counter(c["dataset"] for c in design_rows),
                         dict(ragtruth=6,ragognize=9,techqa=7,cuad=8))
        self.assertEqual(sum(all(c["same_words"]) for c in design_rows),6)
        frozen=design.inputs(design_rows)
        self.assertEqual(frozen,design.inputs(design_rows))
        index={r["id"]:r for r in frozen}
        self.assertEqual(len(index),120)
        for group,(path,_) in design.FILES.items():
            raw=list(map(json.loads,(design.ROOT/path).read_text().splitlines()))
            for c in design_rows:
                if c["dataset"]!=group:
                    continue
                ref=raw[c["row"]]
                self.assertFalse(ref["labels"])
                s1,s2=c["target"]
                self.assertTrue(s1<s2<len(c["units"]))
                for i in range(4):
                    x=index[f"{c['id']}:{i}"]
                    self.assertEqual(set(x),{"id","response","prompt","context"})
                    for k in ("response","prompt"):
                        self.assertEqual(x[k],ref[k])
                    doc=ref["context"]
                    for j in (0,1):
                        if i & (1<<j):
                            for old,new in c["changes"][j]:
                                doc=doc.replace(old,new,1)
                    self.assertEqual(doc,x["context"])
                    self.assertNotIn("__pending_apar__",doc)


if __name__=="__main__":
    unittest.main()
