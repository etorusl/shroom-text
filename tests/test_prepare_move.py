"""Check which factual links change without using the generator to reconstruct labels."""
from collections import Counter
import copy
import unittest

from scripts import prepare_move as design


class MoveInputs(unittest.TestCase):
    def test_invariants(self):
        cases = design.build()
        rows = design.inputs(cases)
        self.assertEqual(len(rows),200)
        self.assertEqual(len({r['context'] for r in rows}),200)
        self.assertEqual(sum(r["evidence_first"] for r in cases),25)
        self.assertEqual(design.inputs(cases),rows)
        mapping = {r["id"]:r for r in rows}
        self.assertEqual(len(mapping),200)
        for c in cases:
            ref = c["routing"]
            codes,values = zip(*c["links"])
            for i,claim in enumerate(c["claims"]):
                self.assertIn(values[2*i],claim)
                self.assertIn(c["subjects"][2*i],claim)
            for v,ctx in enumerate(c["contexts"]):
                row = mapping[f"{c['id']}:{v}"]
                self.assertEqual(set(row),{"id","response","prompt","context"})
                self.assertEqual(row["prompt"],c["prompt"])
                self.assertEqual(row["response"]," ".join(c["claims"]))
                self.assertEqual(row["context"],ctx)
                passages = ctx.split("\n\n")
                self.assertEqual(len(passages),2)
                self.assertEqual(passages[int(not c["evidence_first"])],c["evidence"])
                changed = passages[int(c["evidence_first"])]
                self.assertEqual(Counter(ref),Counter(changed))
                for i,code in enumerate(codes):
                    j = (1,0,3,2)[i] if (v in (1,3) if i<2 else v in (2,3)) else i
                    self.assertEqual(changed.index(codes[j]),ref.index(code))
                    self.assertNotIn(code,row["response"])
                    self.assertNotIn(values[i],changed)

    def test_changed_untouched_record_rejected(self):
        cases = copy.deepcopy(design.build())
        cases[0]["contexts"][1]=cases[0]["contexts"][2]
        with self.assertRaises(ValueError):
            design.validate(cases)


if __name__=="__main__":
    unittest.main()
