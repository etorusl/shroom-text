"""Small deterministic tests for dev-only top-k pooling and precision controls."""
import copy
import json
import unittest

import numpy as np
import torch

from scripts import learn_topk as pool
from shroom.scoring import topk_confidence


def sample():
    rows = []
    # The 5% mean ranks the narrow errors below all flat negatives. A threshold
    # adjustment cannot fix that ordering while maintaining precision 1.
    for i in range(12):
        for j,(p,truth) in enumerate([([.95]+[0.]*99,1),([.3]*100,0),([.9]*100,1)]):
            rows.append(dict(id=f"{i}-{j}",group=str(i),dataset=f"set{i%2}",gold=bool(truth),
                             g=.5,has_bio=True,features=pool.features(p),topk=topk_confidence(p)))
    return rows


class LearnedPoolTest(unittest.TestCase):
    def test_features_match_existing_decoder(self):
        for n in (1,2,3,19,70,200,401):
            p = np.linspace(.001,.99,n,dtype=np.float32)
            x = pool.features(p)
            self.assertEqual(len(x),8)
            self.assertEqual(x[6],topk_confidence(p))
            self.assertEqual(x[0],float(p[-1]))
            self.assertGreaterEqual(x[1],x[4])
            self.assertGreaterEqual(x[5],x[7])
            self.assertEqual(x,pool.features(p[::-1]))
        for bad in ([],[-.1],[float("nan")],[1.01],[[.5]]):
            with self.assertRaises(ValueError):
                pool.features(bad)

    def test_smoke_reproducibility_and_json(self):
        rows = sample()
        with torch.inference_mode():
            state = pool.fit(rows,smoke=True)
        self.assertEqual(state,pool.fit(reversed(rows),smoke=True))
        self.assertEqual(state,json.loads(json.dumps(state,allow_nan=False)))
        self.assertEqual(state["updates"],8)
        self.assertGreater(state["fit"]["first_grad_norm"],0)
        self.assertFalse(state["fit"]["flat_fit"])
        self.assertAlmostEqual(sum(state["weights"]),1.)
        self.assertGreater(min(state["weights"]),0.)

    def test_no_group_leakage_or_detector_dependent_split(self):
        rows = sample()
        train,cal = pool.split(rows)
        self.assertFalse({x["group"] for x in train} & {x["group"] for x in cal})
        self.assertEqual(len(rows),len(train)+len(cal))
        self.assertEqual(len(cal),len(train))
        state = pool.fit(rows,smoke=True)
        for r in cal:
            r.update(g=0.,features=[0.]*8,topk=0.,has_bio=False)
        after = pool.fit(rows,smoke=True)
        self.assertEqual(state["weights"],after["weights"])
        self.assertEqual(state["fit"],after["fit"])
        self.assertEqual(after["threshold"],.5)
        self.assertEqual(after["calibration"]["learned"]["fallback"],
                         "undefined_baseline_precision")

    def test_learned_ordering_beats_pure_recalibration(self):
        rows = sample()
        state = pool.fit(rows)
        cal = state["calibration"]
        self.assertLess(state["fit"]["loss_end"],state["fit"]["loss_start"])
        self.assertEqual(state["updates"],250)
        self.assertEqual(cal["control"]["recall"],.5)
        self.assertTrue(cal["learned"]["feasible"])
        self.assertEqual(cal["learned"]["recall"],1.)
        self.assertEqual(cal["learned"]["precision"],cal["baseline"]["precision"])
        self.assertGreater(cal["changed_vs_control"],0)
        for r in rows:
            self.assertEqual(pool.score(state,r)>=state["threshold"],r["gold"])

    def test_use_complete_score_ties_and_reject_bad_inputs(self):
        choice = pool._choose([(.8,True),(.8,False),(.7,True)],2,dict(tp=1,fp=0))
        self.assertFalse(choice["feasible"])
        self.assertEqual(choice["fallback"],"precision_target_infeasible")
        self.assertEqual(choice["fixed"]["tp"],2)
        for replacement in (dict(topk=.9),dict(split="test"),dict(id="0-1")):
            rows = copy.deepcopy(sample())
            rows[0].update(replacement)
            with self.assertRaises(ValueError):
                pool.fit(rows,smoke=True)
        with self.assertRaises(ValueError):
            pool.fit(sample()[:3],smoke=True)

    def test_frozen_gate_and_empty_bio(self):
        rows = sample()
        _,cal = pool.split(rows)
        cal[0]["g"] = .499
        cal[2]["has_bio"] = False
        state = pool.fit(rows,smoke=True)
        info = state["calibration"]
        self.assertEqual(info["eligible"],len(cal)-2)
        self.assertEqual(info["learned"]["fn"],2)
        self.assertEqual(info["baseline"]["tp"],len(cal)//3-1)


if __name__=="__main__":
    unittest.main()
