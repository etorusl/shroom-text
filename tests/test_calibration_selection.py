"""Cross-fitting, exact threshold selection and interaction with empty BIO spans."""
import json
import unittest

import numpy as np

from scripts import calibration_selection as cs
from scripts.calibration_methods import METHODS, predict


class Selection(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.x = rng.random((96, 9))
        self.y = (self.x[:, 0] + self.x[:, 1]) >= 1
        self.eligible = rng.random(len(self.x)) < .8
        self.groups = np.arange(len(self.x)) // 3
        self.sources = self.groups % 3

    def test_end_to_end_and_grouped_refit(self):
        folds = set()
        for method in METHODS:
            state, policy, summary = cs.select(method, self.x, self.y, self.eligible,
                                                self.groups, self.sources, smoke=True)
            json.dumps([state, policy, summary], allow_nan=False)
            self.assertEqual(state["n_fit"], len(self.y))
            self.assertEqual(len(summary["folds"]), 3)
            self.assertEqual(sum(f["n"] for f in summary["folds"]), len(self.y))
            self.assertEqual(sum(f["groups"] for f in summary["folds"]), len(set(self.groups)))
            folds.add(summary["folds_sha256"])
            r = summary["response"]
            self.assertEqual(r["tp"] + r["fn"], self.y.sum())
            self.assertEqual(sum(r[k] for k in ("tp", "fp", "fn", "tn")), len(self.y))
            self.assertEqual(policy["feasible"], r["precision"] >= .7)
            self.assertEqual(summary["calibration"]["n"], len(self.y))
            scores = predict(state, self.x)
            self.assertEqual(cs.decide(policy, self.x, scores).dtype, bool)
            if method == "baseline":
                self.assertEqual((policy["g_thr"], policy["tau"]), (.5, .5))
                expected = (self.x[:, :2] >= .5).all(axis=1) & self.eligible
                self.assertEqual(r, cs._response(self.y, expected))
        self.assertEqual(len(folds), 1)

    def test_adjacent_sources_and_permutation(self):
        groups = self.groups.astype(str)
        sources = self.sources.astype(str)
        sources[0] = "other"
        fold = cs._folds(groups, sources, self.y, 5)
        for group in set(groups):
            self.assertEqual(len(set(fold[groups == group])), 1)
        ix = np.random.default_rng(8).permutation(len(groups))
        np.testing.assert_array_equal(cs._folds(groups[ix], sources[ix], self.y[ix], 5), fold[ix])
        self.assertEqual(set(fold), set(range(5)))

    def test_grid_matches_exhaustive_search_with_ties(self):
        x = self.x.round(2)
        x[:2, :2] = [[0, 0], [1, 1]]
        policy = cs._policy("grid", x, None, self.y, self.eligible)
        best = None
        for i in range(101):
            for j in range(101):
                flags = (x[:, 0] >= i/100) & (x[:, 1] >= j/100) & self.eligible
                tp = int((self.y & flags).sum())
                fp = int(flags.sum()) - tp
                if tp and tp*10 >= (tp+fp)*7:
                    key = (tp, -fp, -(i-50)**2 - (j-50)**2, -i, -j)
                    if best is None or key > best:
                        best = key
        self.assertEqual(policy, dict(g_thr=-best[-2]/100, tau=-best[-1]/100))

    def test_scalar_ties_and_eligibility(self):
        scores = np.array([.8, .8, .7, .5, .3, .3])
        y = np.array([1, 1, 1, 0, 0, 1], dtype=bool)
        eligible = np.array([1, 1, 1, 0, 1, 1], dtype=bool)
        policy = cs._policy("beta", self.x[:6], scores, y, eligible)
        self.assertEqual(policy["threshold"], .3)
        eligible[-1] = False
        policy = cs._policy("beta", self.x[:6], scores, y, eligible)
        self.assertEqual(policy["threshold"], .5)
        flags = cs.decide(policy, self.x[:6], scores)
        self.assertTrue(flags[3])
        report = cs._response(y, flags & eligible)
        self.assertEqual((report["tp"], report["fp"], report["recall"]), (3, 0, .75))

    def test_no_feasible_operating_point(self):
        self.x[:, :2] = .7
        self.y[::2], self.y[1::2] = True, False
        for method in ("grid", "isotonic"):
            _, policy, summary = cs.select(method, self.x, self.y, np.ones_like(self.y),
                                            self.groups, self.sources)
            self.assertFalse(policy["feasible"])
            self.assertGreater(summary["response"]["tp"], 0)
            _, policy, summary = cs.select(method, self.x, self.y, np.zeros_like(self.y),
                                            self.groups, self.sources)
            self.assertFalse(policy["feasible"])
            self.assertEqual(summary["response"]["fn"], self.y.sum())
        scores = np.array([.8, .8, .6, .6, .2, .2])
        y = np.array([1, 0, 1, 0, 0, 0], dtype=bool)
        chosen = cs._policy("platt", self.x[:6], scores, y, np.ones_like(y))
        self.assertEqual(chosen, {"threshold": .6})

    def test_invalid_folds(self):
        for groups in (self.groups[:-1], np.zeros_like(self.groups)):
            with self.assertRaises(ValueError):
                cs.select("baseline", self.x, self.y, self.eligible, groups, self.sources)
        with self.assertRaises(ValueError):
            cs.select("grid", self.x, self.groups == 0, self.eligible, self.groups, self.sources)


if __name__ == "__main__":
    unittest.main()
