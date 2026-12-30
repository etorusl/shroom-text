"""Contract checks for the nine frozen detector scoring methods."""
import json
import unittest

import numpy as np
import torch

from scripts.calibration_methods import METHODS, fit, predict


class CalibrationMethods(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.x = rng.random((96, 9))
        self.x[:, 7:] *= 10
        self.x[:2, :7] = [[0.] * 7, [1.] * 7]
        self.y = (self.x[:, 0] + self.x[:, 1] + .1 * rng.normal(size=len(self.x)) > 1).astype(int)

    def test_all_methods_smoke_reload_and_prediction_parity(self):
        self.assertEqual(METHODS, ("baseline", "grid", "platt", "isotonic", "beta",
                                   "joint_bce", "joint_brier", "mlp_bce", "mlp_brier"))
        x, y = self.x.copy(), self.y.copy()
        for method in METHODS:
            with self.subTest(method=method):
                with torch.inference_mode():
                    state = fit(method, x, y, smoke=True)
                reloaded = json.loads(json.dumps(state, allow_nan=False))
                self.assertEqual(reloaded, state)
                pred = predict(reloaded, x)
                self.assertEqual(pred.shape, (len(x),))
                self.assertTrue(((0 <= pred) & (pred <= 1)).all())
                np.testing.assert_array_equal(pred, predict(state, x))
                # Using the training statistics must keep each prediction independent
                # of the other points in the inference batch.
                np.testing.assert_allclose(predict(reloaded, x[:2]), pred[:2], atol=1e-12)
                if method in ("baseline", "grid"):
                    np.testing.assert_array_equal(pred, np.minimum(x[:, 0], x[:, 1]))
                elif method != "isotonic":
                    self.assertLess(state["objective_end"], state["objective_start"])
                    self.assertLessEqual(state["iterations"], 5)
        np.testing.assert_array_equal(x, self.x)
        np.testing.assert_array_equal(y, self.y)

    def test_gate_calibrators_monotone_and_gate_only(self):
        z = self.x.copy()
        z[:, 0] = np.linspace(0, 1, len(z))
        for method in ("platt", "beta", "isotonic"):
            with self.subTest(method=method):
                state = fit(method, self.x, self.y)
                pred = predict(state, z)
                self.assertTrue((np.diff(pred) >= -1e-12).all())
                self.assertGreater(pred[-1], pred[0])
                flipped = z.copy()
                flipped[:, 1:] = z[::-1, 1:]
                np.testing.assert_array_equal(pred, predict(state, flipped))

    def test_isotonic_ties_weighting_interpolation_and_extrapolation(self):
        # The three labels at 0.3 have average 2/3. Pool them with the
        # singleton at 0.5 to get 2/4, preserving the flat region between.
        x = self.x[:6].copy()
        x[:, 0] = [.5, .3, .1, .3, .9, .3]
        state = fit("isotonic", x, [0, 1, 0, 1, 1, 0])
        x[:, 0] = [0, .2, .3, .4, .7, 1.]
        np.testing.assert_allclose(predict(state, x), [0, .25, .5, .5, .75, 1.])

    def test_paired_fits_and_constant_features(self):
        rng = torch.random.get_rng_state()
        x = self.x.copy()
        x[:, -1] = 4.
        for family in ("joint", "mlp"):
            scores = []
            for objective in ("bce", "brier"):
                name = family + "_" + objective
                state = fit(name, x, self.y, seed=111)
                self.assertEqual(state["loss"], objective)
                self.assertLess(state["objective_end"], state["objective_start"])
                p = predict(state, x)
                np.testing.assert_allclose(p, predict(fit(name, x, self.y, seed=111), x))
                self.assertLess(np.mean((self.y - p)**2), .1)
                scores.append(p)
                if family == "joint":
                    altered = x.copy()
                    altered[:, 2:] = 0
                    np.testing.assert_array_equal(predict(state, altered), p)
            self.assertFalse(np.allclose(*scores))
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))

    def test_all_ties(self):
        for method in METHODS:
            x = np.zeros_like(self.x)
            state = fit(method, x, self.y)
            p = predict(state, x)
            self.assertTrue(np.isfinite(p).all())
            self.assertAlmostEqual(np.ptp(p), 0.)
            if method == "isotonic":
                self.assertAlmostEqual(p[0], self.y.mean())

    def test_validation(self):
        for invalid in (self.x[:, :-1], self.x[0], np.full_like(self.x, np.nan),
                        np.full_like(self.x, -1), np.full_like(self.x, 2)):
            with self.assertRaises(ValueError):
                fit("platt", invalid, self.y)
        for labels in (self.y[:-1], np.ones_like(self.y), self.y * .5, self.y[:, None]):
            with self.assertRaises(ValueError):
                fit("joint_brier", self.x, labels)
        with self.assertRaises(ValueError):
            fit("unknown", self.x, self.y)


if __name__ == "__main__":
    unittest.main()
