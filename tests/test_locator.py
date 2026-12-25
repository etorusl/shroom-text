import math
import unittest

import torch

from shroom.locator import Locator, _alignment, _targets, loss


def zero_logits(length):
    return {
        "p": torch.zeros(length),
        "q": torch.zeros(length),
        "g": torch.zeros(()),
        "bio": torch.zeros(length, 3),
        "valid": torch.ones(length, dtype=torch.bool),
    }


class LocatorTests(unittest.TestCase):
    def test_real_answer_shapes_and_gradient_to_backbone(self):
        # Published train-en-10120: one token covers " two", gold covers "two".
        offsets = [(0, 5), (5, 9), (9, 13), (13, 20), (20, 28),
                   (28, 31), (31, 35), (35, 46), (46, 47)]
        labels = [{"start": 10, "end": 13, "label": "miscounting", "prob": 1.0}]
        network = Locator(hidden_size=12, n_layers=4, dim=16)
        states = torch.randn(9, 4, 12, requires_grad=True)
        out = network(states, offsets, 47)
        self.assertEqual({k: tuple(v.shape) for k, v in out.items()}, {
            "p": (47,), "q": (47,), "g": (), "bio": (47, 3),
            "types": (47, 5), "valid": (47,),
        })
        self.assertEqual(_targets(labels, out["valid"])[1][9:14].tolist(), [0, 1, 2, 2, 0])
        objective, terms = loss(out, labels)
        self.assertFalse(any(value.requires_grad for value in terms.values()))
        objective.backward()
        self.assertTrue((states.grad.abs().sum(dim=(0, 2)) > 0).all())
        self.assertFalse(network.types.weight.requires_grad)
        for name, parameter in network.named_parameters():
            if parameter.requires_grad:
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)

    def test_uncovered_positions_and_repeated_unicode_offsets(self):
        offsets = [(0, 0), (1, 2), (1, 2), (3, 73)]
        index, valid = _alignment(offsets, 74)
        self.assertEqual(index[0, :5].tolist(), [-1, 2, -1, 3, 3])
        self.assertEqual(index[1, :5].tolist(), [0, 0, 0, 0, 1])
        self.assertFalse(valid[-1])
        # A long token exercises saturation of the in-token embedding at index 63.
        network = Locator(4, 2, 8)
        states = torch.randn(4, 2, 4, requires_grad=True)
        out = network(states, offsets, 74)
        self.assertTrue((out["bio"][~valid].argmax(dim=-1) == 0).all())
        self.assertTrue((out["p"][~valid].sigmoid() == 0).all())
        objective, _ = loss(out, [])
        objective.backward()
        self.assertTrue((states.grad[:2] == 0).all())

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            Locator(4, 1, 7)
        network = Locator(4, 1, 8)
        for offsets in ([], [(1, 1)], [(1, 0)], [(-1, 1)], [(0, 3)]):
            with self.subTest(offsets=offsets), self.assertRaises(ValueError):
                network(torch.zeros(1, 1, 4), offsets, 2)
        for bad in ({"start": 0, "end": 3}, {"start": 0, "end": 1, "prob": float("nan")}):
            with self.assertRaises(ValueError):
                loss(zero_logits(2), [bad])


class ObjectiveTests(unittest.TestCase):
    def test_overlapping_and_adjacent_annotations(self):
        labels = [
            {"start": 1, "end": 4, "prob": .4},
            {"start": 2, "end": 4, "prob": .3},
            {"start": 3, "end": 4, "prob": .6},
            {"start": 4, "end": 5, "prob": .5},
        ]
        y, bio = _targets(labels, torch.ones(6, dtype=torch.bool))
        torch.testing.assert_close(y, torch.tensor([0., .4, .7, 1., .5, 0.]))
        self.assertEqual(bio.tolist(), [0, 1, 2, 2, 2, 0])

    def test_six_terms_and_character_mean_bio(self):
        objective, terms = loss(zero_logits(6), [{"start": 1, "end": 3, "prob": .2}])
        # Two positive positions at q=.5: TP=1, FP=2, FN=1.
        tv = 1 - 2 / (2 + .7 * 2 + .3 + 1e-6)
        bio = (4 + 2 + 4) * math.log(3) / 6
        self.assertAlmostEqual(terms["tversky"].item(), tv, places=6)
        self.assertAlmostEqual(terms["bio"].item(), bio, places=6)
        self.assertAlmostEqual(terms["ranking"].item(), .1)
        expected = 1.2 * math.log(2) + tv + .5 * .1 + .5 * bio
        self.assertAlmostEqual(objective.item(), expected, places=6)

    def test_clean_and_all_positive_have_no_ranking_pairs(self):
        for labels in ([], [{"start": 0, "end": 1}]):
            outputs = zero_logits(1)
            outputs["g"] = torch.tensor(1., requires_grad=True)
            outputs["q"].requires_grad_()
            objective, terms = loss(outputs, labels)
            self.assertEqual(terms["ranking"].item(), 0.)
            self.assertAlmostEqual(terms["gate"].item(), math.log1p(math.e) - bool(labels), places=6)
            objective.backward()
            self.assertTrue(torch.isfinite(objective))
            self.assertNotEqual(outputs["q"].grad.item(), 0.)

    def test_top_five_percent_minimum_three_and_short_fallback(self):
        for n, k in [(2, 1), (12, 3), (200, 10)]:
            with self.subTest(n=n):
                outputs = zero_logits(n)
                outputs["p"] = torch.linspace(-1., 1., n, requires_grad=True)
                _, terms = loss(outputs, [])
                mean = outputs["p"].detach().sigmoid()[-k:].mean()
                torch.testing.assert_close(terms["consistency"], (.5 - mean).square())

    def test_gaps_do_not_dilute_loss(self):
        outputs = zero_logits(5)
        outputs["valid"] = torch.tensor([False, True, True, True, False])
        outputs["p"][[0, -1]] = 10
        outputs["q"][[0, -1]] = 10
        padded, _ = loss(outputs, [])
        direct, _ = loss(zero_logits(3), [])
        torch.testing.assert_close(padded, direct)


if __name__ == "__main__":
    unittest.main()
