import math
import unittest

import torch

from shroom.token_locator import TokenLocator, decode, targets, token_loss


def span(a, b):
    return {"start": a, "end": b}


class TokenLocatorTest(unittest.TestCase):
    def test_partial_nested_and_untyped_spans(self):
        text = "A 2007\tand 4"
        offsets = [(0, 0), (0, 1), (1, 6), (6, 7), (7, 10), (10, 12)]
        gold = [dict(span(3, 7), label="unsupported"), span(5, 6), span(11, 12)]
        expected = torch.tensor([-1., 0., 1., -1., 0., 1.])
        y = targets(text, offsets, gold)
        torch.testing.assert_close(y, expected)
        self.assertEqual(y.device.type, "cpu")
        self.assertEqual(targets(text, offsets, []).tolist(), [-1, 0, 0, -1, 0, 0])
        # Label includes only the leading whitespace of the second token.
        self.assertEqual(targets("a b", [(0, 1), (1, 3)], [span(0, 2)]).tolist(), [1, 0])

    def test_unicode_duplicate_offsets(self):
        text = "火😺x"
        offsets = [(0, 0), (0, 1), (1, 2), (1, 2), (2, 3), (0, 0)]
        self.assertEqual(targets(text, offsets, [span(1, 2)]).tolist(), [-1, 0, 1, 1, 0, -1])
        for a, b in [(1., 0.), (0., 1.), (1., 1.)]:
            self.assertEqual(decode(text, offsets, [1., 0., a, b, 0., 1.], .5), [span(1, 2)])

    def test_spans_and_threshold(self):
        text = "  A\u2003 B X 9."
        offsets = [(0, 3), (3, 4), (4, 6), (6, 8), (8, 10), (10, 11)]
        self.assertEqual(decode(text, offsets, [.5, 0., .9, .49, .8, .2], .5),
                         [span(2, 6), span(9, 10)])
        self.assertEqual(decode(text, offsets, [1.]*6, .5), [span(2, 11)])
        self.assertEqual(decode("a-b", [(0, 1), (2, 3)], [1., 1.], .5), [span(0, 1), span(2, 3)])
        self.assertEqual(decode("9", [(0, 1)], [.5], .5), [span(0, 1)])
        self.assertEqual(decode("9", [(0, 1)], [.49], .5), [])

    def test_loss_weight_ignore_and_gradients(self):
        logits = torch.zeros(3, requires_grad=True)
        objective = token_loss(logits, torch.tensor([1, 0, -1]))
        self.assertAlmostEqual(objective.item(), math.log(2)*2.5, places=6)
        objective.backward()
        torch.testing.assert_close(logits.grad, torch.tensor([-1., .25, 0.]))
        self.assertEqual(token_loss(logits, torch.full((3,), -1)).item(), 0.)

    def test_learnable_binary_token_model(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(13)
            model = TokenLocator(hidden=12, n_layers=4, dim=8)
            self.assertTrue(model.gru.bidirectional)
            self.assertEqual(model.gru.hidden_size, 4)
            self.assertEqual(model(torch.rand(1, 4, 12)).shape, (1,))
            x = torch.randn(5, 4, 12, requires_grad=True)
            z = model(x)
            self.assertEqual(z.shape, (5,))
            token_loss(z, torch.tensor([1, 0, 0, -1, 1])).backward()
            for name, p in model.named_parameters():
                self.assertIsNotNone(p.grad, name)
                self.assertTrue(p.grad.isfinite().all() and p.grad.abs().sum() > 0, name)
            self.assertTrue((x.grad.abs().sum((0, 2)) > 0).all())

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            TokenLocator(hidden=8, dim=3)
        model = TokenLocator(hidden=8, dim=8)
        for shape in [(0, 4, 8), (4, 8), (3, 2, 8)]:
            with self.assertRaises(ValueError):
                model(torch.zeros(shape))
        with self.assertRaises(ValueError):
            token_loss(torch.zeros(3), torch.zeros(2))
        with self.assertRaises(ValueError):
            targets("a", [(0, 1)], [span(0, 2)])
        for bad in [[(0, 4)], [(2, 1)], [(1, 2), (0, 1)]]:
            with self.assertRaises(ValueError):
                targets("ab", bad, [])
        for bad in [[float("nan")], [2.], [], [0., 1.]]:
            with self.assertRaises(ValueError):
                decode("a", [(0, 1)], bad, .5)
