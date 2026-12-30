"""CPU checks for resuming Mixed through the final evaluation of epoch 3."""
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts import finish_mixed_epoch3 as finish
from scripts import train_mixed_curve as curve


MARKS = [1262, 1514, 1766, 2018, 2271, 2523, 2775, 3027]


class FinishMixedEpoch3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        size, extra = divmod(38_636_848, 16_141)
        cls.rows = curve.order([dict(id=str(i), n=size + (i < extra))
                                for i in range(16_141)], 3)
        cls.order_hash = curve.keyhash(cls.rows)

    def cursor(self, step, evaluated=False):
        used = min(16_141, (step - 2018) * 16)
        return dict(
            config=dict(n=16_141, train_tokens=38_636_848, orders={"3": self.order_hash}),
            epoch=3, step=step, epoch_count=used, count=16_141 + used,
            processed=38_636_848 + sum(r["n"] for r in self.rows[:used]),
            history=[dict(step=s, curve={}) for s in MARKS
                     if s < step or (evaluated and s == step)],
        )

    def test_schedule(self):
        self.assertEqual(finish.END, 3027)
        self.assertEqual(finish.MARKS, MARKS)

    def test_resume_without_skipping_or_replaying_examples(self):
        for step, evaluated in [(2688, False), (2775, False), (2775, True)]:
            with self.subTest(step=step, evaluated=evaluated):
                state = self.cursor(step, evaluated)
                finish.validate_cursor(state, self.rows)
                batches = list(finish.groups(state, self.rows))
                self.assertEqual([s for s, _ in batches], list(range(step + 1, 3028)))
                self.assertEqual([len(g) for _, g in batches], [16] * (3026 - step) + [13])
                remaining = [row for _, group in batches for row in group]
                self.assertEqual(remaining, self.rows[(step - 2018) * 16:])
                self.assertEqual(state["count"] + len(remaining), 32_282)
                self.assertEqual(state["processed"] + sum(r["n"] for r in remaining),
                                 77_273_696)

    def test_no_training_past_final_step_even_if_eval_pending(self):
        for evaluated in (False, True):
            with self.subTest(evaluated=evaluated):
                state = self.cursor(3027, evaluated)
                finish.validate_cursor(state, self.rows)
                self.assertEqual(state["count"], 32_282)
                self.assertEqual(list(finish.groups(state, self.rows)), [])

    def test_save_after_each_evaluation_and_skip_completed_checks(self):
        events = []
        sets = {"train": self.rows, "dev": [{"id": "test"}]}

        def evaluate(run, cfg, parent, bb, head, ids, data, state):
            self.assertIs(data, sets)
            events.append(("evaluate", state["step"]))
            state["history"].append(dict(step=state["step"], curve={}))

        def save(path, bb, head, opt, state):
            self.assertEqual(path, Path("train/last.pt"))
            events.append(("save", state["history"][-1]["step"]))

        with patch.object(curve, "evaluate", evaluate), patch.object(curve, "checkpoint", save):
            for step in (2688, 2775, 2776, 3026, 3027):
                state = self.cursor(step)
                for _ in range(2):
                    finish.evaluate_pending(Path("train"), state, None, None, None, None, None, sets)
                    finish.validate_cursor(state, self.rows)
        self.assertEqual(events, [("evaluate", 2775), ("save", 2775),
                                  ("evaluate", 3027), ("save", 3027)])

    def test_failed_validation_does_not_record_the_final_checkpoint(self):
        state = self.cursor(3027)
        with patch.object(curve, "evaluate", side_effect=RuntimeError("incomplete")), \
                patch.object(curve, "checkpoint") as save:
            with self.assertRaisesRegex(RuntimeError, "incomplete"):
                finish.evaluate_pending(Path("train"), state, None, None, None, None, None, {})
            save.assert_not_called()
        self.assertEqual(state["history"][-1]["step"], 2775)

    def test_original_mixed_scores_can_precede_curve_history(self):
        state = self.cursor(2775)
        original = [dict(step=s) for s in (253, 505, 757, 1009)]
        state["history"] = original + state["history"]
        finish.validate_cursor(state, self.rows)
        self.assertEqual(state["history"][:4], original)

    def test_invalid_cursor(self):
        state = self.cursor(2688)
        for key, value in (("epoch", 4), ("step", 2689), ("step", 2017), ("step", 3028),
                           ("count", state["count"] + 1), ("epoch_count", state["epoch_count"] - 1),
                           ("processed", state["processed"] + 1)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                finish.validate_cursor(dict(state, **{key: value}), self.rows)
        shuffled = self.rows.copy()
        shuffled[-2], shuffled[-1] = shuffled[-1], shuffled[-2]
        with self.assertRaises(ValueError):
            finish.validate_cursor(state, shuffled)
        with self.assertRaises(ValueError):
            finish.validate_cursor(dict(self.cursor(3027, True), step=3028), self.rows)

    def test_bad_evaluation_history(self):
        state = self.cursor(3027)
        prior = state["history"]
        for history in (prior[:-1], prior[1:], prior + prior[-1:],
                        prior + [dict(step=3280, curve={})]):
            with self.subTest(history=history), self.assertRaises(ValueError):
                finish.validate_cursor(dict(state, history=history), self.rows)
