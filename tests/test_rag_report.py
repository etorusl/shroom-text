"""Audit the postprocessing comparison and paired source bootstrap on toy outputs."""
import unittest
from copy import deepcopy

from scripts.report_ragtruth import compare_stages, per_source, rank_metrics, summary
from shroom.evaluation import location_scores, predictions
from shroom.rag_metrics import rag_scores


def fixture():
    items, raws = [], []
    for i, (span, candidate, confidence) in enumerate((
        ((0, 4), (0, 4), .95), ((0, 4), (4, 8), .9), ((0, 4), None, .8),
        ((0, 4), (0, 4), .01), ((0, 2), (0, 2), .9), (None, None, .1),
    )):
        labels = []
        if span:
            labels.append(dict(start=span[0], end=span[1], prob=1., label="unsupported"))
        items.append(dict(id=str(i), meta={"source_id": str(i//2)}, response="One. Two!",
                          context="Evidence", labels=labels))
        tags = [0]*9
        if candidate:
            start, end = candidate
            tags[start:end] = [1] + [2]*(end-start-1)
        raws.append(dict(id=str(i), p=[.99]*9, g=confidence, bio=tags, types=[[.3, .7]]*9))
    thresholds = dict(g_thr=.5, tau=.15)
    rows = predictions(items, raws, **thresholds)
    report = dict(thresholds=thresholds, postprocessing=dict(min_len=3, merge_gap=2))
    for k, options in [
        ("before_cleanup", dict(**thresholds, postprocess=False)),
        ("without_gates", dict(g_thr=0)),
        ("without_gates_or_cleanup", dict(g_thr=0, postprocess=False)),
    ]:
        report[k] = location_scores(items, predictions(items, raws, **options))
    return items, rows, raws, report


class AuditTests(unittest.TestCase):
    def test_equal_scores_are_thresholded_together(self):
        y = [True, False, False, True]
        self.assertEqual(rank_metrics(y, [.8, .2, .4, .9])["auroc"], 1.)
        self.assertEqual(rank_metrics(y, [.8, .2, .4, .9])["average_precision"], 1.)
        self.assertEqual(rank_metrics(y, [1.] * 4),
                         dict(auroc=.5, average_precision=.5, positive_rate=.5))

    def test_follow_each_error_through_stages(self):
        items, rows, raws, report = fixture()
        result = compare_stages(items, rows, raws, report)
        self.assertEqual(result["positive_outcomes"],
                         dict(overlap=1, disjoint=1, no_bio=1, blocked_with_bio=1, removed_by_cleanup=1))
        self.assertEqual(result["gold_boundaries"]["exact_recall_ceiling"], 0.)
        before = result["untyped"]["before_cleanup"]
        self.assertEqual(before["exact_span"]["tp"], 2)
        self.assertEqual(rag_scores(items, rows)["exact_span"]["tp"], 0)
        damaged = deepcopy(rows)
        damaged[0]["labels"][0]["end"] -= 1
        with self.assertRaisesRegex(ValueError, "boundaries"):
            compare_stages(items, damaged, raws, report)

    def test_bootstrap_groups_and_delta(self):
        items, rows, *_ = fixture()
        units = per_source(items, rows)
        self.assertEqual(units.shape, (3, 10))
        self.assertTrue((units[:,0] == 2).all())
        report = summary(units, draws=100)
        self.assertEqual(report, summary(units, draws=100))
        self.assertAlmostEqual(report["delta_vs_empty"]["value"], .75/6)
        self.assertAlmostEqual(report["dirty_iou"]["value"], .75/5)
        self.assertAlmostEqual(report["response_f1"]["value"], 4/7)
        self.assertAlmostEqual(report["char_f1"]["value"], rag_scores(items,rows)["char"]["f1"])
