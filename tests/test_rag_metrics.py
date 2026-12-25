import json
import unittest

from shroom.rag_metrics import rag_scores, type_scores
from shroom.scoring import RAG_CATS, decode


C, U = RAG_CATS


def span(start, end, label=C):
    return {"start": start, "end": end, "label": label}


def row(key, *labels):
    return {"id": key, "response": "🦊abcde", "labels": list(labels)}


class RagScoresTest(unittest.TestCase):
    def test_two_class_decode_live_and_offline(self):
        raw = {"bio": [1, 2, 2, 1, 2, 2], "g": 1, "p": [1] * 6}
        live = dict(raw, types=[[1, 0]] * 3 + [[0, 1]] * 3)
        offline = dict(raw, targ=[0, 0, 0, 1, 1, 1])
        for data in (live, offline):
            spans = decode(data, "abcdef", categories=RAG_CATS)
            self.assertEqual([s["label"] for s in spans], ["contradiction", "unsupported"])
        with self.assertRaises(ValueError):
            decode(live, "abcdef")
        with self.assertRaises(ValueError):
            decode(dict(raw, targ=[2] * 6), "abcdef", categories=RAG_CATS)

    def test_response_hits_do_not_require_overlap(self):
        gold = [row("a", span(0, 1)), row("b", span(2, 6)), row("c"), row("d")]
        pred = [row("d"), row("c", span(3, 5)), row("b"), row("a", span(5, 6))]
        scores = rag_scores(gold, pred)
        self.assertEqual(scores["n"], 4)
        response = scores["response"]
        for count in ("tp", "fp", "fn", "tn"):
            self.assertEqual(response[count], 1)
        self.assertEqual(response["f1"], 0.5)
        self.assertEqual(scores["char"]["tp"], 0)
        self.assertEqual(scores["char"]["fn"], 5)
        self.assertEqual(scores["char"]["fp"], 3)
        json.dumps(scores, allow_nan=False)

    def test_overlapping_gold_is_unioned_per_type(self):
        gold = row("x", span(0, 3), span(0, 3), span(2, 4), span(2, 6, U))
        pred = row("x", span(1, 4), span(2, 5, U))
        scores = rag_scores([gold], [pred])
        self.assertEqual(scores["char"]["support"], 6)
        self.assertAlmostEqual(scores["char"]["f1"], 8 / 10)
        typed = scores["typed_char"]
        self.assertEqual(typed["micro"]["support"], 8)
        self.assertEqual(typed["micro"]["tp"], 6)
        for label in RAG_CATS:
            self.assertEqual(typed["per_class"][label]["tp"], 3)
            self.assertEqual(typed["per_class"][label]["support"], 4)
        self.assertAlmostEqual(typed["macro_f1"], 6 / 7)
        self.assertEqual(scores["exact_span"]["support"], 3)
        self.assertEqual(scores["exact_span"]["tp"], 0)

    def test_type_error_with_exact_boundaries_and_micro_pooling(self):
        gold = [row("x", span(0, 1)), row("y", span(0, 6, U))]
        pred = [row("x", span(0, 1, U)), row("y", span(0, 6, U))]
        scores = rag_scores(gold, pred)
        self.assertEqual(scores["char"]["f1"], 1.0)
        self.assertEqual(scores["exact_span"]["f1"], 1.0)
        self.assertEqual(scores["exact_typed_span"]["f1"], 0.5)
        self.assertAlmostEqual(scores["typed_char"]["micro"]["f1"], 6 / 7)
        self.assertAlmostEqual(scores["typed_char"]["macro_f1"], 6 / 13)
        missed = rag_scores(gold, [row("x"), row("y", span(0, 6, U))])
        self.assertAlmostEqual(missed["char"]["recall"], 6 / 7)

    def test_empty_masks_and_invalid_inputs(self):
        x = row("x")
        scores = rag_scores([x], [x])
        self.assertEqual(scores["response"]["tn"], 1)
        self.assertEqual(scores["char"]["f1"], 0.0)
        self.assertEqual(scores["typed_char"]["macro_f1"], 0.0)
        json.dumps(scores, allow_nan=False)
        for wrong in [row("y"), row("x", span(0, 7)), row("x", span(1, 1)),
                      row("x", span(0, 3, "other"))]:
            with self.assertRaises(ValueError):
                rag_scores([x], [wrong])
        with self.assertRaises(ValueError):
            rag_scores([x, x], [x, x])

    def test_mlp_gold_boundaries(self):
        scores = type_scores([C, C, U, U, U], [C, U, U, U, U])
        self.assertEqual(scores["confusion"], {C: {C: 1, U: 1}, U: {C: 0, U: 3}})
        self.assertEqual(scores["n"], 5)
        self.assertAlmostEqual(scores["accuracy"], 4 / 5)
        self.assertAlmostEqual(scores["per_class"][U]["precision"], 3 / 4)
        self.assertAlmostEqual(scores["per_class"][C]["recall"], 1 / 2)
        self.assertAlmostEqual(scores["macro_f1"], (2 / 3 + 6 / 7) / 2)
        self.assertEqual(type_scores([C], [C])["macro_f1"], 0.5)
        json.dumps(type_scores([], []), allow_nan=False)
        for gold, pred in [([C], []), (["unknown"], [U]), ([C], ["unknown"])]:
            with self.assertRaises(ValueError):
                type_scores(gold, pred)


if __name__ == "__main__":
    unittest.main()
