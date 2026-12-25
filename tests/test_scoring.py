import json
import unittest

from shroom.scoring import CATS, decode, score, topk_confidence, tune_thresholds


def raw(tags, p=0.8, gate=0.9, key="1"):
    return {
        "id": key,
        "bio": tags,
        "p": [p] * len(tags) if isinstance(p, float) else p,
        "types": [[1.0, 0, 0, 0, 0] for _ in tags],
        "g": gate,
    }


def span(a, b, p=1.0, label="invention"):
    return {"start": a, "end": b, "prob": p, "label": label}


def item(key, labels, response="abcd"):
    return {"id": key, "response": response, "labels": labels}


class DecodeTests(unittest.TestCase):
    def test_published_restaurant_example(self):
        # English tune record 10120, local scores outside the candidate omitted.
        text = "There are two people sitting in the restaurant."
        r = raw([0] * 10 + [1, 2, 2] + [0] * 34, gate=0.82119)
        r["p"][10:13] = [0.8521, 0.7031, 0.7558]
        result, = decode(r, text)
        self.assertEqual(text[result["start"]:result["end"]], "two")
        self.assertAlmostEqual(result["prob"], 0.7703333)
        self.assertEqual(result["label"], "invention")
        r["g"] = 0.48488
        self.assertEqual(decode(r, text), [])

    def test_orphan_i_consecutive_b_and_minimum_length(self):
        r = raw([2, 2, 0, 1, 1, 2, 2])
        text = "10 xabc"
        spans = decode(r, text, postprocess=False)
        self.assertEqual([(s["start"], s["end"]) for s in spans], [(0, 2), (3, 4), (4, 7)])
        self.assertEqual([s["start"] for s in decode(r, text)], [4])

    def test_gate_equality_and_topk(self):
        r = raw([1, 2, 2], p=0.25, gate=0.5)
        self.assertEqual(len(decode(r, "abc", tau=0.25)), 1)
        self.assertEqual(decode(r, "abc", tau=0.3, postprocess=False), [])
        self.assertEqual(decode(r, "abc", g_thr=0.6, postprocess=False), [])
        self.assertAlmostEqual(topk_confidence([0.0, 1.0]), 0.5)
        self.assertAlmostEqual(topk_confidence([1.0] + [0.0] * 25), 1 / 3)
        self.assertAlmostEqual(topk_confidence([1.0] + [0.0] * 199), 0.1)
        self.assertEqual(decode(raw([]), ""), [])

    def test_live_and_dump_provisional_types(self):
        r = raw([1, 2, 2])
        r["types"] = [[0.51, 0.50, 0, 0, 0], [0.51, 0.50, 0, 0, 0], [0, 1, 0, 0, 0]]
        self.assertEqual(decode(r, "xyz")[0]["label"], CATS[1])
        del r["types"]
        r["targ"] = [0, 0, 1]
        self.assertEqual(decode(r, "xyz")[0]["label"], CATS[0])

    def test_trim_then_merge_by_type_weighted_by_trimmed_lengths(self):
        r = raw([1, 2, 2, 2, 2, 0, 1, 2, 2], p=[0.0] + [1.0] * 4 + [0.0] * 4)
        text = "“abc” def"
        merged, = decode(r, text)
        self.assertEqual((merged["start"], merged["end"]), (1, 9))
        # The first span retains the pre-trim mean of 0.8. Both trimmed lengths are 3.
        self.assertAlmostEqual(merged["prob"], 0.4)
        self.assertEqual(len(decode(r, text, merge_gap=1)), 2)
        r["types"][6:] = [[0, 1, 0, 0, 0]] * 3
        self.assertEqual(len(decode(r, text)), 2)

    def test_unicode_and_short_answer(self):
        r = raw([0, 1, 0])
        self.assertEqual(decode(r, "🦊三。"), [])
        self.assertEqual(decode(r, "🦊三。", min_len=1)[0]["start"], 1)


class MetricTests(unittest.TestCase):
    def test_macro_per_answer_and_reordered_ids(self):
        gold = [item("x", []), item("y", [span(0, 2)])]
        pred = [item("y", [span(1, 3)]), item("x", [])]
        metrics = score(gold, pred)
        self.assertAlmostEqual(metrics["iou"], (1 + 1 / 3) / 2)
        self.assertAlmostEqual(metrics["dirty_iou"], 1 / 3)
        self.assertEqual(metrics["floor"], 0.5)
        self.assertEqual(metrics["clean_ok"], 1)
        self.assertEqual(metrics["dirty_hits"], 1)
        self.assertAlmostEqual(metrics["cor"], 0.5)
        self.assertAlmostEqual(metrics["cor_lbl"], 0.5)
        json.dumps(metrics, allow_nan=False)

    def test_empty_masks_and_constant_vectors(self):
        gold = [item("x", []), item("y", [span(0, 4)])]
        perfect = score(gold, [item("x", []), item("y", [span(0, 4, 0.1)])])
        for key in ["iou", "cor", "cor_lbl"]:
            self.assertEqual(perfect[key], 1)
        flipped = score(gold, [item("x", [span(0, 4)]), item("y", [])])
        for key in ["iou", "cor", "cor_lbl"]:
            self.assertEqual(flipped[key], 0)
        self.assertEqual(flipped["false_alarms"], 1)

    def test_spearman_overlap_sum_for_gold_overwrite_for_predictions(self):
        gold = [item("x", [span(0, 2, 0.5), span(1, 3, 0.5, "OCR")])]
        pred = [item("x", [span(0, 3, 0.9), span(1, 2, 0.1, "OCR")])]
        # Gold [0.5, 1, 0.5, 0], prediction [0.9, 0.1, 0.9, 0].
        metrics = score(gold, pred)
        self.assertAlmostEqual(metrics["cor"], 1 / 3)
        self.assertEqual(metrics["iou"], 1)

    def test_cor_lbl_averages_union_of_present_types(self):
        gold = [item("x", [span(0, 1)])]
        pred = [item("x", [span(0, 1), span(2, 3, label="OCR")])]
        self.assertAlmostEqual(score(gold, pred)["cor_lbl"], 0.5)
        pred = [item("x", [span(0, 1, label="OCR")])]
        metrics = score(gold, pred)
        self.assertEqual(metrics["cor_lbl"], 0)
        self.assertAlmostEqual(metrics["cor"], 1)
        self.assertEqual(metrics["iou"], 1)

    def test_invalid_pairs_and_boundaries(self):
        x, y = item("x", []), item("y", [])
        for items, preds in [([], []), ([x], [y]), ([x, x], [x, y]),
                             ([x, y], [x, x]), ([x], [x, y]), ([x, y], [x]),
                             ([x], [item("x", [span(0, 5)])])]:
            with self.assertRaises(ValueError):
                score(items, preds)

    def test_tuning_before_postprocess_and_first_tie(self):
        gold = [item("x", [span(0, 1)]), item("y", []), item("z", [])]
        outputs = [raw([1, 0, 0, 0], 0.39, 0.8, "z"),
                   raw([1, 0, 0, 0], 0.40, 0.5, "x"),
                   raw([1, 0, 0, 0], 0.80, 0.39, "y")]
        self.assertEqual(tune_thresholds(gold, outputs), {"iou": 1.0, "g_thr": 0.4, "tau": 0.4})
        self.assertEqual(tune_thresholds(gold[:1], outputs[1:2]),
                         {"iou": 1.0, "g_thr": 0.0, "tau": 0.0})


if __name__ == "__main__":
    unittest.main()
