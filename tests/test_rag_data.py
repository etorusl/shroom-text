"""Network-free checks for RAGTruth QA splits and custom prediction rows."""
import json
import tempfile
import unittest
from pathlib import Path

from shroom.rag_data import ensure_disjoint, load_rag, validate_rag
from shroom.scoring import score


def example(uid="A", source="S"):
    return {
        "id": uid, "prompt": " what colour", "context": "passage 1: Blue.\n\n",
        "response": " 🟢 e\u0301\n",
        "labels": [{"start": 3, "end": 5, "text": "e\u0301", "label": "unsupported", "prob": 1.0}],
        "meta": {"source_id": source},
    }


class RagDataTests(unittest.TestCase):
    def test_round_trip_all_labeled_splits(self):
        row = example()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ("train", "dev", "test"):
                path = root / f"{split}.jsonl"
                path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
                self.assertEqual(load_rag(root, split), [row])
            with self.assertRaisesRegex(ValueError, "split"):
                load_rag(root, "../other")
            path.write_text(json.dumps(row) + "\n{", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "test.jsonl:2"):
                load_rag(root, "test")

    def test_predict_requires_only_input_fields(self):
        row = example()
        del row["labels"], row["meta"]
        self.assertEqual(validate_rag([row], labeled=False), [row])
        for field in row:
            for bad in (None, 42, "", " \t\n"):
                with self.subTest(field=field, bad=bad), self.assertRaisesRegex(ValueError, field):
                    validate_rag([{**row, field: bad}], labeled=False)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_rag([row, row], labeled=False)
        with self.assertRaises(ValueError):
            validate_rag([], labeled=False)

    def test_labeled_rows_and_clean_response(self):
        row = example()
        row["labels"] = []
        validate_rag([row])
        for change in ({"meta": None}, {"meta": {}}, {"meta": {"source_id": " "}}, {"labels": None}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_rag([{**row, **change}])

    def test_bounds_refer_to_original_codepoints(self):
        row = example()
        span = row["labels"][0]
        for change in (
            {"start": -1}, {"start": True}, {"end": 3}, {"end": 7}, {"end": 5.0},
            {"text": "é"}, {"start": 0, "end": 1, "text": " "}, {"label": "other"},
            {"prob": float("nan")}, {"prob": 1.1},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_rag([{**row, "labels": [{**span, **change}]}])

    def test_nested_and_repeated_gold_are_preserved(self):
        row = example()
        span = row["labels"][0]
        outer = dict(start=1, end=5, text="🟢 e\u0301", label="contradiction")
        row["labels"] = [span, outer, dict(span, implicit_true=True)]
        self.assertEqual(len(validate_rag([row])[0]["labels"]), 3)
        row["labels"].append(dict(span, label="contradiction"))
        with self.assertRaisesRegex(ValueError, "conflicting"):
            validate_rag([row])

    def test_missing_gold_probability_is_binary(self):
        row = example()
        del row["labels"][0]["prob"]
        metrics = score(validate_rag([row]), [example()])
        self.assertAlmostEqual(metrics["cor"], 1.)
        self.assertAlmostEqual(metrics["cor_lbl"], 1.)

    def test_leakage_by_source_even_with_different_response_ids(self):
        train = [example(), example("B")]
        ensure_disjoint(train, [example("C", "T")])
        with self.assertRaisesRegex(ValueError, "source_id"):
            ensure_disjoint(train, [example("C")])
