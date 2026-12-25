import unittest

import torch

from shroom.locator import Locator, loss
from shroom.span_types import TypeData, classifier


RAG_TYPES = ("contradiction", "unsupported")


def answer(source_id, category):
    return {
        "context": "Reference text",
        "meta": {"source_id": source_id},
        "response": "abc",
        "labels": [{"start": 0, "end": 2, "label": category, "prob": 1.0}],
    }


class RagHeadTests(unittest.TestCase):
    def test_rag_locator_gradient_and_type_shape(self):
        x = torch.randn(2, 2, 4, requires_grad=True)
        locator = Locator(4, n_layers=2, dim=8, n_types=2)
        out = locator(x, [(0, 1), (1, 3)], 3)
        self.assertEqual(tuple(out["types"].shape), (3, 2))
        total, _ = loss(out, answer(1, RAG_TYPES[0])["labels"])
        total.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertFalse(locator.types.weight.requires_grad)
        self.assertIsNone(locator.types.weight.grad)

    def test_custom_label_order_and_source_split(self):
        data = TypeData(categories=RAG_TYPES[::-1])
        for source in range(10):
            for label in RAG_TYPES:
                # Multiple answers from a source must enter the same partition.
                data.add(answer(source, label), torch.randn(1, 2, 4), [(0, 3)])
        self.assertEqual(data.groups, [i // 2 for i in range(20)])
        self.assertEqual(data.targets, [1, 0] * 10)
        state, report = data.train("cpu", seed=13, epochs=2)
        self.assertEqual(report["train_spans"], 18)
        self.assertEqual(report["validation_spans"], 2)
        model = classifier(4, n_types=2)
        model.load_state_dict(state)
        self.assertEqual(tuple(model(torch.cat(data.features)).shape), (20, 2))
        self.assertTrue(0 <= report["balanced_accuracy"] <= 1)

    def test_no_split_with_single_source(self):
        data = TypeData(RAG_TYPES)
        for label in RAG_TYPES:
            row = answer("shared", label)
            row["image_name"] = label  # context takes precedence over image_name
            data.add(row, torch.randn(1, 2, 4), [(0, 3)])
        with self.assertRaises(ValueError):
            data.train("cpu", seed=13, epochs=1)

    def test_annotations_without_type_do_not_enter_mlp(self):
        data = TypeData(RAG_TYPES)
        x = torch.randn(1, 2, 4)
        data.add(answer(7, None), x, [(0, 3)])
        with self.assertRaises(ValueError):
            data.add(answer(8, "OCR"), x, [(0, 3)])
        self.assertEqual((data.features, data.targets, data.groups), ([], [], []))

    def test_vision_defaults_keep_five_categories(self):
        data = TypeData()
        data.add({"response": "abc", "image_name": "demo.jpg",
                  "labels": [{"start": 1, "end": 2, "label": "miscounting"}]},
                 torch.randn(1, 2, 4), [(0, 3)])
        self.assertEqual(data.groups, ["demo.jpg"])
        self.assertEqual(data.targets, [3])
        self.assertEqual(Locator(4, 2, 8).types.out_features, 5)
        self.assertEqual(classifier(4)[-1].out_features, 5)


if __name__ == "__main__":
    unittest.main()
