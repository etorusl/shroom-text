"""Checks on the label-blind context permutation, with no model or external data."""
from collections import Counter
import copy
import unittest

from scripts.english_shuffle_plan import build_plan, ORDER


def fixture():
    sets = {}
    for name in ("rushallu", *reversed(ORDER)):
        rows = [dict(id=f"{name}-{i}-{j}", context=f"Source {i}", prompt="same question",
                     response="an answer", labels=[{"start": 0, "end": 2}] if i%2 else [])
                for i, count in enumerate([1, 2, 1, 2, 1, 1, 2, 1]) for j in range(count)]
        sets[name] = (rows, {row["id"]: [row["id"], 500] for row in rows})
    return sets


class EnglishShufflePlanTest(unittest.TestCase):
    def test_derangement_bijection_groups_order_and_no_mutation(self):
        sets = fixture()
        frozen = copy.deepcopy(sets)
        plan = build_plan(sets)
        self.assertEqual(sets, frozen)
        self.assertEqual(plan["seed"], 13)
        self.assertEqual(list(plan["datasets"]), ["techqa", "cuad", "trivia"])
        for name, result in plan["datasets"].items():
            contexts = {row["id"]: row["context"] for row in sets[name][0]}
            left, right = zip(*result["pairs"])
            self.assertEqual(list(left), list(contexts))
            self.assertCountEqual(right, list(contexts))
            self.assertEqual(Counter(contexts.values()), Counter(contexts[k] for k in right))
            self.assertEqual(result["groups"], 8)
            mapping = {}
            for a, b in result["pairs"]:
                self.assertNotEqual(contexts[a], contexts[b])
                self.assertEqual(mapping.setdefault(contexts[a], contexts[b]), contexts[b])
            # Each multiplicity bin is exactly one cycle.
            counts = Counter(contexts.values())
            for start in mapping:
                expected = {key for key, n in counts.items() if n == counts[start]}
                key, cycle = start, set()
                while key not in cycle:
                    cycle.add(key)
                    key = mapping[key]
                self.assertEqual(key, start)
                self.assertEqual(cycle, expected)

    def test_deterministic_and_independent_of_labels_and_order(self):
        sets = fixture()
        first = build_plan(sets)
        self.assertEqual(first, build_plan(sets, 13))
        self.assertNotEqual(first["datasets"], build_plan(sets, 73)["datasets"])
        del sets["rushallu"]
        for rows, lens in sets.values():
            for r in rows:
                del r["labels"], r["prompt"], r["response"]
                lens[r["id"]] = None
        self.assertEqual(first, build_plan(sets))
        for rows, _ in sets.values():
            rows.reverse()
        new = build_plan(sets)
        for name in ORDER:
            self.assertEqual(new["datasets"][name]["pairs"],
                             list(reversed(first["datasets"][name]["pairs"])))

    def test_impossible_and_malformed_inputs(self):
        for kind in ("singleton", "duplicate", "mismatch", "blank", "normalized", "empty"):
            with self.subTest(kind=kind):
                sets = fixture()
                rows, lens = sets["techqa"]
                if kind == "singleton":
                    rows.append(dict(id="new", context=rows[1]["context"]))
                    lens["new"] = ["new", 1]
                elif kind == "duplicate":
                    rows.append(rows[0].copy())
                elif kind == "mismatch":
                    lens.pop(rows[0]["id"])
                elif kind == "blank":
                    rows[0]["context"] = "   "
                elif kind == "normalized":
                    rows[0]["context"] = "  SOURCE   ２  "
                else:
                    rows.clear()
                    lens.clear()
                with self.assertRaises(ValueError):
                    build_plan(sets)


if __name__ == "__main__":
    unittest.main()
