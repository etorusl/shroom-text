"""Offline checks for the v1.1 splits and the optional five-source Mixed archive."""
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "benchmark/v1"
RELEASE = ROOT / "benchmark/v1_1"
CACHE = ROOT / "data/shroom-v1/sources"
TEST = json.loads((V1 / "manifest.json").read_text(encoding="utf-8"))
SPEC = json.loads((RELEASE / "splits.json").read_text(encoding="utf-8"))
TEST_HASH = "89e8fa0e3b64261e5c4e425a5c02f225d5f6bb976aa0a483ffd9498bbe1c361f"
SPLITS = {  # answers, positives, distinct pairs, groups, full JSONL hash
    "train": (4888, 1312, 3692, 2472, "ee1dc59bc770981eeb00d4d645b0242f24cf669ecf250701c7e0886515de2e36"),
    "validation": (1122, 305, 890, 482, "3469277ff9d724c99c6f04bf5c8f15e49971a4b4caa82e2a1e6e96d736a27281"),
}
SIZES = {"train": (1148, 1525, 2215), "validation": (302, 510, 310)}
INDEX_HASHES = {
    "train": "5e2bc6f75c114194864dd32e154c2bb1130a84d141c846ccef98e8145717b229",
    "validation": "4ca36bbc3f8bbe38f09b050dc6b20a7cf14f31b2889f212946005871e9e52e41",
}
MIXED = {
    "train": (16141, 4655, "df5f727b7e5feab37e6da0b03cbb6ba4c024519ca21ae1375db62d932a15ad8d"),
    "validation": (2129, 613, "9c5c25828fe18a4252f4c2e64547bfdfb0510bf4b8b5455097bec653790c8c41"),
}


def digest(path):
    checksum = sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            checksum.update(block)
    return checksum.hexdigest()


class Release(unittest.TestCase):
    def test_pinned_splits(self):
        self.assertEqual(SPEC["version"], "1.1.0")
        self.assertEqual(SPEC["test_sha256"], TEST_HASH)
        self.assertEqual(TEST["files"]["test.jsonl"], TEST_HASH)
        self.assertEqual(set(SPEC["splits"]), set(SPLITS))
        for split, (size, positives, pairs, _, checksum) in SPLITS.items():
            spec = SPEC["splits"][split]
            self.assertEqual((spec["answers"], spec["positive"], spec["sha256"]),
                             (size, positives, checksum))
            self.assertEqual(spec["unique_pairs"], pairs)
            self.assertEqual(spec["index_sha256"], INDEX_HASHES[split])
            self.assertEqual(digest(RELEASE / "data" / f"{split}.parquet"), spec["index_sha256"])
            self.assertEqual(set(spec["sources"]), {"techqa", "cuad", "trivia"})
            counts = tuple(spec["sources"][name]["answers"] for name in TEST["order"])
            self.assertEqual(counts, SIZES[split])
            mixed = SPEC["mixed"][split]
            self.assertEqual((mixed["n"], mixed["positive"], mixed["sha256"]), MIXED[split])

    def test_upstream_partitions_and_exclusions(self):
        totals = {"train": (4985, 1312, 20239, 3933), "validation": (1130, 305, 5703, 1148)}
        for split, expected in totals.items():
            sources = SPEC["splits"][split]["sources"]
            fields = ("raw", "positive", "sentences", "positive_sentences")
            self.assertEqual(tuple(sum(s[k] for s in sources.values()) for k in fields), expected)
            for name, spec in sources.items():
                part = "valid" if (name, split) == ("trivia", "validation") else split
                self.assertEqual(spec["upstream_split"], part)
                self.assertEqual(spec["raw"] - sum(spec["excluded"].values()), spec["answers"])
        self.assertEqual(SPEC["splits"]["train"]["sources"]["trivia"]["excluded"]["conflicting"], 7)

    def test_sources_are_pinned(self):
        sources = list(SPEC["auxiliary"].values())
        for part in SPEC["splits"].values():
            sources.extend(part["sources"].values())
            self.assertEqual(part["sources"]["trivia"]["sha256"], TEST["sources"]["trivia"]["sha256"])
        for source in sources:
            self.assertRegex(source["sha256"], r"^[0-9a-f]{64}$")
            self.assertRegex(source["revision"], r"^[0-9a-f]{40}$")
            self.assertIn(source["revision"], source["url"])


@unittest.skipUnless(find_spec("pyarrow"), "split builder requires optional PyArrow")
class SplitBuilder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from benchmark.v1_1 import build_splits

        cls.builder = build_splits

    def test_indexes_are_disjoint(self):
        import pyarrow.parquet as pq

        test = pq.read_table(V1 / "data/test.parquet")
        seen = {field: set(test[field].to_pylist()) for field in ("id", "pair_id", "group_id")}
        first_trivia = {"train": (0, "trivia:1115"), "validation": (48, "trivia:2263")}
        for split, (size, _, pairs, groups, _) in SPLITS.items():
            table = pq.read_table(RELEASE / "data" / f"{split}.parquet")
            self.assertEqual(table.schema, test.schema)
            self.assertEqual(table["order"].to_pylist(), list(range(size)))
            for field, expected in (("id", size), ("pair_id", pairs), ("group_id", groups)):
                values = set(table[field].to_pylist())
                self.assertEqual(len(values), expected)
                self.assertTrue(seen[field].isdisjoint(values), f"shared {field} in {split}")
                seen[field].update(values)
            rows = table.to_pylist()
            start = 0
            for name, count in zip(TEST["order"], SIZES[split], strict=True):
                part = rows[start:start + count]
                self.assertTrue(all(r["dataset"] == name and r["id"].startswith(name + ":")
                                    for r in part))
                positions = [r["source_row"] for r in part]
                self.assertEqual(positions, sorted(set(positions)))
                if name == "trivia":
                    # The physical row in the interleaved file differs from its stored ID.
                    self.assertEqual((positions[0], part[0]["id"]), first_trivia[split])
                start += count

    def test_missing_and_corrupt_sources(self):
        with tempfile.TemporaryDirectory() as work, patch.object(self.builder.m, "urlopen") as network:
            out = Path(work)
            with self.assertRaises(FileNotFoundError):
                self.builder.build(out, offline=True, include_test=False)
            first = SPEC["splits"]["train"]["sources"]["techqa"]
            (out / "sources" / first["filename"]).write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                self.builder.build(out, offline=True, include_test=False)
            network.assert_not_called()
            self.assertFalse(list(out.glob("*.jsonl")))

    def test_compact_projection(self):
        row = dict(id="techqa:x", prompt="Q", context="C", response="A",
                   labels=[dict(start=0, end=1, text="A", label=None)],
                   meta=dict(units=[[0, 1]], group="example", gold=1))
        train = self.builder.compact(row, "train")
        self.assertEqual(train["meta"], {"dataset": "techqa"})
        self.assertEqual(train["labels"], [dict(start=0, end=1, label=None)])
        validation = self.builder.compact(row, "validation")
        self.assertEqual(validation["meta"], {"dataset": "techqa", "units": [[0, 1]]})

    def test_rebuild_cached_archives(self):
        def cached(sources):
            return all((CACHE / source["filename"]).is_file() for source in sources.values())

        if not all(cached(part["sources"]) for part in SPEC["splits"].values()):
            self.skipTest("local train and validation files unavailable")
        include_test = cached(TEST["sources"])
        mixed = cached(SPEC["auxiliary"])
        with tempfile.TemporaryDirectory() as work, patch.object(self.builder.m, "urlopen") as network:
            out = Path(work)
            paths = self.builder.build(out, CACHE, offline=True, mixed=mixed, include_test=include_test)
            network.assert_not_called()
            expected = {out / f"{split}.jsonl": info[-1] for split, info in SPLITS.items()}
            if include_test:
                expected[out / "test.jsonl"] = TEST_HASH
                self.assertEqual(digest(out / "inputs.jsonl"), TEST["files"]["inputs.jsonl"])
            if mixed:
                expected[out / "mixed/train.jsonl"] = MIXED["train"][-1]
                expected[out / "mixed/dev.jsonl"] = MIXED["validation"][-1]
            self.assertEqual(set(paths), set(expected))
            for path, checksum in expected.items():
                self.assertEqual(digest(path), checksum, path.name)


if __name__ == "__main__":
    unittest.main()
