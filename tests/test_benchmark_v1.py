"""Offline release checks for the SHROOM Text Benchmark v1 index and materializer."""
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "benchmark/v1"
INDEX = V1 / "data/test.parquet"
MANIFEST = json.loads((V1 / "manifest.json").read_text(encoding="utf-8"))
COUNTS = {  # answers, positive answers, sentences, positive sentences, unique pairs, groups
    "techqa": (314, 131, 2823, 918, 157, 157),
    "cuad": (510, 38, 2458, 109, 510, 102),
    "trivia": (645, 224, 694, 229, 457, 457),
}


class Release(unittest.TestCase):
    def test_release_files(self):
        names = set()
        for line in (V1 / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
            digest, name = line.split("  ")
            self.assertEqual(sha256((V1 / name).read_bytes()).hexdigest(), digest, name)
            names.add(name)
        self.assertEqual(names, {"README.md", "data/test.parquet", "manifest.json",
                                 "materialize.py", "reference_metrics.json", "score.py"})
        metrics = json.loads((V1 / "reference_metrics.json").read_text(encoding="utf-8"))
        for key, tp, hits, f1 in (("base", 134, 133, 50.05), ("mixed", 249, 247, 71.36)):
            overall = metrics[key]["overall"]
            self.assertEqual(overall["n"], MANIFEST["answers"])
            self.assertEqual(overall["response"]["tp"], tp)
            self.assertEqual(overall["localization"]["answer_hits"], hits)
            self.assertEqual(round(100 * overall["localization"]["f1"], 2), f1)

    def test_summary(self):
        self.assertEqual(MANIFEST["version"], "1.0.0")
        self.assertEqual((MANIFEST["language"], MANIFEST["split"]), ("en", "test"))
        self.assertEqual(MANIFEST["order"], list(COUNTS))
        self.assertEqual(set(MANIFEST["sources"]), set(COUNTS))
        fields = ("answers", "positive", "sentences", "positive_sentences")
        for name, counts in COUNTS.items():
            spec = MANIFEST["sources"][name]
            self.assertEqual(tuple(spec[k] for k in fields), counts[:4])
            self.assertRegex(spec["revision"], r"^[0-9a-f]{40}$")
            self.assertIn(spec["revision"], spec["url"])
            for key in ("sha256", "normalized_sha256"):
                self.assertRegex(spec[key], r"^[0-9a-f]{64}$")
        keys = ("answers", "positive", "negative", "positive_sentences", "unique_pairs")
        self.assertEqual(tuple(MANIFEST[k] for k in keys), (1469, 393, 1076, 1256, 1124))

    def test_frozen_hashes(self):
        self.assertEqual(MANIFEST["index_sha256"], sha256(INDEX.read_bytes()).hexdigest())
        self.assertEqual(MANIFEST["index_sha256"],
                         "f9d48b00b4e54e7f468b518e7947518ee20023b71a5b7c8723d61741143be782")
        self.assertEqual(MANIFEST["files"], {
            "test.jsonl": "89e8fa0e3b64261e5c4e425a5c02f225d5f6bb976aa0a483ffd9498bbe1c361f",
            "inputs.jsonl": "d3d7454437855ec37e2f6b2674f0df69e0950a413b350e8bca09adc3c5a3d844",
        })


@unittest.skipUnless(find_spec("pyarrow"), "materializer requires optional PyArrow")
class Materializer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from benchmark.v1 import materialize

        cls.m = materialize

    def test_index_order_groups_and_no_text_columns(self):
        import pyarrow.parquet as pq

        table = pq.read_table(INDEX)
        self.assertEqual(table.column_names, ["order", "dataset", "id", "source_row",
                                              "pair_id", "group_id", "row_sha256"])
        rows = table.to_pylist()
        self.assertEqual([r["order"] for r in rows], list(range(MANIFEST["answers"])))
        self.assertEqual(len({r["id"] for r in rows}), len(rows))
        self.assertEqual(len({r["pair_id"] for r in rows}), MANIFEST["unique_pairs"])
        start = 0
        for name, (size, _, _, _, pairs, groups) in COUNTS.items():
            part = rows[start:start + size]
            positions = [r["source_row"] for r in part]
            self.assertEqual(positions, sorted(set(positions)))
            self.assertEqual(len({r["pair_id"] for r in part}), pairs)
            self.assertEqual(len({r["group_id"] for r in part}), groups)
            for r in part:
                self.assertEqual(r["dataset"], name)
                self.assertTrue(r["id"].startswith(name + ":"))
                self.assertRegex(r["row_sha256"], r"^[0-9a-f]{64}$")
                for field in ("pair_id", "group_id"):
                    self.assertRegex(r[field], r"^[0-9a-f]{24}$")
            start += size
        self.assertEqual(start, len(rows))

    def test_repeated_sentences_cleanup_and_grouping(self):
        raw = dict(id="x", question="Q?", documents=["One", "Two"], generation_model_name="M",
                   response=" 🐝\tx.\n🐝 x. ", response_sentences=[("a", "🐝 x."), ("b", "🐝 x.")],
                   unsupported_response_sentence_keys=["b."], adherence_score=False)
        for name in ("techqa", "cuad"):
            row = self.m.normalize(name, raw)
            self.assertEqual(row["id"], f"{name}:x:M")
            self.assertEqual(row["context"], "One\n\nTwo")
            self.assertEqual(row["meta"]["units"], [[1, 5], [6, 10]])
            self.assertTrue(row["meta"]["key_cleanup"])
            self.assertEqual(row["labels"], [dict(start=6, end=10, text="🐝 x.", label=None)])
            other = self.m.normalize(name, dict(raw, question="Different?"))
            self.assertEqual(row["meta"]["group"] == other["meta"]["group"], name == "cuad")
        for change in (dict(unsupported_response_sentence_keys=["z"]),
                       dict(unsupported_response_sentence_keys=["b", "b."]),
                       dict(response_sentences=[("a", "🐝 x."), ("a.", "🐝 x.")]),
                       dict(adherence_score=0), dict(adherence_score=True),
                       dict(response="mismatch"), dict(response=raw["response"] + "!")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.m.normalize("techqa", dict(raw, **change))

    def test_trivia_votes_and_labels(self):
        raw = dict(question="Q?", article="Reading", model="M", source="example",
                   answer="A B C D", answer_sentence_list=["A", "B", "C", "D"],
                   sentence_level_majority_vote=["supports", "contradicts", "supplementary", "not-mentioned"],
                   response_level_label_binary=1, __index_level_0__=42)
        row = self.m.normalize("trivia", raw)
        self.assertEqual(row["id"], "trivia:42")
        self.assertEqual(row["labels"], [dict(start=2, end=3, text="B", label="contradiction"),
                                         dict(start=6, end=7, text="D", label="unsupported")])
        for change in (dict(response_level_label_binary=0), dict(article=" "),
                       dict(sentence_level_majority_vote=["supports"])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.m.normalize("trivia", dict(raw, **change))

    def test_missing_and_corrupt_sources_fail_offline(self):
        with tempfile.TemporaryDirectory() as work, patch.object(self.m, "urlopen") as network:
            directory = Path(work)
            spec = MANIFEST["sources"]["techqa"]
            with self.assertRaises(FileNotFoundError):
                self.m.build(directory, directory, offline=True)
            (directory / spec["filename"]).write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                self.m.build(directory, directory, offline=True)
            network.assert_not_called()
            for name in MANIFEST["files"]:
                self.assertFalse((directory / name).exists())

    def test_offline_assembly_if_cached(self):
        cache = ROOT / ".scratch/rag_candidates"
        if not all((cache / spec["filename"]).is_file() for spec in MANIFEST["sources"].values()):
            self.skipTest("local source cache unavailable")
        with tempfile.TemporaryDirectory() as work, patch.object(self.m, "urlopen") as network:
            test = self.m.build(work, cache, offline=True)
            network.assert_not_called()
            inputs = Path(work) / "inputs.jsonl"
            for path in (test, inputs):
                self.assertEqual(sha256(path.read_bytes()).hexdigest(), MANIFEST["files"][path.name])
            with test.open("rb") as full, inputs.open("rb") as blind:
                for name, (size, positives, sentences, errors, _, _) in COUNTS.items():
                    lines = [full.readline() for _ in range(size)]
                    shard = b"".join(lines)
                    spec = MANIFEST["sources"][name]
                    self.assertEqual(sha256(shard).hexdigest(), spec["normalized_sha256"])
                    original = ROOT / ".scratch/transfer_data" / f"{name}.jsonl"
                    if original.is_file():
                        self.assertTrue(shard == original.read_bytes(), f"{name} shard differs")
                    rows = list(map(json.loads, lines))
                    self.assertEqual(sum(r["meta"]["gold"] for r in rows), positives)
                    self.assertEqual(sum(len(r["meta"]["units"]) for r in rows), sentences)
                    self.assertEqual(sum(len(r["labels"]) for r in rows), errors)
                    for row in rows:
                        expected = {k: row[k] for k in ("id", "prompt", "context", "response")}
                        self.assertEqual(json.loads(blind.readline()), expected)
                self.assertFalse(full.read(1) or blind.read(1))


if __name__ == "__main__":
    unittest.main()
