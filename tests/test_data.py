"""Network-free checks for the SHROOM-Visions data pipeline."""
import hashlib
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from shroom import data


class DataTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_published_protocol(self):
        path = Path(data.__file__).with_name("en_protocol.json")
        protocol = json.loads(path.read_text(encoding="utf-8"))
        tune, heldout = set(protocol["tune_dev"]), set(protocol["heldout"])
        self.assertEqual((len(tune), len(heldout)), (202, 157))
        self.assertFalse(tune & heldout)
        self.assertIn("train-en-10120", tune)
        self.assertIn("train-en-9922", heldout)
        self.assertTrue(data._is_dev("5385707185_04d9bcb638_o.jpg"))

    def test_original_offsets_and_unlabeled_test(self):
        d = self.root / "fr"
        d.mkdir()
        row = dict(id="x", image_name="a.jpg", language="fr", prompt="?", response=" e\u0301\n")
        (d / "test.jsonl").write_text(json.dumps(row), encoding="utf-8")
        self.assertEqual(data.load_split(self.root, "fr", "test"), [row])
        row["labels"] = [dict(start=1, end=3, prob=1.0, label="other")]
        (d / "train.jsonl").write_text(json.dumps(row), encoding="utf-8")
        self.assertEqual(data.load_split(self.root, "fr", "train"), [row])
        with self.assertRaisesRegex(ValueError, "heldout"):
            data.load_split(self.root, "fr", "heldout")

    def test_image_overlap_is_detected(self):
        counts = {"fr": dict(train=1, tune=0, test=1)}
        rows = [dict(id="r", image_name="a.jpg")]
        with patch.dict(data.COUNTS, counts), patch.object(data, "_is_dev", return_value=False):
            with self.assertRaisesRegex(ValueError, "Image leakage"):
                data._partition(rows, [dict(id="s", image_name="a.jpg")], "fr")

    def test_incomplete_download_can_resume_and_be_reused(self):
        expected = b"abcdef"
        archive = self.root / data.ANNOTATIONS
        part = self.root / (data.ANNOTATIONS + ".part")
        meta = (len(expected), "sha256", hashlib.sha256(expected).hexdigest())
        first = io.BytesIO(expected[:2])
        first.status = 200
        second = io.BytesIO(expected[2:])
        second.status = 206
        second.headers = {"Content-Range": "bytes 2-5/6"}
        with patch.dict(data.ARCHIVES, {data.ANNOTATIONS: meta}), patch(
            "urllib.request.urlopen", side_effect=[first, second]
        ) as download:
            with self.assertRaisesRegex(ValueError, "resume"):
                data._archive(self.root, data.ANNOTATIONS)
            self.assertFalse(archive.exists())
            self.assertEqual(part.read_bytes(), expected[:2])
            self.assertEqual(data._archive(self.root, data.ANNOTATIONS).read_bytes(), expected)
            self.assertEqual(download.call_args.args[0].get_header("Range"), "bytes=2-")
            self.assertFalse(part.exists())
            self.assertEqual(data._archive(self.root, data.ANNOTATIONS), archive)
            self.assertEqual(download.call_count, 2)
            archive.write_bytes(b"badzip")
            with self.assertRaisesRegex(ValueError, "Checksum"):
                data._archive(self.root, data.ANNOTATIONS)

    def _tar(self, name, symlink=False):
        path = self.root / "images.tar.gz"
        with tarfile.open(path, "w:gz") as archive:
            member = tarfile.TarInfo(name)
            if symlink:
                member.type = tarfile.SYMTYPE
                member.linkname = "/outside"
                archive.addfile(member)
            else:
                member.size = 3
                archive.addfile(member, io.BytesIO(b"pic"))
        return path

    def test_only_requested_images_are_extracted(self):
        dest = self.root / "images"
        archive = self._tar("shroom-vis-images/example.jpg")
        data._extract_images(archive, dest, {"example.jpg"})
        self.assertEqual((dest / "example.jpg").read_bytes(), b"pic")
        with self.assertRaisesRegex(ValueError, "missing"):
            data._extract_images(archive, dest, {"absent.jpg"})

    def test_invalid_tar_members_are_rejected(self):
        dest = self.root / "images"
        for name, symlink in [("../x.jpg", False), ("/tmp/x.jpg", False), ("images/x.jpg", True)]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                data._extract_images(self._tar(name, symlink), dest, {"x.jpg"})
            self.assertFalse((dest / "x.jpg").exists())
            self.assertFalse((self.root / "x.jpg").exists())


if __name__ == "__main__":
    unittest.main()
