"""Prepare SHROOM-Visions 2026 from https://helsinki-nlp.github.io/shroom/2026.

The English evaluation IDs in en_protocol.json are from sckwokyboom/
Vision-Hallucination-Detector, commit 3ac76c33326f42c298cd40137c295bc2c4f5acc7,
splits/en.eval_protocol.json (MIT, see THIRD_PARTY.md).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
import tempfile
import urllib.request
import zipfile
from contextlib import contextmanager
from pathlib import Path, PurePosixPath


BASE = "https://a3s.fi/mickusti-2007780-pub/"
ANNOTATIONS = "shroom-visions-data.zip"
IMAGES = "shroom-visions-images.tar.gz"
# Public 12 May 2026 release. The image digest is the object store's ETag.
ARCHIVES = {
    ANNOTATIONS: (3_902_416, "sha256", "e0d67d001bd335bd9df1ca94f4a24f016d5ccc97691828fc1d4d0948cab0b960"),
    IMAGES: (2_474_438_047, "md5", "5ff552f9458fa2bf667865041c72c3be"),
}
COUNTS = {
    "en": dict(train=3440, tune=202, heldout=157, test=1201),
    "fr": dict(train=3410, tune=357, test=1233),
    "it": dict(train=3417, tune=329, test=1254),
    "zh": dict(train=3438, tune=352, test=1210),
}


def _archive(root: Path, name: str) -> Path:
    """Validate local archives or resume a partial download on each invocation."""
    dst = root / name
    part = root / (name + ".part")
    size, algorithm, expected = ARCHIVES[name]
    source = dst if dst.is_file() else part
    if source == part:
        if part.is_symlink():
            raise ValueError(f"Refusing to write through a symlink: {part}")
        offset = part.stat().st_size if part.exists() else 0
        if offset < size:
            print(f"Downloading {name} ({offset:,} / {size:,} bytes). Rerun to resume.", flush=True)
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            request = urllib.request.Request(BASE + name, headers=headers)
            with urllib.request.urlopen(request, timeout=120) as response:
                # If the server ignores Range, restart instead of appending the full archive.
                if response.status == 206:
                    if not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                        raise ValueError(f"Unexpected byte range for {name}")
                    mode = "ab"
                elif response.status == 200:
                    mode = "wb"
                else:
                    raise ValueError(f"Unexpected HTTP status {response.status} for {name}")
                with part.open(mode) as out:
                    shutil.copyfileobj(response, out, length=1024**2)
    if source.stat().st_size != size:
        hint = "Rerun to resume" if source == part and source.stat().st_size < size else "Check the archive"
        raise ValueError(f"{hint}: {source} has {source.stat().st_size} bytes, expected {size}")
    digest = hashlib.new(algorithm, usedforsecurity=False)
    with source.open("rb") as f:
        for chunk in iter(lambda: f.read(1024**2), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Checksum mismatch: move {source} aside and rerun prepare")
    if source == part:
        part.replace(dst)
    return dst


@contextmanager
def _atomic(path: Path):
    """Do not leave a partial image or split under its final name."""
    f = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(f.name)
    try:
        with f:
            yield f
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _extract_images(archive: Path, dest: Path, wanted: set[str]) -> None:
    """Flatten the archive's wrapper directory without honoring paths or links."""
    dest.mkdir(parents=True, exist_ok=True)
    seen = set()
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts or "\\" in member.name:
                raise ValueError(f"Unsafe image path: {member.name}")
            name = path.name
            if name not in wanted:
                continue
            if name in seen or not member.isfile() or not (0 < member.size <= 256 * 1024**2):
                raise ValueError(f"Invalid or duplicate image: {member.name}")
            seen.add(name)
            with tar.extractfile(member) as src, _atomic(dest / name) as out:
                shutil.copyfileobj(src, out)
                if out.tell() != member.size:
                    raise ValueError(f"Truncated image: {name}")
    if missing := wanted - seen:
        raise ValueError(f"{len(missing)} images missing in archive, including {min(missing)}")


def _read_rows(stream, language: str, *, labeled: bool) -> list[dict]:
    rows = []
    seen = set()
    for line in stream:
        if not line.strip():
            continue
        row = json.loads(line)
        name, uid = row["image_name"], row["id"]
        if not name or Path(name).name != name or name == ".." or "\\" in name:
            raise ValueError(f"Invalid image name: {name!r}")
        if uid in seen or row["language"] != language:
            raise ValueError(f"Unexpected language or duplicate ID: {uid}")
        seen.add(uid)
        if not isinstance(row["response"], str) or not isinstance(row["prompt"], str):
            raise ValueError(f"Invalid prompt or response: {uid}")
        if labeled:
            for label in row["labels"]:
                if not 0 <= label["start"] < label["end"] <= len(row["response"]):
                    raise ValueError(f"Invalid character offsets: {uid}")
        rows.append(row)
    return rows


def _is_dev(image: str) -> bool:
    digest = hashlib.md5(f"13:{image}".encode(), usedforsecurity=False).digest()
    return int.from_bytes(digest[:4], "big") / 2**32 < 0.1


def _partition(train: list[dict], test: list[dict], language: str) -> dict[str, list]:
    splits = {split: [] for split in COUNTS[language]}
    splits["test"] = test
    if language == "en":
        protocol = json.loads(Path(__file__).with_name("en_protocol.json").read_text(encoding="utf-8"))
        tune, heldout = set(protocol["tune_dev"]), set(protocol["heldout"])
        dev = {r["id"] for r in train if _is_dev(r["image_name"])}
        if tune & heldout or tune | heldout != dev:
            raise ValueError("English IDs do not match the published evaluation protocol")
    else:
        tune = {r["id"] for r in train if _is_dev(r["image_name"])}
        heldout = set()
    for row in train:
        split = "heldout" if row["id"] in heldout else "tune" if row["id"] in tune else "train"
        splits[split].append(row)
    images = set()
    for split, rows in splits.items():
        names = {r["image_name"] for r in rows}
        if overlap := images & names:
            raise ValueError(f"Image leakage in {language}/{split}: {min(overlap)}")
        images.update(names)
        expected = COUNTS[language][split]
        if len(rows) != expected:
            raise ValueError(f"{language}/{split}: expected {expected} examples, got {len(rows)}")
    return splits


def load_split(root: str | Path, language: str, split: str) -> list[dict]:
    """Read original records, preserving Unicode offsets and all whitespace."""
    if split not in COUNTS.get(language, {}):
        raise ValueError(f"No {language}/{split} split. Only English has a separate heldout split.")
    path = Path(root) / language / f"{split}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run python -m shroom.data prepare --root {root} --language {language}")
    with path.open("rb") as f:
        return _read_rows(f, language, labeled=split != "test")


def prepare(root: str | Path, language: str = "en", annotations_only: bool = False) -> None:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    languages = tuple(COUNTS) if language == "all" else (language,)
    wanted = set()
    with zipfile.ZipFile(_archive(root, ANNOTATIONS)) as z:
        for lang in languages:
            if lang not in COUNTS:
                raise ValueError(f"Unsupported language: {lang}")
            with z.open(f"distrib/shroom-vision.train.{lang}.labeled.jsonl") as stream:
                train = _read_rows(stream, lang, labeled=True)
            with z.open(f"distrib/shroom-vision.test.{lang}.unlabeled.jsonl") as stream:
                test = _read_rows(stream, lang, labeled=False)
            splits = _partition(train, test, lang)
            (root / lang).mkdir(exist_ok=True)
            for split, rows in splits.items():
                with _atomic(root / lang / f"{split}.jsonl") as out:
                    for row in rows:
                        out.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
                        wanted.add(row["image_name"])
                print(f"{lang}/{split}: {len(rows)} examples, {len({r['image_name'] for r in rows})} images")
    if not annotations_only:
        dest = root / "images"
        if not all(p.is_file() and p.stat().st_size for p in (dest / name for name in wanted)):
            _extract_images(_archive(root, IMAGES), dest, wanted)
        print(f"Ready: {len(wanted)} images in {dest}")


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=["prepare"])
    cli.add_argument("--root", type=Path, default=Path("data"))
    cli.add_argument("--language", choices=[*COUNTS, "all"], default="en")
    cli.add_argument("--annotations-only", action="store_true", help="Skip the 2.47 GB image archive")
    args = cli.parse_args()
    prepare(args.root, args.language, args.annotations_only)


if __name__ == "__main__":
    main()
