"""Recreate the original 512/64 SHROOM pilot in its original order, without heldout."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shroom.data import load_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "data-pilot")
    args = parser.parse_args()
    pilot = json.loads((ROOT / "output/analysis/everest-pilot.json").read_text())
    files = {}
    for split, size in (("train", 512), ("tune", 64)):
        pool = {r["id"]: r for r in load_split(args.data, "en", split)}
        ids = pilot[split + "_ids"]
        if len(set(ids)) != size or len(ids) != size:
            raise ValueError(f"Unexpected pilot size for {split}")
        rows = [pool[uid] for uid in ids]
        for row in rows:
            image = args.data / "images" / row["image_name"]
            if not image.is_file():
                raise FileNotFoundError(image)
        files[split] = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out / "images").symlink_to((args.data / "images").resolve(), target_is_directory=True)
    (args.out / "en").mkdir()
    for split, content in files.items():
        (args.out / "en" / f"{split}.jsonl").write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
