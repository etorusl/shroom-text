"""Read text-only RAGTruth QA examples without normalizing character offsets."""
from __future__ import annotations

import json
from pathlib import Path


def _source_id(item: dict) -> str:
    meta = item.get("meta")
    source = meta.get("source_id") if isinstance(meta, dict) else None
    if not isinstance(source, str) or not source.strip() or source != source.strip():
        raise ValueError(f"{item.get('id')}: invalid meta.source_id")
    return source


def _validate_labels(item: dict) -> None:
    uid, response = item["id"], item["response"]
    if not isinstance(item.get("labels"), list):
        raise ValueError(f"{uid}: expected a labels list")
    targets = {}
    for index, span in enumerate(item["labels"]):
        where = f"{uid}: labels[{index}]"
        if not isinstance(span, dict):
            raise ValueError(f"{where} must be an object")
        start, end = span.get("start"), span.get("end")
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(response):
            raise ValueError(f"{where}: invalid character offsets")
        text = response[start:end]
        if not text.strip() or span.get("text", text) != text:
            raise ValueError(f"{where}: text mismatch or whitespace-only span")
        label = span.get("label")
        if label not in ("contradiction", "unsupported"):
            raise ValueError(f"{where}: unknown label {label!r}")
        prob = span.get("prob", 1.0)
        if type(prob) not in (int, float) or not 0 <= prob <= 1:
            raise ValueError(f"{where}: invalid prob")
        # RAGTruth includes nested spans and repeated annotations with differing
        # implicit_true flags. Neither changes the per-span target.
        if targets.setdefault((start, end), label) != label:
            raise ValueError(f"{where}: conflicting types for identical offsets")


def validate_rag(items: list[dict], labeled: bool = True) -> list[dict]:
    """Validate in place without modifying text. Predict only needs the four strings."""
    if not isinstance(items, list) or not items:
        raise ValueError("Expected a non-empty list of RAG examples")
    seen = set()
    for i, item in enumerate(items, 1):
        if not isinstance(item, dict):
            raise ValueError(f"Row {i}: expected a JSON object")
        for field in ("id", "prompt", "context", "response"):
            value = item.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Row {i}: missing or blank {field}")
        uid = item["id"]
        if uid != uid.strip() or uid in seen:
            raise ValueError(f"Row {i}: invalid or duplicate id {uid!r}")
        seen.add(uid)
        if labeled:
            _source_id(item)
            _validate_labels(item)
    return items


def load_rag(root: Path, split: str) -> list[dict]:
    """All three prepared RAGTruth QA splits, including test, are labeled."""
    if split not in ("train", "dev", "test"):
        raise ValueError(f"Unknown RAG split {split!r}")
    path = Path(root) / f"{split}.jsonl"
    rows = []
    with path.open(encoding="utf-8") as file:
        for number, line in enumerate(file, 1):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: {exc.msg}") from exc
    try:
        return validate_rag(rows)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def ensure_disjoint(train: list[dict], dev: list[dict]) -> None:
    """Never split answers to one source across training and evaluation."""
    shared = {_source_id(row) for row in train} & {_source_id(row) for row in dev}
    if shared:
        raise ValueError(f"RAG source_id leakage: {len(shared)} shared, including {min(shared)!r}")
