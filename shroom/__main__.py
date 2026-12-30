"""One-GPU SHROOM-Visions and RAGTruth QA training, evaluation and prediction."""
import argparse
import json
from pathlib import Path

import torch

from .backbone import MODEL, REVISION
from .data import COUNTS, load_split
from .evaluation import evaluate
from .rag_data import load_rag, validate_rag
from .train import Recipe, fit, load, restore


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return n


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train", help="Train on train, choose epochs and thresholds on tune")
    train.add_argument("--model", default=MODEL, help="HF repository or local model folder")
    train.add_argument("--revision", help="Optional Hugging Face model revision")
    train.add_argument("--language", choices=COUNTS, default="en")
    train.add_argument("--task", choices=("vision", "rag"), default="vision")
    train.add_argument("--run", type=Path)
    train.add_argument("--epochs", type=positive, default=5, help="Total epochs, including warm-up")
    train.add_argument("--accum", type=positive, default=16)
    train.add_argument("--seed", type=int, default=13)
    train.add_argument("--single", action="store_true", help="Ablation: one copy of the answer")
    train.add_argument("--frozen", action="store_true", help="Ablation: no LoRA updates")
    train.add_argument("--no-types", action="store_true", help="Use a constant type instead of MLP")
    train.add_argument("--limit-train", type=positive)
    train.add_argument("--limit-tune", type=positive)
    train.add_argument("--resume", action="store_true", help="Resume at the last epoch boundary")

    val = sub.add_parser("eval", help="Evaluate a saved checkpoint without retuning")
    val.add_argument("--split", choices=("heldout", "tune", "dev", "test"))
    val.add_argument("--condition", choices=("correct", "no_image", "no_context", "shuffled"), default="correct")
    predict = sub.add_parser("predict", help="Predict custom JSONL with images or text contexts")
    predict.add_argument("--input", type=Path, required=True)
    predict.add_argument("--images", type=Path, help="Image directory for vision checkpoints only")
    for p in (val, predict):
        p.add_argument("--checkpoint", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--min-len", type=positive, default=3)
        p.add_argument("--merge-gap", type=int, default=2)
        filtering = p.add_mutually_exclusive_group()
        filtering.add_argument("--no-gates", action="store_true")
        filtering.add_argument("--topk-only", action="store_true",
                               help="Skip the response Gate and keep the checkpoint's top-k threshold")
    for p in (train, val):
        p.add_argument("--data", type=Path)
    for p in (train, val, predict):
        p.add_argument("--device", default="cuda:0")
    sub.add_parser("smoke", help="Offline CPU training and inference on a tiny random Gemma")
    return cli


def main():
    args = parser().parse_args()
    if args.command == "smoke":
        from tests.test_pipeline import smoke
        smoke()
        return
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA is unavailable. Check your GPU environment or run 'python -m shroom smoke'.")
        torch.cuda.set_device(device.index or 0)
        if not torch.cuda.is_bf16_supported():
            raise SystemExit("This training recipe requires CUDA with BF16 support.")
        print(f"GPU: {torch.cuda.get_device_name(device)}; torch {torch.__version__}", flush=True)
    if args.command == "train":
        revision = args.revision or (REVISION if args.model == MODEL else None)
        cfg = Recipe(model=args.model, revision=revision, language=args.language, task=args.task,
                     single=args.single, frozen=args.frozen, types=not args.no_types,
                     seed=args.seed, accum=args.accum, limit_train=args.limit_train,
                     limit_tune=args.limit_tune)
        if cfg.task == "rag":
            data = args.data or Path("data/ragtruth-qa")
            run = args.run or Path("runs/ragtruth-echo")
            train, tune = load_rag(data, "train"), load_rag(data, "dev")
            images = None
        else:
            data = args.data or Path("data")
            run = args.run or Path("runs/en-echo")
            train = load_split(data, args.language, "train")
            tune = load_split(data, args.language, "tune")
            images = data / "images"
        fit(cfg, train, tune, images, run, device, args.epochs, args.resume)
        return
    state = load(args.checkpoint)
    recipe = state["recipe"]
    rag = recipe.get("task") == "rag"
    if args.command == "eval":
        if rag:
            items = load_rag(args.data or Path("data/ragtruth-qa"), args.split or "dev")
            images = None
        else:
            data = args.data or Path("data")
            items = load_split(data, recipe["language"], args.split or "tune")
            images = data / "images"
        condition = args.condition
        if condition == ("no_image" if rag else "no_context"):
            raise SystemExit("Condition does not match the checkpoint task")
    else:
        items = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines()
                 if line.strip()]
        images, condition = args.images, "correct"
        if rag:
            validate_rag(items, labeled=False)
            items = [{k: r[k] for k in ("id", "context", "prompt", "response")} for r in items]
            images = None
        elif images is None:
            raise SystemExit("--images is required for a vision checkpoint")
    if not items or len({r["id"] for r in items}) != len(items):
        raise SystemExit("Expected nonempty JSONL with unique IDs.")
    if (args.out / "predictions.jsonl").exists():
        raise SystemExit(f"Predictions already exist in {args.out}. Use a fresh --out directory.")
    bb, head, types = restore(state, device)
    gates = dict(state["thresholds"])
    if args.no_gates or args.topk_only:
        gates["g_thr"] = 0.0
    if args.no_gates:
        gates["tau"] = 0.0
    report = evaluate(bb, head, types, items, images, gates, args.out,
                      single=recipe["single"], condition=condition, seed=recipe["seed"],
                      min_len=args.min_len, merge_gap=args.merge_gap)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
