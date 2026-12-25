"""One-device training with a decoder warm-up, followed by joint LoRA updates."""
import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .backbone import MODEL, TAPS, Backbone
from .evaluation import locate, location_scores, predictions, write_jsonl
from .locator import Locator, loss
from .scoring import CATS, RAG_CATS, tune_thresholds
from .rag_data import ensure_disjoint
from .span_types import TypeData, classifier


@dataclass(frozen=True)
class Recipe:
    model: str = MODEL
    revision: str | None = None
    language: str = "en"
    single: bool = False
    frozen: bool = False
    types: bool = True
    seed: int = 13
    accum: int = 16
    limit_train: int | None = None
    limit_tune: int | None = None
    taps: tuple = TAPS
    rank: int = 16
    dim: int = 768
    lr_locator: float = 3e-4
    lr_lora: float = 1e-4
    task: str = "vision"

    @property
    def categories(self):
        return RAG_CATS if self.task == "rag" else CATS


def build(cfg, device):
    bb = Backbone.load(cfg.model, device, cfg.revision, cfg.taps, cfg.rank)
    head = Locator(bb.hidden, len(cfg.taps), cfg.dim, n_types=len(cfg.categories)).to(device)
    print(f"device={device} hidden={bb.hidden} heads={sum(p.numel() for p in head.parameters()):,}"
          f" lora={sum(p.numel() for p in bb.weights().values()):,}"
          f" in {len(bb.adapters)} projections", flush=True)
    return bb, head


def save(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def restore(state, device):
    cfg = Recipe(**state["recipe"])
    bb, head = build(cfg, device)
    bb.restore(state["lora"])
    head.load_state_dict(state["locator"])
    types = None
    if state["classifier"] is not None:
        types = classifier(bb.hidden, n_types=len(cfg.categories)).to(device).eval()
        types.load_state_dict(state["classifier"])
    return bb, head, types


def train_epoch(bb, head, optimizer, train, images, cfg, epoch, type_data, order):
    update = epoch > 1 and not cfg.frozen
    bb.mode(training=update, enabled=update)
    head.train()
    optimizer.zero_grad(set_to_none=True)
    totals = {}
    params = [p for group in optimizer.param_groups for p in group["params"] if p.requires_grad]
    start = time.monotonic()
    batches = bb.training_batches((train[i] for i in order), images, cfg.single)
    for step, (item, h, offsets) in enumerate(batches):
        # Correct normalization for a final group shorter than accum.
        group_size = min(cfg.accum, len(train) - (step // cfg.accum) * cfg.accum)
        if type_data is not None:
            type_data.add(item, h, offsets)
        z = head(h, offsets, len(item["response"]))
        value, terms = loss(z, item["labels"])
        (value / group_size).backward()
        for name, term in dict(total=value.detach(), **terms).items():
            totals[name] = totals.get(name, 0) + term
        if (step + 1) % cfg.accum == 0 or step + 1 == len(train):
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if (step + 1) % 100 == 0 or step + 1 == len(train):
            print(f"epoch={epoch} train={step+1}/{len(train)} lora={update} "
                  f"loss={totals['total'].item()/(step+1):.4f} "
                  f"elapsed={time.monotonic()-start:.1f}s", flush=True)
    return {k: v.item() / len(train) for k, v in totals.items()}


def fit(cfg: Recipe, train: list, tune: list, images: Path | None, run: Path,
        device: torch.device, epochs: int, resume=False):
    if min(cfg.accum, epochs) < 1:
        raise ValueError("accum and epochs must be positive")
    if cfg.task not in ("vision", "rag") or (cfg.task == "rag") != (images is None):
        raise ValueError("Provide the image directory for vision only")
    if cfg.task == "rag":
        ensure_disjoint(train, tune)
    elif {r["image_name"] for r in train} & {r["image_name"] for r in tune}:
        raise ValueError("Image overlap between train and tune")
    train = [r for r in train if r["response"].strip()][:cfg.limit_train]
    tune = tune[:cfg.limit_tune]
    if not train or not tune:
        raise ValueError("Training and validation data must be nonempty")
    groups = {r["meta"]["source_id"] if cfg.task == "rag" else r["image_name"]
              for r in train if r["labels"]}
    if cfg.types and len(groups) < 2:
        raise ValueError("Type training needs spans from >=2 sources. Use more rows or --no-types.")
    if images is not None:
        for item in train + tune:
            if item["response"].strip() and not (images / item["image_name"]).is_file():
                raise FileNotFoundError(f"Missing image {item['image_name']} under {images}")
    fingerprint = hashlib.sha256(json.dumps([train, tune], sort_keys=True).encode()).hexdigest()
    run.mkdir(parents=True, exist_ok=True)
    last = run / "last.pt"
    best = run / "best.pt"
    if not resume and (last.exists() or best.exists()):
        raise FileExistsError(f"Checkpoints already in {run}. Choose a new run or pass --resume.")
    if resume and not (last.exists() and best.exists()):
        raise FileNotFoundError("Resuming requires both last.pt and best.pt")
    old = load(last) if resume else None
    if old and (Recipe(**old["recipe"]) != cfg or old["data_hash"] != fingerprint):
        raise ValueError("Recipe or data changed. Use the same options and splits for --resume.")
    if old and (old["cuda_rng"] is not None) != (device.type == "cuda"):
        raise ValueError("Resume on the same device type (CPU or CUDA) as the initial run")
    if old and epochs <= old["epoch"]:
        raise ValueError(f"Already completed {old['epoch']} epochs, increase --epochs to continue")
    torch.manual_seed(cfg.seed)
    bb, head = build(cfg, device)
    opt = torch.optim.AdamW([
        {"params": [p for p in head.parameters() if p.requires_grad], "lr": cfg.lr_locator},
        {"params": list(bb.weights().values()), "lr": cfg.lr_lora},
    ])
    history = []
    best_iou = -1
    type_state = type_report = None
    if old:
        bb.restore(old["lora"])
        head.load_state_dict(old["locator"])
        opt.load_state_dict(old["optimizer"])
        type_state, type_report = old["classifier"], old["type_report"]
        history, best_iou = old["history"], old["best_iou"]
        torch.set_rng_state(old["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(old["cuda_rng"], device)
        del old

    print(f"train={len(train)} tune={len(tune)} seed={cfg.seed} single={cfg.single}", flush=True)
    rng = np.random.default_rng(cfg.seed)
    for _ in history:
        rng.permutation(len(train))  # Restore the published epoch ordering on resume.
    for epoch in range(len(history) + 1, epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start = time.monotonic()
        type_data = TypeData(categories=cfg.categories) if cfg.types and epoch == 1 else None
        losses = train_epoch(bb, head, opt, train, images, cfg, epoch, type_data,
                             rng.permutation(len(train)))
        if type_data is not None:
            # Keep the locator's RNG stream independent of the supervised type MLP.
            with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                type_state, type_report = type_data.train(device, cfg.seed)
            print(f"type classifier: {type_report}", flush=True)
            del type_data
        raws = locate(bb, head, tune, images, single=cfg.single)
        tuned = tune_thresholds(tune, raws)
        gates = {key: tuned[key] for key in ("tau", "g_thr")}
        before = location_scores(tune, predictions(tune, raws, **gates, postprocess=False))
        after = location_scores(tune, predictions(tune, raws, **gates))
        report = {"epoch": epoch, "train_loss": losses, "thresholds": gates, "tune": before,
                  "tune_post": after, "seconds": time.monotonic() - start}
        if device.type == "cuda":
            report["peak_allocated_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
        print(json.dumps(report, allow_nan=False), flush=True)
        history.append(report)
        state = dict(recipe=asdict(cfg), data_hash=fingerprint, epoch=epoch, thresholds=gates,
                     locator=head.state_dict(), lora={k: v.detach() for k,v in bb.weights().items()},
                     classifier=type_state, type_report=type_report, metrics=report)
        if before["iou"] > best_iou:
            best_iou = before["iou"]
            save(best, state)
            write_jsonl(run / "best_tune.raw.jsonl", raws)
        state.update(optimizer=opt.state_dict(), history=history, best_iou=best_iou,
                     rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)
        save(last, state)
        write_jsonl(run / "history.jsonl", history)
    print(f"Best tune IoU before cleanup: {best_iou:.6f} -> {best}", flush=True)
    return history
