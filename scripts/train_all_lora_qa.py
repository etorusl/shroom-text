"""Start the all-layer BiGRU run from clean Gemma on the frozen RAGTruth QA split."""
import argparse
from dataclasses import asdict
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.guardian_gate import digest
from scripts.train_fresh_ragtruth import check_types, datasets
from scripts.train_guardian_binary import fingerprint, peak, write_json
from scripts.train_rag_mix import THRESHOLDS
from shroom.backbone import REVISION, prepare
from shroom.evaluation import locate, location_scores, predictions, write_jsonl
from shroom.expanded_lora import expand, features, group_names
from shroom.guardian_binary import configure_attention
from shroom.scoring import tune_thresholds
from shroom.span_types import TypeData, classifier
from shroom.train import Recipe, build, load, save, train_epoch

ARCHITECTURE = "all_lora_bigru"


def text_features(bb, prepared):
    inputs = prepared.inputs
    mm = inputs.get("mm_token_type_ids")
    if not inputs["attention_mask"].all() or (mm is not None and mm.any()):
        raise ValueError("Expected unpadded text")
    return features(bb, inputs["input_ids"].to(bb.device), prepared.review,
                    checkpointing=any(m.up.requires_grad for m in bb.adapters.values()))


def smoke_subset(processor, rows, size):
    """Include both maxima. The last two train positions occur after two AdamW steps in epoch 2."""
    def length(row):
        return prepare(processor, row, None, False, False).inputs["input_ids"].shape[1]

    largest = max(rows, key=length)
    widest = max(rows, key=lambda row: len(row["response"]))
    required = [largest] if largest is widest else [widest, largest]
    keep = {r["id"] for r in required}
    subset = [r for r in rows if r["id"] not in keep][:size-len(required)] + required
    if len(subset) != size:
        raise ValueError("Unexpected QA smoke size")
    return subset, length(largest)


def setup(cfg, device):
    # Initialize the BiGRU before drawing the extra low-rank matrices.
    bb, head = build(cfg, device)
    meta = expand(bb)
    if (meta["layers"] != 48 or meta["adapters"] != 328 or not hasattr(head, "gru")
            or meta["rank"] != 32 or meta["alpha"] != 64 or meta["lora_params"] != 131_137_536
            or any(p.requires_grad for p in head.types.parameters())
            or torch.stack([m.up.detach().count_nonzero() for m in bb.adapters.values()]).any()):
        raise RuntimeError("Expected a fresh BiGRU and 328 zero-delta adapters")
    configure_attention(bb)
    bb.features = partial(text_features, bb)
    bb.mode(training=True)
    if {id(p) for p in bb.model.parameters() if p.requires_grad} != {id(p) for p in bb.weights().values()}:
        raise RuntimeError("Only LoRA parameters should be trainable in Gemma")
    bb.mode(training=False)
    return bb, head, meta


def joint_norms(bb, head):
    # The first joint step changes the zero-initialized up matrices. At the
    # second step gradients should also reach the randomly initialized downs.
    norms = {}
    for group, names in group_names(bb).items():
        for side in ("down", "up"):
            params = [getattr(bb.adapters[name], side) for name in names]
            if not params or any(p.grad is None for p in params):
                raise ValueError(f"Missing adapter gradients in {group}.{side}")
            norms[f"{group}.{side}"] = torch.stack([p.grad.norm() for p in params]).norm().item()
    norms["gru"] = torch.stack([p.grad.norm() for p in head.gru.parameters()]).norm().item()
    if any(not math.isfinite(n) or n <= 0 for n in norms.values()):
        raise ValueError(f"Nonfinite or missing joint gradients {norms}")
    return norms


def fit_epoch(run, bb, head, opt, train, cfg, epoch, collection, order):
    updates = 0
    steps = math.ceil(len(train) / cfg.accum)
    norms = {}

    def before_step(_optimizer, _args, _kwargs):
        nonlocal updates
        if epoch > 1 and updates == 1:
            norms.update(joint_norms(bb, head))
            print("joint_gradients", epoch, norms, flush=True)
        updates += 1
        if updates == 1 or updates % 10 == 0 or updates == steps:
            write_json(run/"progress.json", dict(phase="qa_train", epoch=epoch, epoch_step=updates,
                       epoch_steps=steps, count=min(updates*cfg.accum, len(train)), n=len(train),
                       timestamp=time.time(), peak_reserved_gib=peak()))

    handle = opt.register_step_pre_hook(before_step)
    try:
        losses = train_epoch(bb, head, opt, train, None, cfg, epoch, collection, order)
    finally:
        handle.remove()
    if updates != steps or (epoch > 1 and not norms) or not all(math.isfinite(x) for x in losses.values()):
        raise RuntimeError("Incomplete QA epoch or nonfinite losses")
    return losses, norms


def run(args):
    started = time.monotonic()
    run = args.run
    run.mkdir(exist_ok=True, parents=True, mode=0o700)
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    if torch.cuda.device_count() != 1 or gpu != "GPU-" + str(torch.cuda.get_device_properties(0).uuid):
        raise RuntimeError("Expected one GPU selected by UUID")
    free, total = torch.cuda.mem_get_info()
    if free < 58 * 2**30:
        raise RuntimeError("Insufficient GPU memory")
    torch.cuda.set_per_process_memory_fraction(min(.84, (free - 6 * 2**30)/total))
    device = torch.device("cuda:0")
    smoke = args.smoke
    epochs = 2 if smoke else 5
    cfg = Recipe(rank=32, task="rag", revision=REVISION)
    train, dev, _, data_hash = datasets(False)
    del _
    torch.manual_seed(cfg.seed)
    bb, head, meta = setup(cfg, device)
    sizes = {}
    if smoke:
        train, sizes["longest_train"] = smoke_subset(bb.processor, train, 64)
        dev, sizes["longest_dev"] = smoke_subset(bb.processor, dev, 16)
        data_hash = hashlib.sha256(json.dumps([train, dev], sort_keys=True).encode()).hexdigest()
        print("QA_SMOKE_MAX_TOKENS", sizes, flush=True)
    config = dict(architecture=ARCHITECTURE, smoke=smoke, source=None, gpu=gpu, pretrained=cfg.model,
                  recipe=asdict(cfg), n=len(train), n_dev=len(dev), epochs=epochs, expanded=meta,
                  adapters=meta["adapters"], layers=meta["layers"], data_hash=data_hash,
                  rank=meta["rank"], alpha=meta["alpha"], lora_params=meta["lora_params"],
                  selection="last_joint" if smoke else "dev_pre_cleanup_iou", **sizes,
                  code={p.name:digest(p) for p in (Path(__file__), ROOT/"shroom/expanded_lora.py",
                        ROOT/"shroom/train.py", ROOT/"shroom/backbone.py", ROOT/"shroom/locator.py")})
    config = json.loads(json.dumps(config))
    initial = dict(gru=fingerprint(head.gru.state_dict()), lora=fingerprint(bb.weights()),
                   types=fingerprint(head.types.state_dict()), locator=fingerprint(head.state_dict()))
    for name, data in [("config.json", config), ("initial.json", initial)]:
        path = run/name
        if path.exists() and json.loads(path.read_text()) != data:
            raise ValueError(f"QA inputs or initialization changed in {path}")
        write_json(path, data)
    print("CLEAN_GEMMA", cfg.model, len(train), len(dev), meta, flush=True)
    opt = torch.optim.AdamW([dict(params=[p for p in head.parameters() if p.requires_grad], lr=cfg.lr_locator),
                             dict(params=list(bb.weights().values()), lr=cfg.lr_lora)])
    last, best = run/"last.pt", run/"best.pt"
    rng = np.random.default_rng(cfg.seed)
    history, best_iou = [], -1.
    types = type_report = None
    if last.exists():
        prev = load(last)
        if (prev["config"] != config or prev["initial"] != initial or prev["epoch"] != len(prev["history"])
                or prev["metrics"] != prev["history"][-1] or not best.exists()):
            raise ValueError("Bad QA resume state")
        bb.restore(prev["lora"])
        head.load_state_dict(prev["locator"])
        opt.load_state_dict(prev["optimizer"])
        history, best_iou = prev["history"], prev["best_iou"]
        types, type_report = prev["classifier"], prev["type_report"]
        torch.set_rng_state(prev["rng"])
        torch.cuda.set_rng_state(prev["cuda_rng"], device)
        for record in history:
            if hashlib.sha256(rng.permutation(len(train)).tobytes()).hexdigest() != record["order"]:
                raise RuntimeError("QA example order changed")
        print("QA_RESTORED", len(history), "AdamW", len(opt.state), flush=True)
        del prev
    for epoch in range(len(history)+1, epochs+1):
        start = time.monotonic()
        collection = TypeData(categories=cfg.categories) if epoch == 1 else None
        order = rng.permutation(len(train))
        losses, norms = fit_epoch(run, bb, head, opt, train, cfg, epoch, collection, order)
        if (fingerprint(head.gru.state_dict()) == initial["gru"]
                or fingerprint(head.types.state_dict()) != initial["types"]
                or (fingerprint(bb.weights()) == initial["lora"]) != (epoch == 1)):
            raise ValueError("Expected BiGRU warm-up followed by joint training")
        if collection is not None:
            check_types(collection, cfg.seed)
            with torch.random.fork_rng(devices=[device]):
                types, type_report = collection.train(device, cfg.seed)
            del collection
        write_json(run/"progress.json", dict(phase="qa_dev", epoch=epoch, n=len(dev), timestamp=time.time()))
        raws = locate(bb, head, dev, None)
        tuned = tune_thresholds(dev, raws)
        gates = {k:tuned[k] for k in ("g_thr", "tau")}
        before = location_scores(dev, predictions(dev, raws, **gates, postprocess=False))
        after = location_scores(dev, predictions(dev, raws, **gates))
        report = dict(epoch=epoch, thresholds=gates, train_loss=losses, tune=before, tune_post=after,
                      order=hashlib.sha256(order.tobytes()).hexdigest(), joint_gradients=norms,
                      seconds=time.monotonic()-start, peak_reserved_gib=peak())
        print("QA_DEV", epoch, before["iou"], gates, flush=True)
        history.append(report)
        state = dict(recipe=asdict(cfg), architecture=ARCHITECTURE, expanded=meta, data_hash=data_hash,
                     epoch=epoch, thresholds=THRESHOLDS, ragtruth_thresholds=gates, smoke=smoke,
                     locator=head.state_dict(), lora={k:v.detach() for k,v in bb.weights().items()},
                     classifier=types, type_report=type_report, metrics=report)
        if smoke or before["iou"] > best_iou:
            best_iou = before["iou"]
            save(best, state)
            write_jsonl(run/"best_tune.raw.jsonl", raws)
        save(last, dict(state, config=config, initial=initial, optimizer=opt.state_dict(), history=history,
                        best_iou=best_iou, rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(device)))
        write_jsonl(run/"history.jsonl", history)
    saved = load(best)
    chosen = history[-1] if smoke else max(history, key=lambda x:x["tune"]["iou"])
    if (saved["metrics"] != chosen or saved["data_hash"] != data_hash or saved["expanded"] != meta
            or saved["thresholds"] != THRESHOLDS or saved["architecture"] != ARCHITECTURE
            or saved["smoke"] != smoke or saved["recipe"] != asdict(cfg)):
        raise ValueError("RAGTruth selection mismatch")
    bb.restore(saved["lora"])
    head.load_state_dict(saved["locator"])
    mlp = classifier(bb.hidden, n_types=2).to(device).eval()
    mlp.load_state_dict(saved["classifier"])
    if (fingerprint(bb.weights()) != fingerprint(saved["lora"])
            or fingerprint(head.state_dict()) != fingerprint(saved["locator"])
            or fingerprint(mlp.state_dict()) != fingerprint(saved["classifier"])
            or fingerprint(head.gru.state_dict()) == initial["gru"]
            or fingerprint(head.types.state_dict()) != initial["types"]):
        raise ValueError("Reloaded QA weights failed integrity verification")
    write_json(run/"complete.json", dict(config, status="complete", best_sha256=digest(best),
               best_epoch=saved["epoch"], reload_verified=True, best_dev_iou=chosen["tune"]["iou"],
               best_lora_updated=fingerprint(bb.weights()) != initial["lora"],
               steps=epochs*math.ceil(len(train)/cfg.accum), joint_gradients=history[-1]["joint_gradients"],
               peak_reserved_gib=peak(), seconds_this_session=time.monotonic()-started))
    write_json(run/"progress.json", dict(phase="complete", epoch=epochs, timestamp=time.time()))
    print("RAGTRUTH_DONE", saved["epoch"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        run(parser.parse_args())
