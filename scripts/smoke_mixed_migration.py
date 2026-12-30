"""Verify the frozen Mixed step 2271 on another H100, without saving any weights.

The real continuation still needs to finish the evaluation pending at step 2271.
This process tests its next optimizer update in memory and exits.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import train_mixed_curve as curve
from scripts import train_rag_mix as mix

STEP = 2271
LAST_SHA = "18ca6da57156932782472439783c9fe55ca7d972ab0a25e347bc1256d981aadc"
NEXT_SHA = "c7df004a3bf6ff7f67dc22353f2dc878fa2fe22545f05733393a0e8bd5b9aa82"


def next_group(state, sets):
    cfg = state["config"]
    if (state["step"] != STEP or state["epoch"] != 3 or state["epoch_count"] != 4048
            or state["count"] != 20189 or cfg["accum"] != 16 or cfg["smoke"]
            or state["history"][-1]["step"] != 2018 or state["best_step"] != 2018
            or curve.schedule(False).get(STEP) != (3, 1)
            or cfg["thresholds"] != mix.THRESHOLDS
            or (len(sets["train"]), len(sets["dev"])) != (16141, 2129)):
        raise ValueError("Unexpected Mixed checkpoint or data")
    rows = curve.order(sets["train"], state["epoch"])
    start = state["epoch_count"]
    if (curve.keyhash(rows) != cfg["orders"]["3"]
            or start != (STEP - 2*curve.START)*curve.ACCUM
            or state["processed"] != cfg["train_tokens"] + sum(r["n"] for r in rows[:start])):
        raise ValueError("Training order or cursor mismatch")
    group = rows[start:start+curve.ACCUM]
    if len(group) != 16 or curve.keyhash(group) != NEXT_SHA:
        raise ValueError("Expected the original batch for step 2272")
    return group


def check_rng(cpu, cuda, device):
    if not torch.equal(cpu, torch.get_rng_state()) or not torch.equal(cuda, torch.cuda.get_rng_state(device)):
        raise ValueError("Restored RNG state mismatch")


def main(run, out):
    run, out = run.resolve(), out.resolve()
    if out.is_relative_to(run) or out.suffix != ".json" or out.exists():
        raise ValueError("Choose a new JSON path outside the training directory")
    checkpoint = run/"last.pt"
    if mix.digest(checkpoint) != LAST_SHA:
        raise ValueError("Step 2271 checkpoint hash mismatch")
    state = curve.load(checkpoint)
    if (state["config"]["tokens"] != curve.CHECKS[curve.d.TOKENS/"ready.json"]
            or mix.digest(curve.d.TOKENS/"ready.json") != state["config"]["tokens"]):
        raise ValueError("Wrong Mixed token cache")
    ids, sets = mix.read_data(curve.d.TOKENS)
    group = next_group(state, sets)
    device = torch.device("cuda:0")
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
    if torch.cuda.device_count() != 1 or gpu != "GPU-"+str(torch.cuda.get_device_properties(0).uuid):
        raise RuntimeError("Select exactly one GPU by UUID")
    free, total = torch.cuda.mem_get_info()
    if free < 58 * 2**30:
        raise RuntimeError("Insufficient GPU memory")
    torch.cuda.set_per_process_memory_fraction(min(.84, (free-6*2**30)/total))
    torch.manual_seed(mix.SEED)
    bb, head = mix.init(mix.PARENT, device, stream=False)
    bb.mode(training=True)
    hp = [p for p in head.parameters() if p.requires_grad]
    lp = list(bb.weights().values())
    opt = torch.optim.AdamW([{"params": hp, "lr": curve.RATES[0]},
                             {"params": lp, "lr": curve.RATES[1]}])
    cpu_rng, cuda_rng = state["cpu_rng"], state["cuda_rng"]
    before = {k: state[k] for k in ("locator", "lora")}
    curve.restore(bb, head, opt, state, device)
    curve.check_optim(opt.state_dict(), STEP)
    check_rng(cpu_rng, cuda_rng, device)
    print("restored", STEP, "AdamW states", len(opt.state), "torch", torch.__version__, flush=True)

    controls = mix.tiny(sets["dev"])[:10]
    bb.mode(training=False)
    head.eval()
    with torch.random.fork_rng(devices=[0]):
        preds = [curve.d.retry(lambda: curve.predict(bb, head, ids, r)) for r in controls]
    summary = curve.metrics.summarize(controls, preds)
    curve.dev_scores(controls, preds, summary)
    check_rng(cpu_rng, cuda_rng, device)
    print("dev controls", len(controls), "next group tokens", sum(r["n"] for r in group), flush=True)

    bb.mode(training=True)
    head.train()
    values, retried = mix.safe_backward(bb, head, ids, group, opt)
    if not all(math.isfinite(x) for x in values.values()):
        raise RuntimeError("Non-finite training loss")
    norms = mix.gradient_norms(bb, head)
    grad = torch.nn.utils.clip_grad_norm_(hp+lp, 1., error_if_nonfinite=True)
    opt.step()
    opt.zero_grad(set_to_none=True)
    curve.check_optim(opt.state_dict(), STEP+1)
    curve.report_changed(bb, head, before)
    if not torch.stack([p.isfinite().all() for p in hp+lp]).all().item():
        raise RuntimeError("Non-finite weights after the smoke step")
    if mix.digest(checkpoint) != LAST_SHA:
        raise RuntimeError("Source checkpoint changed during smoke test")
    proof = dict(source_step=STEP, step=STEP+1, changed=True, saved_weights=False,
                 checkpoint_sha256=LAST_SHA, group_sha256=NEXT_SHA,
                 torch=str(torch.__version__), gpu=gpu, rng_restored=True,
                 epoch=state["epoch"], epoch_count_before=state["epoch_count"],
                 n=len(group), dev_verified=len(controls), rates=list(curve.RATES),
                 adamw_states=len(opt.state), loss=values["total"]/len(group), grad=float(grad),
                 norms=norms, retried=retried, peak_reserved_gib=curve.peak())
    out.parent.mkdir(parents=True, exist_ok=True)
    curve.write(out, proof)
    print(json.dumps(proof, allow_nan=False), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        main(args.run, args.out)
