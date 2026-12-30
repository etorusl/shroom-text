"""Finish the migrated Mixed run including full train and dev checks through step 3027."""
import argparse
from collections import Counter
import fcntl
import math
import os
from pathlib import Path
import shutil
import sys
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import resume_mixed_migration as resume
from scripts import train_mixed_curve as curve

mix, read, write = curve.mix, curve.read, curve.write
BEGIN, END = 2 * curve.START, 3 * curve.START
MARKS = [s for s in curve.schedule(False) if s <= END]


def validate_cursor(state, rows):
    cfg, step = state["config"], state["step"]
    if (state["epoch"] != 3 or not BEGIN <= step <= END or len(rows) != cfg["n"]
            or curve.keyhash(rows) != cfg["orders"]["3"]):
        raise ValueError("Wrong epoch, step or sample order")
    used = min((step - BEGIN) * curve.ACCUM, len(rows))
    if (state["epoch_count"] != used or state["count"] != cfg["n"] + used
            or state["processed"] != cfg["train_tokens"] + sum(r["n"] for r in rows[:used])):
        raise ValueError("Training cursor does not match the shuffled examples")
    past = [s for s in MARKS if s < step]
    done = [p["step"] for p in state["history"] if "curve" in p]
    if done != past and not (step in MARKS and done == past + [step]):
        raise ValueError("Missing or unexpected evaluation")


def groups(state, rows):
    for step in range(state["step"] + 1, END + 1):
        start = (step - 1 - BEGIN) * curve.ACCUM
        yield step, rows[start:start + curve.ACCUM]


def prepare(folder, target):
    run = folder / "train"
    spec = read(folder / "migration.json")
    source = spec["source_gpu"]
    if (target != spec["gpu"] or mix.digest(Path(resume.__file__)) != spec["launcher"]
            or spec["trainer"] != resume.TRAINER_SHA or spec["source_sha256"] != resume.LAST_SHA):
        raise ValueError("Check migration provenance and GPU selection")
    if shutil.disk_usage(folder).free < 5 * 2**30:
        raise RuntimeError("Less than 5 GiB free")
    _, parent = curve.input_state(source)
    del _
    ids, sets = mix.read_data(curve.d.TOKENS)
    cfg = curve.config(parent, sets["train"], sets["dev"], False)
    rows = curve.order(sets["train"], 3)
    step, sha = resume.check_origin(folder, source, target)
    state = curve.load(run / "last.pt")
    if (state["config"] != cfg or state["step"] != step or mix.digest(run / "last.pt") != sha
            or "cuda_rng" not in state or "cpu_rng" not in state):
        raise ValueError("Changed configuration or checkpoint")
    validate_cursor(state, rows)
    print("verified", step, sha, "end", END, "pending",
          [s for s in MARKS if s > state["history"][-1]["step"]], flush=True)
    return spec, sha, state, parent, ids, sets, rows


def evaluate_pending(run, state, bb, head, opt, parent, ids, sets):
    step = state["step"]
    if step in MARKS and not any(p["step"] == step for p in state["history"]):
        curve.evaluate(run, state["config"], parent, bb, head, ids, sets, state)
        curve.checkpoint(run / "last.pt", bb, head, opt, state)


def train(run, target, state, parent, ids, sets, rows):
    if torch.cuda.device_count() != 1 or target != "GPU-" + str(torch.cuda.get_device_properties(0).uuid):
        raise RuntimeError("Expected one GPU selected by UUID")
    device = torch.device("cuda:0")
    free, total = torch.cuda.mem_get_info()
    if free < 58 * 2**30:
        raise RuntimeError("Insufficient GPU memory")
    torch.cuda.set_per_process_memory_fraction(min(.84, (free - 6 * 2**30) / total))
    torch.manual_seed(mix.SEED)
    bb, head = mix.init(mix.PARENT, device, stream=False)
    bb.mode(training=True)
    hp = [p for p in head.parameters() if p.requires_grad]
    lp = list(bb.weights().values())
    if ({id(p) for p in bb.model.parameters() if p.requires_grad} != {id(p) for p in lp}
            or any(p.requires_grad for p in head.types.parameters())):
        raise RuntimeError("Unexpected trainable parameters")
    opt = torch.optim.AdamW([{"params": hp, "lr": curve.RATES[0]}, {"params": lp, "lr": curve.RATES[1]}])
    cpu, cuda = state["cpu_rng"], state["cuda_rng"]
    curve.restore(bb, head, opt, state, device)
    if not torch.equal(cpu, torch.get_rng_state()) or not torch.equal(cuda, torch.cuda.get_rng_state(device)):
        raise ValueError("RNG restore failed")
    start = state["step"]
    print("restored", start, "RNG verified, AdamW", len(opt.state), "rates", curve.RATES, flush=True)
    cfg, totals = state["config"], Counter(state["totals"])
    evaluate_pending(run, state, bb, head, opt, parent, ids, sets)
    for step, group in groups(state, rows):
        t0 = time.monotonic()
        bb.mode(training=True)
        head.train()
        values, retried = mix.safe_backward(bb, head, ids, group, opt)
        if not all(math.isfinite(v) for v in values.values()):
            raise RuntimeError("Non-finite training loss")
        grad = torch.nn.utils.clip_grad_norm_(hp + lp, 1., error_if_nonfinite=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
        totals.update(values)
        state.update(step=step, count=state["count"] + len(group),
                     processed=state["processed"] + sum(r["n"] for r in group), totals=dict(totals),
                     epoch_count=state["epoch_count"] + len(group), retries=state["retries"] + int(retried))
        curve.progress(run, phase="train", epoch=3, step=step, epoch_step=step-BEGIN,
                       end=END, count=state["count"], epoch_count=state["epoch_count"],
                       processed=state["processed"], train_tokens=cfg["train_tokens"],
                       loss=totals["total"]/state["epoch_count"], group_loss=values["total"]/len(group),
                       grad=float(grad), retries=state["retries"], seconds=round(time.monotonic()-t0, 2),
                       rates=list(curve.RATES))
        if step == start + 1 or step % 32 == 0 or step in MARKS:
            curve.checkpoint(run / "last.pt", bb, head, opt, state)
        evaluate_pending(run, state, bb, head, opt, parent, ids, sets)
    validate_cursor(state, rows)
    curve.report_changed(bb, head, parent)
    best = curve.load(run / "best.pt")
    checkpoints = [p for p in state["history"] if "curve" in p]
    if (state["step"] != END or state["processed"] != 2 * cfg["train_tokens"]
            or [p["step"] for p in checkpoints] != MARKS or read(run / "curve.json") != checkpoints
            or best["step"] != state["best_step"]
            or best["metrics"] != max(state["history"], key=lambda p:p["dev"]["macro_localization_f1"])
            or curve.fingerprint(best["classifier"]) != curve.fingerprint(parent["classifier"])):
        raise ValueError("Incomplete final checks")
    result = dict(cfg, changed=True, resumed=True, step=END, steps=END, epoch=3, epochs=3,
                  additional_epochs=2, evaluation_steps=MARKS, evaluations=len(MARKS),
                  processed=state["processed"], count=state["count"], best_step=state["best_step"],
                  best_dev_macro_f1=state["best_score"], best_sha256=mix.digest(run / "best.pt"),
                  type_mlp_unchanged=True, retries=state["retries"], peak_reserved_gib=curve.peak(),
                  finished=time.time(), finish_script_sha256=mix.digest(Path(__file__)))
    write(run / "complete.json", result)
    curve.progress(run, phase="complete", epoch=3, step=END, end=END, evaluations=len(MARKS))


def launch(folder, target):
    run = folder / "train"
    if (run / "complete.json").exists():
        raise ValueError("Already complete")
    spec, sha, state, parent, ids, sets, rows = prepare(folder, target)
    status = dict(spec=spec, pid=os.getpid(), start_step=state["step"], start_sha256=sha,
                  started=time.time(), current="train", end=END, evaluation_steps=MARKS,
                  finish_script_sha256=mix.digest(Path(__file__)))

    def update(phase, **fields):
        status.update(status=phase, updated=time.time(), **fields)
        write(folder / "status.json", status)
        print(phase, fields, flush=True)

    try:
        while True:
            free, busy = resume.check_device(target)
            if free >= 62000 and busy <= 15:
                break
            update("waiting_gpu", free_mib=free, busy=busy)
            time.sleep(5)
        update("running", free_mib=free)
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
            train(run, target, state, parent, ids, sets, rows)
        update("complete", current=None, best_step=state["best_step"], finished=time.time())
    except BaseException as e:
        update("failed", reason=str(e)[:320])
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="Validate the saved cursor on CPU only")
    args = parser.parse_args()
    folder = args.run.resolve()
    target = os.environ["CUDA_VISIBLE_DEVICES"]
    if not (target.startswith("GPU-") and all(c.isalnum() or c == "-" for c in target)):
        parser.error("Select exactly one GPU by UUID")
    os.umask(0o077)
    if args.check:
        prepare(folder, target)
    else:
        with (folder / ".queue.lock").open("a") as job, (ROOT / f".{target}.lock").open("a") as device:
            for fp in (job, device):
                fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
            launch(folder, target)
