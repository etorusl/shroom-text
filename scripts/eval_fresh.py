"""Evaluate the fully transferred Transformer on the warm encoder's test suites."""
import argparse
import os
from pathlib import Path
import sys

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_decoder as decoder
from scripts.guardian_gate import digest
from scripts.train_guardian_binary import fingerprint
from shroom.fresh_locator import ARCHITECTURE, init_transformer


def load_selected(train, parent, smoke, device):
    """Reuse the dev-selection checks but bind them to this run's Transformer."""
    source = digest(parent)
    cfg = dict(checkpoint=source, thresholds={"g_thr": .5, "tau": .5})
    state = decoder.encoder_state(train, cfg, smoke)
    config = state["config"]
    if (state.get("architecture") != ARCHITECTURE or config.get("full_transfer") is not True
            or config["source"] != source or config["smoke"] != smoke
            or cfg["thresholds"] != decoder.ev.transfer.GATES):
        raise ValueError("Expected complete transfer from the fresh Transformer")
    path = train/"best.pt"
    bb, head = init_transformer(path, device, stream=False)
    if (digest(path) != cfg["checkpoint"] or fingerprint(bb.weights()) != fingerprint(state["lora"])
            or fingerprint(head.state_dict()) != fingerprint(state["locator"])):
        raise ValueError("Loaded weights differ from selected checkpoint")
    return bb, head, cfg["step"], cfg["checkpoint"], source


def evaluate(root, smoke, gpu):
    prefix = "smoke-" if smoke else ""
    train, parent = root/(prefix+"train"), root/(prefix+"ragtruth")/"best.pt"
    out = root/(prefix+"eval")
    sets = decoder.inp.datasets(ROOT/"data/transfer01", smoke)
    if set(sets) != set(decoder.inp.SUITES) or any(not rows for rows,_ in sets.values()):
        raise ValueError("Missing or empty test suite")
    n = sum(len(rows) for rows,_ in sets.values())
    print("INPUTS_OK", prefix+"eval", n, flush=True)
    bb, head, step, checkpoint, source = load_selected(train, parent, smoke, torch.device("cuda:0"))
    decoder.encoder_replay(bb, head, train, step, smoke)
    out.mkdir(exist_ok=True, parents=True)
    cache, files = decoder.evaluate(bb, head, "encoder", sets, None, out, checkpoint, smoke)
    result = decoder.score_sets(sets, cache, ("baseline",))
    baseline = result["baseline"]
    if (set(files) != set(sets) or set(baseline) != set(sets) | {"english"}
            or any(baseline[k]["n"] != len(rows) for k,(rows,_) in sets.items())
            or baseline["english"]["n"] != sum(len(sets[k][0]) for k in decoder.inp.ENGLISH)):
        raise ValueError("Incomplete evaluation")
    decoder.write(out/"metrics.json", {"encoder": result})
    proof = dict(status="complete", stage=prefix+"eval", smoke=smoke, gpu=gpu, n=n,
                 architecture=ARCHITECTURE, step=step, checkpoint=checkpoint, source=source,
                 files=files, metrics_sha256=digest(out/"metrics.json"),
                 peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    decoder.write(out/"complete.json", proof)
    print("DONE", prefix+"eval", n, flush=True)


def run(args):
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
    if torch.cuda.device_count() != 1 or gpu != "GPU-"+str(torch.cuda.get_device_properties(0).uuid):
        raise RuntimeError("Unexpected GPU")
    free, total = torch.cuda.mem_get_info()
    if free < 52*2**30:
        raise RuntimeError("Insufficient GPU memory")
    torch.cuda.set_per_process_memory_fraction(min(.86, (free-5*2**30)/total))
    torch.manual_seed(13)
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        evaluate(args.root.resolve(), args.smoke, gpu)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    os.umask(0o077)
    run(parser.parse_args())
