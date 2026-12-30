"""Fresh character Transformer for RAGTruth and strict full-checkpoint transfer."""
from pathlib import Path

import torch

from shroom.backbone import Backbone, MODEL, REVISION, TAPS
from shroom.encoder_locator import build_head
from shroom.locator import Locator
from shroom.scoring import RAG_CATS
from shroom.span_types import classifier
from shroom.train import load

ARCHITECTURE = "transformer_encoder"
DIM = 768
RANK = 16


def build_transformer(device, stream=False):
    """Start with pretrained Gemma, zero LoRA updates and a fresh locator.

    Set torch.manual_seed before calling. As in the original experiment, the
    base weights stay frozen. No RAGTruth or mixed checkpoint is read here.
    """
    from scripts.guardian_gate import (ALL_ATTENTION_FUNCTIONS, AutoModelForImageTextToText,
                                       AutoProcessor, WINDOW, make_attention)

    device = torch.device(device)
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    loc = "cpu" if stream else str(device)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True, dtype=torch.bfloat16,
        device_map={"":loc}, attn_implementation="sdpa").model
    bb = Backbone(model, processor, TAPS, RANK)
    lm = bb.model.language_model
    if len(lm.layers) != 48 or lm.config.sliding_window != WINDOW or lm.config.num_kv_shared_layers != 0:
        raise ValueError("Unexpected Gemma attention configuration")
    lm.norm.to(device)
    lm.rotary_emb.to(device)
    ALL_ATTENTION_FUNCTIONS.register("guardian_local", make_attention(device))
    lm.config._attn_implementation = "guardian_local"
    head = build_head(Locator(bb.hidden, len(TAPS), DIM, n_types=len(RAG_CATS))).eval().to(device)
    if (not bb.adapters or any(m.up.detach().count_nonzero() for m in bb.adapters.values())
            or head.mix.detach().count_nonzero() or hasattr(head, "gru")):
        raise ValueError("Expected zero initial LoRA updates and a fresh Transformer")
    return bb, head


def validate_transformer(state):
    """Require a full two-type RAG checkpoint. A GRU checkpoint is incompatible."""
    recipe = state["recipe"]
    if (state.get("architecture") != ARCHITECTURE or recipe.get("architecture") != ARCHITECTURE
            or recipe["model"] != MODEL or recipe["revision"] != REVISION or recipe["task"] != "rag"
            or recipe["single"] or tuple(recipe["taps"]) != TAPS or recipe["dim"] != DIM
            or recipe["rank"] != RANK or not recipe["types"]):
        raise ValueError("Expected a matching RAG Echo Transformer checkpoint")
    locator = state["locator"]
    if (not any(k.startswith("encoder.") for k in locator) or any(k.startswith("gru.") for k in locator)
            or not state["lora"] or not state["classifier"] or not state["type_report"]):
        raise ValueError("Incomplete RAG Echo Transformer checkpoint")
    # Validate the external MLP without consuming any training RNG or GPU memory.
    with torch.device("meta"):
        probe = classifier(locator["project.weight"].shape[1], n_types=len(RAG_CATS))
    expected = {k:v.shape for k,v in probe.state_dict().items()}
    if expected != {k:v.shape for k,v in state["classifier"].items()}:
        raise ValueError("Unexpected type classifier shape")


def init_transformer(checkpoint, device, stream=False):
    """Load both LoRA and the entire trained locator, including its encoder."""
    state = load(Path(checkpoint))
    validate_transformer(state)
    bb, head = build_transformer(device, stream=stream)
    bb.restore(state["lora"])
    bb.mode(training=False)
    head.load_state_dict(state["locator"], strict=True)
    return bb, head.eval()
