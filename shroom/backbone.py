"""One multimodal forward pass, without generation or vocabulary logits."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

MODEL = "google/gemma-4-12B-it"
REVISION = "43c9d014b231474fa7212dbb48a762566c2b255d"
TAPS = (24, 32, 40, 47)


def prompt(question: str, answer: str, single: bool = False) -> str:
    """The reviewed copy always starts on a new line in both conditions."""
    candidate = f"Question: {question}\nCandidate answer:"
    body = answer.rstrip()
    if not single:
        candidate += f" {body}\nReview token by token:"
    return candidate + "\n" + body


def review_slice(tokenizer, ids: list[int], response: str):
    """Match the final copy and retain offsets in Python Unicode code points."""
    body = response.rstrip()
    if not body:
        raise ValueError("Cannot locate an empty answer")
    encoded = tokenizer("\n" + body, add_special_tokens=False, return_offsets_mapping=True)
    target = encoded["input_ids"]
    # Newline anchoring keeps tokenization independent of the question and template.
    start = next((i for i in range(len(ids) - len(target), -1, -1)
                  if ids[i] == target[0] and ids[i:i + len(target)] == target), None)
    if start is None:
        raise ValueError("Review tokens not found in the rendered prompt. Check the chat template.")
    offsets = [(max(a - 1, 0), b - 1) for a, b in encoded["offset_mapping"]]
    skip = next(i for i, (a, b) in enumerate(offsets) if body[a:b].strip())
    return slice(start + skip, start + len(target)), offsets[skip:]


@dataclass
class Prepared:
    inputs: dict[str, torch.Tensor]
    review: slice
    offsets: list[tuple[int, int]]


def prepare(processor, item: dict, directory: Path | None, single: bool, no_image: bool) -> Prepared:
    image = None
    content = []
    text = prompt(item["prompt"], item["response"], single)
    if directory is None:
        # Text-only RAG. Never expose labels, source ID, generator, or quality flags.
        text = f"Context:\n{item['context']}\n\n{text}"
    elif not no_image:
        path = directory / item["image_name"]
        if not path.resolve().is_relative_to(directory.resolve()):
            raise ValueError(f"Image outside the input directory: {path}")
        with Image.open(path) as src:
            image = src.convert("RGB")
        if max(image.size) > 768:
            scale = 768 / max(image.size)
            image = image.resize(tuple(max(1, int(n * scale)) for n in image.size))
        content.append({"type": "image"})
    content.append({"type": "text", "text": text})
    text = processor.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=False
    )
    inputs = processor(text=text, images=image, return_tensors="pt")
    review, offsets = review_slice(processor.tokenizer, inputs["input_ids"][0].tolist(),
                                   item["response"])
    return Prepared(dict(inputs), review, offsets)


class Adapter(nn.Module):
    """BF16 base with an FP32 update. Evaluation can bypass the update entirely."""

    def __init__(self, base: nn.Linear, rank=16, alpha=32, dropout=0.05):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.dropout = nn.Dropout(dropout)
        self.scale = alpha / rank
        self.enabled = True
        kwargs = dict(device=base.weight.device, dtype=torch.float32)
        self.down = nn.Parameter(torch.empty(rank, base.in_features, **kwargs))
        self.up = nn.Parameter(torch.zeros(base.out_features, rank, **kwargs))
        nn.init.kaiming_uniform_(self.down, a=5 ** 0.5)

    def forward(self, x):
        out = self.base(x)
        if not self.enabled:
            return out
        delta = F.linear(F.linear(self.dropout(x).float(), self.down), self.up)
        return out + (delta * self.scale).to(out.dtype)


class Backbone:
    def __init__(self, model, processor, taps=TAPS, rank=16):
        self.model = model.requires_grad_(False).eval()
        self.processor = processor
        self.taps = tuple(taps)
        self.device = next(model.parameters()).device
        self.hidden = model.config.text_config.hidden_size
        self.adapters = {}
        blocks = model.language_model.layers
        if not self.taps or min(taps) < 0 or max(taps) >= len(blocks):
            raise ValueError(f"Invalid taps {taps} for {len(blocks)} transformer blocks")
        for i in range(min(taps), max(taps) + 1):
            attn = blocks[i].self_attn
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                projection = getattr(attn, name, None)
                if name == "v_proj" and projection is None and attn.use_alternative_attention:
                    continue  # full attention reuses the key projection
                if not isinstance(projection, nn.Linear):
                    raise ValueError(f"Unexpected attention projection {i}.{name}")
                module = Adapter(projection, rank=rank, alpha=rank * 2)
                setattr(attn, name, module)
                self.adapters[f"{i}.{name}"] = module
        self.mode(training=False)

    @classmethod
    def load(cls, model_id, device, revision=None, taps=TAPS, rank=16):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        processor = AutoProcessor.from_pretrained(model_id, revision=revision)
        if not processor.tokenizer.is_fast:
            raise ValueError("Token-to-character alignment requires the fast tokenizer")
        # Use the multimodal base directly. The LM head would allocate [seq, 262144].
        model = AutoModelForImageTextToText.from_pretrained(
            model_id, revision=revision, device_map={"": str(device)},
            dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            attn_implementation="sdpa",
        ).model
        return cls(model, processor, taps=taps, rank=rank)

    def mode(self, *, training: bool, enabled=True):
        # The frozen model stays in eval mode, even during LoRA training.
        for module in self.adapters.values():
            module.enabled = enabled
            module.dropout.train(training and enabled)
            module.up.requires_grad_(training and enabled)
            module.down.requires_grad_(training and enabled)

    def weights(self) -> dict[str, nn.Parameter]:
        return {f"{name}.{key}": getattr(module, key)
                for name, module in self.adapters.items() for key in ("down", "up")}

    @torch.no_grad()
    def restore(self, state: dict):
        weights = self.weights()
        if weights.keys() != state.keys():
            raise ValueError("LoRA checkpoint and model have different projections")
        for name, param in weights.items():
            if param.shape != state[name].shape:
                raise ValueError(f"LoRA shape mismatch for {name}")
            param.copy_(state[name])

    def features(self, prepared: Prepared):
        inputs = {k: v.to(self.device) for k, v in prepared.inputs.items()}
        # On H100, cuDNN SDPA can spend seconds building plans for each new length.
        # Keep Flash / memory-efficient / math SDPA and restore caller settings on exit.
        kernels = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
        with sdpa_kernel(kernels) if self.device.type == "cuda" else nullcontext():
            outputs = self.model(**inputs, return_dict=True, use_cache=False, output_hidden_states=True)
        return torch.stack([outputs.hidden_states[i + 1][0, prepared.review] for i in self.taps],
                           dim=1).float()

    def training_batches(self, items, image_dir, single):
        """One CPU producer, in training order, never prefetch GPU tensors or graphs."""
        if self.device.type != "cuda":
            for item in items:
                yield item, *self.encode(item, image_dir, single)
            return
        with ThreadPoolExecutor(max_workers=1) as pool:
            def submit(item):
                return pool.submit(prepare, self.processor, item, image_dir, single, False)

            iterator = iter(items)
            item = next(iterator, None)
            future = submit(item) if item else None
            while item is not None:
                try:
                    prepared = future.result()
                    nxt = next(iterator, None)
                    future = submit(nxt) if nxt else None
                    h = self.features(prepared)
                except Exception as exc:
                    exc.add_note(f"SHROOM item {item['id']}, image {item.get('image_name')}")
                    raise
                yield item, h, prepared.offsets
                item = nxt

    def encode(self, item, image_dir, single=False, no_image=False):
        try:
            prepared = prepare(self.processor, item, image_dir, single, no_image)
            return self.features(prepared), prepared.offsets
        except Exception as exc:
            exc.add_note(f"SHROOM item {item['id']}, image {item.get('image_name')}")
            raise
