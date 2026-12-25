"""Offline CPU fixture with a randomly initialized Gemma4Unified and labeled dot images."""
import json
import string
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from transformers import (
    Gemma4UnifiedAudioFeatureExtractor,
    Gemma4UnifiedConfig,
    Gemma4UnifiedForConditionalGeneration,
    Gemma4UnifiedImageProcessor,
    Gemma4UnifiedProcessor,
    Gemma4UnifiedVideoProcessor,
    GemmaTokenizer,
)


def _save_model(path: Path) -> None:
    # Keep one word and its leading space in the same token, exercising char offsets.
    symbols = ["<pad>", "<eos>", "<bos>", "<unk>", "<mask>"]
    symbols.extend(string.ascii_letters + "▁\n?.:")
    symbols.extend(["▁t", "▁tw", "▁two"])
    tokenizer = GemmaTokenizer(
        vocab={text: i for i, text in enumerate(symbols)},
        merges=[("▁", "t"), ("▁t", "w"), ("▁tw", "o")],
        extra_special_tokens={f"{k}_token": f"<{k}>" for k in ("boi", "eoi", "image", "audio", "boa", "eoa")},
    )
    processor = Gemma4UnifiedProcessor(
        feature_extractor=Gemma4UnifiedAudioFeatureExtractor(),
        image_processor=Gemma4UnifiedImageProcessor(max_soft_tokens=70, patch_size=4, pooling_kernel_size=2),
        tokenizer=tokenizer,
        video_processor=Gemma4UnifiedVideoProcessor(),
        image_seq_length=70,
        chat_template=(
            "{{ bos_token }}{% for msg in messages %}{% for entry in msg['content'] %}"
            "{{ '<image>' if entry['type'] == 'image' else entry['text'] }}"
            "{% endfor %}{% endfor %}"
        ),
    )
    processor.save_pretrained(path)
    config = Gemma4UnifiedConfig(
        text_config=dict(
            vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64,
            num_hidden_layers=4, layer_types=["sliding_attention"] * 3 + ["full_attention"],
            num_attention_heads=2, num_key_value_heads=1, num_global_key_value_heads=1,
            head_dim=16, global_head_dim=16, attention_k_eq_v=True,
        ),
        vision_config=dict(patch_size=4, pooling_kernel_size=2, mm_embed_dim=32, output_proj_dims=32),
        audio_config=None,
        image_token_id=tokenizer.image_token_id, boi_token_id=tokenizer.boi_token_id,
        eoi_token_id=tokenizer.eoi_token_id, audio_token_id=tokenizer.audio_token_id,
        boa_token_id=tokenizer.boa_token_id, eoa_token_index=tokenizer.eoa_token_id,
        video_token_id=processor.video_token_id,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        Gemma4UnifiedForConditionalGeneration(config).save_pretrained(path)


def make_fixture(root: Path) -> None:
    _save_model(root / "model")
    images = root / "data" / "images"
    records = root / "data" / "en"
    images.mkdir(parents=True, exist_ok=True)
    records.mkdir(parents=True, exist_ok=True)
    for j, split in enumerate(("train", "tune", "heldout", "test")):
        with (records / f"{split}.jsonl").open("w", encoding="utf-8") as out:
            for i in range(12 if split == "train" else 4):
                uid = f"tiny-{split}-{i}"
                count, color = i % 2, (i // 2) % 2
                img = Image.new("RGB", (64, 64), "white")
                draw = ImageDraw.Draw(img)
                for k in range(2 + count):
                    x, y = 4 + 19 * k, 5 + j * 10 + i // 4
                    draw.ellipse((x, y, x + 12, y + 12), fill=("red", "blue")[color])
                img.save(images / f"{uid}.png")
                wrong_count = i % 4 == 0
                wrong_color = i % 4 == 1
                number = ("two", "three")[count ^ wrong_count]
                adjective = ("red", "blue")[color ^ wrong_color]
                answer = f"I see {number} {adjective} dots."
                row = dict(id=uid, language="en", split=split, image_name=f"{uid}.png",
                           prompt="How many dots and what color?", response=answer)
                if split != "test":
                    row["labels"] = []
                    if wrong_count or wrong_color:
                        word = number if wrong_count else adjective
                        start = answer.index(word)
                        kind = "miscounting" if wrong_count else "mischaracterization"
                        row["labels"].append(dict(start=start, end=start + len(word), label=kind, prob=1.0))
                out.write(json.dumps(row) + "\n")
