"""Offline tests for expanding and checkpointing Gemma 4 Unified adapters."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from transformers import Gemma4UnifiedConfig, Gemma4UnifiedModel

from shroom import expanded_lora as ext
from shroom.backbone import Backbone
from shroom.guardian_binary import features as original_features
from shroom.train import Recipe, build
from tests.tiny import _save_model


def model(**overrides):
    text = dict(vocab_size=96, hidden_size=32, num_hidden_layers=4, intermediate_size=64,
                layer_types=["sliding_attention"] * 3 + ["full_attention"],
                num_attention_heads=2, num_key_value_heads=1, num_global_key_value_heads=1,
                head_dim=16, global_head_dim=16, attention_k_eq_v=True)
    text.update(overrides)
    cfg = Gemma4UnifiedConfig(
        text_config=text, attn_implementation="sdpa", audio_config=None,
        vision_config=dict(patch_size=4, pooling_kernel_size=2, mm_embed_dim=32, output_proj_dims=32))
    return Gemma4UnifiedModel(cfg)


class ExpandedLoRA(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(2)
        torch.manual_seed(13)
        self.ids = torch.randint(5, 90, (1, 25))
        self.review = slice(-6, None)

    def test_exact_12b_geometry_without_allocating_weights(self):
        with torch.device("meta"):
            bb = Backbone(model(hidden_size=3840, intermediate_size=15360, num_hidden_layers=48,
                                layer_types=(["sliding_attention"] * 5 + ["full_attention"]) * 8,
                                num_attention_heads=16, num_key_value_heads=8,
                                head_dim=256, global_head_dim=512), None, rank=32)
            self.assertEqual(sum(p.numel() for p in bb.weights().values()), 21_331_968)
            meta = ext.expand(bb)
        self.assertEqual(meta, json.loads(json.dumps(meta)))
        self.assertEqual(meta["adapters"], 328)
        self.assertEqual((meta["rank"], meta["alpha"]), (32, 64))
        self.assertEqual(meta["lora_params"], 131_137_536)
        self.assertEqual(meta["groups"], dict(lower_attn=92, upper_attn=92, lower_mlp=72, upper_mlp=72))
        self.assertEqual(len(bb.weights()), 656)
        for i in range(48):
            for name in ("q_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
                self.assertIn(f"{i}.{name}", bb.adapters)
            self.assertEqual(f"{i}.v_proj" in bb.adapters, (i+1) % 6 != 0)

    @torch.no_grad()
    def test_fresh_zero_delta_and_checkpoint_reload(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "base"
            _save_model(path)
            cfg = Recipe(model=str(path), task="rag", taps=(2, 3), rank=32, dim=32)
            bb, _ = build(cfg, torch.device("cpu"))
        ids = self.ids % bb.model.language_model.config.vocab_size
        parent = dict(bb.adapters)
        baseline = original_features(bb, ids, self.review)
        ext.expand(bb)
        self.assertEqual(bb.taps, (2, 3))
        self.assertEqual(list(bb.adapters)[:len(parent)], list(parent))
        for key, adapter in bb.adapters.items():
            if key in parent:
                self.assertIs(parent[key], adapter)
            self.assertFalse(adapter.up.count_nonzero())
        self.assertFalse(any(p.requires_grad for p in bb.model.parameters()))
        with patch.object(ext, "MLP_CHUNK_ABOVE", 1), patch.object(ext, "checkpoint", side_effect=AssertionError):
            self.assertTrue(torch.equal(baseline, ext.features(bb, ids, self.review)))
        for adapter in bb.adapters.values():
            adapter.up.normal_(0, .01)
        snapshot = {k: v.clone() for k, v in bb.weights().items()}
        changed = ext.features(bb, ids, self.review)
        self.assertFalse(torch.equal(changed, baseline))
        for adapter in bb.adapters.values():
            adapter.up.zero_()
        bb.restore(snapshot)
        self.assertTrue(torch.equal(changed, ext.features(bb, ids, self.review)))
        with self.assertRaises(ValueError):
            ext.expand(bb)

    def test_gradients_to_all_groups_and_base_frozen(self):
        bb = Backbone(model(), None, taps=(2, 3), rank=32)
        bb.mode(training=True)
        ext.expand(bb)
        self.assertEqual({id(p) for p in bb.model.parameters() if p.requires_grad},
                         {id(p) for p in bb.weights().values()})
        target = torch.randn(6, 2, 32)
        for step in (1, 2):
            bb.model.zero_grad(set_to_none=True)
            with patch.object(ext, "checkpoint", wraps=ext.checkpoint) as check:
                out = ext.features(bb, self.ids, self.review)
                self.assertEqual(check.call_count, 4)
            (out * target).mean().backward()
            self.assertTrue(all(p.grad is None for p in bb.model.parameters() if not p.requires_grad))
            for key, p in bb.weights().items():
                self.assertIsNotNone(p.grad, key)
                self.assertTrue(torch.isfinite(p.grad).all(), key)
                self.assertEqual(bool(p.grad.count_nonzero()), step == 2 or key.endswith(".up"), key)
                with torch.no_grad():
                    p.add_(p.grad, alpha=-.01)

    def test_chunked_checkpoint_rng_and_backward(self):
        bb = Backbone(model(), None, taps=(2, 3), rank=32)
        ext.expand(bb)
        bb.mode(training=True)
        with torch.no_grad():
            for module in bb.adapters.values():
                module.up.normal_(0, .01)
        target = torch.randn(6, 2, 32)

        def backward(recompute):
            torch.manual_seed(42)
            bb.model.zero_grad(set_to_none=True)
            with torch.autograd.graph.save_on_cpu():
                out = ext.features(bb, self.ids, self.review, checkpointing=recompute)
                (out * target).mean().backward()
            return out.detach(), {k: v.grad.clone() for k, v in bb.weights().items()}, torch.get_rng_state()

        with patch.object(ext, "MLP_CHUNK", 7), patch.object(ext, "MLP_CHUNK_ABOVE", 12):
            direct = backward(False)
            nested = backward(True)
        torch.testing.assert_close(direct, nested)
        for module in bb.adapters.values():
            module.dropout.eval()
        full = backward(False)
        with patch.object(ext, "MLP_CHUNK", 7), patch.object(ext, "MLP_CHUNK_ABOVE", 12):
            tiled = backward(True)
        torch.testing.assert_close(full, tiled, rtol=5e-4, atol=1e-4)

    def test_invalid_parent_is_rejected_before_wrapping(self):
        bb = Backbone(model(), None, taps=(2, 3), rank=16)
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            ext.expand(bb)
        self.assertIsInstance(bb.model.language_model.layers[0].self_attn.q_proj, torch.nn.Linear)
        self.assertEqual(len(bb.adapters), 7)
