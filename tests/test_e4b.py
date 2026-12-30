"""Offline tests using real randomly initialized Gemma4 decoder layers and PLE."""
from pathlib import Path
import string
import tempfile
import unittest
from unittest.mock import patch

import torch
from transformers import (Gemma4AudioFeatureExtractor, Gemma4Config, Gemma4ForConditionalGeneration,
                          Gemma4ImageProcessor, Gemma4Model, Gemma4Processor,
                          Gemma4VideoProcessor, GemmaTokenizer)

from shroom import e4b
from shroom.backbone import Backbone, Prepared, prepare


def config(tied=False, shared=2):
    return Gemma4Config(text_config=dict(
        vocab_size=128, vocab_size_per_layer_input=128, hidden_size=32, hidden_size_per_layer_input=8,
        num_hidden_layers=8, intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, global_head_dim=16, num_global_key_value_heads=2, sliding_window=8,
        num_kv_shared_layers=shared, attention_k_eq_v=tied, use_double_wide_mlp=True,
        layer_types=["sliding_attention","full_attention"]*4), attn_implementation="sdpa")


def processor():
    symbols = ["<pad>", "<eos>", "<bos>", "<unk>", "<mask>"]+list(string.ascii_letters+"▁\n?.:")
    tok = GemmaTokenizer(
        vocab={t:i for i,t in enumerate(symbols)}, merges=[],
        extra_special_tokens={f"{k}_token":f"<{k}>" for k in ("boi","eoi","image","audio","boa","eoa")})
    return Gemma4Processor(
        feature_extractor=Gemma4AudioFeatureExtractor(), image_processor=Gemma4ImageProcessor(),
        tokenizer=tok, video_processor=Gemma4VideoProcessor(),
        chat_template="{{bos_token}}{% for msg in messages %}{% for entry in msg['content'] %}"
                      "{{entry['text']}}{% endfor %}{% endfor %}")


def stock(bb, prepared):
    # Backbone.features calls the entire stock Hugging Face model and collects
    # output_hidden_states, including final RMS normalization at the last tap.
    cfg = bb.model.language_model.config
    backend = cfg._attn_implementation
    cfg._attn_implementation = "sdpa"
    try:
        return Backbone.features(bb, prepared)
    finally:
        cfg._attn_implementation = backend


class TestE4B(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(2)
        torch.manual_seed(7)

    def test_pretrained_loader_text_and_review_slice(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            processor().save_pretrained(path)
            Gemma4ForConditionalGeneration(config()).save_pretrained(path)
            bb = e4b.E4BBackbone.load(path, torch.device("cpu"), taps=(4,5,6,7), rank=2)
            item = dict(prompt="Where is Rome?", context="Rome is in Italy.", response="In Italy.")
            prepared = prepare(bb.processor, item, None, False, False)
            with torch.no_grad():
                reference = stock(bb, prepared)
                h, offsets = bb.encode(item, None)
                [(example, batched, positions)] = bb.training_batches([item],None,False)
            self.assertEqual((example, positions), (item, offsets))
            self.assertEqual(h.shape, (len(offsets), 4, 32))
            torch.testing.assert_close(h, reference, rtol=2e-4, atol=1e-4)
            torch.testing.assert_close(h, batched)
            self.assertTrue(all(not x.count_nonzero() for k,x in bb.weights().items() if k.endswith(".up")))

    def test_parity_and_shared_kv_gradients(self):
        bb = e4b.E4BBackbone(Gemma4Model(config()), None, taps=(4,5,6,7), rank=2)
        self.assertEqual(len(bb.adapters), 12)
        for i in (4,5,6,7):
            self.assertIn(f"{i}.q_proj",bb.adapters)
            self.assertEqual(f"{i}.k_proj" in bb.adapters, i<6)
            self.assertEqual(f"{i}.v_proj" in bb.adapters, i<6)
        ids = torch.randint(3,120,(1,29))
        review = slice(14,26)
        prepared = Prepared({"input_ids":ids},review,[])
        with torch.no_grad():
            for module in bb.adapters.values():
                module.up.normal_(0, .012)
        bb.mode(training=True)
        weights = torch.randn(12,4,32)

        def step(fn):
            bb.model.zero_grad(set_to_none=True)
            torch.manual_seed(49)
            h = fn()
            (h*weights).mean().backward()
            gradients = {}
            for name,p in bb.weights().items():
                self.assertIsNotNone(p.grad, name)
                self.assertTrue(torch.isfinite(p.grad).all() and p.grad.norm()>0, name)
                gradients[name] = p.grad.clone()
            self.assertTrue(all(p.grad is None for p in bb.model.parameters() if not p.requires_grad))
            return h.detach(), gradients

        expected, reference = step(lambda:stock(bb, prepared))
        with patch.object(e4b,"PLE_CHUNK",7), patch.object(e4b,"OFFLOAD_ABOVE",16):
            raw, direct = step(lambda:e4b.features(bb, ids, review, checkpointing=False))
            checked, grads = step(lambda:e4b.features(bb, ids, review))
        torch.testing.assert_close(raw, expected, rtol=2e-4, atol=1e-4)
        torch.testing.assert_close(direct, reference, rtol=5e-4, atol=5e-5)
        torch.testing.assert_close(checked, raw)
        torch.testing.assert_close(grads, direct)

    def test_window_boundaries_frozen_kv_producer_and_invalid_input(self):
        bb = e4b.E4BBackbone(Gemma4Model(config(tied=True, shared=4)),None,taps=(3,5,7),rank=2)
        self.assertIn("3.k_proj", bb.adapters)
        self.assertNotIn("3.v_proj",bb.adapters)
        for n in (1,8,9,16,17):
            ids = torch.randint(3,120,(1,n))
            prepared = Prepared({"input_ids":ids},slice(-3,None),[])
            with torch.no_grad():
                torch.testing.assert_close(bb.features(prepared),stock(bb,prepared),rtol=2e-4,atol=1e-4)
        for args in ((ids, slice(1,1)),(ids, slice(0,5,2)),(ids.float(),slice(None)),
                     (ids.expand(2,-1),slice(None))):
            with self.assertRaises(ValueError):
                e4b.features(bb,*args)
        for name,value in (("attention_mask",0),("mm_token_type_ids",1)):
            with self.assertRaises(ValueError):
                bb.features(Prepared({"input_ids":ids,name:torch.full_like(ids,value)},slice(None),[]))


if __name__ == "__main__":
    unittest.main()
