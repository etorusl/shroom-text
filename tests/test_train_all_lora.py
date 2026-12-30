"""Schedule, replay and memory guards of the rank-32 Mixed stage."""
import unittest
from unittest.mock import patch, Mock

import torch

from scripts import train_all_lora as tr


class MixedAllLoRA(unittest.TestCase):
    def test_orders_rates_and_checks(self):
        self.assertEqual(tr.schedule(False), [253,505,757,1009,1262,1514,1766,2018])
        self.assertEqual(tr.schedule(True), [3])
        self.assertAlmostEqual(tr.rates(1)[1], 3e-5/50)
        self.assertEqual(tr.rates(50), (1e-4,3e-5))
        for step in (1009,1010,2018):
            for lr, want in zip(tr.rates(step), (1e-5,3e-6), strict=True):
                self.assertAlmostEqual(lr,want)

    def test_smoke_max_lengths_follow_optimizer_initialization(self):
        rows = [dict(id=str(i), n=i+1, dataset=tr.mix.SOURCES[i%5], response='x',
                     labels=[dict(label=None)] if i%2 else []) for i in range(80)]
        rows[-1]["n"] = 81892
        rows[-2]["n"] = 24540
        rows[-3]["n"] = 24589
        rows[-4]["response"] = "wide"
        chosen = tr.smoke_train(rows)
        self.assertEqual(len(set(x["id"] for x in chosen)),45)
        self.assertEqual(len(chosen),45)
        self.assertEqual(chosen[16]["n"],81892)
        self.assertEqual(chosen[32]["n"],24540)
        self.assertIn(rows[-4],chosen[-13:])

    def test_pending_eval_cursor_including_short_batch(self):
        orders = [[dict(n=i+1) for i in range(18)]]*2
        cfg = dict(n=18, train_tokens=171, evaluation_steps=[1,2,3,4])
        for step, used in enumerate((16,18,16,18), 1):
            epoch = (step-1)//2+1
            state = dict(config=cfg, step=step, epoch=epoch, epoch_count=used,
                         count=(epoch-1)*18+used, processed=(epoch-1)*171+used*(used+1)//2,
                         history=[dict(step=i) for i in range(1,step)])
            tr.check_state(state,cfg,orders)
            state["history"].append(dict(step=step))
            tr.check_state(state,cfg,orders)
            with self.assertRaises(ValueError):
                tr.check_state(dict(state,epoch_count=used+1),cfg,orders)
            with self.assertRaises(ValueError):
                tr.check_state(dict(state,history=state["history"]+[dict(step=step)]),cfg,orders)

    def test_retry_resets_gradients_rng_and_restores_ffn_config(self):
        bb, opt = Mock(), Mock()
        defaults = tr.expanded.MLP_CHUNK, tr.expanded.MLP_CHUNK_ABOVE
        attempts = []
        def backward(bb,head,ids,group):
            attempts.append((torch.rand(1).item(),tr.expanded.MLP_CHUNK))
            if len(attempts) == 1:
                raise torch.cuda.OutOfMemoryError("simulated")
            return dict(total=2.)
        with torch.random.fork_rng(devices=[]), patch.object(tr.mix, "backward_group", backward), \
                patch.object(torch.cuda,"get_rng_state",return_value="GPU"), \
                patch.object(torch.cuda,"set_rng_state") as restore, patch.object(torch.cuda,"empty_cache"):
            result, retried = tr.safe_backward(bb,None,None,[{}],opt)
        self.assertTrue(retried)
        self.assertEqual(opt.zero_grad.call_count,2)
        restore.assert_called_once_with("GPU",bb.device)
        self.assertEqual(result["total"],2.)
        self.assertEqual(attempts[0][0],attempts[1][0])
        self.assertEqual(attempts[1][1],1024)
        self.assertEqual((tr.expanded.MLP_CHUNK,tr.expanded.MLP_CHUNK_ABOVE),defaults)

    def test_no_retry_for_data_error(self):
        bb, opt = Mock(), Mock()
        with patch.object(tr.mix,"backward_group",side_effect=ValueError("input")) as backward, \
                patch.object(torch.cuda,"get_rng_state",return_value="GPU"):
            with self.assertRaisesRegex(ValueError,"input"):
                tr.safe_backward(bb,None,None,[{}],opt)
        self.assertEqual(backward.call_count,1)
