"""Verify the downloadable heads and both inference modes without loading Gemma."""
from pathlib import Path
from unittest.mock import patch
from contextlib import redirect_stdout, redirect_stderr
import io
import json
import tempfile
import unittest

import torch

from shroom import __main__ as cli
from shroom.locator import Locator
from shroom.span_types import classifier
from shroom.token_locator import TokenLocator
from shroom.train import load
from scripts.verify_english_decoders import paired, replay

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/analysis/rag-datasets/benchmark-predictions"
GOLD = ROOT / "data/shroom-v1/test.jsonl"


class PublishedSolution(unittest.TestCase):
    def test_inference_heads(self):
        mixed = load(ROOT/"runs/rag-mix-01/inference.pt")
        self.assertEqual(mixed["step"], 1009)
        self.assertEqual(mixed["thresholds"], {"g_thr": .5, "tau": .5})
        self.assertEqual(len(mixed["lora"]), 184)
        self.assertNotIn("optimizer", mixed)
        with torch.device("meta"):
            Locator(3840,n_types=2).load_state_dict(mixed["locator"],assign=True)
            classifier(3840,n_types=2).load_state_dict(mixed["classifier"],assign=True)
        token = load(ROOT/"runs/token-qa-r16-01/best.pt")
        self.assertEqual((token["epoch"],token["threshold"]),(3,.59))
        self.assertEqual(mixed["lora"].keys(),token["lora"].keys())
        with torch.device("meta"):
            TokenLocator().load_state_dict(token["head"],assign=True)

    def test_filters_on_inference_path(self):
        ck = dict(thresholds=dict(g_thr=.5,tau=.5), recipe=dict(task="rag", single=False, seed=13))
        with tempfile.TemporaryDirectory() as work:
            input_path = Path(work)/"in.jsonl"
            input_path.write_text(json.dumps(dict(id="a",prompt="Q?",context="1",response="2"))+"\n")
            args = ["shroom","predict","--input",str(input_path),"--out",work,"--device","cpu",
                    "--checkpoint","dummy.pt"]
            for opts, thresholds in [([], (.5,.5)), (["--topk-only"], (0.,.5)), (["--no-gates"], (0.,0.))]:
                with patch("sys.argv",args+opts), patch.object(cli, "load",return_value=ck), \
                     patch.object(cli,"restore",return_value=(None,None,None)), \
                     patch.object(cli,"evaluate",return_value={}) as run, redirect_stdout(io.StringIO()):
                    cli.main()
                self.assertEqual(run.call_args.args[5],dict(zip(("g_thr","tau"),thresholds)))
                self.assertEqual(ck["thresholds"],dict(g_thr=.5,tau=.5))
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli.parser().parse_args(args[1:]+["--topk-only","--no-gates"])

    def test_paired_tied_outputs(self):
        gold = [dict(id="a:1", response="abc", labels=[dict(start=0,end=1)],
                     meta=dict(units=[[0,3]],gold=1,group="s"))]
        result = paired(gold,gold,gold,repeats=5)
        self.assertEqual(result["delta_interval95"]["sentence_f1"],[0.,0.])

    @unittest.skipUnless(GOLD.is_file(), "Build the benchmark locally to replay all English outputs")
    def test_benchmark_replay(self):
        ci,preds = replay(GOLD)
        self.assertEqual(preds,list(map(json.loads,(OUT/"topk.jsonl").read_text().splitlines())))
        self.assertEqual(ci,json.loads((OUT/"topk-intervals.json").read_text()))


if __name__=="__main__":
    unittest.main()
