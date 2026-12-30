"""Fresh encoder consistency on CPU without loading a production backbone."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from scripts import eval_fresh as fresh


class FreshEvaluation(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_selected_transformer_binding(self):
        train = self.root/"train"
        train.mkdir()
        parent = self.root/"parent.pt"
        parent.write_bytes(b"fresh-ragtruth")
        (self.root/"ready.json").write_text("{}")
        config = dict(full_transfer=True,source=fresh.digest(parent),smoke=False)
        best = dict(step=42,dev={"macro_localization_f1":.5})
        lora = {"a": torch.tensor([.1])}
        locator = {"b": torch.tensor([.2])}
        torch.save(dict(architecture=fresh.ARCHITECTURE,config=config,metrics=best,
                        step=42,thresholds=dict(g_thr=.5,tau=.5),lora=lora,locator=locator),
                   train/"best.pt")
        sha = fresh.digest(train/"best.pt")
        write = fresh.decoder.write
        write(train/"history.json",[dict(step=1,dev={"macro_localization_f1":.2}),best])
        write(train/"config.json",config)
        write(train/"complete.json",dict(**config,tokens=fresh.digest(self.root/"ready.json"),
                                         best_step=42,best_sha256=sha,encoder_updated=True,
                                         reload_verified=True,type_mlp_unchanged=True,
                                         architecture=fresh.ARCHITECTURE))
        cpu = torch.device("cpu")
        bb = SimpleNamespace(weights=lambda:lora)
        head = SimpleNamespace(state_dict=lambda:locator)
        with (patch.object(fresh.decoder,"TOKENS",self.root),
              patch.object(fresh,"init_transformer",return_value=(bb,head)) as init):
            loaded = fresh.load_selected(train,parent,False,cpu)
            self.assertEqual(loaded,(bb,head,42,sha,fresh.digest(parent)))
            init.assert_called_once_with(train/"best.pt",cpu,stream=False)
            with self.assertRaises(ValueError):
                fresh.load_selected(train,parent,True,cpu)
            locator["b"].add_(.01)
            with self.assertRaisesRegex(ValueError,"weights"):
                fresh.load_selected(train,parent,False,cpu)
            parent.write_bytes(b"different")
            with self.assertRaisesRegex(ValueError,"encoder run"):
                fresh.load_selected(train,parent,False,cpu)

    def test_suites_controls_and_artifacts(self):
        dec = fresh.decoder
        sets,cache = {},{}
        for name in dec.inp.SUITES:
            rows,packed = [],[]
            for version in range(4 if name in dec.inp.TESTS else 1):
                key=f"{name}:{version}"
                labels=[dict(start=i*4,end=i*4+3) for i in range(2) if version & (1<<i)]
                rows.append(dict(id=key,response="one two",labels=labels,
                                 meta=dict(units=[[0,3],[4,7]],source="cuad",gold=int(bool(version)))))
                packed.append(dict(id=key,bio_spans=labels,g=.75,topk=.75))
            sets[name]=rows,{}
            cache[name]=packed
        files = {name:"sha" for name in sets}
        with (patch.object(dec.inp,"datasets",return_value=sets),
              patch.object(fresh,"load_selected",return_value=("bb","head",3,"checkpoint","source")) as load,
              patch.object(dec,"encoder_replay") as replay,
              patch.object(dec,"evaluate",return_value=(cache,files)) as infer,
              patch.object(torch.cuda,"max_memory_reserved",return_value=2**30)):
            for smoke in (True,False):
                prefix = "smoke-" if smoke else ""
                out = self.root/(prefix+"eval")
                train = self.root/(prefix+"train")
                fresh.evaluate(self.root,smoke,"GPU-synthetic")
                load.assert_called_with(train,self.root/(prefix+"ragtruth")/"best.pt",
                                        smoke,torch.device("cuda:0"))
                replay.assert_called_with("bb","head",train,3,smoke)
                infer.assert_called_with("bb","head","encoder",sets,None,out,"checkpoint",smoke)
                metrics = json.loads((out/"metrics.json").read_text())["encoder"]["baseline"]
                self.assertEqual(metrics["english"]["n"],3)
                self.assertEqual(metrics["move"]["relocation"]["move"],1)
                self.assertEqual(metrics["natural"]["long"]["all_four"],1)
                proof = json.loads((out/"complete.json").read_text())
                self.assertEqual(proof["smoke"],smoke)
                self.assertEqual(proof["n"],11)
                self.assertEqual(proof["status"],"complete")
                self.assertEqual(proof["checkpoint"],"checkpoint")
                self.assertEqual(proof["metrics_sha256"],fresh.digest(out/"metrics.json"))

    def test_partial_run_rejected(self):
        with patch.object(fresh.decoder.inp,"datasets",return_value={}):
            with self.assertRaisesRegex(ValueError,"suite"):
                fresh.evaluate(self.root,True,"GPU-synthetic")
        self.assertFalse((self.root/"smoke-eval/complete.json").exists())


if __name__=="__main__":
    unittest.main()
