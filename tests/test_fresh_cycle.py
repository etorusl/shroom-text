"""Offline RAGTruth -> untyped Mixed -> scoring integration with real tiny Gemma."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts import train_fresh_ragtruth as qa, train_fresh_mix as second
from scripts import train_rag_mix as mix, run_decoder
from shroom import fresh_locator as fresh
from shroom.backbone import prepare
from shroom.train import Recipe
from tests.tiny import _save_model
from tests.test_rag_pipeline import examples


class FreshCycle(unittest.TestCase):
    def test_from_clean_checkpoint_to_mixed_evaluation(self):
        self.addCleanup(torch.set_num_threads,torch.get_num_threads())
        self.addCleanup(torch.set_rng_state,torch.get_rng_state())
        torch.set_num_threads(2)
        root=Path(self.enterContext(tempfile.TemporaryDirectory()))
        _save_model(root/"base")
        device=torch.device("cpu")
        cfg=Recipe(model=str(root/"base"),task="rag",taps=(0,1,2,3),dim=32,rank=2,accum=3)
        def new_model(device,stream=False):
            bb,old=qa.build(cfg,device)
            return bb,qa.build_head(old)
        self.enterContext(patch.multiple(fresh,MODEL=cfg.model,REVISION=None,TAPS=cfg.taps,
                                         DIM=cfg.dim,RANK=cfg.rank,build_transformer=new_model))
        torch.manual_seed(cfg.seed)
        bb,head=new_model(device)
        training,dev,test=examples("train",12),examples("dev",6),examples("test",6)
        start=qa.fingerprint(bb.weights())
        first=qa.fingerprint(head.encoder.state_dict())
        self.assertTrue(all(not m.up.count_nonzero() for m in bb.adapters.values()))
        opt=torch.optim.AdamW([dict(params=head.parameters(),lr=cfg.lr_locator),
                               dict(params=list(bb.weights().values()),lr=cfg.lr_lora)])
        data=qa.TypeData(cfg.categories)
        rng=np.random.default_rng(cfg.seed)
        for epoch in [1,2]:
            qa.train_epoch(bb,head,opt,training,None,cfg,epoch,data if epoch==1 else None,
                           rng.permutation(len(training)))
            if epoch==1:
                qa.check_types(data,cfg.seed)
                types,report=data.train(device,cfg.seed)
            self.assertEqual(qa.fingerprint(bb.weights())==start,epoch==1)
            self.assertNotEqual(qa.fingerprint(head.encoder.state_dict()),first)
        raw=qa.locate(bb,head,dev,None)
        selected=qa.tune_thresholds(dev,raw)
        params={k:selected[k] for k in ("g_thr","tau")}
        state=qa.checkpoint(cfg,head,bb,types,report,dict(epoch=2,thresholds=params),"tiny",True)
        path=root/"qa.pt"
        qa.save(path,state)
        original=second.initialization(bb,head,state)
        bb,head=fresh.init_transformer(path,device)
        self.assertEqual(second.initialization(bb,head,qa.load(path)),original)
        # One mixed update with type-free, sentence-wide annotation.
        bb.mode(training=True)
        head.train()
        opt=torch.optim.AdamW([dict(params=head.parameters(),lr=mix.LR_HEAD),
                               dict(params=list(bb.weights().values()),lr=mix.LR_LORA)])
        group=[]
        ids=[]
        for r in examples("mixed",4):
            a=prepare(bb.processor,r,None,False,False)
            tokens=a.inputs["input_ids"][0].tolist()
            labels=[dict(start=0,end=len(r["response"]),label=None,prob=1.)] if r["labels"] else []
            group.append(dict(r,labels=labels,offset=len(ids),n=len(tokens),start=a.review.start,
                              end=a.review.stop,offsets=a.offsets))
            ids.extend(tokens)
        losses=mix.backward_group(bb,head,np.asarray(ids),group)
        self.assertTrue(np.isfinite(losses["total"]))
        opt.step()
        self.assertNotEqual(qa.fingerprint(head.encoder.state_dict()),original["encoder"])
        self.assertNotEqual(qa.fingerprint(bb.weights()),original["lora"])
        self.assertEqual(qa.fingerprint(head.types.state_dict()),original["types"])
        qa.save(root/"mixed.pt",dict(state,locator=head.state_dict(),lora=bb.weights()))
        before=qa.locate(bb,head,test,None)
        bb,head=fresh.init_transformer(root/"mixed.pt",device)
        self.assertEqual(before,qa.locate(bb,head,test,None))
        mlp=qa.classifier(bb.hidden,n_types=2).eval()
        mlp.load_state_dict(types)
        result=qa.evaluate(bb,head,mlp,test,None,mix.THRESHOLDS,root/"test")
        self.assertEqual(result["n"],len(test))
        self.assertEqual(qa.fingerprint(mlp.state_dict()),original["type_mlp"])
        with torch.no_grad():
            for r in test:
                h,offsets=bb.encode(r,None)
                packed,_=run_decoder.pack(head(h,offsets,len(r["response"])),r["id"],r["response"],len(h))
                for mode in run_decoder.FIXED:
                    self.assertEqual(run_decoder.project(packed,mode)["id"],r["id"])
