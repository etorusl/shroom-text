"""One CPU head pass must reproduce four independently decoded policies."""
import unittest

import torch

from scripts import run_decoder as runner
from shroom.scoring import RAG_CATS, decode, topk_confidence


TEXT = "Alpha, beta. X! Gamma?"
UNITS = [[0,12],[13,15],[16,len(TEXT)]]
POLICIES = {"baseline":(.5,.5), "gate":(.5,0.), "topk":(0.,.5), "bio":(0.,0.)}


def fixture(g, p, mask=3):
    tags = torch.zeros(len(TEXT),dtype=torch.long)
    # First two spans should merge, X is too short, and orphan I starts Gamma.
    if mask & 1:
        tags[:5] = torch.tensor([1,2,2,2,2])
        tags[7:11] = torch.tensor([1,2,2,2])
    tags[13] = 1
    if mask & 2:
        tags[16:] = 2
    probs = torch.full((len(TEXT),),float(p))
    types = torch.zeros((len(TEXT),2))
    types[:,0] = 1.
    z=dict(g=torch.tensor(float(g)),p=probs,bio=torch.nn.functional.one_hot(tags,3).float(),types=types)
    raw=dict(g=float(z["g"].sigmoid()),p=probs.sigmoid().tolist(),
             bio=tags.tolist(),types=types.sigmoid().tolist())
    return z, raw


def reference(raw, mode):
    gate, tau = POLICIES[mode]
    return [dict(start=r["start"], end=r["end"])
            for r in decode(raw, TEXT, categories=RAG_CATS, g_thr=gate,tau=tau,
                            min_len=3, merge_gap=2)]


class DecoderPolicies(unittest.TestCase):
    def test_exact_parity(self):
        self.assertEqual(set(runner.FIXED),set(POLICIES))
        for g in (-1.,0.,1.):
            for p in (-1.,0.,1.):
                with self.subTest(g=g,p=p):
                    z,expected=fixture(g,p)
                    packed,raw=runner.pack(z,"id",TEXT,91)
                    self.assertEqual(raw,expected)
                    self.assertEqual(packed["g"],expected["g"])
                    self.assertEqual(packed["topk"],topk_confidence(expected["p"]))
                    self.assertEqual(packed["bio_spans"],[dict(start=0,end=11),dict(start=16,end=21)])
                    for mode in POLICIES:
                        self.assertEqual(runner.project(packed,mode),
                                         dict(id="id",labels=reference(expected,mode)))

    def test_reference_and_lengths(self):
        z,expected=fixture(1.,1.)
        packed,_=runner.pack(z,"a",TEXT,42)
        labels=[dict(s,label="unsupported") for s in reference(expected,"baseline")]
        ref=dict(id="a",labels=labels,g=expected["g"],tokens=42,topk=topk_confidence(expected["p"]))
        runner.verify_reference(packed,ref)
        runner.verify_reference(packed,dict(id="a",labels=labels,g=expected["g"]+.0005))
        for delta in (dict(id="b"),dict(labels=[]),dict(tokens=43),dict(topk=.1),dict(g=.1)):
            with self.assertRaises(ValueError):
                runner.verify_reference(packed,ref|delta)
        with self.assertRaises(ValueError):
            runner.pack(z,"a",TEXT+" ",42)
        with self.assertRaises(ValueError):
            runner.project(packed,"bogus")

    def test_score_sets_keeps_contrasts_separate(self):
        rows,cache = [],[]
        for v,(g,p) in enumerate(((1,1),(1,-1),(-1,1),(1,1))):
            z,raw=fixture(g,p,v)
            key=f"case:{v}"
            cache.append(runner.pack(z,key,TEXT,30)[0])
            rows.append(dict(id=key,response=TEXT,labels=reference(raw,"bio"),
                             meta=dict(units=UNITS,source="cuad",gold=int(v!=0))))
        results=runner.score_sets({"natural":(rows,{}),"cuad":(rows[:2],{})},
                                  {"natural":cache,"cuad":cache[:2]},runner.FIXED)
        for mode,expected in (("baseline",0),("gate",1),("topk",1),("bio",2)):
            metrics=results[mode]
            self.assertEqual(metrics["english"],metrics["cuad"])
            self.assertEqual(metrics["english"]["n"],2)
            loc=metrics["natural"]["relocation"]
            self.assertEqual(loc,metrics["natural"]["long"])
            self.assertEqual(loc["exact"],expected)
            self.assertEqual(loc["move"],int(expected==2))
            self.assertEqual(loc["all_four"],int(expected==2))
            self.assertEqual(metrics["natural"]["response"]["tp"],1+expected)


if __name__=="__main__":
    unittest.main()
