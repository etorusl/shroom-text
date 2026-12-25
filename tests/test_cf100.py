"""Integrity checks for the fixed, paired single-fact experiment."""
from collections import Counter
import hashlib
import unittest

from scripts.cf100 import build, KINDS, pack, VARIANTS
from scripts.report_cf100 import compare, summarize


class CF100Test(unittest.TestCase):
    def test_exact_experiment_input(self):
        items=build()
        self.assertEqual(len(items),300)
        self.assertEqual(hashlib.sha256(pack(items)).hexdigest(),
                         "bf5a81b5b8ee5f94599dcaaa239ca85a0c5c23f10d67bf1d05c7c2f9021174ee")
        counts=Counter()
        for i in range(0,len(items),3):
            orig, change, ctrl=items[i:i+3]
            self.assertEqual([x['meta']['variant'] for x in (orig,change,ctrl)],list(VARIANTS))
            self.assertEqual(len({(x['prompt'],x['response']) for x in (orig,change,ctrl)}),1)
            self.assertEqual(len({x['context'] for x in (orig,change,ctrl)}),3)
            self.assertFalse(orig['labels'] or ctrl['labels'])
            t,=change['labels']
            self.assertEqual(change['response'][t['start']:t['end']],t['text'])
            self.assertEqual(change['context'].count(t['text']),int(change['meta']['other_mention']))
            counts[change['meta']['kind'],t['label'],change['meta']['other_mention']]+=1
        self.assertEqual(len(counts),len(KINDS)*4)
        self.assertEqual(set(counts.values()),{5})

    def test_thresholds_overlap_exact_and_type_are_distinct(self):
        o,e,p=build()[:3]
        t,=e['labels']
        def sample(item,g,spans):
            n=len(item['response'])
            return item,dict(g=g,p=[.9]*n,bio=[0]*n),dict(labels=spans)
        group=dict(supported=sample(o,.7,[]),edited=sample(e,.9,[dict(t,start=t['start']-1)]),
                   paraphrase=sample(p,.2,[]))
        res=summarize([compare(group)])
        self.assertEqual(res['gate_switch'],0)
        self.assertEqual(res['final_switch'],1)
        self.assertEqual(res['hits_with_correct_type'],1)
        self.assertEqual(res['only_exact'],0)
        group['edited']=sample(e,.9,[dict(t,label='unsupported')])
        res=summarize([compare(group)])
        self.assertEqual(res['only_exact'],1)
        self.assertEqual(res['only_exact_typed'],0)
        group['edited']=sample(e,.9,[t])
        self.assertEqual(summarize([compare(group)])['all_three_strict'],1)
