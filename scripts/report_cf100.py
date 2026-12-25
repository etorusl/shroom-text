"""Audit CF100 output and compare original/edited answers along with semantic controls."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.cf100 import build, KINDS, pack, VARIANTS
from scripts.report_ragtruth import paired, rank_metrics, mask
from shroom.rag_metrics import rag_scores
from shroom.scoring import decode, score, topk_confidence, RAG_CATS


def intervals(spans):
    return [(s['start'],s['end']) for s in spans]


def audit(path):
    items=build()
    if (path/'items.jsonl').read_bytes()!=pack(items):
        raise ValueError("Inputs differ from tracked fixtures")
    raw=paired(items,path/'raw.jsonl')
    pred=paired(items,path/'predictions.jsonl')
    examples=paired(items,path/'examples.jsonl')
    metrics=json.loads((path/'metrics.json').read_text())
    gates=metrics['thresholds']
    if (gates!={'g_thr':.5,'tau':.5} or metrics['types']!='mlp'
            or metrics['postprocessing']!={'min_len':3,'merge_gap':2}
            or rag_scores(items,pred)!=metrics['rag']):
        raise ValueError("Inconsistent scores or protocol")
    for k,v in score(items,pred).items():
        np.testing.assert_allclose(metrics['final'][k],v,atol=1e-10,rtol=0)
    by_source={}
    for i,r,p,x in zip(items,raw,pred,examples,strict=True):
        if (any(i[k]!=x[k] for k in ('id','context','prompt','response'))
                or i['labels']!=x['gold'] or r['g']!=x['g']
                or len(i['response'])!=len(r['p'])):
            raise ValueError(f"Bad input alignment {i['id']}")
        y=decode(r,i['response'],categories=RAG_CATS,**gates)
        ungated=decode(r,i['response'],categories=RAG_CATS,g_thr=0,postprocess=False)
        if (intervals(y)!=intervals(p['labels']) or intervals(ungated)!=intervals(x['bio_candidates'])
                or [dict(s,text=i['response'][s['start']:s['end']]) for s in p['labels']]!=x['predicted']):
            raise ValueError(f"Bad decoding {i['id']}")
        np.testing.assert_allclose(topk_confidence(r['p']),x['topk'],atol=1e-10,rtol=0)
        source=i['meta']['source_id']
        by_source.setdefault(source,{})[i['meta']['variant']]=(i,r,p)
    rows=[compare(group) for group in by_source.values()]
    # The primary metrics count each pair once. The control is not a second negative.
    ix=[j for j,i in enumerate(items) if i['meta']['variant']!='paraphrase']
    primary=rag_scores([items[j] for j in ix],[pred[j] for j in ix])
    gate_ranking=rank_metrics([bool(items[j]['labels']) for j in ix],[raw[j]['g'] for j in ix])
    return rows,primary,gate_ranking,metrics['types_on_gold_spans']


def compare(group):
    (o,ro,po),(e,re,pe),(p,rp,pp)=(group[v] for v in VARIANTS)
    assert o['response']==e['response']==p['response'] and o['prompt']==e['prompt']==p['prompt']
    t=e['labels'][0]
    a,b=t['start'],t['end']
    m=e['meta']
    rows=pe['labels']
    n=len(e['response'])
    expected=mask([t],n)
    final=mask(rows,n)
    bio=np.asarray(re['bio'])!=0
    hit=[s for s in rows if s['start']<b and s['end']>a]
    matched=any(s['label']==t['label'] for s in hit)
    exact=(a,b) in intervals(rows)
    only=len(rows)==1 and exact
    def in_target(raw):
        return float(np.mean(raw['p'][a:b]))
    def spans(xs):
        return [dict(s,text=e['response'][s['start']:s['end']]) for s in xs['labels']]
    return dict(id=m['source_id'],kind=m['kind'],edit=m['edit'],other_mention=m['other_mention'],
                target=t['text'],start=a,end=b,
                g_original=ro['g'],g_edited=re['g'],g_paraphrase=rp['g'],
                target_score_original=in_target(ro),target_score_edited=in_target(re),
                target_score_paraphrase=in_target(rp),topk_edited=topk_confidence(re['p']),
                flag_original=bool(po['labels']),flag_edited=bool(rows),flag_paraphrase=bool(pp['labels']),
                bio_hit=bool(bio[a:b].any()),bio_exact=bool(np.array_equal(bio,expected)),
                full_coverage=bool(final[a:b].all()),hit=bool(hit),correct_type=matched,exact=exact,
                only_exact=only,only_exact_typed=only and matched,
                iou=float((final&expected).sum()/(final|expected).sum()),
                original_spans=spans(po),edited_spans=spans(pe),paraphrase_spans=spans(pp),
                question=e['prompt'],answer=e['response'],original_context=o['context'],
                edited_context=e['context'],paraphrase_context=p['context'])


def summarize(rows):
    col=lambda name: np.asarray([r[name] for r in rows])
    count=lambda x:int(np.count_nonzero(x))
    x,y,z=[col('flag_'+v) for v in ('original','edited','paraphrase')]
    a,b,c=[col('g_'+v) for v in ('original','edited','paraphrase')]
    original,edited,control=[col('target_score_'+v) for v in ('original','edited','paraphrase')]
    passing=(b>=.5)&(col('topk_edited')>=.5)
    switch=~x&y
    return dict(n=len(rows), gate_means=[float(v.mean()) for v in (a,b,c)],
                gate_positives=[count(v>=.5) for v in (a,b,c)],
                gate_increase=count(b>a), gate_switch=count((a<.5)&(b>=.5)),
                gate_edit_above_both=count(b>np.maximum(a,c)),
                gate_edit_larger_than_control_change=count((b-a)>abs(c-a)),
                gate_control_changes=count((a>=.5)!=(c>=.5)),
                mean_gate_delta=float(np.mean(b-a)),mean_abs_control_delta=float(np.mean(abs(c-a))),
                target_means=[float(v.mean()) for v in (original,edited,control)],
                target_score_increased=count(edited>original),
                final_positives=[count(v) for v in (x,y,z)],
                final_switch=count(switch),reversed=count(x&~y),
                controls_changed=count(x!=z),original_and_control_clean=count(~x&~z),
                both_controls_clean_edit_positive=count(switch&~z),
                both_thresholds_pass=count(passing),
                blocked_by_gate=count(b<.5),blocked_by_topk_after_gate=count((b>=.5)&~passing),
                empty_after_passing=count(passing & ~y),
                hits_if_raw_bio=count(col('bio_hit')),exact_mask_if_raw_bio=count(col('bio_exact')),
                hits=count(col('hit')),full_coverage=count(col('full_coverage')),
                hits_with_correct_type=count(col('correct_type')),exact=count(col('exact')),
                only_exact=count(col('only_exact')),only_exact_typed=count(col('only_exact_typed')),
                switched_with_hit=count(switch & col('hit')),
                switched_with_typed_hit=count(switch & col('correct_type')),
                all_three_strict=count(~x&~z&col('only_exact_typed')),
                mean_edited_iou=float(col('iou').mean()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--path',type=Path,default=ROOT/'runs'/'ragtruth-echo'/'cf100')
    parser.add_argument('--out',type=Path,default=ROOT/'output'/'cf100')
    args=parser.parse_args()
    rows,primary,ranking,types=audit(args.path)
    def split(k,values):
        return {str(v):summarize([r for r in rows if r[k]==v]) for v in values}
    report=dict(order=['original','edited','paraphrase'],all=summarize(rows),
                by_edit=split('edit',RAG_CATS),by_kind=split('kind',KINDS),
                other_mention=split('other_mention',[True,False]),
                by_edit_and_mention={f'{cat}_{v}':summarize([r for r in rows
                    if r['edit']==cat and r['other_mention']==v]) for cat in RAG_CATS for v in (True,False)},
                primary_200=primary,gate_ranking_200=ranking,types_on_gold=types)
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    (args.out/'cases.jsonl').write_bytes(pack(rows))
    with (args.out/'cases.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,list) else v for k,v in row.items()})
    print(json.dumps({k:report[k] for k in ('all','gate_ranking_200','types_on_gold')},indent=2))


if __name__=='__main__':
    main()
