"""Prepare five-source RAG locator training data, keeping original response offsets.

Run after prepare_ragtruth_qa.py and prepare_ragognize.py. Supply the original
transfer evaluation files plus {techqa,cuad}-{train,validation}.parquet.
Test examples only contribute exclusion keys. No test split is exported.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path

if __package__:
    from .prepare_rag_transfer import FILES, bench_row, convert, digest, trivia_row, validate
else:
    from prepare_rag_transfer import FILES, bench_row, convert, digest, trivia_row, validate


NATIVE = {'ragtruth': 'ragtruth-qa', 'ragognize': 'ragognize'}
DATASETS = (*NATIVE, 'techqa', 'cuad', 'trivia')
BENCH = ['id', 'documents', 'question', 'response', 'generation_model_name',
         'response_sentences', 'unsupported_response_sentence_keys', 'adherence_score']
TRIVIA = ['question', 'article', 'answer', 'model', 'source', 'answer_sentence_list',
          'sentence_level_majority_vote', 'response_level_label_binary', '__index_level_0__']


def sources(data, src, name, split):
    if name in NATIVE:
        return [data / NATIVE[name] / f'{split}.jsonl']
    if split == 'test' or name == 'trivia':
        return [src / filename for filename in FILES[name]]
    suffix = 'validation' if split == 'dev' else 'train'
    return [src / f'{name}-{suffix}.parquet']


def rows(paths, name, split):
    if name in NATIVE:
        with paths[0].open(encoding='utf-8') as f:
            for r in map(json.loads, f):
                r['id'] = f"{name}:{r['id']}"
                r['meta']['gold'] = int(bool(r['labels']))
                yield r
    elif split == 'test':
        yield from convert(name, paths)
    else:
        import pyarrow.parquet as pq
        if name == 'trivia':
            part = 'valid' if split == 'dev' else 'train'
            table = pq.read_table(paths[0], columns=TRIVIA, filters=[('split', '=', part)])
            for r in table.to_pylist():
                yield trivia_row(r)
        else:
            for batch in pq.ParquetFile(paths[0]).iter_batches(64, columns=BENCH):
                for r in batch.to_pylist():
                    yield bench_row(r, name)


def text_hash(s):
    return hashlib.sha256(' '.join(s.casefold().split()).encode()).digest()


def keys(name, r):
    """Source IDs are dataset-specific. Also check full texts across datasets."""
    yield 'context', text_hash(r['context'])
    if name != 'cuad':  # CUAD deliberately repeats a fixed bank of questions.
        yield 'question', text_hash(r['prompt'])
    if name in NATIVE:
        field = 'source_id' if name == 'ragtruth' else 'user_prompt_index'
        yield name, r['meta'][field]
    elif name in ('techqa', 'cuad'):
        source_id = r['id'].rsplit(':', 1)[0]
        yield name, source_id.rsplit('__', 1)[0] if name == 'cuad' else source_id


def compact(name, r):
    # A null type still represents a positive span. Preserve adjacent sentences
    # separately and keep the original Unicode text, including all whitespace.
    labels = [dict(start=s['start'], end=s['end'], label=s['label']) for s in r['labels']]
    return dict(id=r['id'], context=r['context'], prompt=r['prompt'], response=r['response'],
                labels=labels, meta=dict(dataset=name))


def select(name, examples, held_out, reserve, ids, split, stream):
    stats = Counter(raw=0, raw_positive=0, n=0, positive=0, spans=0, untyped=0)
    signatures, pending = defaultdict(set), []
    for r in examples:
        validate(r)  # Fail closed on bad alignment or gate/span disagreement.
        if r['id'] in ids:
            raise ValueError(f"Duplicate row ID {r['id']}")
        ids.add(r['id'])
        stats.update(raw=1, raw_positive=int(bool(r['labels'])))
        identity = list(keys(name, r))
        if split != 'train':
            reserve.update(identity)
        if split == 'test':
            continue
        match = next((held_out[k] for k in identity if k in held_out), None)
        if match:
            stats[f'excluded_{match}'] += 1
            continue
        item = compact(name, r)
        if split == 'dev':
            item['meta']['units'] = r['meta'].get('units', [])
        text = (item['prompt'], item['context'], item['response'])
        signatures[text].add(tuple(sorted((s['start'], s['end']) for s in item['labels'])))
        pending.append((text, item))
    # Keep distinct generator samples with identical targets. Reject every
    # training copy if the very same input was assigned incompatible masks.
    stats['repeated_inputs'] = len(pending) - len(signatures)
    for text, item in pending:
        if split == 'train' and len(signatures[text]) > 1:
            stats['excluded_conflicting'] += 1
            continue
        labels = item['labels']
        stats.update(n=1, positive=int(bool(labels)), spans=len(labels),
                     untyped=sum(s['label'] is None for s in labels))
        print(json.dumps(item, ensure_ascii=False, separators=(',', ':')), file=stream)
    return dict(stats)


def build(data, src, out):
    out.mkdir(parents=True, exist_ok=True)
    report = dict(sources={}, held_out_test={}, splits={}, outputs={})
    held_out, ids = {}, set()
    for split in ('test', 'dev', 'train'):
        reserve, stats = set(), {}
        path = out / f'{split}.jsonl'
        tmp = path.with_suffix('.tmp')
        names = (*DATASETS, 'rushallu') if split == 'test' else DATASETS
        target = nullcontext() if split == 'test' else tmp.open('w', encoding='utf-8')
        with target as stream:
            for name in names:
                paths = sources(data, src, name, split)
                report['sources'][f'{name}/{split}'] = {p.name: digest(p) for p in paths}
                counts = select(name, rows(paths, name, split), held_out, reserve, ids, split, stream)
                if split == 'test':
                    report['held_out_test'][name] = counts['raw']
                else:
                    stats[name] = counts
                    if not 0 < counts['positive'] < counts['n']:
                        raise ValueError(f'Missing class in {name}/{split}')
                print(split, name, counts, flush=True)
        for key in reserve:
            held_out.setdefault(key, split)
        if split == 'test':
            continue
        tmp.replace(path)
        report['splits'][split] = stats
        report['outputs'][split] = dict(sha256=digest(path),
            n=sum(s['n'] for s in stats.values()), positive=sum(s['positive'] for s in stats.values()))
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--src', type=Path, default=Path('.scratch/rag_candidates'))
    parser.add_argument('--out', type=Path, default=Path('.scratch/mix01'))
    args = parser.parse_args()
    print(build(args.data, args.src, args.out)['outputs'])
