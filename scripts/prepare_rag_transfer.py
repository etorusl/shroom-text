"""Convert four audited public evaluation sets to the frozen RAGTruth Echo schema.

Only context, prompt and response are model inputs. Character offsets are Unicode
code points into the exact source response, with an exclusive end.
"""
import argparse
import ast
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path


AUDIT = Path(__file__).resolve().parents[1] / 'output/analysis/rag-datasets/metrics.json'
RUS_TYPES = {'Contradiction': 'contradiction', 'Unconfirmed': 'unsupported'}
TRIVIA_TYPES = {'contradicts': 'contradiction', 'not-mentioned': 'unsupported',
                'supports': None, 'supplementary': None}
FILES = {'techqa': ['techqa.parquet'], 'rushallu': ['sberquad-rag.csv', 'ruscibench-rag.csv'],
         'cuad': ['cuad.parquet'], 'trivia': ['triviaplus_dataset.parquet']}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def group(*parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()[:24]


def align_sentences(response, sentences):
    """Match the full ordered sequence, so repeated sentences remain distinct."""
    positions = [i for i, c in enumerate(response) if not c.isspace()]
    compact = ''.join(response.split())
    units, pos = [], 0
    for sentence in sentences:
        needle = ''.join(sentence.split())
        if not needle or not compact.startswith(needle, pos):
            raise ValueError(f'Sentence alignment failed at nonspace offset {pos}')
        end = pos + len(needle)
        units.append([positions[pos], positions[end - 1] + 1])
        pos = end
    if pos != len(positions):
        raise ValueError('Uncovered suffix in response')
    return units


def span(response, bounds, label):
    start, end = bounds
    return dict(start=start, end=end, label=label, text=response[start:end])


def bench_row(r, name):
    prompt, context, response = r['question'], '\n\n'.join(r['documents']), r['response']
    keys = [k.rstrip('.') for k, _ in r['response_sentences']]
    raw = r['unsupported_response_sentence_keys']
    unsupported = {k.rstrip('.') for k in raw}
    if (len(set(keys)) != len(keys) or len(unsupported) != len(raw)
            or not unsupported.issubset(keys)):
        raise ValueError(f"Unresolved RAGBench sentence key for {r['id']}")
    units = align_sentences(response, [s for _, s in r['response_sentences']])
    labels = [span(response, bounds, None) for k, bounds in zip(keys, units, strict=True)
              if k in unsupported]
    gid = group(context) if name == 'cuad' else group(prompt, context)
    if type(r['adherence_score']) is not bool:
        raise ValueError('Expected boolean adherence_score')
    generator = r['generation_model_name']
    meta = dict(group=gid, generator=generator, source=name, position=None, units=units,
                gold=int(not r['adherence_score']), key_cleanup=any(k.endswith('.') for k in raw))
    return dict(id=f"{name}:{r['id']}:{generator}", context=context, prompt=prompt,
                response=response, labels=labels, meta=meta)


def russian_row(r, source):
    annotations = json.loads(r['answer'])
    tags = {a['type'] for a in annotations if a['type']}
    if tags and tags.isdisjoint(RUS_TYPES):
        return None  # Out-of-task labels alone must not become negatives.
    docs = [x['doc_text'] for x in ast.literal_eval(r['docs'])]
    position = int(r['rel_position_mod'])
    if len(docs) != 5 or position not in range(-1, 5):
        raise ValueError('Unexpected RusHallu document layout')
    prompt, context, response = r['query_text'], '\n\n'.join(docs), r['model_output']
    labels, ambiguous = [], False
    for a in annotations:
        if a['type'] not in RUS_TYPES:
            continue
        quote = a['span']
        start = response.find(quote)
        if not quote.strip() or start == -1:
            raise ValueError(f"Missing RusHallu quote in {source}:{r['query_id']}")
        ambiguous |= response.find(quote, start + 1) != -1
        labels.append(span(response, (start, start + len(quote)), RUS_TYPES[a['type']]))
    labels.sort(key=lambda x: (x['start'], x['end']))
    meta = dict(group=group(prompt, context), generator='YandexGPT-5-Lite', source=source,
                position=position, units=[], gold=int(bool(tags.intersection(RUS_TYPES))),
                ambiguous=ambiguous, other_tags=sorted(tags.difference(RUS_TYPES)))
    return dict(id=f"rushallu:{source}:{r['query_id']}", context=context, prompt=prompt,
                response=response, labels=labels, meta=meta)


def trivia_row(r):
    prompt, context, response = r['question'], r['article'], r['answer']
    units = align_sentences(response, r['answer_sentence_list'])
    types = (TRIVIA_TYPES[x] for x in r['sentence_level_majority_vote'])
    labels = [span(response, bounds, label) for bounds, label in zip(units, types, strict=True)
              if label is not None]
    meta = dict(group=group(prompt, context), generator=r['model'], source=r['source'],
                position=None, units=units, gold=r['response_level_label_binary'])
    return dict(id=f"trivia:{r['__index_level_0__']}", context=context, prompt=prompt,
                response=response, labels=labels, meta=meta)


def convert(name, paths):
    import pyarrow.parquet as pq
    if name == 'rushallu':
        for path in paths:
            with path.open(encoding='utf-8-sig', newline='') as f:
                for r in csv.DictReader(f):
                    row = russian_row(r, path.stem)
                    if row is not None:
                        yield row
    elif name == 'trivia':
        cols = ['question', 'article', 'answer', 'model', 'source', 'answer_sentence_list',
                'sentence_level_majority_vote', 'response_level_label_binary', '__index_level_0__']
        for r in pq.read_table(paths[0], columns=cols, filters=[('split', '=', 'test')]).to_pylist():
            yield trivia_row(r)
    else:
        cols = ['id', 'documents', 'question', 'response', 'generation_model_name',
                'response_sentences', 'unsupported_response_sentence_keys', 'adherence_score']
        for r in pq.read_table(paths[0], columns=cols).to_pylist():
            yield bench_row(r, name)


def validate(r):
    if not all(r[k].strip() for k in ('id', 'context', 'prompt', 'response')):
        raise ValueError(f"Empty field in {r['id']}")
    if r['meta']['gold'] != int(bool(r['labels'])):
        raise ValueError(f"Response and local labels disagree in {r['id']}")
    for s in r['labels']:
        if not (0 <= s['start'] < s['end'] <= len(r['response'])
                and s['text'] == r['response'][s['start']:s['end']] and s['text'].strip()):
            raise ValueError(f"Invalid span in {r['id']}")


def build(src, out):
    audit = json.loads(AUDIT.read_text())
    source_hashes = {}
    for filenames in FILES.values():
        for filename in filenames:
            actual = digest(src/filename)
            if actual != audit['files'][filename]['sha256']:
                raise ValueError(f"Source differs from audited version: {filename}")
            source_hashes[filename] = actual
    out.mkdir(parents=True, exist_ok=True)
    stats, all_ids = {}, set()
    for name, filenames in FILES.items():
        rows = list(convert(name, [src/f for f in filenames]))
        ref = audit['trivia_test' if name == 'trivia' else name]
        if name == 'rushallu':
            ref = ref['target_vs_clean']
        for r in rows:
            validate(r)
            if r['id'] in all_ids:
                raise ValueError(f"Duplicate row {r['id']}")
            all_ids.add(r['id'])
        positive = sum(r['meta']['gold'] for r in rows)
        if (len(rows), positive) != (ref['responses'], ref['errors']):
            raise ValueError(f"Counts differ from audited version for {name}")
        path = out/(name+'.jsonl')
        tmp = path.with_suffix('.tmp')
        with tmp.open('w', encoding='utf-8') as f:
            for r in rows:
                print(json.dumps(r, ensure_ascii=False, separators=(',', ':')), file=f)
        tmp.replace(path)
        stats[name] = dict(n=len(rows), positive=positive, bytes=path.stat().st_size,
                           sha256=digest(path), groups=len({r['meta']['group'] for r in rows}),
                           labels=Counter(s['label'] or 'untyped' for r in rows for s in r['labels']),
                           ambiguous=sum(r['meta'].get('ambiguous', False) for r in rows),
                           key_cleanup=sum(r['meta'].get('key_cleanup', False) for r in rows))
        print(name, stats[name], flush=True)
    manifest = dict(sources=source_hashes, datasets=stats, total=len(all_ids))
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--src', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    build(args.src, args.out)
