"""Build the grouped binary Guardian splits on Everest, keeping only metadata in memory."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import gzip
import hashlib
import io
import json
from pathlib import Path
import random

if __package__:
    from .prepare_guardian_gate import EXCLUDED, short_hash
else:
    from prepare_guardian_gate import EXCLUDED, short_hash


def archive_lines(path):
    import pyarrow as pa
    with pa.input_stream(str(path), compression="zstd") as z:
        yield from io.BufferedReader(z, buffer_size=1 << 20)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def row(x, cluster):
    return dict(id=short_hash(x['sample_id']), context=x['prompt'], prompt='',
                response=x['response'], label=x['label'], cluster=cluster, kind=x['kind'],
                origin='+'.join(x['origins']) or 'none', domain=x['domain'])


def pilot_rows(directory):
    result = {}
    with (directory/'inputs.jsonl').open(encoding='utf8') as f, (directory/'labels.jsonl').open(encoding='utf8') as g:
        for item, gold in zip(map(json.loads, f), map(json.loads, g), strict=True):
            if item['id'] != gold['id'] or gold['line'] in result:
                raise ValueError('Pilot IDs or lines are inconsistent')
            result[gold['line']] = item | {k: gold[k] for k in ('label', 'cluster', 'kind', 'origin', 'domain')}
    return result


def keys(x):
    # Include the actual model input even when upstream IDs or checksums differ.
    digest = hashlib.sha256(json.dumps([x['prompt'], x['response'].rstrip()],
                                       ensure_ascii=False).encode()).hexdigest()
    identity = [('id', short_hash(x['sample_id'])), ('text', digest)]
    if x['input_sha256']:
        identity.append(('input', x['input_sha256']))
    related = [(k, v) for k in ('task_families', 'trajectories') for v in x[k] if v]
    return identity, related


def assign(lines, pilot, seed, dev_size=512):
    stats = Counter()
    parent, owners, examples, seen_pilot = {}, {}, {}, set()
    signatures = defaultdict(set)

    def root(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    for n, line in enumerate(lines, 1):
        stats['archive'] += 1
        x = json.loads(line)
        test = n in pilot
        if test:
            if (not x['in_historical_eval'] or x['in_historical_train']
                    or row(x, pilot[n]['cluster']) != pilot[n]):
                raise ValueError(f'Pilot mismatch on line {n}')
            seen_pilot.add(n)
        else:
            if not x['in_historical_train'] or x['in_historical_eval']:
                stats['outside_train_only'] += 1
                continue
            stats['historical_train_only'] += 1
            if x['label_status'] != 'labeled' or x['label'] not in (0, 1):
                stats['invalid_label'] += 1
                continue
            if not x['prompt'].strip() or not x['response'].strip():
                stats['empty'] += 1
                continue
            if not EXCLUDED.isdisjoint(x['flags']):
                stats['flagged'] += 1
                continue
            stats['candidates'] += 1

        identity, related = keys(x)
        parent[n] = n
        for key in identity + related:
            a, b = root(n), root(owners.setdefault(key, n))
            if a != b:
                parent[max(a, b)] = min(a, b)
        if not test:
            examples[n] = (identity, x['label'])
            for k in identity:
                signatures[k].add((identity[1], x['label']))

    if seen_pilot != set(pilot):
        raise ValueError('Missing pilot rows in archive')
    blocked = {root(n) for n in pilot}
    groups = defaultdict(list)
    used = set()
    for n, (identity, label) in examples.items():
        group = root(n)
        if group in blocked:
            stats['overlap_test_component'] += 1
        elif any(len(signatures[k]) != 1 for k in identity):
            stats['ambiguous'] += 1
        elif used.intersection(identity):
            stats['duplicate'] += 1
        else:
            used.update(identity)
            groups[group].append(n)

    stats['distinct_groups'] = len(groups)
    stats['largest_group'] = max(map(len, groups.values()), default=0)
    stats['available'] = sum(map(len, groups.values()))
    print('selection', dict(stats), flush=True)
    if stats['available'] <= dev_size or len(groups) < 2:
        raise ValueError('Too few eligible independent groups')
    rng = random.Random(seed)
    order = list(groups)
    for _ in range(32):
        rng.shuffle(order)
        dev, size = set(), 0
        for g in order:
            new_size = size + len(groups[g])
            if abs(new_size - dev_size) < abs(size - dev_size) and new_size < stats['available']:
                dev.add(g)
                size = new_size
            if size == dev_size:
                break
        plan = {n: ('dev' if g in dev else 'train', short_hash('group-' + str(g)))
                for g in groups for n in groups[g]}
        if len({(split, examples[n][1]) for n, (split, _) in plan.items()}) == 4:
            break
    else:
        raise ValueError('Cannot obtain both classes in each split')
    return plan, stats


def build(archive, pilot_dir, out, seed=13, dev_size=512, test_size=512):
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    if (out/'manifest.json').exists():
        raise FileExistsError('Use a new output directory')
    pilot = pilot_rows(pilot_dir)
    if len(pilot) != test_size or len({r['id'] for r in pilot.values()}) != test_size:
        raise ValueError('Unexpected pilot size or duplicate ID')
    plan, stats = assign(archive_lines(archive), pilot, seed, dev_size)
    files = {s: out/(s+'.jsonl.gz') for s in ('train', 'dev', 'test')}
    counts = {s: {'n': 0, 'label': Counter(), 'kind': Counter(), 'origin': Counter()} for s in files}
    clusters = defaultdict(set)
    with ExitStack() as stack:
        writers = {s: stack.enter_context(gzip.GzipFile(str(path), mode='wb', mtime=0, compresslevel=1))
                   for s, path in files.items()}

        def emit(s, item):
            writers[s].write((json.dumps(item, ensure_ascii=False, separators=(',', ':'))+'\n').encode())
            counts[s]['n'] += 1
            for k in ('label', 'kind', 'origin'):
                counts[s][k][item[k]] += 1
            clusters[s].add(item['cluster'])

        for item in pilot.values():
            emit('test', item)
        for n, line in enumerate(archive_lines(archive), 1):
            if n in plan:
                split, cluster = plan.pop(n)
                emit(split, row(json.loads(line), cluster))
                if not plan:
                    break
        if plan:
            raise ValueError('Archive changed between passes')
    for s, path in files.items():
        counts[s].update(sha256=sha(path), bytes=path.stat().st_size, clusters=len(clusters[s]))
    manifest = dict(seed=seed, archive_sha256=sha(archive), selection=stats, splits=counts,
                    excluded_flags=sorted(EXCLUDED), dev_target=dev_size,
                    group_keys=['sample_id','input_sha256','prompt+response.rstrip','task_families','trajectories'])
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(manifest), flush=True)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'pilot', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--seed', type=int, default=13)
    args = parser.parse_args()
    build(args.archive, args.pilot, args.out, args.seed)
