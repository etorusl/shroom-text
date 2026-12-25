"""Small synthetic archives exercise grouped data splitting without GPU or pyarrow."""
import gzip
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import guardian_binary_data as data


def example(i, **kwargs):
    return dict(sample_id=f'id-{i}', in_historical_train=True, in_historical_eval=False,
                label_status='labeled', label=i % 2, prompt=f'Вопрос {i}',
                response=f'Ответ {i}', flags=[], task_families=[f'family-{i//2}'],
                trajectories=[f'trajectory-{i}'], input_sha256=f'hash-{i}',
                kind='text' if i % 2 else 'tool', origins=['ordinary'], domain=None) | kwargs


def sample_archive():
    held = [example(i, in_historical_train=False, in_historical_eval=True) for i in (0, 1)]
    bad = [example(2, task_families=['other', 'family-0']),
           example(3, task_families=[], trajectories=['trajectory-2']),
           example(4, trajectories=['trajectory-0']),
           example(5, input_sha256='hash-1'),
           example(6, prompt=held[1]['prompt'], response=held[1]['response']+' '),
           example(7, sample_id='id-0'),
           example(8, flags=['quarantined']),
           example(9, label_status='conflict'),
           example(10, in_historical_eval=True),
           example(11, response='   '),
           example(12, label=0),
           example(13, label=1, prompt='Вопрос 12', response='Ответ 12'),
           example(14, label=0),
           example(15, label=0, prompt='Вопрос 14', response='Ответ 14')]
    clean = [example(i) for i in range(16, 52)]
    return held + bad + clean


class GuardianBinaryDataTest(unittest.TestCase):
    def write_pilot(self, path, rows):
        with (path/'inputs.jsonl').open('w', encoding='utf8') as f, (path/'labels.jsonl').open('w', encoding='utf8') as g:
            # Pilot order deliberately differs from archive order.
            for n in (2, 1):
                item = data.row(rows[n-1], 'original-cluster')
                print(json.dumps({k: item[k] for k in ('id', 'context', 'prompt','response')}), file=f)
                print(json.dumps(dict(item, line=n)), file=g)

    def test_splits(self):
        rows = sample_archive()
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            self.write_pilot(root, rows)
            archive = root/'archive.jsonl'
            archive.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            with patch.object(data, 'archive_lines', side_effect=lambda p: p.read_bytes().splitlines()):
                m1, m2 = (data.build(archive, root, root/d, dev_size=8, test_size=2)
                          for d in ('first', 'second'))
                self.assertEqual(m1, m2)
                with self.assertRaises(FileExistsError):
                    data.build(archive, root, root/'first', dev_size=8, test_size=2)
            sel = m1['selection']
            self.assertEqual(sel['overlap_test_component'], 6)
            self.assertEqual(sel['flagged'], 1)
            self.assertEqual(sel['empty'], 1)
            self.assertEqual(sel['invalid_label'], 1)
            self.assertEqual(sel['ambiguous'], 2)
            self.assertEqual(sel['duplicate'], 1)
            self.assertEqual(sel['available'], 37)
            outputs = {}
            for split in ('train', 'dev', 'test'):
                path = root/'first'/(split+'.jsonl.gz')
                with gzip.open(path) as f:
                    outputs[split] = list(map(json.loads, f))
                self.assertEqual(m1['splits'][split]['sha256'], data.sha(path))
                self.assertEqual(m1['splits'][split]['n'], len(outputs[split]))
                self.assertEqual(set(m1['splits'][split]['label']), {0, 1})
            self.assertEqual(outputs['test'], list(data.pilot_rows(root).values()))
            self.assertEqual(len(outputs['dev']), 8)
            owners, ids = {}, set()
            by_uid = {data.short_hash(r['sample_id']):r for r in reversed(rows)}
            for split, items in outputs.items():
                for x in items:
                    self.assertNotIn(x['id'], ids)
                    ids.add(x['id'])
                    original = by_uid[x['id']]
                    for group in data.keys(original):
                        for identity in group:
                            self.assertEqual(owners.setdefault(identity, split), split)

    def test_changed_pilot(self):
        rows = sample_archive()
        pilot = {1: data.row(rows[0], 'fixed')}
        rows[0]['label'] = 1 - rows[0]['label']
        with self.assertRaisesRegex(ValueError, 'Pilot mismatch'):
            data.assign(map(json.dumps, rows), pilot, 13, dev_size=4)

    def test_giant_component_fails(self):
        rows = [example(i, task_families=['shared']) for i in range(20)]
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, 'Too few'):
            data.assign(map(json.dumps, rows), {}, 13, dev_size=4)
