"""Verify mixed locator supervision and exclusions without downloading any datasets."""
import io
import json
import unittest

from scripts.prepare_rag_mix import keys, select
from scripts.prepare_rag_transfer import bench_row, trivia_row


def bench(tag='Q', question='Цена?', context='Цена 3 €', name='techqa'):
    return bench_row(dict(
        id=tag, documents=[context], question=question,
        response='  Цена 3 €.\n\nЦена 4 €. А завтра — 5 €.',
        response_sentences=[['a', 'Цена 3 €.'], ['b', 'Цена 4 €.'], ['c', 'А завтра — 5 €.']],
        generation_model_name='M1', unsupported_response_sentence_keys=['b.', 'c'],
        adherence_score=False), name)


def collect(rows, name='techqa', split='train', held_out=None):
    dest, reserve = io.StringIO(), set()
    counts = select(name, rows, held_out or {}, reserve, set(), split, dest)
    return counts, [json.loads(s) for s in dest.getvalue().splitlines()], reserve


class PrepareMixTest(unittest.TestCase):
    def test_sentences_with_no_type_are_positive(self):
        counts, [item], _ = collect([bench()], split='dev')
        self.assertEqual((counts['positive'], counts['untyped']), (1, 2))
        spans = item['labels']
        self.assertEqual([s['label'] for s in spans], [None, None])
        self.assertEqual([item['response'][s['start']:s['end']] for s in spans],
                         ['Цена 4 €.', 'А завтра — 5 €.'])
        self.assertEqual(item['meta']['dataset'], 'techqa')
        self.assertEqual(item['meta']['units'][1:], [[s['start'], s['end']] for s in spans])

    def test_untyped_native_interval_is_unchanged(self):
        row = dict(id='ragognize:x', context='x', prompt='y', response='Здесь ошибка 2.',
                   labels=[dict(start=13, end=14, text='2', label=None, prob=1.0)],
                   meta=dict(user_prompt_index=7, gold=1))
        counts, [item], _ = collect([row], 'ragognize', 'dev')
        self.assertEqual(item['meta']['units'], [])
        self.assertEqual(item['labels'], [dict(start=13, end=14, label=None)])
        self.assertEqual(counts['positive'], 1)

    def test_held_out_sources_contexts_and_prompts(self):
        counts, exported, protected = collect([bench()], split='test')
        self.assertEqual((counts['raw'], exported), (1, []))
        other = [bench('Q', 'other?', 'other'), bench('Z', ' ЦЕНА? ', 'different'),
                 bench('P', 'x', 'ЦЕНА \n 3 €'), bench('Y', 'unused', 'unseen')]
        counts, [allowed], reserved = collect(other, split='dev',
                                              held_out=dict.fromkeys(protected, 'test'))
        self.assertEqual(counts['excluded_test'], 3)
        self.assertEqual(allowed['id'], other[-1]['id'])
        self.assertTrue(set(keys('techqa', other[-1])).issubset(reserved))

    def test_cuad_different_contracts_may_share_templates(self):
        _, _, protected = collect([bench('X__abc', name='cuad')], 'cuad', 'test')
        batch = [bench('X__xyz', context='other', name='cuad'),
                 bench('Y__abc', context='different', name='cuad'),
                 bench('Z__abc', name='cuad')]
        counts, [allowed], _ = collect(batch, 'cuad', held_out=dict.fromkeys(protected, 'test'))
        self.assertEqual(counts['excluded_test'], 2)
        self.assertEqual(allowed['id'], 'cuad:Y__abc:M1')

    def test_conflicting_annotation_discards_all_train_copies(self):
        def example(i, label):
            return trivia_row(dict(
                __index_level_0__=i, source='nq', question='What?', article='Context',
                answer='A B C.', answer_sentence_list=['A', 'B C.'], model='test',
                sentence_level_majority_vote=['supplementary', label],
                response_level_label_binary=int(label != 'supports')))

        one, two = example(1, 'contradicts'), example(2, 'supports')
        counts, output, _ = collect([one, two], 'trivia')
        self.assertEqual((output, counts['excluded_conflicting']), ([], 2))
        counts, [item], _ = collect([one], 'trivia')
        self.assertEqual(item['labels'], [dict(start=2, end=6, label='contradiction')])
        self.assertEqual(counts['positive'], 1)

    def test_inconsistent_targets_and_duplicate_ids_abort(self):
        with self.assertRaisesRegex(ValueError, 'disagree'):
            collect([dict(bench(), labels=[])])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            collect([bench(), bench()])
