"""Small synthetic cases for the public zero-shot transfer set conversion."""
import json
import unittest

from scripts.prepare_rag_transfer import align_sentences, bench_row, russian_row, trivia_row, validate


class TransferDataTest(unittest.TestCase):
    def test_order_and_unicode(self):
        text = '  А📚\nб.   А📚 б.\n'
        offsets = align_sentences(text, ['А📚 б.', 'А📚 б.'])
        self.assertEqual([text[a:b] for a, b in offsets], ['А📚\nб.', 'А📚 б.'])
        for bad in [['А📚 б.'], ['А б.', 'А📚 б.'], ['А📚 б.', '', 'А📚 б.']]:
            with self.assertRaises(ValueError):
                align_sentences(text, bad)

    def test_techqa_ids_key_cleanup_and_groups(self):
        data = dict(id='x', question='which?', documents=['1', '2'], response='Yes.\nNo.',
                    generation_model_name='a', adherence_score=False,
                    response_sentences=[['a', 'Yes.'], ['b', 'No.']],
                    unsupported_response_sentence_keys=['b.'])
        t1 = bench_row(data, 'techqa')
        validate(t1)
        self.assertEqual(t1['context'], '1\n\n2')
        self.assertEqual(t1['labels'], [dict(start=5, end=8, text='No.', label=None)])
        self.assertTrue(t1['meta']['key_cleanup'])
        t2 = bench_row(dict(data, generation_model_name='b'), 'techqa')
        self.assertNotEqual(t1['id'], t2['id'])
        self.assertEqual(t1['meta']['group'], t2['meta']['group'])
        a = bench_row(data, 'cuad')
        b = bench_row(dict(data, question='where?'), 'cuad')
        self.assertEqual(a['meta']['group'], b['meta']['group'])
        for keys in (['d.'], ['a', 'a.']):
            with self.assertRaises(ValueError):
                bench_row(dict(data, unsupported_response_sentence_keys=keys), 'techqa')

    def test_russian_filter_and_first_match(self):
        def row(*tags):
            raw = dict(query_id='id', query_text='Когда?', model_output='В мае. В мае.',
                       docs=str([dict(doc_text=str(x)) for x in range(5)]),
                       rel_position_mod='-1', answer=json.dumps([dict(type=t, span='мае') for t in tags]))
            return russian_row(raw, 'sberquad-rag')

        good = row(None)
        validate(good)
        self.assertFalse(good['labels'])
        self.assertIsNone(row('Missing'))
        r = row('Unconfirmed', 'Partial')
        validate(r)
        self.assertEqual(r['meta']['position'], -1)
        self.assertEqual(r['meta']['other_tags'], ['Partial'])
        self.assertTrue(r['meta']['ambiguous'])
        self.assertEqual(r['labels'], [dict(start=2, end=5, text='мае', label='unsupported')])
        self.assertEqual(row('Contradiction')['labels'][0]['label'], 'contradiction')

    def test_trivia_vote_and_response_must_agree(self):
        raw = dict(__index_level_0__=8, source='nq', question='What?', article='Context',
                   answer='A B C D', answer_sentence_list=['A', 'B', 'C', 'D'], model='test',
                   sentence_level_majority_vote=['supports', 'supplementary', 'not-mentioned', 'contradicts'],
                   response_level_label_binary=1, response_level_label_binary_ws_llm_aaj=0)
        t = trivia_row(raw)
        validate(t)
        self.assertEqual([s['label'] for s in t['labels']], ['unsupported', 'contradiction'])
        self.assertEqual(t['meta']['units'], [[0, 1], [2, 3], [4, 5], [6, 7]])
        with self.assertRaises(ValueError):
            validate(trivia_row(dict(raw, response_level_label_binary=0)))
        with self.assertRaises(ValueError):
            trivia_row(dict(raw, sentence_level_majority_vote=['supports']))
