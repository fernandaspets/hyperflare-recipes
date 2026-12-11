import unittest

from qualify.graph_subset_reproduction import compare


class GraphSubsetReplay(unittest.TestCase):
    def setUp(self):
        self.command = ['ignition', 'export', 'org/model@rev']
        self.producer = [*self.command, '--graph-allow-list=init1,narrow-*']
        self.inspect = {'core': {'signatures_verified': True}, 'preparation': {
            'checkpoint_repository': 'org/model', 'checkpoint_revision': 'rev', 'local_checkpoint': False,
            'reproduction_args': self.command}}

    def test_missing_is_not_full_catalog_equivalence(self):
        result = compare(self.producer, self.inspect)
        self.assertEqual(result['selector_replay'], 'missing')
        self.assertIsNone(result['reproduction_selectors'])
        self.assertEqual(result['producer_selectors'], ['init1', 'narrow-*'])

    def test_changed_pattern_is_not_replayed_but_order_does_not_matter(self):
        self.command.extend(['--graph-allow-list', 'narrow-*,init1'])
        self.assertEqual(compare(self.producer, self.inspect)['selector_replay'], 'match')
        self.command[-1] = 'narrow-prefill*,init1'
        self.assertEqual(compare(self.producer, self.inspect)['selector_replay'], 'different')

    def test_refuse_wrong_checkpoint_or_unverified_receipt(self):
        with self.assertRaisesRegex(ValueError, 'checkpoint'):
            compare([*self.producer[:2], 'org/model@other', self.producer[-1]], self.inspect)
        self.inspect['core']['signatures_verified'] = False
        with self.assertRaisesRegex(ValueError, 'signatures'):
            compare(self.producer, self.inspect)
