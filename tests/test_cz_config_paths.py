"""crispz-sdxl: a model path list in config.txt keeps its existing folders when one is
missing (modules/config.py get_dir_or_set_default), instead of being dropped whole.

Run:  python -m pytest tests/test_cz_config_paths.py -q
"""
import os
import shutil
import sys
import tempfile
import unittest

sys.argv = sys.argv[:1]

import modules.config as cfg  # noqa: E402


class TestPathLists(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix='czpaths_')
        self.a = os.path.join(self.dir, 'SDXL')
        self.b = os.path.join(self.dir, 'SD')
        os.makedirs(self.a)
        os.makedirs(self.b)
        self.saved = dict(cfg.config_dict)

    def tearDown(self):
        cfg.config_dict.clear()
        cfg.config_dict.update(self.saved)
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_a_full_list_is_kept(self):
        cfg.config_dict['cz_test_paths'] = [self.a, self.b]
        self.assertEqual(cfg.get_dir_or_set_default('cz_test_paths', ['../models/checkpoints/'], True), [self.a, self.b])

    def test_a_missing_folder_is_skipped_not_fatal(self):
        cfg.config_dict['cz_test_paths'] = [self.a, os.path.join(self.dir, 'nope'), self.b]
        self.assertEqual(cfg.get_dir_or_set_default('cz_test_paths', ['../models/checkpoints/'], True), [self.a, self.b])

    def test_all_missing_falls_back_to_the_default(self):
        cfg.config_dict['cz_test_paths'] = [os.path.join(self.dir, 'nope')]
        out = cfg.get_dir_or_set_default('cz_test_paths', ['../models/checkpoints/'], True)
        self.assertTrue(out[0].endswith('checkpoints'))

    def test_a_single_string_still_works(self):
        cfg.config_dict['cz_test_paths'] = self.a
        self.assertEqual(cfg.get_dir_or_set_default('cz_test_paths', ['../models/checkpoints/'], True), [self.a])


if __name__ == '__main__':
    unittest.main()
