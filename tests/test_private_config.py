"""Checks for the private-value boundary used by the publication copy."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location('private_config', Path(__file__).resolve().parents[1] / 'publication_private_config.py')
CONFIG = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CONFIG)


class PrivateConfigurationTests(unittest.TestCase):
    def tearDown(self):
        CONFIG._values.cache_clear()

    def test_relative_labels_need_no_configuration(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(CONFIG.resolve('Day -1 / Month 6'), 'Day -1 / Month 6')

    def test_embedded_values_are_resolved_from_private_file(self):
        with tempfile.TemporaryDirectory() as folder:
            filename = Path(folder) / 'values.json'
            filename.write_text(json.dumps({'PRIVATE_VALUE_001': 'authorized-value'}))
            with patch.dict(os.environ, {'TRBD_PRIVATE_CONFIG': str(filename)}):
                self.assertEqual(CONFIG.resolve('x/{{PRIVATE_VALUE_001}}/y'), 'x/authorized-value/y')

    def test_missing_configuration_fails_without_inventing_values(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError):
                CONFIG.resolve('{{PRIVATE_VALUE_001}}')

    def test_missing_key_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            filename = Path(folder) / 'values.json'
            filename.write_text('{}')
            with patch.dict(os.environ, {'TRBD_PRIVATE_CONFIG': str(filename)}):
                with self.assertRaises(ValueError):
                    CONFIG.resolve('{{PRIVATE_VALUE_001}}')


if __name__ == '__main__':
    unittest.main()
