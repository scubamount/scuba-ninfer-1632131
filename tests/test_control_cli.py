"""CLI control identity and selected-model transport against CPU fixture server."""
import unittest
from pathlib import Path
from unittest.mock import patch
import test_model_control as fixture


class ControlCliTests(unittest.TestCase):
    make_controller = fixture.ModelControlTests.make_controller
    serve = fixture.ModelControlTests.serve

    def test_explicit_load_and_unload_verify_identity_and_read_back(self):
        from local_provider.__main__ import control
        ctl, _ = self.make_controller()
        server = self.serve(ctl)
        config = {**ctl.config, 'port': server.server_port,
                  '_repo_root': str(Path(__file__).resolve().parents[1])}
        loaded = control(config, 'load', 'child.py')
        self.assertEqual(loaded['loaded_model'], 'child.py')
        self.assertEqual(control(config, 'unload')['state'], 'unloaded')
        config['_repo_root'] += '/other-checkout'
        with patch.object(ctl, 'load', side_effect=AssertionError('must not load')):
            with self.assertRaisesRegex(RuntimeError, 'checkout'):
                control(config, 'load', 'child.py')


if __name__ == '__main__':
    unittest.main()
