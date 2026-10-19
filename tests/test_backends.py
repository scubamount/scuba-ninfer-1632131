"""Backend-specific profile contracts; no inference or external assets."""
import unittest


class BackendTests(unittest.TestCase):
    def test_shared_helpers_preserve_ninfer_and_support_llama(self):
        from local_provider.backends import context_size, engine_kind, model_id
        ninfer = {'parameters': {'--model-id': 'swift', '--max-context': '131072'}}
        llama = {'engineType': 'llama.cpp', 'parameters': {
            '--alias': 'llama', '--ctx-size': '32768'}}
        self.assertEqual((engine_kind(ninfer), model_id(ninfer), context_size(ninfer)),
                         ('ninfer', 'swift', 131072))
        self.assertEqual((engine_kind(llama), model_id(llama), context_size(llama)),
                         ('llama.cpp', 'llama', 32768))
        with self.assertRaisesRegex(ValueError, 'engine'):
            engine_kind({'engineType': 'unsupported'})


if __name__ == '__main__':
    unittest.main()
