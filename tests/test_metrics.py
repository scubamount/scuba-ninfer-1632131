"""Metadata metrics tests use real SQLite and a deterministic monotonic clock."""
import importlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class MetricsTests(unittest.TestCase):
    def api(self):
        self.assertIsNotNone(importlib.util.find_spec('local_provider.metrics'),
                             'Metadata metrics module must exist')
        return importlib.import_module('local_provider.metrics')

    def test_durable_lifetime_and_new_controller_session(self):
        api = self.api()
        with tempfile.TemporaryDirectory(dir=Path(tempfile.gettempdir()).resolve()) as directory:
            store = api.MetricsStore(directory, known_models=['test-model'])
            clock = Clock()
            request = api.RequestMetrics(store, 'test-model', '/v1/chat/completions', clock=clock)
            request.observe_json({'usage': {'prompt_tokens': 12, 'completion_tokens': 4}})
            clock.now = 2
            request.finish(True)
            request.finish(False)  # Terminal recording is idempotent.
            snapshot = store.snapshot()
            self.assertEqual(snapshot['session']['requests'], 1)
            self.assertEqual(snapshot['lifetime']['generated_tokens'], 4)
            self.assertEqual(snapshot['models']['test-model']['session']['prompt_tokens'], 12)
            self.assertEqual(snapshot['recent'][0]['wall_s'], 2)
            self.assertIsNone(snapshot['recent'][0]['cached_tokens'])
            restarted = api.MetricsStore(directory, known_models=['test-model']).snapshot()
            self.assertNotEqual(snapshot['session']['id'], restarted['session']['id'])
            self.assertEqual(restarted['session']['requests'], 0)
            self.assertEqual(restarted['lifetime']['requests'], 1)
            self.assertEqual(restarted['models']['test-model']['lifetime']['prompt_tokens'], 12)
            self.assertTrue((Path(directory) / 'metrics.sqlite3').is_file())
            json.dumps(restarted, allow_nan=False)


    def test_cumulative_usage_and_backend_decode_semantics(self):
        api = self.api()
        with tempfile.TemporaryDirectory(dir=Path(tempfile.gettempdir()).resolve()) as directory:
            store = api.MetricsStore(directory, known_models=['test-model'])
            clock = Clock()
            request = api.RequestMetrics(store, 'test-model', '/v1/chat/completions',
                                         engine='ninfer', clock=clock)
            clock.now = 1
            request.start_generation()
            clock.now = 2
            request.observe({'choices': [{'delta': {'role': 'assistant'}}]})
            self.assertIsNone(store.snapshot()['active'][0]['ttft_s'])
            clock.now = 3
            request.observe({'choices': [{'delta': {'reasoning_content': 'SECRET'}}]})
            clock.now = 4
            request.observe({'choices': [{'delta': {'content': 'SECRET'}}],
                             'usage': {'prompt_tokens': 100, 'completion_tokens': 237,
                                       'prompt_tokens_details': {'cached_tokens': 80},
                                       'completion_tokens_details': {'reasoning_tokens': 7}},
                             'timings': {'prompt_n': 20, 'prompt_ms': 500,
                                         'cache_n': 80, 'predicted_n': 237,
                                         'predicted_ms': 1808.4152,
                                         'predicted_per_second': 130.5010044}})
            # A repeated final cumulative receipt must not double count.
            request.observe({'usage': {'prompt_tokens': 100, 'completion_tokens': 237}})
            clock.now = 6
            request.finish(True)
            snapshot = store.snapshot()
            row = snapshot['recent'][0]
            self.assertEqual((row['prompt_tokens'], row['cached_tokens'], row['prefill_tokens']), (100, 80, 20))
            self.assertEqual((row['generated_tokens'], row['reasoning_tokens'], row['decode_tokens']), (237, 7, 236))
            self.assertEqual((row['wall_s'], row['queue_startup_s'], row['ttft_s'], row['first_useful_s']), (6, 1, 3, 4))
            self.assertAlmostEqual(snapshot['session']['decode_tps'], 236 / 1.8084152)
            self.assertEqual(snapshot['session']['prefill_tps'], 40)
            self.assertEqual(snapshot['active'], [])
            self.assertNotIn('SECRET', json.dumps(snapshot))
            llama = api.RequestMetrics(store, 'test-model', '/v1/chat/completions', engine='llama.cpp', clock=clock)
            llama.observe_json({'timings': {'prompt_n': 8, 'prompt_ms': 1000,
                                            'predicted_n': 10, 'predicted_ms': 1000}})
            llama.finish(True)
            aggregate = store.snapshot()['session']
            self.assertEqual(aggregate['generated_tokens'], 247)
            self.assertAlmostEqual(aggregate['decode_tps'], 246 / 2.8084152)
            self.assertEqual(aggregate['prefill_tps'], 28 / 1.5)


    def test_numeric_allowlist_unknowns_failures_and_weighted_denominators(self):
        api = self.api()
        with tempfile.TemporaryDirectory(dir=Path(tempfile.gettempdir()).resolve()) as directory:
            store = api.MetricsStore(directory, known_models=['test-model'])
            for bad in (None, True, -1, float('nan'), float('inf'), '9', 1.5, 10**1000, {'secret': 'SECRET'}):
                request = api.RequestMetrics(store, 'test-model', '/v1/chat/completions')
                request.observe_json({'usage': {'prompt_tokens': bad, 'completion_tokens': bad},
                                      'timings': {'prompt_n': bad, 'prompt_ms': None}})
                request.finish(False, error_type='SECRET https://private.invalid/error')
            zero = api.RequestMetrics(store, 'test-model', '/v1/chat/completions', engine='llama.cpp')
            zero.observe_json({'usage': {'prompt_tokens': 0, 'completion_tokens': 0},
                               'timings': {'prompt_n': 0, 'prompt_ms': 0,
                                           'predicted_n': 0, 'predicted_ms': 0}})
            zero.finish(True)
            self.assertEqual(store.snapshot()['recent'][0]['generated_tokens'], 0)
            self.assertIsNone(store.snapshot()['session']['decode_tps'])
            failed = api.RequestMetrics(store, 'test-model', '/v1/chat/completions', engine='llama.cpp')
            failed.observe_json({'usage': {'prompt_tokens': 20, 'completion_tokens': 100},
                                 'timings': {'prompt_n': 20, 'prompt_ms': 1,
                                             'predicted_n': 100, 'predicted_ms': 1}})
            failed.finish(False, error_type='timeout')
            for count, ms in ((10, 1000), (90, 3000)):
                request = api.RequestMetrics(store, 'test-model', '/v1/chat/completions', engine='llama.cpp')
                request.observe_json({'timings': {'predicted_n': count, 'predicted_ms': ms}})
                request.finish(True)
            # Counts without matching times must not inflate the speed numerator.
            missing_time = api.RequestMetrics(store, 'test-model', '/v1/chat/completions', engine='llama.cpp')
            missing_time.observe_json({'timings': {'predicted_n': 999}})
            missing_time.finish(True)
            snapshot = store.snapshot()
            aggregate = snapshot['session']
            self.assertEqual(aggregate['generated_tokens'], 1199)
            self.assertEqual(aggregate['failed_generated_tokens'], 100)
            self.assertEqual(aggregate['decode_rate_tokens'], 100)
            self.assertEqual(aggregate['decode_rate_s'], 4)
            self.assertEqual(aggregate['decode_tps'], 25)
            self.assertEqual(aggregate['prefill_rate_count'], 0)
            self.assertEqual(snapshot['recent'][3]['error_type'], 'timeout')
            self.assertNotIn('SECRET', json.dumps(snapshot, allow_nan=False))


    def test_responses_messages_and_tools_only_mark_actual_generation(self):
        api = self.api()
        with tempfile.TemporaryDirectory(dir=Path(tempfile.gettempdir()).resolve()) as directory:
            store = api.MetricsStore(directory, known_models=['test-model'])
            clock = Clock()
            response = api.RequestMetrics(store, 'test-model', '/v1/responses', clock=clock)
            clock.now = 1
            response.observe({'type': 'response.created', 'response': {'id': 'SECRET'}})
            self.assertIsNone(store.snapshot()['active'][0]['ttft_s'])
            clock.now = 2
            response.observe({'type': 'response.reasoning_summary_text.delta', 'delta': 'SECRET'})
            clock.now = 3
            response.observe({'type': 'response.function_call_arguments.delta', 'delta': 'SECRET'})
            response.observe({'type': 'response.completed', 'response': {'usage': {
                'input_tokens': 20, 'output_tokens': 9, 'input_tokens_details': {'cached_tokens': 4},
                'output_tokens_details': {'reasoning_tokens': 3}}, 'output': ['SECRET']}})
            response.finish(True)
            row = store.snapshot()['recent'][0]
            self.assertEqual((row['prompt_tokens'], row['cached_tokens'], row['generated_tokens'], row['reasoning_tokens']), (20, 4, 9, 3))
            self.assertEqual((row['ttft_s'], row['first_useful_s']), (2, 3))
            self.assertIsNone(row['decode_tokens'])
            messages = api.RequestMetrics(store, 'test-model', '/v1/messages', clock=clock)
            messages.observe({'type': 'message_start', 'message': {'usage': {
                'input_tokens': 10, 'cache_read_input_tokens': 5, 'cache_creation_input_tokens': 2,
                'output_tokens': 0}, 'content': ['SECRET']}})
            messages.observe({'type': 'content_block_start', 'content_block': {'type': 'tool_use', 'name': 'SECRET'}})
            self.assertIsNone(store.snapshot()['active'][0]['ttft_s'])
            clock.now = 4
            messages.observe({'type': 'content_block_delta', 'delta': {'type': 'input_json_delta', 'partial_json': 'SECRET'}})
            for output_count in (4, 4, 3):
                messages.observe({'type': 'message_delta', 'usage': {'output_tokens': output_count}})
            messages.finish(True)
            row = store.snapshot()['recent'][0]
            self.assertEqual((row['prompt_tokens'], row['cached_tokens'], row['generated_tokens']), (17, 5, 4))
            self.assertEqual(row['ttft_s'], 1)
            # Nonstream observes known token numbers, never manufactures TTFT.
            nonstream = api.RequestMetrics(store, 'test-model', '/v1/responses', clock=clock)
            nonstream.observe_json({'usage': {'input_tokens': 0, 'output_tokens': 0}, 'output': ['SECRET']})
            nonstream.finish(True)
            self.assertIsNone(store.snapshot()['recent'][0]['ttft_s'])
            for malformed in (None, [], {'choices': [None, 1]}, {'usage': [], 'timings': 'SECRET'}):
                ignored = api.RequestMetrics(store, 'test-model', '/v1/responses', clock=clock)
                ignored.observe(malformed)
                ignored.observe_json(malformed)
                ignored.finish(False)
                self.assertIsNone(store.snapshot()['recent'][0]['generated_tokens'])
            self.assertNotIn('SECRET', json.dumps(store.snapshot(), allow_nan=False))


    def test_bounded_recent_logs_catalog_and_in_memory_store(self):
        api = self.api()
        with tempfile.TemporaryDirectory(dir=Path(tempfile.gettempdir()).resolve()) as directory:
            store = api.MetricsStore(directory, known_models=['test-model'], recent_limit=3,
                                     log_max_bytes=2048)
            for index in range(30):
                request = api.RequestMetrics(store, 'test-model', '/v1/chat/completions')
                request.observe_json({'usage': {'completion_tokens': 2}, 'content': 'SECRET'})
                request.finish(True)
            snapshot = store.snapshot()
            self.assertEqual(len(snapshot['recent']), 3)
            self.assertEqual(snapshot['lifetime']['requests'], 30)
            logs = list(Path(directory).glob('metrics.jsonl*'))
            self.assertTrue(logs)
            self.assertLessEqual(len(logs), 2)
            for log in logs:
                self.assertLessEqual(log.stat().st_size, 2048)
                for line in log.read_text().splitlines():
                    self.assertNotIn('SECRET', line)
                    self.assertEqual(json.loads(line)['model'], 'test-model')
            secret = api.RequestMetrics(store, 'SECRET', 'https://SECRET/private?prompt=SECRET')
            secret.finish(False, error_type='SECRET')
            self.assertEqual(store.snapshot()['recent'][0]['model'], 'unknown')
            self.assertEqual(store.snapshot()['recent'][0]['path'], 'unknown')
            self.assertNotIn('SECRET', json.dumps(store.snapshot()))
        memory = api.MetricsStore(None)
        request = api.RequestMetrics(memory, 'valid-model-v1', '/v1/responses')
        request.finish(True)
        self.assertEqual(memory.snapshot()['lifetime']['requests'], 1)
        self.assertIn('valid-model-v1', memory.snapshot()['models'])
        memory.close()


    def test_refuses_symlinks_hardlinks_and_late_log_redirection(self):
        api = self.api()
        with tempfile.TemporaryDirectory(dir=Path(tempfile.gettempdir()).resolve()) as root:
            root = Path(root)
            target = root / 'target'
            target.mkdir()
            alias = root / 'alias'
            try:
                alias.symlink_to(target, target_is_directory=True)
            except (NotImplementedError, OSError) as error:
                self.skipTest('Symlink creation unavailable: ' + type(error).__name__)
            with self.assertRaises((ValueError, OSError)):
                api.MetricsStore(alias)
            victim = root / 'victim'
            victim.write_text('SECRET')
            for name in ('metrics.sqlite3', 'metrics.sqlite3-journal', 'metrics.jsonl', 'metrics.jsonl.1'):
                directory = root / name.replace('.', '_')
                directory.mkdir()
                (directory / name).symlink_to(victim)
                with self.assertRaises((ValueError, OSError)):
                    api.MetricsStore(directory)
                self.assertEqual(victim.read_text(), 'SECRET')
            hard = root / 'hard'
            hard.mkdir()
            (hard / 'metrics.jsonl').hardlink_to(victim)
            with self.assertRaises((ValueError, OSError)):
                api.MetricsStore(hard)
            late = root / 'late'
            store = api.MetricsStore(late)
            request = api.RequestMetrics(store, 'valid-model', '/v1/responses')
            (late / 'metrics.jsonl').symlink_to(victim)
            with self.assertRaises((ValueError, OSError)):
                request.finish(True)
            request.finish(True)  # Failure must not make a terminal attempt retryable.
            self.assertEqual(victim.read_text(), 'SECRET')


    def test_thread_safety_bounded_active_and_no_event_disk_writes(self):
        from concurrent.futures import ThreadPoolExecutor
        api = self.api()
        with tempfile.TemporaryDirectory(dir=Path(tempfile.gettempdir()).resolve()) as directory:
            store = api.MetricsStore(directory)
            database = Path(directory) / 'metrics.sqlite3'
            before = database.read_bytes()
            pending = [api.RequestMetrics(store, 'model', '/v1/chat/completions') for _ in range(70)]
            pending[-1].observe({'choices': [{'delta': {'tool_calls': [{'function': {'arguments': '{'}}]}}]})
            self.assertEqual(database.read_bytes(), before)
            self.assertFalse((Path(directory) / 'metrics.jsonl').exists())
            self.assertLessEqual(len(store.snapshot()['active']), 64)
            self.assertIsNone(store.snapshot()['active'][-1]['generated_tokens'])
            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(lambda request: request.finish(True), pending))
            snapshot = store.snapshot()
            self.assertEqual(snapshot['session']['requests'], 70)
            self.assertEqual(snapshot['lifetime']['requests'], 70)
            self.assertEqual(snapshot['active'], [])
            snapshot['session']['requests'] = 999
            self.assertEqual(store.snapshot()['session']['requests'], 70)
        memory = api.MetricsStore(None, recent_limit=2)
        for index in range(135):
            api.RequestMetrics(memory, 'model-' + str(index), '/v1/responses').finish(True)
        snapshot = memory.snapshot()
        self.assertLessEqual(len(snapshot['models']), 128)
        self.assertEqual(snapshot['lifetime']['requests'], 135)
        self.assertEqual(len(snapshot['recent']), 2)
        self.assertEqual(snapshot['models']['unknown']['lifetime']['requests'], 8)
        memory.close()


    def test_malformed_and_extreme_timing_receipts_stay_json_safe(self):
        api = self.api()
        store = api.MetricsStore(None)
        request = api.RequestMetrics(store, 'model', '/v1/chat/completions', engine='llama.cpp')
        request.observe({'choices': [{'delta': {'tool_calls': [{'function': {'arguments': {'bad': 'SECRET'}}}]}}]})
        self.assertIsNone(store.snapshot()['active'][0]['ttft_s'])
        request.observe_json({'timings': {'predicted_n': 1, 'predicted_ms': 1e-300}})
        request.finish(True)
        json.dumps(store.snapshot(), allow_nan=False)
        extreme = api.RequestMetrics(store, 'model', '/v1/chat/completions', engine='llama.cpp')
        extreme.observe_json({'timings': {'predicted_n': 10**15, 'predicted_ms': 1e-300}})
        extreme.finish(True)
        snapshot = store.snapshot()
        self.assertIsNone(snapshot['session']['decode_tps'])
        json.dumps(snapshot, allow_nan=False)
        store.close()


    def test_rates_pair_same_receipt_and_active_exposes_known_speed(self):
        api = self.api()
        store = api.MetricsStore(None)
        request = api.RequestMetrics(store, 'model', '/v1/chat/completions', engine='ninfer')
        request.observe({'timings': {'prompt_n': 10, 'prompt_ms': 500,
                                    'predicted_n': 11, 'predicted_ms': 1000}})
        active = store.snapshot()['active'][0]
        self.assertEqual((active['prefill_tps'], active['decode_tps']), (20, 10))
        request.observe({'timings': {'predicted_n': 101}})
        request.finish(True)
        snapshot = store.snapshot()
        self.assertEqual(snapshot['recent'][0]['generated_tokens'], 101)
        self.assertEqual(snapshot['session']['decode_rate_tokens'], 10)
        self.assertEqual(snapshot['session']['decode_tps'], 10)
        # Explicitly malformed cache components make a Messages total unknown.
        invalid = api.RequestMetrics(store, 'model', '/v1/messages')
        invalid.observe_json({'usage': {'input_tokens': 5, 'cache_read_input_tokens': 'SECRET'}})
        invalid.finish(True)
        self.assertIsNone(store.snapshot()['recent'][0]['prompt_tokens'])
        store.close()


if __name__ == '__main__':
    unittest.main()
