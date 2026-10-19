"""Isolated subprocess controller regressions; never actual inference."""
import json
import os
from pathlib import Path
import socket
import sys
import threading
import tempfile
import time
import unittest
from unittest.mock import patch
import urllib.request

CHILD = r'''
import argparse, json, os, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
parser = argparse.ArgumentParser()
parser.add_argument('--host')
parser.add_argument('--port', type=int)
parser.add_argument('--max-concurrency')
parser.add_argument('--max-context', type=int)
parser.add_argument('--ctx-size', type=int)
parser.add_argument('--alias')
parser.add_argument('--model')
parser.add_argument('--parallel')
parser.add_argument('--model-id', default='child.py')
parser.add_argument('--delay', type=float, default=0)
parser.add_argument('--exit-early', action='store_true')
parser.add_argument('--wrong-model', action='store_true')
parser.add_argument('--wrong-context', action='store_true')
parser.add_argument('--startup-stderr')
parser.add_argument('--startup-stdout')
args, extra = parser.parse_known_args()
print('fixture-body-not-for-logs', flush=True)
print('fixture-body-not-for-logs', file=sys.stderr, flush=True)
root = Path.cwd()
old_alive = False
if os.environ.get('EXPECT_DEAD'):
    target = int(os.environ['EXPECT_DEAD'])
    if os.name == 'nt':
        import ctypes
        k = ctypes.WinDLL('kernel32', use_last_error=True)
        k.OpenProcess.argtypes = (ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong)
        k.OpenProcess.restype = ctypes.c_void_p
        k.WaitForSingleObject.argtypes = (ctypes.c_void_p, ctypes.c_ulong)
        k.WaitForSingleObject.restype = ctypes.c_ulong
        k.CloseHandle.argtypes = (ctypes.c_void_p,)
        handle = k.OpenProcess(0x00100000, False, target)
        if handle:
            try:
                wait = k.WaitForSingleObject(handle, 0)
                if wait not in (0, 258):
                    raise RuntimeError('Cannot verify previous process exit')
                old_alive = wait == 258
            finally:
                k.CloseHandle(handle)
        elif ctypes.get_last_error() not in (87, 1168):
            raise ctypes.WinError(ctypes.get_last_error())
    else:
        try:
            os.kill(target, 0)
            old_alive = True
        except ProcessLookupError:
            pass
with (root / 'starts.jsonl').open('a') as f:
    f.write(json.dumps({'pid': os.getpid(), 'argv': sys.argv, 'old_alive': old_alive,
                        'set': os.environ.get('CONTROLLER_SET'),
                        'clear': os.environ.get('CONTROLLER_CLEAR')}) + '\n')
if args.startup_stderr:
    sys.stderr.write(args.startup_stderr)
    sys.stderr.flush()
if args.startup_stdout:
    sys.stdout.write(args.startup_stdout)
    sys.stdout.flush()
if args.exit_early:
    sys.exit(3)
time.sleep(args.delay)
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/fixture-generation':
            print('CUDA out of memory: private-generation-body', flush=True)
            print('Memory admission failed: private-generation-body', file=sys.stderr, flush=True)
        payload = {'data': [{'id': 'wrong' if args.wrong_model else (args.alias or args.model_id),
                             'context_window': (args.max_context or 1) + int(args.wrong_context)}]}
        if self.path == '/props':
            payload = {'default_generation_settings': {'n_ctx': (args.ctx_size or 1) + int(args.wrong_context)}}
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *args):
        pass
HTTPServer.allow_reuse_address = True
HTTPServer((args.host, args.port), Handler).serve_forever()
'''


def unused_port():
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        return listener.getsockname()[1]


def wait_until(predicate, timeout=3):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError('condition did not become true')

def temporary_directory():
    scratch = Path(__file__).resolve().parents[1] / 'state' / 'test-temp'
    scratch.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=scratch)


class ControllerTests(unittest.TestCase):
    def make_controller(self, parameters=None, **config):
        from local_provider.controller import Controller
        temporary = temporary_directory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name).resolve()
        (root / 'child.py').write_text(CHILD)
        settings = {'port': unused_port(), 'backend_port': unused_port(),
                    'startup_timeout_seconds': 2, 'queue_timeout_seconds': 2,
                    'idle_seconds': 60}
        settings.update(config)
        profile = {'modelPath': 'child.py', 'enginePath': sys.executable,
                   'parameters': {'--max-context': '4096', '--model-id':'child.py', **(parameters or {})},
                   'environment': {'CONTROLLER_SET': 'yes', 'CONTROLLER_CLEAR': None}}
        controller = Controller(settings, profile, root, root / 'state')
        def close_and_assert_reaped():
            child = controller._process
            readers = list(controller._readers)
            controller.close()
            if child is not None:
                self.assertIsNotNone(child.poll(), 'fixture child survived cleanup')
            self.assertFalse(controller._reaper.is_alive(), 'idle reaper survived cleanup')
            self.assertTrue(all(not reader.is_alive() for reader in readers), 'output reader survived cleanup')
        self.addCleanup(close_and_assert_reaped)
        return controller, root

    def starts(self, root):
        path = root / 'starts.jsonl'
        return [] if not path.exists() else [json.loads(line) for line in path.read_text().splitlines()]

    def startup_clock(self):
        real_clock = time.monotonic
        offset = [0]
        clock = patch('local_provider.controller.time.monotonic',
                      side_effect=lambda: real_clock() + offset[0])
        clock.start()
        self.addCleanup(clock.stop)
        def advance(seconds=31):
            offset[0] += seconds
        return advance

    def test_failed_model_cooldown_prevents_respawn_until_clock_expiry(self):
        from local_provider.controller import BackendError
        advance = self.startup_clock()
        controller, root = self.make_controller(parameters={'--exit-early': None})
        with self.assertRaises(BackendError):
            with controller.acquire():
                self.fail('failed child must not yield')
        status = controller.status()
        self.assertEqual(status['state'], 'error')
        self.assertGreater(status['retry_after_seconds'], 29)
        self.assertLessEqual(status['retry_after_seconds'], 30)
        del controller.profile['parameters']['--exit-early']
        advance(10)
        self.assertGreater(controller.status()['retry_after_seconds'], 19)
        self.assertLessEqual(controller.status()['retry_after_seconds'], 20)
        for _ in range(5):
            with self.assertRaisesRegex(BackendError, 'cooldown'):
                with controller.acquire():
                    self.fail('cooldown must not yield')
        self.assertEqual(len(self.starts(root)), 1)
        self.assertEqual(controller.status()['active_requests'], 0)
        self.assertEqual(controller.status()['queued_requests'], 0)
        advance(10)
        with self.assertRaisesRegex(BackendError, 'cooldown'):
            with controller.acquire():
                self.fail('retries must not extend the original deadline')
        advance(11)
        with controller.acquire():
            status = controller.status()
            self.assertEqual(status['state'], 'ready')
            self.assertEqual(status['retry_after_seconds'], 0)
            self.assertIsNone(status['error'])
            self.assertIsNone(status['error_code'])
            self.assertIsNone(status['startup_exit_code'])
        self.assertEqual(len(self.starts(root)), 2)

    def test_unload_clears_visible_startup_error_without_bypassing_cooldown(self):
        from local_provider.controller import BackendError
        controller, root = self.make_controller(parameters={'--exit-early': None})
        with self.assertRaises(BackendError):
            with controller.acquire():
                self.fail('failed child must not yield')
        controller.unload()
        status = controller.status()
        self.assertEqual(status['state'], 'unloaded')
        self.assertIsNone(status['error'])
        self.assertIsNone(status['error_code'])
        self.assertIsNone(status['startup_exit_code'])
        with self.assertRaisesRegex(BackendError, 'cooldown'):
            with controller.acquire():
                self.fail('unload must not allow a retry storm')
        self.assertEqual(len(self.starts(root)), 1)

    def test_startup_stderr_classifies_safe_failure_and_retains_only_metadata(self):
        from local_provider.controller import BackendError
        controller, root = self.make_controller(parameters={
            '--exit-early': None,
            '--startup-stderr': 'CUDA out of memory: private-prompt /secret/model token=private\n'})
        with self.assertRaises(BackendError) as failure:
            with controller.acquire():
                self.fail('failed child must not yield')
        status = controller.status()
        self.assertEqual(status['error_code'], 'cuda_oom')
        self.assertEqual(status['startup_exit_code'], 3)
        logs = list((root / 'state').glob('engine-*.jsonl'))
        events = [json.loads(line) for path in logs for line in path.read_text().splitlines()]
        failures = [event for event in events if event['event'] == 'startup_failed']
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0]['error_code'], 'cuda_oom')
        self.assertEqual(failures[0]['startup_exit_code'], 3)
        self.assertEqual(failures[0]['retry_after_seconds'], 30)
        safe = json.dumps([status, events]) + str(failure.exception)
        for raw in ('private-prompt', '/secret/model', 'token=private', 'CUDA out of memory'):
            self.assertNotIn(raw, safe)

    def test_startup_classifier_uses_narrow_known_failure_signatures(self):
        from local_provider.controller import BackendError
        cases = [
            ('strict could not admit max_context=131072 with the requested KV capacity and reserve; context was not reduced\n', 'memory_admission'),
            ('Memory admission failed: private details\n', 'memory_admission'),
            ('Memory admission denied: private details\n', 'memory_admission'),
            ('CUDA error: out of memory\n', 'cuda_oom'),
            ('cudaMalloc failed: out of memory\n', 'cuda_oom'),
            ('Failed to load model: No such file or directory /private/model\n', 'asset_missing'),
            ('Error binding server: Address already in use\n', 'port_in_use'),
            ('private CUDA model context memory missing port text\n', 'engine_exit'),
            ('CUDA out of memory: final unterminated line', 'cuda_oom'),
        ]
        for message, expected in cases:
            with self.subTest(expected=expected, message=message):
                controller, _ = self.make_controller(parameters={
                    '--exit-early': None, '--startup-stderr': message})
                with self.assertRaises(BackendError):
                    with controller.acquire():
                        self.fail('failed child must not yield')
                self.assertEqual(controller.status()['error_code'], expected)
                self.assertEqual(controller.status()['startup_exit_code'], 3)
                self.assertIsNone(controller._startup_diagnostic)

    def test_startup_spawn_failures_use_safe_codes_without_exception_details(self):
        import traceback
        from local_provider.controller import BackendError
        for error, expected in ((FileNotFoundError('private missing executable'), 'asset_missing'),
                                (PermissionError('private environment value'), 'unknown')):
            with self.subTest(expected=expected):
                controller, root = self.make_controller()
                with patch('subprocess.Popen', side_effect=error):
                    with self.assertRaises(BackendError) as failure:
                        with controller.acquire():
                            self.fail('spawn failure must not yield')
                status = controller.status()
                self.assertEqual(status['error_code'], expected)
                self.assertIsNone(status['startup_exit_code'])
                text = ''.join(traceback.format_exception(failure.exception))
                text += json.dumps(status)
                text += ''.join(path.read_text() for path in (root / 'state').glob('engine-*.jsonl'))
                self.assertNotIn('private', text)

    def test_oversized_startup_lines_are_discarded_and_parser_recovers(self):
        from local_provider.controller import BackendError
        signature = 'CUDA out of memory: '
        for size, tail, expected in ((4096, '', 'cuda_oom'),
                                     (4097, '', 'engine_exit'),
                                     (20000, '\nMemory admission failed: safe-code-only\n', 'memory_admission')):
            with self.subTest(size=size):
                message = signature + 'x' * (size - len(signature)) + tail
                controller, root = self.make_controller(parameters={
                    '--exit-early': None, '--startup-stderr': message})
                lengths = []
                classify = controller._classify_startup_line
                def capture(line):
                    lengths.append(len(line))
                    return classify(line)
                with patch.object(controller, '_classify_startup_line', side_effect=capture):
                    with self.assertRaises(BackendError):
                        with controller.acquire():
                            self.fail('failed child must not yield')
                self.assertEqual(controller.status()['error_code'], expected)
                self.assertTrue(lengths)
                self.assertTrue(all(length <= 4096 for length in lengths))
                self.assertIsNone(controller._startup_diagnostic)
                logs = ''.join(path.read_text() for path in (root / 'state').glob('engine-*.jsonl'))
                self.assertNotIn(signature, logs)
                self.assertNotIn('x' * 32, logs)

    def test_stdout_and_post_ready_generation_output_are_never_classified(self):
        from local_provider.controller import BackendError
        failed, _ = self.make_controller(parameters={
            '--exit-early': None, '--startup-stdout': 'CUDA out of memory: private-stdout\n'})
        with self.assertRaises(BackendError):
            with failed.acquire():
                self.fail('failed child must not yield')
        self.assertEqual(failed.status()['error_code'], 'engine_exit')
        controller, root = self.make_controller(parameters={
            '--startup-stderr': 'incomplete-private-startup-fragment'})
        # Copy the mutable byte buffer at invocation, not at later inspection.
        seen = []
        classify = controller._classify_startup_line
        def capture(line):
            seen.append(bytes(line))
            return classify(line)
        with patch.object(controller, '_classify_startup_line', side_effect=capture):
            with controller.acquire() as backend:
                self.assertIsNone(controller._startup_diagnostic)
                with urllib.request.urlopen(backend + '/fixture-generation') as response:
                    response.read()
            controller.unload()  # joins readers, proving generated bytes were drained
        self.assertTrue(all(b'private-generation-body' not in line for line in seen))
        status = controller.status()
        self.assertIsNone(status['error_code'])
        self.assertIsNone(status['startup_exit_code'])
        logs = ''.join(path.read_text() for path in (root / 'state').glob('engine-*.jsonl'))
        for raw in ('private-generation-body', 'private-startup-fragment'):
            self.assertNotIn(raw, logs + json.dumps(status))

    def make_two_model_controller(self):
        from local_provider.controller import Controller
        original, root = self.make_controller()
        llama_root = root / 'llama-assets'
        llama_root.mkdir()
        launcher = llama_root / ('llama-server.exe' if os.name == 'nt' else 'llama-server')
        if os.name == 'nt':
            import shutil
            # CreateProcess requires a real PE image, not a POSIX shebang.
            shutil.copy2(sys.executable, launcher)
            for dll in Path(sys.base_prefix).glob('python*.dll'):
                shutil.copy2(dll, llama_root / dll.name)
        else:
            launcher.write_text('#!' + sys.executable + '\n' + CHILD)
            launcher.chmod(0o700)
        (llama_root / 'model.gguf').touch()
        llama = {'engineType': 'llama.cpp', 'enginePath': launcher.name, 'modelPath': 'model.gguf',
                 'parameters': {'--alias': 'llama', '--ctx-size': '32768', '--gpu-layers': 'all',
                                '--parallel': '1', '--flash-attn': 'on', '--cache-type-k': 'q4_0',
                                '--cache-type-v': 'q4_0', '--no-context-shift': None}}
        if os.name == 'nt':
            llama['parameters'] = {'-c': CHILD, **llama['parameters']}
            llama['environment'] = {'PYTHONHOME': sys.base_prefix}
        settings = {**original.config, '_models': {
            'child.py': {'profile': original.profile, 'deployment_root': str(root)},
            'llama': {'profile': llama, 'deployment_root': str(llama_root)}}}
        controller = Controller(settings, original.profile, root, root / 'state')
        self.addCleanup(controller.close)
        return controller, root, llama_root

    def test_model_cooldown_does_not_unload_other_model_or_block_shared_fifo(self):
        from local_provider.controller import BackendError
        controller, root, llama_root = self.make_two_model_controller()
        controller.models['child.py']['profile']['parameters']['--exit-early'] = None
        with self.assertRaises(BackendError):
            with controller.acquire():
                self.fail('failed child must not yield')
        entered, errors = [], []
        def request(identifier):
            try:
                with controller.acquire(identifier):
                    entered.append(identifier)
            except BackendError as error:
                errors.append((identifier, str(error)))
        threads = []
        with controller.acquire('llama'):
            child = controller._process
            assert child is not None
            for index, identifier in enumerate(('child.py', 'llama')):
                thread = threading.Thread(target=request, args=(identifier,))
                threads.append(thread)
                thread.start()
                wait_until(lambda: controller.status()['queued_requests'] == index + 1)
            self.assertEqual(controller.status()['active_requests'], 1)
        for thread in threads:
            thread.join(3)
        self.assertTrue(all(not thread.is_alive() for thread in threads))
        self.assertEqual(entered, ['llama'])
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0][0], 'child.py')
        self.assertIn('cooldown', errors[0][1])
        self.assertIsNone(child.poll())
        self.assertEqual(controller.status()['pid'], child.pid)
        self.assertEqual(controller.status()['state'], 'ready')
        self.assertEqual(controller.status()['retry_after_seconds'], 0)
        self.assertEqual(len(self.starts(root)), 1)
        self.assertEqual(len(self.starts(llama_root)), 1)

    def test_model_switch_reaps_old_pid_before_new_spawn_and_reports_selected_profile(self):
        import hashlib
        controller, root, llama_root = self.make_two_model_controller()
        self.assertEqual(set(controller.models), {'child.py', 'llama'})
        with controller.acquire():
            old = controller._process
        controller.models['llama']['profile'].setdefault('environment', {})['EXPECT_DEAD'] = str(old.pid)
        with controller.acquire('llama'):
            self.assertIsNotNone(old.poll())
            self.assertEqual(controller.model_id, 'llama')
            status = controller.status()
            self.assertEqual((status['model'], status['context_size']), ('llama', 32768))
            digest = hashlib.sha256(json.dumps(controller.profile, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
            self.assertEqual(status['profile_sha256'], digest)
            start = self.starts(llama_root)[0]
            self.assertFalse(start['old_alive'])
            argv = start['argv']
            self.assertEqual(argv[argv.index('--model') + 1], str(llama_root / 'model.gguf'))
            self.assertEqual(argv[argv.index('--parallel') + 1], '1')
            self.assertNotIn('--max-concurrency', argv)
            self.assertNotIn('--model-id', argv)
            self.assertNotIn('--max-context', argv)
            llama_child = controller._process
        with controller.acquire():
            self.assertIsNotNone(llama_child.poll())
            self.assertEqual(controller.status()['model'], 'child.py')
        self.assertEqual(len(self.starts(root)), 2)

    def test_cross_model_queue_is_fifo_and_unknown_never_queues_or_reloads(self):
        controller, root, llama_root = self.make_two_model_controller()
        entered, errors = [], []
        releases = [threading.Event(), threading.Event()]
        def request(index, identifier):
            try:
                with controller.acquire(identifier):
                    entered.append((index, controller.status()['model']))
                    releases[index].wait(3)
            except Exception as error:
                errors.append(error)
        threads = []
        with controller.acquire():
            old = controller._process
            for index, identifier in enumerate(('llama', 'child.py')):
                thread = threading.Thread(target=request, args=(index, identifier))
                threads.append(thread)
                thread.start()
                wait_until(lambda: controller.status()['queued_requests'] == index + 1 or errors)
            try:
                with self.assertRaisesRegex(ValueError, 'Unknown'):
                    with controller.acquire('missing'):
                        self.fail('unknown model must not acquire')
                self.assertEqual(controller.status()['queued_requests'], 2)
                self.assertEqual(controller.status()['pid'], old.pid)
                self.assertEqual(controller.status()['model'], 'child.py')
                self.assertEqual(self.starts(llama_root), [])
                self.assertEqual(entered, [])
            except BaseException:
                for release in releases: release.set()
                raise
        try:
            wait_until(lambda: len(entered) == 1 or errors)
            self.assertEqual(entered, [(0, 'llama')])
            self.assertIsNotNone(old.poll())
            releases[0].set()
            wait_until(lambda: len(entered) == 2 or errors)
            self.assertEqual(entered, [(0, 'llama'), (1, 'child.py')])
        finally:
            for release in releases: release.set()
            for thread in threads: thread.join(4)
        self.assertEqual(errors, [])
        self.assertTrue(all(not thread.is_alive() for thread in threads))
        self.assertEqual(len(self.starts(root)), 2)
        self.assertEqual(len(self.starts(llama_root)), 1)

    def test_llama_readiness_rejects_wrong_alias_or_props_capacity_and_reaps(self):
        from local_provider.controller import BackendError
        advance = self.startup_clock()
        controller, root, llama_root = self.make_two_model_controller()
        parameters = controller.models['llama']['profile']['parameters']
        for option in ('--wrong-model', '--wrong-context'):
            parameters[option] = None
            try:
                with self.subTest(option=option), self.assertRaisesRegex(BackendError, 'id/context'):
                    with controller.acquire('llama'):
                        self.fail('wrong backend metadata must not be ready')
                self.assertIsNone(controller.status()['pid'])
                self.assertEqual(controller.status()['state'], 'error')
                self.assertEqual(controller.status()['error_code'], 'metadata_mismatch')
            finally:
                del parameters[option]
                advance()
        with controller.acquire('llama'):
            self.assertEqual(controller.status()['state'], 'ready')
        self.assertEqual(len(self.starts(llama_root)), 3)

    def test_llama_assets_cannot_escape_deployment_root(self):
        from local_provider.controller import Controller
        controller, root, llama_root = self.make_two_model_controller()
        for name in ('enginePath', 'modelPath'):
            controller.models['llama']['profile'][name] = str(root / 'child.py')
            try:
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'deployment_root'):
                    Controller({**controller.config, '_models': controller.models},
                               controller.models['child.py']['profile'], root, root / 'invalid')
            finally:
                controller.models['llama']['profile'][name] = ('llama-server.exe' if os.name == 'nt' else 'llama-server') if name == 'enginePath' else 'model.gguf'

    def test_first_acquire_starts_real_child_and_reports_ready(self):
        controller, root = self.make_controller(parameters={
            '--host': '0.0.0.0', '--port': '1', '--max-concurrency': '99',
            '--custom-preserved': 'value'})
        with patch.dict(os.environ, {'CONTROLLER_CLEAR': 'remove-me'}):
            with controller.acquire() as backend:
                self.assertEqual(backend, f"http://127.0.0.1:{controller.config['backend_port']}")
                status = controller.status()
                self.assertEqual(status['state'], 'ready')
                self.assertEqual(status['active_requests'], 1)
                self.assertIsNotNone(status['pid'])
                with urllib.request.urlopen(backend + '/v1/models') as response:
                    self.assertEqual(json.load(response)['data'][0]['id'], 'child.py')
                starts = self.starts(root)
                self.assertEqual(len(starts), 1)
                self.assertEqual(starts[0]['set'], 'yes')
                self.assertIsNone(starts[0]['clear'])
                argv = starts[0]['argv']
                self.assertEqual(argv[0], str(root / 'child.py'))
                self.assertEqual(argv[argv.index('--host') + 1], '127.0.0.1')
                self.assertEqual(argv[argv.index('--port') + 1], str(controller.config['backend_port']))
                self.assertEqual(argv[argv.index('--max-concurrency') + 1], '1')
                self.assertIn('--custom-preserved', argv)
        self.assertEqual(controller.status()['active_requests'], 0)
        self.assertIsNotNone(controller.status()['idle_elapsed_seconds'])

    def test_real_ninfer_alias_and_metadata_contract(self):
        controller, root = self.make_controller(parameters={'--model-id':'swift-1.5-qwen3.8-27b-xxs'})
        with controller.acquire():
            self.assertEqual(controller.status()['model'],'swift-1.5-qwen3.8-27b-xxs')

    def test_overlapping_acquires_are_fifo_and_start_once(self):
        controller, root = self.make_controller(parameters={'--delay': '0.15'})
        releases = [threading.Event() for _ in range(3)]
        entered, errors = [], []
        def request(index):
            try:
                with controller.acquire():
                    entered.append(index)
                    releases[index].wait(3)
            except Exception as error:
                errors.append(error)
        threads = []
        try:
            for index in range(3):
                thread = threading.Thread(target=request, args=(index,))
                threads.append(thread)
                thread.start()
                if index == 0:
                    wait_until(lambda: controller.status()['state'] == 'loading')
                else:
                    wait_until(lambda: controller.status()['queued_requests'] == index or errors)
            self.assertEqual(controller.status()['active_requests'], 1)
            self.assertEqual(controller.status()['queued_requests'], 2)
            self.assertEqual(errors, [])
            wait_until(lambda: entered == [0])
            releases[0].set()
            wait_until(lambda: entered == [0, 1])
            releases[1].set()
            wait_until(lambda: entered == [0, 1, 2])
        finally:
            for release in releases:
                release.set()
            for thread in threads:
                thread.join(4)
        self.assertEqual(errors, [])
        self.assertTrue(all(not thread.is_alive() for thread in threads))
        self.assertEqual(len(self.starts(root)), 1)
        self.assertEqual(controller.status()['queued_requests'], 0)

    def test_idle_eviction_ignores_status_polling_and_active_work(self):
        controller, root = self.make_controller(idle_seconds=0.12)
        with controller.acquire():
            pid = controller.status()['pid']
            end = time.monotonic() + 0.2
            while time.monotonic() < end:
                self.assertEqual(controller.status()['pid'], pid)
                self.assertEqual(controller.status()['state'], 'ready')
                time.sleep(0.01)
        wait_until(lambda: controller.status()['state'] == 'unloaded')
        self.assertIsNone(controller.status()['pid'])
        with controller.acquire():
            self.assertNotEqual(controller.status()['pid'], pid)
        self.assertEqual(len(self.starts(root)), 2)

    def test_invalidation_stops_child_without_releasing_active_lease(self):
        from local_provider.controller import BusyError
        controller, root = self.make_controller()
        with controller.acquire():
            child = controller._process
            with self.assertRaises(BusyError):
                controller.unload()
            controller.invalidate()
            self.assertIsNotNone(child.poll())
            self.assertEqual(controller.status()['active_requests'], 1)
            self.assertIsNone(controller.status()['pid'])
            self.assertEqual(controller.status()['state'], 'error')
        with controller.acquire():
            self.assertEqual(controller.status()['state'], 'ready')
        controller.unload()
        self.assertEqual(controller.status()['state'], 'unloaded')
        self.assertEqual(len(self.starts(root)), 2)

    def test_rejects_unsafe_configuration_before_any_spawn(self):
        from local_provider.controller import Controller
        controller, root = self.make_controller()
        invalid_configs = [
            {'host': '0.0.0.0'}, {'host': 'example.com'},
            {'port': controller.config['backend_port']}, {'backend_port': 0},
            {'port': 65536}, {'backend_port': True}, {'max_pending': -1},
            {'idle_seconds': -1}, {'startup_timeout_seconds': 0},
            {'queue_timeout_seconds': float('nan')}, {'backend_timeout_seconds': float('inf')},
        ]
        with patch('subprocess.Popen', side_effect=AssertionError('must not spawn')):
            for change in invalid_configs:
                with self.subTest(change=change), self.assertRaises(ValueError):
                    candidate = Controller({**controller.config, **change}, controller.profile, root, root / 'invalid')
                    candidate.close()
            for change in ({'modelPath': 'absent'}, {'enginePath': 'absent'},
                           {'parameters': {'--max-context': '0'}},
                           {'parameters': {'--max-context': '-1'}},
                           {'parameters': {'--max-context': 'not-an-integer'}},
                           {'parameters': {'--max-context': '4096', '--chat-template': '../escape'}},
                           {'parameters': {'--max-context': '4096', '--device-profile-path': '../escape'}}):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    candidate = Controller(controller.config, {**controller.profile, **change}, root, root / 'invalid')
                    candidate.close()

    def test_startup_cancellation_reaps_owned_child_before_releasing_lease(self):
        controller, _ = self.make_controller(parameters={'--delay': '1'})
        import subprocess
        real_popen = subprocess.Popen
        children = []
        def spawn(*args, **kwargs):
            child = real_popen(*args, **kwargs)
            children.append(child)
            return child
        with patch('subprocess.Popen', side_effect=spawn), patch.object(
                controller._http, 'open', side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                with controller.acquire():
                    self.fail('cancelled startup must not yield')
        self.assertEqual(len(children), 1)
        self.assertIsNotNone(children[0].poll())
        self.assertIsNone(controller.status()['pid'])
        self.assertEqual(controller.status()['active_requests'], 0)

    def test_preexisting_matching_listener_is_never_adopted_or_stopped(self):
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from local_provider.controller import BackendError
        advance = self.startup_clock()
        controller, root = self.make_controller()
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"data":[{"id":"child.py","context_length":4096}]}')
            def log_message(self, *args):
                pass
        server = HTTPServer(('127.0.0.1', controller.config['backend_port']), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with self.assertRaisesRegex(BackendError, 'listener'):
                with controller.acquire():
                    self.fail('must not adopt existing service')
            self.assertEqual(self.starts(root), [])
            self.assertIsNone(controller.status()['pid'])
            self.assertEqual(controller.status()['state'], 'error')
            self.assertEqual(controller.status()['error_code'], 'port_in_use')
            self.assertIsNone(controller.status()['startup_exit_code'])
            with urllib.request.urlopen(controller.backend_url + '/v1/models') as response:
                self.assertEqual(response.status, 200)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(2)
        advance()
        with controller.acquire():
            self.assertEqual(controller.status()['state'], 'ready')

    def test_startup_failures_are_reaped_and_retryable(self):
        import subprocess
        from local_provider.controller import BackendError
        advance = self.startup_clock()
        controller, root = self.make_controller(startup_timeout_seconds=2)
        real_popen = subprocess.Popen
        children = []
        def spawn(*args, **kwargs):
            child = real_popen(*args, **kwargs)
            children.append(child)
            return child
        with patch('subprocess.Popen', side_effect=spawn):
            for option, expected in (('--exit-early', 'engine_exit'),
                                     ('--wrong-model', 'metadata_mismatch'),
                                     ('--wrong-context', 'metadata_mismatch'),
                                     ('--delay', 'startup_timeout')):
                controller.profile['parameters'][option] = '3' if option == '--delay' else None
                with self.subTest(option=option), self.assertRaises(BackendError):
                    with controller.acquire():
                        self.fail('invalid child must not yield')
                self.assertEqual(controller.status()['state'], 'error')
                self.assertEqual(controller.status()['error_code'], expected)
                self.assertEqual(controller.status()['startup_exit_code'], 3 if option == '--exit-early' else None)
                self.assertIsNone(controller.status()['pid'])
                self.assertIsNotNone(children[-1].poll())
                del controller.profile['parameters'][option]
                advance()
            with controller.acquire():
                self.assertEqual(controller.status()['state'], 'ready')
                self.assertIsNone(controller.status()['error_code'])
                self.assertIsNone(controller.status()['startup_exit_code'])
        self.assertEqual(len(self.starts(root)), 5)

    def test_bounded_queue_rejects_overflow_and_removes_timeouts(self):
        from local_provider.controller import BusyError
        controller, _ = self.make_controller(max_pending=1, queue_timeout_seconds=0.15)
        errors = []
        def queued():
            try:
                with controller.acquire():
                    errors.append(AssertionError('timed out request must not acquire'))
            except Exception as error:
                errors.append(error)
        with controller.acquire():
            thread = threading.Thread(target=queued)
            thread.start()
            try:
                wait_until(lambda: controller.status()['queued_requests'] == 1)
                with self.assertRaisesRegex(BusyError, 'full'):
                    with controller.acquire():
                        self.fail('full queue must not acquire')
                with self.assertRaises(BusyError):
                    controller.unload()
                thread.join(2)
                self.assertFalse(thread.is_alive())
                self.assertEqual(len(errors), 1)
                self.assertIsInstance(errors[0], BusyError)
                self.assertEqual(controller.status()['queued_requests'], 0)
            finally:
                thread.join(2)
        with controller.acquire():
            self.assertEqual(controller.status()['state'], 'ready')

    def test_close_stops_active_child_and_wakes_queued_callers(self):
        from local_provider.controller import BackendError
        controller, _ = self.make_controller()
        errors = []
        def queued():
            try:
                with controller.acquire():
                    errors.append(AssertionError('closed controller must not acquire'))
            except Exception as error:
                errors.append(error)
        with controller.acquire():
            child = controller._process
            thread = threading.Thread(target=queued)
            thread.start()
            try:
                wait_until(lambda: controller.status()['queued_requests'] == 1)
                controller.close()
                self.assertIsNotNone(child.poll())
                self.assertEqual(controller.status()['active_requests'], 1)
            finally:
                thread.join(2)
            self.assertFalse(thread.is_alive())
            self.assertEqual(len(errors), 1)
            self.assertIsInstance(errors[0], BackendError)
        with self.assertRaises(BackendError):
            with controller.acquire():
                self.fail('closed controller must refuse new work')
        self.assertFalse(controller._reaper.is_alive())

    def test_config_paths_resolve_under_deployment_root(self):
        from local_provider.controller import Controller
        original, root = self.make_controller()
        (root / 'config').mkdir()
        for name in ('chat-template', 'device-profile-path'):
            (root / 'config' / name).write_text('fixture')
        profile = {**original.profile, 'parameters': {
            **original.profile['parameters'], '--chat-template': 'config/chat-template',
            '--device-profile-path': 'config/device-profile-path'}}
        controller = Controller(original.config, profile, root, root / 'state')
        self.addCleanup(controller.close)
        with controller.acquire():
            argv = self.starts(root)[0]['argv']
            for flag in ('--chat-template', '--device-profile-path'):
                self.assertEqual(argv[argv.index(flag) + 1], str(root / 'config' / flag[2:]))

    def test_status_reports_abrupt_child_death_and_next_request_reloads(self):
        controller, root = self.make_controller()
        with controller.acquire():
            child = controller._process
            child.kill()
            child.wait(2)
            status = controller.status()
            self.assertEqual(status['state'], 'error')
            self.assertIsNone(status['pid'])
            self.assertEqual(status['active_requests'], 1)
        with controller.acquire():
            self.assertEqual(controller.status()['state'], 'ready')
        self.assertEqual(len(self.starts(root)), 2)

    def test_close_during_readiness_cannot_yield_a_new_lease(self):
        from local_provider.controller import BackendError
        controller, _ = self.make_controller()
        real_open = controller._http.open
        def close_during_open(*args, **kwargs):
            response = real_open(*args, **kwargs)
            with controller._condition:
                controller._closed = True
                controller._condition.notify_all()
            return response
        with patch.object(controller._http, 'open', side_effect=close_during_open):
            with self.assertRaises(BackendError):
                with controller.acquire():
                    self.fail('shutdown during readiness must not yield')
        self.assertIsNone(controller.status()['pid'])

    def test_engine_output_is_only_byte_count_metadata_in_per_start_logs(self):
        controller, root = self.make_controller()
        for _ in range(2):
            with controller.acquire():
                pass
            controller.unload()
        logs = list((root / 'state').glob('engine-*.jsonl'))
        self.assertEqual(len(logs), 2)
        for path in logs:
            text = path.read_text()
            self.assertNotIn('fixture-body-not-for-logs', text)
            self.assertNotIn('CONTROLLER_SET', text)
            events = [json.loads(line) for line in text.splitlines()]
            self.assertEqual([event['event'] for event in events].count('started'), 1)
            self.assertEqual([event['event'] for event in events].count('stopped'), 1)
            outputs = [event for event in events if event['event'] == 'output']
            self.assertEqual({event['stream'] for event in outputs}, {'stdout', 'stderr'})
            self.assertTrue(all(event['bytes'] > 0 for event in outputs))

    def test_acquire_waits_for_reaper_reserved_unload_then_reloads(self):
        controller, root = self.make_controller(idle_seconds=0.05)
        unloading, proceed = threading.Event(), threading.Event()
        real_stop = controller._stop_owned
        def paused_stop():
            if threading.current_thread() is controller._reaper:
                unloading.set()
                proceed.wait(3)
            real_stop()
        entered, errors = threading.Event(), []
        def request():
            try:
                with controller.acquire():
                    entered.set()
            except Exception as error:
                errors.append(error)
        with patch.object(controller, '_stop_owned', side_effect=paused_stop):
            with controller.acquire():
                old_child = controller._process
            thread = None
            try:
                self.assertTrue(unloading.wait(2))
                thread = threading.Thread(target=request)
                thread.start()
                wait_until(lambda: controller.status()['queued_requests'] == 1)
                self.assertEqual(controller.status()['active_requests'], 0)
                self.assertEqual(controller.status()['state'], 'unloading')
                self.assertFalse(entered.is_set())
            finally:
                proceed.set()
                if thread is not None:
                    thread.join(4)
            self.assertTrue(entered.is_set())
            self.assertEqual(errors, [])
            self.assertFalse(thread.is_alive())
            self.assertIsNotNone(old_child.poll())
        self.assertEqual(len(self.starts(root)), 2)

    def test_initial_status_never_spawns(self):
        try:
            from local_provider.controller import Controller
        except ImportError:
            self.fail('Controller has not been implemented')
        with temporary_directory() as directory:
            root = Path(directory)
            (root / 'model.gguf').touch()
            (root / 'engine').touch()
            profile = {'modelPath': 'model.gguf', 'enginePath': 'engine',
                       'parameters': {'--max-context': '4096','--model-id':'fixture-model'}, 'environment': {}}
            with patch('subprocess.Popen', side_effect=AssertionError('must not spawn')):
                controller = Controller({}, profile, root, root / 'state')
                try:
                    status = controller.status()
                    self.assertEqual(status['state'], 'unloaded')
                    self.assertEqual(status['active_requests'], 0)
                    self.assertEqual(status['queued_requests'], 0)
                    self.assertIsNone(status['pid'])
                    self.assertEqual(status['model'], 'fixture-model')
                    json.dumps(status)
                finally:
                    controller.close()


if __name__ == '__main__':
    unittest.main()
