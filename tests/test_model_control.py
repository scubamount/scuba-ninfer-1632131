"""Explicit load uses real CPU fixture children, never model inference or a GPU."""
import json
import threading
from typing import Any, cast
import unittest
import urllib.error
import urllib.request
from unittest.mock import patch

import test_controller as fixture


class ModelControlTests(unittest.TestCase):
    make_controller = fixture.ControllerTests.make_controller
    make_two_model_controller = fixture.ControllerTests.make_two_model_controller
    starts = fixture.ControllerTests.starts
    startup_clock = fixture.ControllerTests.startup_clock

    def test_load_readiness_idempotence_switch_unload_and_idle(self):
        ctl, root, llama_root = self.make_two_model_controller()
        self.assertIsNone(ctl.status()['loaded_model'])
        ctl.load('child.py')
        old = ctl._process
        assert old is not None
        self.assertEqual(ctl.status()['loaded_model'], 'child.py')
        self.assertEqual(ctl.status()['active_requests'], 0)
        ctl.load('child.py')
        self.assertEqual(len(self.starts(root)), 1)
        ctl.models['llama']['profile'].setdefault('environment', {})['EXPECT_DEAD'] = str(old.pid)
        ctl.load('llama')
        self.assertIsNotNone(old.poll())
        self.assertFalse(self.starts(llama_root)[0]['old_alive'])
        self.assertEqual(ctl.status()['loaded_model'], 'llama')
        ctl.unload()
        self.assertIsNone(ctl.status()['loaded_model'])
        ctl._idle_seconds = .06
        ctl.load('child.py')
        fixture.wait_until(lambda: ctl.status()['state'] == 'unloaded')
        self.assertIsNone(ctl.status()['loaded_model'])

    def test_load_rejects_unknown_busy_and_queued_without_releasing_lease(self):
        from local_provider.controller import BusyError
        ctl, root = self.make_controller()
        with self.assertRaises(ValueError):
            ctl.load('unknown')
        with ctl.acquire():
            child = ctl._process
            assert child is not None
            with self.assertRaises(BusyError):
                ctl.load('child.py')
            self.assertEqual(ctl.status()['active_requests'], 1)
            self.assertEqual(ctl.status()['pid'], child.pid)
        # An already-reserved FIFO waiter cannot be jumped by an admin operation.
        token = object()
        with ctl._condition:
            ctl._queue.append(token)
        try:
            with self.assertRaises(BusyError):
                ctl.load('child.py')
        finally:
            with ctl._condition:
                ctl._queue.remove(token)
        self.assertEqual(len(self.starts(root)), 1)

    def test_loading_holds_shared_lease_and_status_poll_does_not_retain(self):
        from local_provider.controller import BusyError
        ctl, _ = self.make_controller(parameters={'--delay': '.25'})
        errors = []
        def load():
            try:
                ctl.load('child.py')
            except Exception as error:
                errors.append(error)
        worker = threading.Thread(target=load)
        worker.start()
        try:
            fixture.wait_until(lambda: ctl.status()['state'] == 'loading')
            self.assertIsNone(ctl.status()['loaded_model'])
            self.assertEqual(ctl.status()['control_operation'], 'load')
            with self.assertRaises(BusyError):
                ctl.load('child.py')
            with self.assertRaises(BusyError):
                ctl.unload()
        finally:
            worker.join(4)
        self.assertFalse(worker.is_alive())
        self.assertEqual(errors, [])
        elapsed = ctl.status()['idle_elapsed_seconds']
        self.assertGreaterEqual(ctl.status()['idle_elapsed_seconds'], elapsed)
        self.assertIsNone(ctl.status()['control_operation'])

    def test_inference_queues_behind_loading_without_overlapping_or_releasing_early(self):
        ctl, root = self.make_controller(parameters={'--delay': '.25'})
        entered, release = threading.Event(), threading.Event()
        errors = []
        def load():
            try:
                ctl.load('child.py')
            except Exception as error:
                errors.append(error)
        def inference():
            try:
                with ctl.acquire('child.py'):
                    entered.set()
                    release.wait(2)
            except Exception as error:
                errors.append(error)
        loader = threading.Thread(target=load)
        request = threading.Thread(target=inference)
        loader.start()
        try:
            fixture.wait_until(lambda: ctl.status()['state'] == 'loading')
            request.start()
            fixture.wait_until(lambda: ctl.status()['queued_requests'] == 1)
            self.assertFalse(entered.is_set())
            self.assertEqual(ctl.status()['active_requests'], 1)
            loader.join(3)
            self.assertTrue(entered.wait(2))
            self.assertEqual(ctl.status()['active_requests'], 1)
        finally:
            release.set()
            loader.join(3)
            if request.ident is not None:
                request.join(3)
        self.assertFalse(loader.is_alive())
        self.assertFalse(request.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(len(self.starts(root)), 1)

    def test_failed_load_preserves_cooldown_and_per_model_status(self):
        from local_provider.controller import BackendError
        ctl, root, _ = self.make_two_model_controller()
        ctl.models['child.py']['profile']['parameters'].update({
            '--exit-early': None, '--startup-stderr': 'Memory admission failed: private\n'})
        with self.assertRaises(BackendError):
            ctl.load('child.py')
        self.assertIsNone(ctl.status()['loaded_model'])
        self.assertEqual(ctl.status()['active_requests'], 0)
        ctl.load('llama')
        catalog = {entry['id']: entry for entry in ctl.status()['catalog']}
        self.assertGreater(catalog['child.py']['retry_after_seconds'], 0)
        with self.assertRaises(BackendError):
            ctl.load('child.py')
        self.assertEqual(ctl.status()['loaded_model'], 'llama')
        self.assertEqual(len(self.starts(root)), 1)
        self.assertNotIn('private', json.dumps(ctl.status()))

    def serve(self, ctl):
        from local_provider.server import create_server
        config = {**ctl.config, 'host': '127.0.0.1', 'port': 0,
                  'max_pending': 8, 'max_request_bytes': 1024,
                  'backend_timeout_seconds': 2, '_models': ctl.models}
        server = create_server(config, ctl.profile, ctl)
        # Receiving the HTTP body does not mean do_POST's finally has released
        # its ingress reservation. Acknowledge each handler's completion before
        # a test inspects or injects shared listener state (including errors).
        completions, completion_lock = {}, threading.Lock()
        self._http_completions = completions
        self._http_completion_lock = completion_lock
        handler = cast(Any, server.RequestHandlerClass)
        class CompletingHandler(handler):
            def finish(self):
                try:
                    super().finish()
                finally:
                    with completion_lock:
                        completed = completions.get(self.headers.get('X-Test-Completion'))
                    if completed is not None:
                        completed.set()
        server.RequestHandlerClass = CompletingHandler
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        def stop():
            server.shutdown()
            server.server_close()
            worker.join(2)
        self.addCleanup(stop)
        self.base = 'http://127.0.0.1:' + str(server.server_port)
        return server

    def request(self, path, body=None, headers=None):
        completed = threading.Event()
        token = str(id(completed))
        with self._http_completion_lock:
            self._http_completions[token] = completed
        request = urllib.request.Request(self.base + path,
            data=None if body is None else json.dumps(body).encode(),
            headers={'Content-Type': 'application/json', **(headers or {}),
                     'X-Test-Completion': token})
        try:
            with urllib.request.urlopen(request, timeout=4) as response:
                return json.load(response)
        finally:
            try:
                self.assertTrue(completed.wait(4), 'HTTP fixture handler did not finish')
            finally:
                with self._http_completion_lock:
                    self._http_completions.pop(token)

    def test_http_load_unload_status_metrics_and_ingress_guards(self):
        ctl, root = self.make_controller()
        server = self.serve(ctl)
        for body in ({}, {'model': []}, {'model': 'missing'}):
            with self.assertRaises(urllib.error.HTTPError) as error:
                self.request('/admin/load', body)
            self.assertEqual(error.exception.code, 400)
        for headers in ({'Origin': 'https://invalid.example'}, {'Host': 'invalid.example'}):
            with self.assertRaises(urllib.error.HTTPError) as error:
                self.request('/admin/load', {'model': 'child.py'}, headers)
            self.assertEqual(error.exception.code, 403)
        self.assertEqual(self.starts(root), [])
        data = self.request('/admin/load', {'model': 'child.py'})
        self.assertTrue(data['ok'])
        self.assertEqual(data['loaded_model'], 'child.py')
        self.assertEqual(server.work_count, 0)
        self.assertEqual(self.request('/metrics')['session']['requests'], 0)
        with ctl.acquire():
            with self.assertRaises(urllib.error.HTTPError) as error:
                self.request('/admin/load', {'model': 'child.py'})
            self.assertEqual(error.exception.code, 409)
            self.assertEqual(ctl.status()['active_requests'], 1)
        with server.work_lock:
            server.work_count = 1
        try:
            with self.assertRaises(urllib.error.HTTPError) as error:
                self.request('/admin/load', {'model': 'child.py'})
            self.assertEqual(error.exception.code, 409)
            with server.work_lock:
                self.assertEqual(server.work_count, 1)
        finally:
            with server.work_lock:
                server.work_count = 0
        with patch.object(server.gpu, 'snapshot', side_effect=RuntimeError('private')):
            status = self.request('/status')
        self.assertEqual(status['loaded_model'], 'child.py')
        self.assertIsNone(status['gpu']['total_mib'])
        self.assertNotIn('private', json.dumps(status))
        self.request('/admin/unload', {})
        self.assertIsNone(self.request('/status')['loaded_model'])

    def test_http_failure_is_safe_and_qualification_blocks_admin_before_loading(self):
        ctl, root = self.make_controller(parameters={'--exit-early': None,
            '--startup-stderr': 'Memory admission failed: private path/prompt\n'})
        server = self.serve(ctl)
        server.qualification_run = 'fixture-run'
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.request('/admin/load', {'model': 'child.py'})
        self.assertEqual(error.exception.code, 503)
        self.assertEqual(self.starts(root), [])
        server.qualification_run = None
        for _ in range(2):
            with self.assertRaises(urllib.error.HTTPError) as error:
                self.request('/admin/load', {'model': 'child.py'})
            self.assertEqual(error.exception.code, 503)
            body = json.load(error.exception)
            self.assertEqual(body['error_code'], 'memory_admission')
            self.assertGreater(body['retry_after_seconds'], 0)
            self.assertNotIn('private', json.dumps(body))
            self.assertEqual(server.work_count, 0)
        self.assertEqual(len(self.starts(root)), 1)


if __name__ == '__main__':
    unittest.main()
