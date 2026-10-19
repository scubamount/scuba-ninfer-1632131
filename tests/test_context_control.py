"""Context controls exercise actual CPU child readiness; no model inference."""
import json
from pathlib import Path
import sys
import threading
import time
import unittest
from unittest.mock import patch
import urllib.error

import test_controller as fixture
import test_model_control as control_fixture


class ContextControlTests(unittest.TestCase):
    starts = fixture.ControllerTests.starts
    serve = control_fixture.ModelControlTests.serve
    request = control_fixture.ModelControlTests.request

    def make_configured(self, llama=False):
        from local_provider.config import load_config
        from local_provider.controller import Controller
        temporary = fixture.temporary_directory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name).resolve()
        (root / 'config').mkdir()
        (root / 'profiles').mkdir()
        (root / 'child.py').write_text(fixture.CHILD)
        profile = {'name':'Fixture', 'modelPath':'child.py', 'enginePath':sys.executable,
                   'parameters':{'--max-context':'131072','--model-id':'child.py',
                                 '--kv-capacity':'131072','--kv-dtype':'rk4v4-e8',
                                 '--cuda-memory-policy':'strict-512-64'},
                   'environment':{'CONTROLLER_SET':'yes'}}
        if llama:
            # Executable symlink is not needed: fixture script runs via Python.
            # Controller requires llama assets under deployment root.
            import shutil
            shutil.copy2(sys.executable, root / 'python')
            profile.update(engineType='llama.cpp', enginePath='python')
            profile['parameters'] = {'--alias':'llama','--ctx-size':'32768',
                '--gpu-layers':'all','--parallel':'1','--flash-attn':'on',
                '--cache-type-k':'f16','--cache-type-v':'f16','--no-context-shift':None}
        source = root / 'profiles/model.json'
        source.write_text(json.dumps(profile))
        cfg = {'deployment_root':str(root),'profile':'profiles/model.json',
               'host':'127.0.0.1','port':fixture.unused_port(),
               'backend_port':fixture.unused_port(),'idle_seconds':300,
               'startup_timeout_seconds':2,'queue_timeout_seconds':2,
               'backend_timeout_seconds':2,'max_pending':8,'max_request_bytes':8388608}
        path = root / 'config/provider.json'
        path.write_text(json.dumps(cfg))
        config, actual, deployment, state = load_config(path)
        ctl = Controller(config, actual, deployment, state)
        self.addCleanup(ctl.close)
        return ctl, root, path

    def test_exact_save_unloads_updates_metadata_and_survives_restart(self):
        from local_provider.config import load_config
        from local_provider.controller import Controller
        ctl, root, path = self.make_configured()
        self.serve(ctl)
        ctl.load('child.py')
        old = ctl._process
        assert old is not None
        original = (root / 'profiles/model.json').read_bytes()
        old_identity = ctl.status()['profile_sha256']
        data = self.request('/admin/context', {'model':'child.py', 'context_size':171000,
                                               'expected_context_size':131072})
        self.assertTrue(data['ok'])
        self.assertIsNotNone(old.poll())
        self.assertEqual(data['state'], 'unloaded')
        self.assertIsNone(data['loaded_model'])
        self.assertEqual(data['context_size'], 171000)
        self.assertNotEqual(data['profile_sha256'], old_identity)
        entry = data['catalog'][0]
        self.assertEqual(entry['context_size'], 171000)
        self.assertIsNone(entry['runtime_context_size'])
        self.assertEqual(entry['context_qualification'], 'unqualified')
        self.assertTrue(entry['context_editable'])
        listed = self.request('/v1/models')['data'][0]
        self.assertEqual(listed['context_window'],171000)
        self.assertEqual(listed['context_qualification'],'unqualified')
        self.assertIsNone(listed['runtime_context_size'])
        self.assertEqual(self.request('/status')['context'],171000)
        self.assertEqual(self.request('/metrics')['session']['requests'],0)
        self.assertEqual(len(self.starts(root)),1)  # Save never generates or loads.
        self.assertEqual((root / 'profiles/model.json').read_bytes(),original)
        config, profile, deployment, state = load_config(path)
        self.assertEqual(profile['parameters']['--max-context'],'171000')
        self.assertEqual(profile['parameters']['--kv-capacity'],'171000')
        self.assertEqual(profile['parameters']['--kv-dtype'],'rk4v4-e8')
        self.assertEqual(profile['parameters']['--cuda-memory-policy'],'strict-512-64')
        restarted = Controller(config, profile, deployment, state)
        self.addCleanup(restarted.close)
        restarted.load('child.py')
        self.assertEqual(restarted.status()['catalog'][0]['runtime_context_size'],171000)
        self.assertEqual(restarted.status()['catalog'][0]['context_qualification'],'unqualified')
        self.assertEqual(restarted.status()['idle_seconds'],300)
        self.assertEqual(len(self.starts(root)),2)

    def test_context_reservation_refuses_new_work_without_queue_or_accounting(self):
        from local_provider.controller import BusyError
        from local_provider.context_settings import save_settings
        ctl, root, _ = self.make_configured()
        server = self.serve(ctl)
        entered, release = threading.Event(), threading.Event()
        results, errors = [], []
        def paused(*args):
            entered.set()
            if not release.wait(3):
                raise AssertionError('save not released')
            return save_settings(*args)
        def save():
            try:
                results.append(self.request('/admin/context', {'model':'child.py',
                    'context_size':171000, 'expected_context_size':131072}))
            except Exception as error:
                errors.append(error)
        with patch('local_provider.context_settings.save_settings', side_effect=paused):
            worker = threading.Thread(target=save)
            worker.start()
            try:
                self.assertTrue(entered.wait(2))
                self.assertEqual(ctl.status()['control_operation'],'context')
                start = time.monotonic()
                with self.assertRaises(BusyError):
                    with ctl.acquire('child.py'):
                        self.fail('context reservation was bypassed')
                self.assertLess(time.monotonic() - start, .2)
                self.assertEqual(ctl.status()['queued_requests'],0)
                for endpoint, body in (('/admin/load',{'model':'child.py'}),
                                       ('/admin/context',{'model':'child.py','context_size':180000,'expected_context_size':131072}),
                                       ('/v1/chat/completions',{'model':'child.py','messages':[]})):
                    with self.assertRaises(urllib.error.HTTPError) as error:
                        self.request(endpoint,body)
                    self.assertEqual(error.exception.code,409)
                self.assertEqual(self.request('/metrics')['session']['requests'],0)
            finally:
                release.set()
                worker.join(4)
        self.assertFalse(worker.is_alive())
        self.assertEqual(errors,[])
        self.assertTrue(results[0]['saved'])
        self.assertEqual(server.work_count,0)
        self.assertEqual(self.starts(root),[])

    def test_qualification_refuses_context_even_with_matching_run_header(self):
        ctl, root, _ = self.make_configured()
        server = self.serve(ctl)
        server.qualification_run = 'fixture-run'
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.request('/admin/context', {'model':'child.py','context_size':171000,
                         'expected_context_size':131072}, {'X-Local-Qualification':'fixture-run'})
        self.assertEqual(error.exception.code,503)
        self.assertEqual(ctl.status()['context_size'],131072)
        self.assertFalse((root / 'state/context-overrides.json').exists())

    def test_strict_values_stale_selection_and_arbitrary_paths_are_rejected(self):
        ctl, root, _ = self.make_configured()
        self.serve(ctl)
        for value in (True, False, '171000', 171000.0, None, [], {}, 0, -1, 16383, 262145):
            with self.subTest(value=value):
                with self.assertRaises(urllib.error.HTTPError) as error:
                    self.request('/admin/context', {'model':'child.py','context_size':value,
                                                   'expected_context_size':131072})
                self.assertEqual(error.exception.code,400)
        for extra in ({'path':'/arbitrary'}, {'profile':'other'}, {'filename':'other'}):
            with self.assertRaises(urllib.error.HTTPError) as error:
                self.request('/admin/context', {'model':'child.py','context_size':171000,
                    'expected_context_size':131072, **extra})
            self.assertEqual(error.exception.code,400)
        for expected, code in ((131071,409), (True,400), ('131072',400)):
            with self.assertRaises(urllib.error.HTTPError) as error:
                self.request('/admin/context', {'model':'child.py','context_size':171000,
                                               'expected_context_size':expected})
            self.assertEqual(error.exception.code,code)
        self.assertEqual(ctl.status()['context_size'],131072)
        self.assertEqual(self.starts(root),[])
        self.assertFalse((root / 'state/context-overrides.json').exists())

    def test_busy_active_queue_loading_unloading_and_ingress_reservations(self):
        from local_provider.controller import BusyError
        ctl, root, _ = self.make_configured()
        server = self.serve(ctl)
        with ctl.acquire():
            old = ctl._process
            with self.assertRaises(urllib.error.HTTPError) as error:
                self.request('/admin/context', {'model':'child.py','context_size':171000,
                                               'expected_context_size':131072})
            self.assertEqual(error.exception.code,409)
            self.assertIs(ctl._process,old)
            self.assertEqual(ctl.status()['active_requests'],1)
        for state in ('loading','unloading'):
            with ctl._condition:
                ctl._state = state
            try:
                with self.assertRaises(BusyError):
                    ctl.save_context('child.py',171000,131072)
            finally:
                with ctl._condition:
                    ctl._state = 'ready'
        with ctl._condition:
            token = object()
            ctl._queue.append(token)
        try:
            with self.assertRaises(BusyError):
                ctl.save_context('child.py',171000,131072)
        finally:
            with ctl._condition:
                ctl._queue.remove(token)
        with server.work_lock:
            server.work_count = 1  # Ingress admitted, before controller acquire.
        try:
            with self.assertRaises(urllib.error.HTTPError) as error:
                self.request('/admin/context', {'model':'child.py','context_size':171000,
                                               'expected_context_size':131072})
            self.assertEqual(error.exception.code,409)
            with server.work_lock:
                self.assertEqual(server.work_count,1)
        finally:
            with server.work_lock:
                server.work_count = 0
        self.assertFalse((root / 'state/context-overrides.json').exists())

    def test_write_failure_keeps_old_configuration_and_reports_unloaded_failure(self):
        ctl, root, _ = self.make_configured()
        self.serve(ctl)
        ctl.save_context('child.py',171000,131072)
        before = (root / 'state/context-overrides.json').read_bytes()
        ctl.load('child.py')
        old = ctl._process
        assert old is not None
        with patch('local_provider.context_settings.os.replace',side_effect=OSError('private path')):
            with self.assertRaises(urllib.error.HTTPError) as error:
                self.request('/admin/context', {'model':'child.py','context_size':180000,
                                               'expected_context_size':171000})
        self.assertEqual(error.exception.code,503)
        data = json.load(error.exception)
        self.assertEqual(data['error'],'context_save_failed')
        self.assertFalse(data['saved'])
        self.assertEqual(data['state'],'unloaded')
        self.assertNotIn('private',json.dumps(data))
        self.assertIsNotNone(old.poll())
        self.assertEqual(ctl.status()['context_size'],171000)
        self.assertEqual((root / 'state/context-overrides.json').read_bytes(),before)
        self.assertFalse((root / 'state/context-overrides.lock').exists())
        self.assertEqual(list((root / 'state').glob('*.tmp')),[])
        self.assertEqual(ctl.status()['active_requests'],0)
        self.assertIsNone(ctl.status()['control_operation'])
        ctl.save_context('child.py',180000,171000)  # explicit retry only

    def test_saved_context_is_not_qualification_and_failed_load_keeps_it(self):
        from local_provider.controller import BackendError
        ctl, _, _ = self.make_configured()
        ctl.save_context('child.py',171000,131072)
        ctl.profile['parameters'].update({'--exit-early':None,
            '--startup-stderr':'Memory admission failed: private\n'})
        with self.assertRaises(BackendError):
            ctl.load('child.py')
        data = ctl.status()
        self.assertEqual(data['state'],'error')
        self.assertEqual(data['context_size'],171000)
        self.assertIsNone(data['catalog'][0]['runtime_context_size'])
        self.assertEqual(data['catalog'][0]['context_qualification'],'unqualified')
        self.assertEqual(data['error_code'],'memory_admission')
        self.assertGreater(data['retry_after_seconds'],0)

    def test_llama_context_uses_real_flag_preserving_gpu_precision_contract(self):
        from local_provider.config import load_config
        ctl, root, path = self.make_configured(llama=True)
        ctl.save_context('llama',65536,32768)
        command = ctl._command()
        self.assertEqual(command[command.index('--ctx-size')+1],'65536')
        self.assertNotIn('--max-context',command)
        self.assertNotIn('--kv-capacity',command)
        self.assertEqual(ctl.profile['parameters']['--cache-type-k'],'f16')
        self.assertEqual(ctl.profile['parameters']['--gpu-layers'],'all')
        _, actual, _, _ = load_config(path)
        self.assertEqual(actual['parameters']['--ctx-size'],'65536')
        with self.assertRaises(ValueError):
            ctl.save_context('llama',171000,65536)

    def test_source_settings_and_cooperating_lock_conflicts_fail_closed(self):
        from local_provider.context_settings import ContextConflict
        from local_provider.config import load_config
        ctl, root, path = self.make_configured()
        source = root / 'profiles/model.json'
        before = source.read_bytes()
        profile = json.loads(before)
        profile['name'] = 'External source edit'
        source.write_text(json.dumps(profile))
        with self.assertRaises(ContextConflict):
            ctl.save_context('child.py',171000,131072)
        self.assertFalse((root / 'state/context-overrides.json').exists())
        source.write_bytes(before)
        state = root / 'state'
        state.mkdir(exist_ok=True)
        lock = state / 'context-overrides.lock'
        lock.write_text('Other writer')
        with self.assertRaises(ContextConflict):
            ctl.save_context('child.py',171000,131072)
        self.assertEqual(lock.read_text(),'Other writer')
        lock.unlink()
        ctl.save_context('child.py',171000,131072)
        other_config, other_profile, deployment, directory = load_config(path)
        from local_provider.controller import Controller
        other = Controller(other_config, other_profile, deployment, directory)
        self.addCleanup(other.close)
        other.save_context('child.py',180000,171000)
        after = (state / 'context-overrides.json').read_bytes()
        with self.assertRaises(ContextConflict):
            ctl.save_context('child.py',190000,171000)
        self.assertEqual((state / 'context-overrides.json').read_bytes(),after)
        self.assertEqual(ctl.status()['context_size'],171000)
        profile = json.loads(before)
        profile['environment']['NEW_SOURCE'] = 'new'
        source.write_text(json.dumps(profile))
        with self.assertRaises(ContextConflict):
            load_config(path)

    def test_safe_paths_bounded_reads_and_malformed_store_fail_closed(self):
        from local_provider.context_settings import ContextConflict
        from local_provider.config import load_config
        ctl, root, path = self.make_configured()
        state = root / 'state'
        state.mkdir()
        target = root / 'unrelated.json'
        target.write_text('untouched')
        store = state / 'context-overrides.json'
        store.symlink_to(target)
        with self.assertRaises(ContextConflict):
            ctl.save_context('child.py',171000,131072)
        self.assertEqual(target.read_text(),'untouched')
        store.unlink()
        for raw in (b'x'*65537, b'{"version":1,"version":1,"models":{}}',
                    b'{"version":1,"models":[]}',b'{}',b''):
            with self.subTest(raw_length=len(raw)):
                store.write_bytes(raw)
                with self.assertRaises(ContextConflict):
                    load_config(path)
        store.unlink()
        source = root / 'profiles/model.json'
        original = source.read_bytes()
        source.unlink()
        outside = root / 'outside-profile.json'
        outside.write_bytes(original)
        source.symlink_to(outside)
        with self.assertRaises(ContextConflict):
            ctl.save_context('child.py',171000,131072)
        source.unlink()
        source.write_bytes(original)
        state.rmdir()
        outside_state = root / 'outside-state'
        outside_state.mkdir()
        state.symlink_to(outside_state, target_is_directory=True)
        with self.assertRaises(ContextConflict):
            ctl.save_context('child.py',171000,131072)
        self.assertEqual(list(outside_state.iterdir()),[])

    def test_additional_model_saves_preserve_other_model_and_default_selection(self):
        from local_provider.config import load_config
        from local_provider.controller import Controller
        original, root, path = self.make_configured()
        original.close()
        other = json.loads((root / 'profiles/model.json').read_bytes())
        other['name'] = 'Second model'
        other['parameters']['--model-id'] = 'second'
        (root / 'profiles/second.json').write_text(json.dumps(other))
        cfg = json.loads(path.read_bytes())
        cfg['additional_models'] = [{'profile':'profiles/second.json','deployment_root':str(root)}]
        path.write_text(json.dumps(cfg))
        before = path.read_bytes()
        config, profile, deployment, state = load_config(path)
        ctl = Controller(config,profile,deployment,state)
        self.addCleanup(ctl.close)
        self.serve(ctl)
        ctl.load('child.py')
        old = ctl._process
        assert old is not None
        self.request('/admin/context', {'model':'second','context_size':171000,'expected_context_size':131072})
        self.assertIsNotNone(old.poll())
        catalog = {entry['id']:entry for entry in self.request('/v1/models')['data']}
        self.assertEqual(catalog['second']['context_window'],171000)
        self.assertEqual(catalog['child.py']['context_window'],131072)
        self.assertEqual(self.request('/status')['model'],'second')
        self.assertEqual(self.request('/status')['context'],171000)
        ctl.load('second')
        self.assertEqual(ctl.status()['context_size'],171000)
        ctl.save_context('child.py',180000,131072)
        config, profile, _, _ = load_config(path)
        self.assertEqual(profile['parameters']['--model-id'],'child.py')
        self.assertEqual(profile['parameters']['--max-context'],'180000')
        self.assertEqual(config['_models']['second']['profile']['parameters']['--max-context'],'171000')
        self.assertEqual(path.read_bytes(),before)


if __name__ == '__main__':
    unittest.main()
