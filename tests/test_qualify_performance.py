"""Offline qualifier tracer bullets; no GPU or real engine is used."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / 'tools/qualify_performance.py'


def runner():
    assert PATH.is_file(), 'bounded qualifier is missing'
    spec = importlib.util.spec_from_file_location('qualify_performance', PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class QualifierTests(unittest.TestCase):
    def setUp(self):
        self.scratch = ROOT/'state'/'test-scratch'
        self.scratch.mkdir(parents=True, exist_ok=True)

    def test_exploration_and_confirmation_caps_cannot_reset(self):
        q = runner()
        clock = [0.0]
        with tempfile.TemporaryDirectory(dir=self.scratch) as directory:
            budget = q.Budget(Path(directory)/'budget.jsonl',4500,clock=lambda:clock[0])
            budget.begin_phase('tuning')
            clock[0] = 1750
            with self.assertRaises(q.PhaseExhausted): budget.require(60)
            budget.begin_phase('confirmation')
            budget.require(2600)
            clock[0] = 4451
            with self.assertRaises(q.PhaseExhausted): budget.require(0)
            with self.assertRaises(ValueError): budget.begin_phase('confirmation')

    def test_budget_explicit_resume_preserves_spend_and_phase_allowance(self):
        q=runner();clock=[0.0]
        with tempfile.TemporaryDirectory(dir=self.scratch) as directory:
            path=Path(directory)/'campaign.jsonl'
            first=q.Budget(path,4500,clock=lambda:clock[0]);first.begin_phase('tuning')
            clock[0]=1700;first.checkpoint('closed')
            second=q.Budget(path,4500,clock=lambda:clock[0],resume=True)
            self.assertEqual(second.elapsed,1700)
            second.begin_phase('tuning')
            with self.assertRaises(q.PhaseExhausted):second.require(110)
            second.checkpoint('closed')
            with self.assertRaises(ValueError):q.Budget(path,4501,resume=True)

    def test_startup_gap_and_floor_violation_fail_closed(self):
        from datetime import datetime,timezone,timedelta
        q=runner();start=datetime.now(timezone.utc)
        sample=lambda seconds,free:{'utc':(start+timedelta(seconds=seconds)).isoformat(),
            'free_vram_mib':free,'processes':[]}
        with self.assertRaises((RuntimeError,ValueError)):
            q.startup_receipt([sample(-1,800),sample(20,800)],start,start+timedelta(seconds=20))
        with self.assertRaises((RuntimeError,ValueError)):
            q.startup_receipt([sample(-1,800),sample(1,500),sample(3,800)],start,start+timedelta(seconds=2))

    def test_idle_snapshot_waits_for_complete_response_lease_release(self):
        q=runner()
        states=iter([{'pid':123,'active_requests':1,'queued_requests':0},
                     {'pid':123,'active_requests':0,'queued_requests':0}])
        class Owner:
            def status(self):return next(states)
        result=q.idle_snapshot(Owner(),pid=123,timeout=1)
        self.assertEqual(result['active_requests'],0)

    def test_oracles_exact_json_and_bounded_code(self):
        q = runner()
        fixtures = q.performance.make_manifest()['fixtures']
        for fixture in fixtures:
            oracle = fixture['oracle']
            if oracle['kind'] == 'python_function':
                self.assertIn('single list comprehension',fixture['prompt'])
                divisor = abs(oracle['cases'][1]['args'][0][0])
                good = f'def select_values(values):\n return [x for x in values if x % {divisor} == 0]'
                self.assertTrue(q.check_oracle(fixture, good))
                for bad in ('import os', 'def select_values(values):\n return [x for x in values if __import__("os")]',
                            'def select_values(values):\n while True: pass',
                            'def select_values(values):\n return [x for x in values if x % 0 == 0]'):
                    self.assertFalse(q.check_oracle(fixture, bad))
            elif oracle['kind'] == 'exact_text':
                self.assertTrue(q.check_oracle(fixture, oracle['expected']))
                self.assertFalse(q.check_oracle(fixture, oracle['expected'].replace('\r\n', '\n')))
            else:
                self.assertTrue(q.check_oracle(fixture, json.dumps(oracle['expected'])))
                self.assertFalse(q.check_oracle(fixture, '{}'))
        self.assertFalse(q.check_oracle({'oracle': {'kind': 'unsupported'}}, 'anything'))

    def test_budget_is_cumulative_exclusive_and_refuses_next_trial(self):
        q = runner()
        clock = [10.0]
        with tempfile.TemporaryDirectory(dir=self.scratch) as directory:
            path = Path(directory)/'budget.jsonl'
            budget = q.Budget(path, 40, clock=lambda: clock[0])
            budget.require(30)
            clock[0] += 15
            budget.checkpoint('trial')
            self.assertEqual(json.loads(path.read_text().splitlines()[-1])['elapsed_s'], 15)
            with self.assertRaises(q.BudgetExhausted):
                budget.require(30)
            with self.assertRaises(FileExistsError):
                q.Budget(path, 40)
            clock[0] += 26
            with self.assertRaises(q.BudgetExhausted):
                budget.require(0)
            budget.checkpoint('closed')
            self.assertEqual(json.loads(path.read_text().splitlines()[-1])['elapsed_s'], 41)
        for invalid in (0, 4501, float('nan')):
            with self.assertRaises(ValueError):
                q.Budget(Path('/not-written'), invalid)

    def test_dependent_tool_uses_real_stream_and_injected_result(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import threading
        q = runner()
        fixture = next(f for f in q.performance.make_manifest()['fixtures'] if f['class'] == 'dependent_tool')
        requests = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args): pass
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                requests.append((body, self.headers.get('X-Local-Qualification')))
                if len(requests) == 1:
                    delta = {'tool_calls': [{'index': 0, 'id': 'call-one', 'function': {
                        'name': 'read_batch', 'arguments': json.dumps(fixture['oracle']['expected_call']['arguments'])}}]}
                    finish = 'tool_calls'
                else:
                    delta = {'content': json.dumps(fixture['oracle']['expected'])}
                    finish = 'stop'
                chunks = [{'choices': [{'delta': delta, 'finish_reason': finish}],
                           'usage': {'completion_tokens': 20}, 'timings': {'predicted_ms': 12}}]
                raw = ''.join('data: ' + json.dumps(c) + '\n\n' for c in chunks).encode() + b'data: [DONE]\n\n'
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers(); self.wfile.write(raw)
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        old = q.verification.BASE
        try:
            q.verification.BASE = f'http://127.0.0.1:{server.server_port}'
            with tempfile.TemporaryDirectory(dir=self.scratch) as directory:
                result = q.execute_fixture(fixture, 'alias', 'label', Path(directory), 'paired-nonce')
            self.assertTrue(result['passed'])
            self.assertTrue(result['gates']['dependent_tool'])
            self.assertNotIn('content', result)
            self.assertEqual(len(requests), 2)
            first, second = requests[0][0], requests[1][0]
            self.assertEqual(requests[0][1], 'label')
            self.assertEqual(first['model'], 'alias')
            self.assertEqual(first['seed'], 42)
            self.assertNotIn('tool_choice', first)
            self.assertEqual(json.loads(second['messages'][-1]['content']), fixture['tool_result'])
            self.assertEqual(second['messages'][-1]['tool_call_id'], 'call-one')
        finally:
            q.verification.BASE = old
            server.shutdown(); server.server_close(); thread.join()

    def test_resource_gate_calls_real_memory_evaluator_and_binds_runtime(self):
        from datetime import datetime, timezone, timedelta
        import hashlib
        q = runner()
        profile = json.loads((ROOT/'profiles/swift-xxs-128k.json').read_text())
        digest = hashlib.sha256(json.dumps(profile, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        start = datetime.now(timezone.utc)
        snapshot = {'pid': 123, 'model': profile['parameters']['--model-id'],
                    'profile_sha256': digest, 'state': 'ready', 'active_requests': 0,
                    'queued_requests': 0, 'idle_seconds': 300}
        samples = [{'utc': (start+timedelta(seconds=n)).isoformat(), 'free_vram_mib': 700,
                    'processes': [{'pid': 123, 'working_set_bytes': 1000,
                    'peak_working_set_bytes': 2000, 'private_bytes': 3000,
                    'peak_pagefile_bytes': 4000, 'gpu_shared_bytes': 0}]} for n in (-1, 1, 3)]
        receipt = q.resource_receipt(samples, start, start+timedelta(seconds=2), snapshot, snapshot, profile)
        self.assertEqual(receipt['pid'], 123)
        self.assertEqual(receipt['limits']['host_ram_limit_gib'], 16)
        for bad_after in ({**snapshot, 'pid': 124}, {**snapshot, 'model': 'other'}):
            with self.assertRaises(ValueError):
                q.resource_receipt(samples, start, start+timedelta(seconds=2), snapshot, bad_after, profile)
        for bad_samples in ([], [samples[0]], [{**s, 'free_vram_mib': 511} for s in samples]):
            with self.assertRaises((ValueError, RuntimeError)):
                q.resource_receipt(bad_samples, start, start+timedelta(seconds=2), snapshot, snapshot, profile)

    def test_tuning_freezes_before_sixty_heldout_rows_and_keeps_failures(self):
        q = runner()
        profiles = q.candidate_profiles(json.loads((ROOT/'profiles/swift-xxs-128k.json').read_text()), 'run')
        events, retained = [], []
        def trial(fixture, name, arm, repeat, phase, nonce):
            events.append((phase, name, fixture['id'], nonce))
            # Only speed64k wins. Other independent dimensions are pruned honestly.
            good = name in ('baseline128k', 'speed64k')
            row = {'fixture': fixture['id'], 'class': fixture['class'], 'arm': arm,
                   'repeat': repeat, 'passed': good, 'status': 'ok' if good else 'failed',
                   'wall_s': 10 if arm == 'baseline' else 8, 'timeout_s': 120,
                   'gates': dict(transport=True, terminal=True, resource=True, dependent_tool=True),
                   'phase': phase, 'candidate': name}
            retained.append(row)
            return row
        result = q.run_plan(profiles, trial, lambda name: events.append(('freeze', name)))
        self.assertEqual(result['selected'], 'speed64k')
        self.assertEqual(result['speed']['decision'], 'promote')
        heldout = [e for e in events if e[0] == 'heldout']
        self.assertEqual(len(heldout), 60)
        freeze = next(i for i, event in enumerate(events) if event[0] == 'freeze')
        self.assertTrue(all(e[0] != 'heldout' for e in events[:freeze]))
        self.assertTrue(any(r['status'] == 'failed' for r in retained))
        self.assertEqual(len(result['records']), len(retained))
        for i in range(0, len(heldout), 2):
            self.assertEqual(heldout[i][2:], heldout[i+1][2:])
        self.assertEqual(len({e[3] for e in heldout}), 30)

    def test_indexed_head_pairs_use_matched_64k_control_through_confirmation(self):
        q = runner()
        profiles = q.candidate_profiles(json.loads((ROOT/'profiles/swift-xxs-128k.json').read_text()), 'run', 'model/proposal.ninfer')
        profiles = {n: profiles[n] for n in ('baseline128k', 'proposal64k', 'speed64k', 'chunk512', 'draft2', 'copy15')}
        def trial(fixture, name, arm, repeat, phase, nonce):
            good = arm == 'baseline' or name == 'proposal64k'
            return dict(fixture=fixture['id'], **{'class': fixture['class']}, arm=arm, repeat=repeat,
                phase=phase, candidate=name, passed=good, status='ok' if good else 'failed',
                wall_s=10 if arm == 'baseline' else 8, timeout_s=120,
                gates=dict(transport=True, terminal=True, resource=True, dependent_tool=True))
        result = q.run_plan(profiles, trial, lambda _: None)
        self.assertEqual(result['records'][0]['candidate'], 'speed64k')
        self.assertEqual(result['tuning']['proposal64k']['control'], 'speed64k')
        self.assertEqual(result['selected'], 'proposal64k')
        self.assertEqual(result['control'], 'speed64k')
        heldout = [r for r in result['records'] if r['phase'] == 'heldout']
        self.assertEqual(len(heldout), 60)
        self.assertEqual({r['candidate'] for r in heldout if r['arm'] == 'baseline'}, {'speed64k'})
        control = copy.deepcopy(profiles['speed64k'])
        head = copy.deepcopy(profiles['proposal64k'])
        for p in (control, head): p['parameters'].pop('--model-id')
        head['parameters'].pop('--lm-head-draft'); head['modelPath'] = control['modelPath']
        self.assertEqual(head, control)

    def test_existing_lifecycle_factory_is_labelled_before_serve_and_always_closed(self):
        from unittest.mock import patch
        q = runner()
        events = []
        class Owner:
            def __init__(self, *args): events.append('controller')
            def close(self): events.append('controller.close')
        class Server:
            qualification_run = None
            def serve_forever(self):
                events.append(('serve', self.qualification_run))
            def shutdown(self): events.append('shutdown')
            def server_close(self): events.append('server.close')
        fake_server = Server()
        with tempfile.TemporaryDirectory(dir=self.scratch) as directory:
            state = Path(directory)
            budget = q.Budget(state/'budget.jsonl', 30)
            with patch.object(q, 'Controller', Owner), patch.object(q, 'create_server', return_value=fake_server), patch.object(q, 'refuse_ports') as ports:
                with self.assertRaisesRegex(RuntimeError, 'synthetic failure'):
                    with q.qualification_session({'port': 18081, 'backend_port': 18082}, {}, state, state, 'public', budget):
                        raise RuntimeError('synthetic failure')
                ports.assert_called_once()
        self.assertIn(('serve', 'public'), events)
        self.assertIn('controller.close', events)
        self.assertIn('server.close', events)
        from contextlib import nullcontext
        for failure in ('server', 'owner'):
            with self.subTest(cleanup=failure), tempfile.TemporaryDirectory(dir=self.scratch) as directory:
                state = Path(directory)
                budget = q.Budget(state/'budget.jsonl', 30)
                broken_owner = patch.object(Owner, 'close', side_effect=RuntimeError('synthetic close failure')) if failure == 'owner' else nullcontext()
                broken_server = patch.object(fake_server, 'shutdown', side_effect=RuntimeError('synthetic shutdown failure')) if failure == 'server' else nullcontext()
                with patch.object(q, 'Controller', Owner), patch.object(q, 'create_server', return_value=fake_server), patch.object(q, 'refuse_ports'), broken_owner, broken_server:
                    with self.assertRaisesRegex(RuntimeError, 'synthetic'):
                        with q.qualification_session({'port': 18081, 'backend_port': 18082}, {}, state, state, 'public', budget):
                            pass
                self.assertFalse(budget.closed)
                self.assertTrue(budget.claim.exists())
                with self.assertRaises(FileExistsError):
                    q.Budget(budget.path, 30, resume=True)

    def test_trial_keeps_load_warm_and_task_separate_with_real_memory_receipt(self):
        from unittest.mock import patch
        from datetime import datetime, timezone, timedelta
        import hashlib
        q = runner()
        profile = json.loads((ROOT/'profiles/swift-xxs-128k.json').read_text())
        digest = hashlib.sha256(json.dumps(profile, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        snapshot = {'pid': 123, 'model': profile['parameters']['--model-id'], 'profile_sha256': digest,
                    'state': 'ready', 'active_requests': 0, 'queued_requests': 0, 'idle_seconds': 300}
        class Owner:
            def status(self): return snapshot
            def invalidate(self): pass
        fixture = q.performance.make_manifest()['fixtures'][4]
        def samples(*args, **kwargs):
            now = datetime.now(timezone.utc)
            return [{'utc': (now+timedelta(seconds=i)).isoformat(), 'free_vram_mib': 800,
                     'processes': [{'pid': 123, 'working_set_bytes': 1000, 'peak_working_set_bytes': 2000,
                     'private_bytes': 3000, 'peak_pagefile_bytes': 4000, 'gpu_shared_bytes': 0}]} for i in (-1, 1)]
        with tempfile.TemporaryDirectory(dir=self.scratch) as directory:
            folder = Path(directory)
            budget = q.Budget(folder/'budget.jsonl', 4500)
            trial = q.Trials(Owner(), {'baseline128k': profile}, 'label', folder/'monitor', folder, budget, 120)
            task = {'passed': True, 'status': 'ok', 'wall_s': 2,
                    'gates': {'transport': True, 'terminal': True, 'resource': False}, 'streams': []}
            with patch.object(q.verification, 'count', return_value=20) as count, patch.object(q.verification, 'stream', return_value={'content': 'READY', 'wall_s': 1}) as warm, patch.object(q, 'wait_samples', side_effect=samples), patch.object(q, 'execute_fixture', return_value=task):
                row = trial(fixture, 'baseline128k', 'baseline', 1, 'tuning', 'nonce')
            self.assertTrue(row['gates']['resource'])
            self.assertEqual(row['wall_s'], 2)
            self.assertIn('load_s', row)
            self.assertIn('warm_task_s', row)
            self.assertEqual(count.call_args.kwargs['headers'], {'X-Local-Qualification': 'label'})
            self.assertEqual(warm.call_args.args[0], [
                {'role': 'system', 'content': 'Synthetic warmup prefix nonce'},
                {'role': 'user', 'content': 'Reply with exactly READY and nothing else.'}])
            self.assertEqual(len((folder/'records.jsonl').read_text().splitlines()), 1)
            with patch.object(q.verification, 'count', return_value=20), patch.object(q.verification, 'stream', return_value={'content': 'READY. Synthetic nonce', 'wall_s': 1}), patch.object(q, 'wait_samples', side_effect=samples), patch.object(q, 'execute_fixture') as execute:
                bad = trial(fixture, 'baseline128k', 'baseline', 2, 'tuning', 'nonce')
            self.assertFalse(bad['passed'])
            self.assertEqual(bad['error_code'], 'warmup_oracle_failed')
            execute.assert_not_called()
            # Responses counting uses flat function definitions; generation
            # retains Chat Completions' nested definitions unchanged.
            dependent = copy.deepcopy(next(f for f in q.performance.make_manifest()['fixtures'] if f['class'] == 'dependent_tool'))
            original_tool = copy.deepcopy(dependent['tool'])
            dependent.update(long_target=122368, context=131072)
            counted = []
            def post(path, body, **kwargs):
                counted.append(body)
                if 'tools' in body:
                    self.assertEqual(kwargs['timeout'], 30)
                    self.assertEqual(body['tools'], [{'type': 'function', **original_tool['function']}])
                return {'input_tokens': 122368}
            long_task = {**task, 'streams': [{'usage': {'prompt_tokens': 122368}}]}
            with patch.object(q.verification, 'post', side_effect=post), patch.object(q.verification, 'stream', return_value={'content': 'READY', 'wall_s': 1}), patch.object(q, 'qualified_long_prompt', return_value=([{'content': 'Synthetic records\nReturn ONLY JSON'}], 122368, {})), patch.object(q, 'wait_samples', side_effect=samples), patch.object(q, 'execute_fixture', return_value=long_task) as execute:
                long_row = trial(dependent, 'baseline128k', 'baseline', 3, 'long_context', 'nonce')
            self.assertTrue(long_row['passed'], long_row)
            self.assertEqual(len(counted), 2)
            self.assertEqual(execute.call_args.args[0]['tool'], original_tool)
            self.assertEqual(dependent['tool'], original_tool)
            from urllib.error import HTTPError
            from email.message import Message
            with patch.object(q.verification, 'stream', side_effect=HTTPError('http://127.0.0.1/synthetic', 400, 'unretained synthetic detail', Message(), None)):
                error_row = q.execute_fixture(dependent, 'alias', 'label', folder, 'nonce')
            self.assertEqual(error_row['http_status'], 400)
            self.assertNotIn('unretained synthetic detail', json.dumps(error_row))
            with patch.object(q.verification, 'post', side_effect=HTTPError('http://127.0.0.1/synthetic', 400, 'unretained synthetic detail', Message(), None)):
                error_row = trial(dependent, 'baseline128k', 'baseline', 4, 'long_context', 'nonce')
            self.assertEqual(error_row['http_status'], 400)
            self.assertNotIn('unretained synthetic detail', json.dumps(error_row))

    def test_run_preflight_uses_catalog_baseline_root_and_verified_proposal(self):
        from unittest.mock import patch
        import hashlib
        q = runner()
        baseline = json.loads((ROOT/'profiles/swift-xxs-128k.json').read_text())
        with tempfile.TemporaryDirectory(dir=self.scratch) as directory:
            root = Path(directory)
            (root/'model').mkdir(); (root/'runtime').mkdir(); (root/'config').mkdir()
            (root/baseline['modelPath']).write_bytes(b'baseline fixture')
            (root/baseline['enginePath']).write_bytes(b'engine fixture')
            (root/'config/chat_template.jinja').write_bytes(b'template fixture')
            (root/'config/device-profiles.json').write_bytes(b'{}')
            profile_file = root/'baseline.json'; profile_file.write_text(json.dumps(baseline))
            proposal = root/'model/proposal.ninfer'; proposal.write_bytes(b'proposal fixture')
            receipt = {'status': 'verified-exact-rows', 'proposal_rows': 65536,
                       'candidate_file_sha256': hashlib.sha256(proposal.read_bytes()).hexdigest(),
                       'baseline_file_sha256': hashlib.sha256((root/baseline['modelPath']).read_bytes()).hexdigest(),
                       'baseline_file_bytes': (root/baseline['modelPath']).stat().st_size,
                       'baseline_semantics_sha256': 'a'*64, 'candidate_preserved_semantics_sha256': 'a'*64}
            Path(str(proposal)+'.receipt.json').write_text(json.dumps(receipt))
            config = {'host': '127.0.0.1', 'port': 18081, 'backend_port': 18082, 'idle_seconds': 300,
                      '_models': {'other-default': {'profile': {}, 'deployment_root': '/absent'},
                                  baseline['parameters']['--model-id']: {'profile': baseline, 'deployment_root': str(root)}}}
            with patch.object(q, 'load_config', return_value=(config, {}, Path('/wrong-default'), root/'state')):
                prepared, profiles, deployment, identity = q.prepare_inputs(root/'provider.json', profile_file, proposal, 'run')
            self.assertEqual(deployment, root)
            self.assertEqual(len(prepared['_models']), 6)
            self.assertIn('proposal64k', profiles)
            self.assertIn('engine_sha256', identity)
            self.assertNotIn('modelPath', json.dumps(identity))
            (root/baseline['modelPath']).write_bytes(b'BASELINE fixture')
            with self.assertRaises(ValueError):
                q.verified_proposal(proposal,root/baseline['modelPath'])
            (root/baseline['modelPath']).write_bytes(b'baseline fixture')
            proposal.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                q.verified_proposal(proposal, root/baseline['modelPath'])

    def test_run_cli_connects_plan_and_receipts_without_deploying_profiles(self):
        from contextlib import contextmanager
        from types import SimpleNamespace
        from unittest.mock import patch
        q = runner()
        baseline = json.loads((ROOT/'profiles/swift-xxs-128k.json').read_text())
        profiles = q.candidate_profiles(baseline, 'label')
        config = {'startup_timeout_seconds': 120, '_models': {
            p['parameters']['--model-id']: {'profile': p} for p in profiles.values()}}
        class Owner:
            models = config['_models']
        @contextmanager
        def session(*args): yield Owner()
        with tempfile.TemporaryDirectory(dir=self.scratch) as directory:
            root = Path(directory)
            monitor = root/'monitor.jsonl'; monitor.write_text('{}\n')
            args = SimpleNamespace(config=root/'config.json', baseline_profile=root/'baseline.json',
                proposal_model=None, memory_log=monitor, state_dir=root/'receipts', budget_seconds=4500)
            outcome = {'selected': None, 'records': [], 'speed': {'decision': 'inconclusive'}}
            with patch.object(q.sys, 'platform', 'win32'), patch.object(q, 'prepare_inputs', return_value=(config, profiles, root, {})), patch.object(q, 'qualification_session', session), patch.object(q, 'run_plan', return_value=outcome) as plan:
                result = q.run_qualification(args)
            self.assertEqual(result['speed']['decision'], 'inconclusive')
            self.assertTrue((args.state_dir/'manifest.json').is_file())
            self.assertTrue((args.state_dir/'summary.json').is_file())
            self.assertTrue((args.state_dir/'budget.jsonl').is_file())
            self.assertEqual(plan.call_count, 1)
            with patch.object(q.sys, 'platform', 'win32'), self.assertRaises(FileExistsError):
                q.run_qualification(args)
            args.state_dir=root/'different-output-directory'
            with patch.object(q.sys,'platform','win32'),patch.object(q,'prepare_inputs',return_value=(config,profiles,root,{})),patch.object(q,'qualification_session',session),patch.object(q,'run_plan',return_value=outcome),self.assertRaises(FileExistsError):
                q.run_qualification(args)
            args.state_dir = root/'context-resume'
            args.resume_budget = True
            with patch.object(q.sys,'platform','win32'), patch.object(q,'prepare_inputs',return_value=(config,profiles,root,{})), patch.object(q,'qualification_session',session), patch.object(q,'run_plan',return_value=outcome), patch.object(q,'run_long_phase',return_value={'decision':'provisional','reason':'test-sentinel'}) as long:
                resumed = q.run_qualification(args)
            long.assert_called_once()
            self.assertEqual(resumed['long_context']['reason'], 'test-sentinel')
            args.state_dir = root/'unsafe-context-resume'
            unsafe = {'records':[{'gates':{'resource':False}}], 'stopped':None, 'speed':{'decision':'inconclusive'}}
            with patch.object(q.sys,'platform','win32'), patch.object(q,'prepare_inputs',return_value=(config,profiles,root,{})), patch.object(q,'qualification_session',session), patch.object(q,'run_plan',return_value=unsafe), patch.object(q,'run_long_phase') as long:
                q.run_qualification(args)
            long.assert_not_called()
            @contextmanager
            def broken_session(*args):
                yield Owner()
                raise RuntimeError('synthetic cleanup failure')
            args.state_dir = root/'failed-cleanup'
            with patch.object(q.sys,'platform','win32'), patch.object(q,'prepare_inputs',return_value=(config,profiles,root,{})), patch.object(q,'qualification_session',broken_session), patch.object(q,'run_plan',return_value=outcome), patch.object(q,'run_long_phase',return_value={'decision':'provisional'}), self.assertRaisesRegex(RuntimeError,'cleanup failure'):
                q.run_qualification(args)
            ledger = root/'performance-gpu-budget.jsonl'
            self.assertNotEqual(json.loads(ledger.read_text().splitlines()[-1])['event'], 'closed')
            self.assertTrue(Path(str(ledger)+'.active').exists())
            with self.assertRaises(FileExistsError):
                q.Budget(ledger, 4500, resume=True)
        with patch.object(q, 'run_qualification') as run:
            self.assertEqual(q.main(['--run']), 2)
            run.assert_not_called()

    def test_proposal_priority_changes_only_order_and_records_amendment(self):
        from contextlib import contextmanager
        from types import SimpleNamespace
        from unittest.mock import patch
        q = runner()
        baseline = json.loads((ROOT/'profiles/swift-xxs-128k.json').read_text())
        profiles = q.candidate_profiles(baseline, 'label', 'model/proposal.ninfer')
        original = copy.deepcopy(profiles)
        config = {'startup_timeout_seconds': 120, '_models': {
            p['parameters']['--model-id']: {'profile': p} for p in profiles.values()}}
        class Owner:
            models = config['_models']
        @contextmanager
        def session(*args): yield Owner()
        with tempfile.TemporaryDirectory(dir=self.scratch) as directory:
            root = Path(directory)
            monitor = root/'monitor.jsonl'; monitor.write_text('{}\n')
            args = SimpleNamespace(config=root/'config', baseline_profile=root/'baseline',
                proposal_model=root/'proposal', memory_log=monitor, state_dir=root/'receipts',
                budget_seconds=4500, proposal_first=True)
            outcome = {'records': [], 'speed': {'decision': 'inconclusive'}}
            with patch.object(q.sys, 'platform', 'win32'), patch.object(q, 'prepare_inputs', return_value=(config, profiles, root, {})), patch.object(q, 'qualification_session', session), patch.object(q, 'run_plan', return_value=outcome) as plan:
                q.run_qualification(args)
            ordered = plan.call_args.args[0]
            self.assertEqual(list(ordered), ['baseline128k', 'proposal64k', 'speed64k', 'chunk512', 'draft2', 'copy15'])
            self.assertEqual(ordered, original)
            manifest = json.loads((args.state_dir/'manifest.json').read_text())
            self.assertEqual(manifest['candidate_order'], list(ordered))
            self.assertEqual(manifest['priority_amendment'], 'owner-approved proposal-first tuning order')
            args.state_dir = root/'missing-proposal'
            missing = {k:v for k,v in profiles.items() if k != 'proposal64k'}
            with patch.object(q.sys, 'platform', 'win32'), patch.object(q, 'prepare_inputs', return_value=(config, missing, root, {})), self.assertRaises(ValueError):
                q.run_qualification(args)
        self.assertEqual(q.main(['--proposal-first']), 0)

    def test_long_prompt_reuses_existing_generator_with_qualified_count(self):
        from unittest.mock import patch
        q = runner()
        with patch.object(q.verification, 'long_prompt', return_value=([{'role': 'user', 'content': 'synthetic'}], 123, {'west': 'key'})) as generate:
            messages, measured, expected = q.qualified_long_prompt(123, 'alias', 'public', seed=41)
        self.assertEqual(measured, 123)
        self.assertEqual(expected, {'west': 'key'})
        self.assertEqual(generate.call_args.kwargs, {'model': 'alias', 'headers': {'X-Local-Qualification': 'public'}, 'seed': 41})

    def test_long_phase_never_calls_partial_retrieval_full_window_qualification(self):
        q = runner()
        profiles = q.candidate_profiles(json.loads((ROOT/'profiles/swift-xxs-128k.json').read_text()), 'run')
        class Budget:
            calls = 0
            def require(self, seconds):
                self.calls += 1
                if self.calls > 3: raise q.BudgetExhausted('test cap')
        class Trial:
            def __call__(self, fixture, *args):
                self.last = fixture
                return {'passed': True, 'gates': {'resource': True}, 'status': 'ok'}
        trial = Trial()
        result = q.run_long_phase(trial, profiles, Budget())
        self.assertEqual(result['decision'], 'provisional')
        self.assertEqual(result['context'], 131072)
        self.assertEqual(len(result['records']), 3)
        self.assertEqual(trial.last['long_target'], 131072-8192-128)
        self.assertEqual(trial.last['max_tokens'], 8192)
        self.assertFalse(result['full_output_tail_qualified'])

    def test_budget_partial_and_baseline_failure_never_promote(self):
        q = runner()
        baseline = json.loads((ROOT/'profiles/swift-xxs-128k.json').read_text())
        profiles = q.candidate_profiles(baseline, 'run')
        calls = []
        def failing_trial(fixture, name, arm, repeat, phase, nonce):
            calls.append(name)
            return {'fixture': fixture['id'], 'class': fixture['class'], 'arm': arm, 'repeat': repeat,
                    'passed': False, 'wall_s': .1, 'timeout_s': 120, 'status': 'error', 'phase': phase,
                    'gates': {'transport': False, 'terminal': False, 'resource': False}}
        result = q.run_plan(profiles, failing_trial, lambda _: self.fail('must not freeze'))
        self.assertEqual(calls, ['baseline128k'])
        self.assertEqual(result['stopped'], 'baseline_failure_requires_diagnosis')
        self.assertEqual(len(result['records']), 1)
        self.assertEqual(result['speed']['decision'], 'inconclusive')

    def test_semantic_failures_are_charged_not_confused_with_mandatory_gate_failures(self):
        q=runner();profile=json.loads((ROOT/'profiles/swift-xxs-128k.json').read_text())
        profiles=q.candidate_profiles(profile,'run');profiles={k:profiles[k] for k in ('baseline128k','speed64k')}
        def trial(fixture,name,arm,repeat,phase,nonce):
            passed=fixture['class']!='exact_edit'
            return dict(fixture=fixture['id'],**{'class':fixture['class']},arm=arm,repeat=repeat,
                phase=phase,passed=passed,status='ok' if passed else 'failed',wall_s=10 if arm=='baseline' else 8,
                timeout_s=120,gates=dict(transport=True,terminal=True,resource=True,dependent_tool=True))
        result=q.run_plan(profiles,trial,lambda name:None)
        self.assertIsNone(result['stopped'])
        self.assertEqual(result['speed']['attempts'],60)
        self.assertEqual(result['speed']['classes']['exact_edit']['baseline']['failed'],6)
        self.assertEqual(result['speed']['classes']['exact_edit']['candidate']['charged_median_s'],120)

    def test_live_run_refuses_non_native_host_before_state_writes(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        q = runner()
        with tempfile.TemporaryDirectory(dir=self.scratch) as directory:
            state = Path(directory)/'not-created'
            with patch.object(q.sys, 'platform', 'darwin'), self.assertRaises(ValueError):
                q.run_qualification(SimpleNamespace(state_dir=state))
            self.assertFalse(state.exists())

    def test_tail_endurance_opt_in_requires_exact_generation_and_length_finish(self):
        from unittest.mock import patch
        q = runner()
        fixture = {'id': 'long.tail', 'class': 'output_tail', 'prompt': 'Continue the synthetic document.',
                   'timeout_s': 120, 'max_tokens': 8192, 'oracle': {'kind': 'output_tail'}}
        completion = {'content': 'synthetic', 'reasoning_content': '', 'tool_calls': [],
                      'finish_reason': 'length', 'usage': {'completion_tokens': 8192},
                      'timings': {'predicted_ms': 1200}, 'wall_s': 1}
        with tempfile.TemporaryDirectory(dir=self.scratch) as directory:
            with patch.object(q.verification, 'stream', return_value=completion) as stream:
                row = q.execute_fixture(fixture, 'alias', 'label', Path(directory), 'nonce')
                self.assertTrue(row['passed'])
                self.assertTrue(stream.call_args.kwargs['allow_length'])
                self.assertEqual(stream.call_args.kwargs['extra'], {'ignore_eos': True})
            with patch.object(q.verification, 'stream', return_value={**completion, 'usage': {'completion_tokens': 8191}}):
                self.assertFalse(q.execute_fixture(fixture, 'alias', 'label', Path(directory), 'nonce')['passed'])

    def test_context_contract_requires_three_documents_dependency_and_tail(self):
        q = runner()
        profiles = q.candidate_profiles(json.loads((ROOT/'profiles/swift-xxs-128k.json').read_text()), 'run')
        class Budget:
            def require(self, seconds): pass
        seen = []
        def trial(fixture, *args):
            seen.append(fixture)
            return {'passed': True, 'gates': {'resource': True, 'transport': True, 'terminal': True, 'dependent_tool': True}, 'status': 'ok'}
        result = q.run_long_phase(trial, profiles, Budget())
        self.assertEqual(result['decision'], 'qualified')
        self.assertEqual([f['class'] for f in seen], ['long_retrieval']*3 + ['dependent_tool', 'output_tail'])
        self.assertTrue(result['full_output_tail_qualified'])
        self.assertTrue(result['dependent_long_task_qualified'])

    def test_refuses_existing_listener_even_when_platform_allows_shared_bind(self):
        from unittest.mock import patch, MagicMock
        q = runner()
        probe = MagicMock()
        probe.__enter__.return_value = probe
        probe.connect_ex.return_value = 0
        with patch('socket.socket', return_value=probe), self.assertRaises(ValueError):
            q.refuse_ports({'host': '127.0.0.1', 'port': 18081, 'backend_port': 18082})
        probe.bind.assert_not_called()

    def test_inert_cli_and_exact_profile_copies(self):
        q = runner()
        self.assertEqual(q.main(['--config', '/absent']), 0)
        baseline = json.loads((ROOT/'profiles/swift-xxs-128k.json').read_text())
        original = copy.deepcopy(baseline)
        profiles = q.candidate_profiles(baseline, 'public-run')
        self.assertEqual(list(profiles), ['baseline128k', 'speed64k', 'chunk512', 'draft2', 'copy15'])
        self.assertEqual(baseline, original)
        identifiers = [p['parameters']['--model-id'] for p in profiles.values()]
        self.assertEqual(len(set(identifiers)), 5)
        self.assertEqual(profiles['draft2']['parameters']['--draft-tokens'], '2')
        self.assertEqual(profiles['copy15']['parameters']['--ngram-draft-tokens'], '15')
        self.assertEqual(profiles['chunk512']['parameters']['--prefill-chunk'], '512')
        for name, profile in profiles.items():
            self.assertEqual(profile['modelPath'], baseline['modelPath'])
            self.assertEqual(profile['environment'], baseline['environment'])
            self.assertEqual(profile['parameters']['--kv-dtype'], 'rk4v4-e8')
            self.assertEqual(profile['parameters']['--max-context'], '131072' if name == 'baseline128k' else '65536')


if __name__ == '__main__':
    unittest.main()
