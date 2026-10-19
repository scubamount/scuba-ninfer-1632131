"""Opt-in bounded qualifier using the existing Controller/create_server boundary.

CLI (native Windows; no registration):
  python -B tools/qualify_performance.py --run --config config/provider.json
    --baseline-profile profiles/swift-xxs-128k.json --memory-log MONITOR.jsonl
    --state-dir state/performance-NEW --budget-seconds 4500
Optional: --proposal-model ASSETS/model/Swift-xxs-proposal64k.ninfer, requiring
its sibling .receipt.json from the independently verified CPU preparation.
Without --run all paths are inert. STATE must not exist; no silent resume. The
deployment-scoped performance-gpu-budget.jsonl survives output-directory changes;
--resume-budget explicitly debits an intact closed campaign, including phase spend.
parent must perform identity-checked exclusive handover and start the native
monitor first. Occupied 18081/18082 are refused, never adopted or terminated.

API: candidate_profiles, check_oracle, execute_fixture, resource_receipt,
run_plan, qualified_long_prompt, run_long_phase, run_qualification(args).
Budget persists cumulative monotonic wall (including waits/load/cleanup), with
an early close watchdog and conservative per-attempt reservation. Tuning uses
one pair per fixture, pruning at failures; only a frozen winner gets 30 heldout
pairs. Exit: 0 performance score promotes, 1 rejects, 2 inconclusive/refused.
That score is NOT profile publication or supported-agent acceptance.

All candidates preserve original weights/KV except independently verified added
proposal rows. JSON is metadata/synthetic preregistration; raw synthetic SSE stays
only under the explicit ignored state directory. No user/session data is read.
128K long qualification separately requires three seeded documents, a dependent
tool result and an actual 8192-token length-ended tail with memory coverage;
partial coverage remains provisional. No 160K experiment is run automatically.
No deployment, credentials, agent defaults, applications, drivers or display
changes. No neural/copy/head-cost attribution from pooled speculative counters.
"""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import sys
import math
import os
import time


class BudgetExhausted(RuntimeError):
    pass


class PhaseExhausted(BudgetExhausted):
    pass


class Budget:
    """Exclusive cumulative ledger; explicit closed-only resume, never reset."""
    def __init__(self, path, seconds, clock=time.monotonic, *, resume=False):
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or not 0 < seconds <= 4500:
            raise ValueError('GPU budget must be finite, positive and at most 4500 seconds')
        self.path, self.seconds, self.clock = Path(path), seconds, clock
        self.claim=Path(str(self.path)+'.active')
        fd=os.open(self.claim,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
        os.close(fd)
        self.offset=0
        self.phase_spent={'tuning':0.0,'confirmation':0.0}
        try:
            if resume:
                rows=[json.loads(line) for line in self.path.read_text().splitlines()]
                if (not rows or rows[-1]['event']!='closed'
                        or any(r['cap_s']!=seconds for r in rows)
                        or any(not math.isfinite(r['elapsed_s']) or r['elapsed_s']<0 for r in rows)
                        or any(b['elapsed_s']<a['elapsed_s'] for a,b in zip(rows,rows[1:]))):
                    raise ValueError('Budget resume requires intact closed cumulative ledger')
                self.offset=rows[-1]['elapsed_s']
                self.phase_spent=rows[-1]['phase_spent_s']
                if any(type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in self.phase_spent.values()):
                    raise ValueError('Invalid phase spend')
            else:
                with self.path.open('x', encoding='utf-8') as output:output.write('')
        except BaseException:
            self.claim.unlink();raise
        self.start = clock()
        self.phase_deadline = None
        self.phases = []
        self.phase_started=0.0
        self.closed=False
        self.checkpoint('resumed' if resume else 'started')

    @property
    def elapsed(self):
        return self.offset + max(0, self.clock() - self.start)

    def require(self, seconds):
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError('Invalid attempt reservation')
        if self.elapsed + seconds >= self.seconds:
            raise BudgetExhausted('Insufficient cumulative GPU budget; no further attempt')
        if self.phase_deadline is not None and self.elapsed + seconds >= self.phase_deadline:
            raise PhaseExhausted('Insufficient phase budget; no further attempt')

    def begin_phase(self, phase):
        expected = ('tuning','confirmation')
        if len(self.phases) >= 2 or phase != expected[len(self.phases)]:
            raise ValueError('Budget phases cannot reset or run out of order')
        if self.phases:
            self.phase_spent[self.phases[-1]]+=self.elapsed-self.phase_started
        self.phases.append(phase)
        self.phase_started=self.elapsed
        self.phase_deadline = min(self.seconds,self.elapsed + max(0,{'tuning':1800,'confirmation':2700}[phase]-self.phase_spent[phase]))
        self.checkpoint('phase_started',phase=phase,phase_deadline_s=self.phase_deadline)

    def checkpoint(self, event, **metadata):
        if self.closed:raise ValueError('Budget already closed')
        spent=dict(self.phase_spent)
        if self.phases:spent[self.phases[-1]]+=self.elapsed-self.phase_started
        with self.path.open('a', encoding='utf-8') as output:
            output.write(json.dumps({'event': event, **metadata, 'elapsed_s': self.elapsed,
                                     'cap_s': self.seconds,'phase_spent_s':spent}, allow_nan=False) + '\n')
            output.flush()
            os.fsync(output.fileno())
        if event=='closed':
            self.closed=True;self.claim.unlink()


# Direct script invocation without installation. Importing starts no work.
if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from local_provider import performance, verification
from local_provider.config import load_config, validate_profile
from local_provider.controller import Controller
from local_provider.server import create_server


def candidate_profiles(baseline, run_id, proposal=None):
    validate_profile(baseline)
    if baseline['parameters'].get('--max-context') != '131072':
        raise ValueError('Require exact 128K baseline')
    profiles = {}
    for name in ('baseline128k', 'speed64k', 'chunk512', 'draft2', 'copy15'):
        profile = copy.deepcopy(baseline)
        p = profile['parameters']
        p['--model-id'] = f'qualification-{run_id}-{name}'
        if name != 'baseline128k':
            p['--max-context'] = p['--kv-capacity'] = '65536'
        if name == 'chunk512':
            p['--prefill-chunk'] = '512'
        if name == 'draft2':
            p['--draft-tokens'] = '2'
        if name == 'copy15':
            p['--ngram-draft-tokens'] = '15'
        validate_profile(profile)
        profiles[name] = profile
    if proposal is not None:
        profile = copy.deepcopy(profiles['speed64k'])
        profile['modelPath'] = str(proposal)
        profile['parameters']['--model-id'] = f'qualification-{run_id}-proposal64k'
        profile['parameters']['--lm-head-draft'] = None
        profiles['proposal64k'] = profile
    return profiles


def check_oracle(fixture, content):
    """Fail closed. Interpret one tiny AST shape; never compile/eval/exec output."""
    import ast
    try:
        oracle = fixture['oracle']
        if oracle['kind'] == 'exact_text':
            return content.encode('utf-8') == oracle['expected'].encode('utf-8')
        if oracle['kind'] in ('json', 'dependent_tool'):
            def pairs(items):
                result = {}
                for key, value in items:
                    if key in result:
                        raise ValueError('Duplicate JSON key')
                    result[key] = value
                return result
            actual = json.loads(content, object_pairs_hook=pairs)
            return json.dumps(actual, sort_keys=True, allow_nan=False) == json.dumps(oracle['expected'], sort_keys=True)
        if oracle['kind'] != 'python_function' or len(content) > 4096:
            return False
        tree = ast.parse(content)
        if len(list(ast.walk(tree))) > 64 or len(tree.body) != 1:
            return False
        fn = tree.body[0]
        if (not isinstance(fn, ast.FunctionDef) or fn.name != 'select_values'
                or fn.decorator_list or fn.returns or fn.type_comment
                or len(fn.args.args) != 1 or fn.args.args[0].arg != 'values'
                or fn.args.args[0].annotation or fn.args.posonlyargs or fn.args.kwonlyargs
                or fn.args.defaults or fn.args.kw_defaults or fn.args.vararg or fn.args.kwarg
                or len(fn.body) != 1 or not isinstance(fn.body[0], ast.Return)):
            return False
        comp = fn.body[0].value
        if not isinstance(comp, ast.ListComp) or len(comp.generators) != 1:
            return False
        gen = comp.generators[0]
        if (gen.is_async or not isinstance(gen.target, ast.Name) or gen.target.id == 'values'
                or not isinstance(gen.iter, ast.Name) or gen.iter.id != 'values'
                or not isinstance(comp.elt, ast.Name) or comp.elt.id != gen.target.id
                or len(gen.ifs) != 1):
            return False
        cond = gen.ifs[0]
        if (not isinstance(cond, ast.Compare) or len(cond.ops) != 1
                or not isinstance(cond.ops[0], ast.Eq) or len(cond.comparators) != 1
                or not isinstance(cond.comparators[0], ast.Constant)
                or type(cond.comparators[0].value) is not int or cond.comparators[0].value != 0
                or not isinstance(cond.left, ast.BinOp) or not isinstance(cond.left.op, ast.Mod)
                or not isinstance(cond.left.left, ast.Name) or cond.left.left.id != gen.target.id
                or not isinstance(cond.left.right, ast.Constant)
                or type(cond.left.right.value) is not int or not 1 <= cond.left.right.value <= 10000):
            return False
        divisor = cond.left.right.value
        return all([x for x in case['args'][0] if x % divisor == 0] == case['expected']
                   for case in oracle['cases'])
    except (ValueError, SyntaxError, TypeError, KeyError, UnicodeError, RecursionError):
        return False


def execute_fixture(fixture, model, label, folder, nonce):
    """Real shared stream parser, including genuine dependent-result consumption."""
    import uuid
    start = time.monotonic()
    messages = [{'role': 'system', 'content': 'Synthetic qualification pair ' + nonce},
                {'role': 'user', 'content': fixture['prompt']}]
    gates = {'transport': False, 'terminal': False, 'resource': False}
    dependent = fixture['class'] == 'dependent_tool'
    tail = fixture['class'] == 'output_tail' and fixture['max_tokens'] == 8192
    if dependent:
        gates['dependent_tool'] = False
    results = []
    row = {'passed': False, 'status': 'error', 'gates': gates}
    try:
        def call(extra):
            remaining = fixture['timeout_s'] - (time.monotonic() - start)
            if remaining <= 0:
                raise TimeoutError('Fixture deadline')
            result = verification.stream(messages, fixture['max_tokens'],
                folder / (uuid.uuid4().hex + '.sse'), model=model,
                headers={'X-Local-Qualification': label}, extra=extra, timeout=remaining,
                allow_length=tail)
            results.append(result)
            return result
        first = call({'tools': [fixture['tool']]} if dependent else {'ignore_eos': True} if tail else None)
        final = first
        if dependent:
            calls = first['tool_calls']
            expected = fixture['oracle']['expected_call']
            valid = (first['finish_reason'] == 'tool_calls' and len(calls) == 1
                     and bool(calls[0]['id']) and calls[0]['function']['name'] == expected['name']
                     and json.loads(calls[0]['function']['arguments']) == expected['arguments'])
            if not valid:
                gates.update(transport=True, terminal=True)
                row['status'] = 'failed'
                return row
            messages += [{'role': 'assistant', 'content': first['content'],
                          'reasoning_content': first['reasoning_content'], 'tool_calls': calls},
                         {'role': 'tool', 'tool_call_id': calls[0]['id'],
                          'content': json.dumps(fixture['tool_result'])}]
            final = call({'tools': [fixture['tool']]})
            gates['dependent_tool'] = final['finish_reason'] == 'stop' and not final['tool_calls']
        gates.update(transport=True, terminal=final['finish_reason'] == ('length' if tail else 'stop') and not final['tool_calls'])
        row['passed'] = (final['usage'].get('completion_tokens') == 8192 if tail else
                         check_oracle(fixture, final['content'])) and gates['terminal']
        if tail:
            row['output_tail_only'] = True
        row['status'] = 'ok' if row['passed'] else 'failed'
    except Exception as error:
        row['status'] = 'timeout' if isinstance(error, (TimeoutError,)) else 'error'
        row['error_type'] = type(error).__name__  # never exception text or generated content
        code = getattr(error, 'code', None)
        if type(code) is int and 100 <= code <= 599:
            row['http_status'] = code
    finally:
        row['wall_s'] = max(time.monotonic() - start, 0.000001)
        row['streams'] = [{key: result.get(key) for key in
                           ('usage', 'timings', 'ttft_s', 'first_useful_s', 'wall_s', 'finish_reason')}
                          for result in results]
    return row


def resource_receipt(samples, start, end, before, after, profile):
    import hashlib
    validate_profile(profile)
    digest = hashlib.sha256(json.dumps(profile, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    for state in (before, after):
        if (type(state.get('pid')) is not int or state['pid'] <= 0
                or state.get('model') != profile['parameters']['--model-id']
                or state.get('profile_sha256') != digest or state.get('state') != 'ready'
                or state.get('idle_seconds') != 300
                or state.get('active_requests') != 0 or state.get('queued_requests') != 0):
            raise ValueError('Missing matching idle, exclusive runtime snapshot')
    if before['pid'] != after['pid']:
        raise ValueError('PID changed during measured work')
    summary = verification.evaluate_memory(samples, start, end,
        {'host_ram_limit_gib': 16, 'min_free_vram_mib': 512})
    if summary['pid'] != before['pid']:
        raise ValueError('Memory log belongs to another runtime')
    return summary


def startup_receipt(samples,start,end):
    from datetime import datetime
    rows=sorted((datetime.fromisoformat(s['utc']),s) for s in samples)
    before=[i for i,(t,_) in enumerate(rows) if t<=start]
    after=[i for i,(t,_) in enumerate(rows) if t>=end]
    if not before or not after:raise ValueError('Missing startup bracket')
    window=rows[before[-1]:after[0]+1]
    if any((b[0]-a[0]).total_seconds()>10 for a,b in zip(window,window[1:])):
        raise ValueError('Startup memory coverage gap')
    for _,sample in window:
        free=sample.get('free_vram_mib')
        if type(free) not in (int,float) or not math.isfinite(free) or free<512:
            raise ValueError('Startup free VRAM floor unknown or violated')
        if len(sample['processes'])>1:raise ValueError('Overlapping engines during startup')
        for p in sample['processes']:
            metrics=[p.get(k) for k in ('working_set_bytes','peak_working_set_bytes','gpu_shared_bytes')]
            if any(type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in metrics):
                raise ValueError('Startup physical memory unavailable')
            if max(metrics[:2])+metrics[2]>16*2**30:raise ValueError('Startup host envelope exceeded')
    return {'sample_count':len(window),'min_free_vram_mib':min(s['free_vram_mib'] for _,s in window)}


def idle_snapshot(owner,*,pid=None,timeout=5):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        state=owner.status()
        if pid is not None and state.get('pid')!=pid:raise ValueError('Owned PID changed before lease release')
        if not state.get('active_requests') and not state.get('queued_requests'):return state
        time.sleep(.01)
    raise ValueError('Response lease did not quiesce')


class QualificationStopped(RuntimeError):
    pass


def comparison_control(name):
    # Only the context-window experiment changes context. Isolate every other
    # knob, especially the indexed head, against the otherwise identical 64K arm.
    return 'baseline128k' if name == 'speed64k' else 'speed64k'


def run_plan(profiles, trial, freeze, budget=None):
    """One tuning pair/fixture, prune on failure; then freeze, never retune heldout."""
    from statistics import median
    import uuid
    manifest = performance.make_manifest()
    records, tuning = [], {}
    selected, stopped = None, None
    def attempt(fixture, name, arm, repeat, phase, nonce):
        row = trial(fixture, name, arm, repeat, phase, nonce)
        records.append(row)
        if arm == 'baseline' and not measured(row):
            raise QualificationStopped('baseline_failure_requires_diagnosis')
        return row
    def good(row):
        return (row['passed'] is True and row['status'] == 'ok'
                and row['wall_s'] <= row['timeout_s'] and all(row['gates'].values()))
    def measured(row):
        return (row['status'] in ('ok','failed') and row['wall_s']<=row['timeout_s']
                and all(row['gates'].values()))
    def charged(row):
        return row['wall_s'] if good(row) else row['timeout_s']
    try:
        if budget is not None:
            budget.begin_phase('tuning')
        for name in profiles:
            if name == 'baseline128k':
                continue
            control = comparison_control(name)
            rows = []
            for fixture in (f for f in manifest['fixtures'] if f['partition'] == 'tuning'):
                nonce = uuid.uuid4().hex
                try:
                    pair = [attempt(fixture, model, arm, 1, 'tuning', nonce) for model, arm in
                            ((control, 'baseline'), (name, 'candidate'))]
                except PhaseExhausted:
                    break
                rows.extend(pair)
                if (not all(measured(r) for r in pair)
                        or int(pair[1]['passed'])<int(pair[0]['passed'])):
                    break
            ratios = []
            if len(rows) == 20 and all(measured(r) for r in rows):
                for task_class in performance.TASK_CLASSES:
                    times = {arm: [charged(r) for r in rows if r['class'] == task_class and r['arm'] == arm]
                             for arm in ('baseline', 'candidate')}
                    ratios.append(median(times['candidate']) / median(times['baseline']))
            tuning[name] = {'control': control, 'attempts': len(rows), 'class_ratios': ratios,
                            'survives': len(ratios) == 5 and median(ratios) <= .90 and max(ratios) <= 1.05}
        survivors = [name for name in tuning if tuning[name]['survives']]
        if budget is not None:
            budget.begin_phase('confirmation')
        if survivors:
            selected = min(survivors, key=lambda name: median(tuning[name]['class_ratios']))
            freeze(selected)
            for fixture in (f for f in manifest['fixtures'] if f['partition'] == 'heldout'):
                for repeat in (1, 2, 3):
                    nonce = uuid.uuid4().hex
                    arms = [(comparison_control(selected), 'baseline'), (selected, 'candidate')]
                    if repeat % 2 == 0:
                        arms.reverse()
                    for name, arm in arms:
                        attempt(fixture, name, arm, repeat, 'heldout', nonce)
    except BudgetExhausted:
        stopped = 'cumulative_budget_exhausted'
    except QualificationStopped as error:
        stopped = str(error)
    heldout = [r for r in records if r.get('phase') == 'heldout']
    return {'selected': selected, 'control': comparison_control(selected) if selected else None,
            'tuning': tuning, 'records': records,
            'speed': performance.score_promotion(heldout), 'stopped': stopped,
            'long_context': {'decision': 'provisional', 'reason': 'full_output_tail_not_qualified'},
            'published': False}


def refuse_ports(config):
    import socket
    if (config.get('host', '127.0.0.1') != '127.0.0.1'
            or config.get('port') != 18081 or config.get('backend_port') != 18082):
        raise ValueError('Qualification must use the existing 127.0.0.1:18081/18082 boundary')
    for port in (18081, 18082):
        with socket.socket() as probe:
            probe.settimeout(.2)
            if probe.connect_ex(('127.0.0.1', port)) == 0:
                raise ValueError('Port occupied; explicit identity-checked handover required')
        with socket.socket() as probe:
            try:
                probe.bind(('127.0.0.1', port))
            except OSError as error:
                raise ValueError('Port occupied; explicit identity-checked handover required') from error


from contextlib import contextmanager


@contextmanager
def qualification_session(config, baseline, deployment, state, label, budget):
    import threading
    refuse_ports(config)
    budget.require(10)
    owner = Controller(config, baseline, deployment, state)
    server = thread = watchdog = None
    try:
        server = create_server(config, baseline, owner)
        server.qualification_run = label  # public isolation label, NOT authentication
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        # Reserve cleanup time; never extend or restart the cumulative clock.
        watchdog = threading.Timer(max(.001, budget.seconds - budget.elapsed - 8), owner.close)
        watchdog.daemon = True
        watchdog.start()
        yield owner
    finally:
        if watchdog is not None:
            watchdog.cancel()
        server_clean = False
        try:
            if server is not None:
                if thread is not None:
                    server.shutdown()
                server.server_close()
            server_clean = True
        finally:
            owner.close()
            if thread is not None:
                thread.join(timeout=5)
                if thread.is_alive():
                    raise RuntimeError('Qualification listener did not stop')
            if server_clean:
                budget.checkpoint('closed')


def wait_samples(log, pid, since, *, end=None, timeout=15):
    """Wait for the external native monitor, never invent or interpolate samples."""
    from datetime import datetime, timezone
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        rows = []
        lines = Path(log).read_text(encoding='utf-8-sig').splitlines()
        for index, line in enumerate(lines):
            try:
                sample = json.loads(line)
                stamp = datetime.fromisoformat(sample['utc'])
                rows.append(sample)
            except json.JSONDecodeError:
                if index != len(lines) - 1:
                    raise
        if rows:
            last = rows[-1]
            stamp = datetime.fromisoformat(last['utc'])
            now = datetime.now(timezone.utc)
            if (0 <= (now - stamp).total_seconds() <= 3
                    and len(last['processes']) == 1 and last['processes'][0]['pid'] == pid
                    and (end is None or stamp >= end)):
                return rows
        time.sleep(.25)
    raise ValueError('Fresh PID-bracketed native memory samples unavailable')


class Trials:
    def __init__(self, owner, profiles, label, memory_log, folder, budget, startup_timeout):
        self.owner, self.profiles, self.label = owner, profiles, label
        self.memory_log, self.folder, self.budget = memory_log, folder, budget
        self.startup_timeout = startup_timeout

    def __call__(self, fixture, name, arm, repeat, phase, nonce):
        from datetime import datetime, timezone
        import threading
        import uuid
        import hashlib
        # Includes model switch/load, startup sample wait, warmup, task and end wait.
        reservation = self.startup_timeout + 15 + 30 + fixture['timeout_s'] + 15 + 10
        if 'long_target' in fixture:
            reservation += 90  # shared generator/count plus exact rendered recount
        self.budget.require(reservation)
        started = time.monotonic()
        since = datetime.now(timezone.utc)
        profile = self.profiles[name]
        model = profile['parameters']['--model-id']
        headers = {'X-Local-Qualification': self.label}
        row = {'passed': False, 'status': 'error', 'gates': {
            'transport': False, 'terminal': False, 'resource': False}}
        row['started_utc']=since.isoformat()
        if fixture['class'] == 'dependent_tool':
            row['gates']['dependent_tool'] = False
        self.budget.checkpoint('trial_started', fixture=fixture['id'], candidate=name, phase=phase)
        timer = None
        trial_timer=threading.Timer(reservation-5,self.owner.invalidate)
        trial_timer.daemon=True;trial_timer.start()
        try:
            load_start = time.monotonic()
            verification.count([{'role': 'user', 'content': 'Synthetic load probe ' + nonce}],
                               model=model, headers=headers)
            row['load_s'] = time.monotonic() - load_start
            before = idle_snapshot(self.owner)
            wait_samples(self.memory_log, before['pid'], since)
            measured_start = datetime.now(timezone.utc)
            row['measured_start_utc']=measured_start.isoformat()
            # Bracket warmup too. Timers cancel through the SAME owner, not a launcher.
            timer = threading.Timer(30, self.owner.invalidate)
            timer.daemon = True; timer.start()
            warm = verification.stream([
                {'role': 'system', 'content': 'Synthetic warmup prefix ' + nonce},
                {'role': 'user', 'content': 'Reply with exactly READY and nothing else.'}],
                128, self.folder/(uuid.uuid4().hex + '.sse'), model=model, headers=headers, timeout=30)
            timer.cancel(); timer.join(); timer = None
            row['warm_task_s'] = warm['wall_s']
            if warm['content'] != 'READY':
                row['error_code'] = 'warmup_oracle_failed'
                raise ValueError('Warm task oracle failed')
            if 'long_target' in fixture:
                timer = threading.Timer(60, self.owner.invalidate)
                timer.daemon = True; timer.start()
                messages, measured, expected = qualified_long_prompt(fixture['long_target'], model, self.label,
                                                                      seed=37 + repeat)
                timer.cancel(); timer.join(); timer = None
                fixture = copy.deepcopy(fixture)
                if fixture['class'] == 'long_retrieval':
                    fixture['prompt'] = messages[0]['content']
                    fixture['oracle']['expected'] = expected
                else:
                    fixture['prompt'] = messages[0]['content'].rsplit('\nReturn ONLY', 1)[0] + '\n' + fixture['prompt']
                rendered = [{'role': 'system', 'content': 'Synthetic qualification pair ' + nonce},
                            {'role': 'user', 'content': fixture['prompt']}]
                measured = verification.count(rendered, model=model, headers=headers,
                    tools=[fixture['tool']] if fixture['class'] == 'dependent_tool' else None, timeout=30)
                row['rendered_input_tokens'] = measured
                if not fixture['long_target'] - 128 <= measured <= fixture['context'] - 8192:
                    raise ValueError('Rendered long input is not near the reserved boundary')
            timer = threading.Timer(fixture['timeout_s'], self.owner.invalidate)
            timer.daemon = True; timer.start()
            task = execute_fixture(fixture, model, self.label, self.folder, nonce)
            row.update(task)
            if 'long_target' in fixture:
                counts = [s['usage'].get('prompt_tokens') for s in task['streams']]
                actual = counts[0] if counts else None
                row['actual_input_tokens'] = actual
                if (not counts or any(type(n) is not int or n > fixture['context'] - 8192 for n in counts)
                        or type(actual) is not int or abs(actual-row['rendered_input_tokens']) > 128):
                    row.update(passed=False, status='failed')
            timer.cancel(); timer.join(); timer = None
            measured_end = datetime.now(timezone.utc)
            row['measured_end_utc']=measured_end.isoformat()
            after = idle_snapshot(self.owner,pid=before['pid'])
            samples = wait_samples(self.memory_log, before['pid'], since, end=measured_end)
            row['startup_resource']=startup_receipt(samples,since,measured_start)
            row['resource'] = resource_receipt(samples, measured_start, measured_end, before, after, profile)
            row['gates']['resource'] = True
        except Exception as error:
            row['error_type'] = type(error).__name__
            code = getattr(error, 'code', None)
            if type(code) is int and 100 <= code <= 599:
                row['http_status'] = code
            row['passed'] = False
            row['status'] = 'timeout' if isinstance(error, TimeoutError) else 'error'
        finally:
            trial_timer.cancel();trial_timer.join()
            if timer is not None:
                timer.cancel(); timer.join()
            row.setdefault('wall_s', max(time.monotonic() - started, .000001))
            row.update(fixture=fixture['id'], **{'class': fixture['class']}, arm=arm, repeat=repeat,
                       phase=phase, candidate=name, timeout_s=fixture['timeout_s'], retries=0,
                       pair_sha256=hashlib.sha256(nonce.encode()).hexdigest(),
                       gpu_trial_wall_s=time.monotonic()-started)
            with (self.folder/'records.jsonl').open('a', encoding='utf-8') as output:
                output.write(json.dumps(row, allow_nan=False) + '\n'); output.flush(); os.fsync(output.fileno())
            self.budget.checkpoint('trial_finished', fixture=fixture['id'], candidate=name,
                                   trial_elapsed_s=row['gpu_trial_wall_s'])
        return row


def file_hash(path):
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def verified_proposal(proposal, baseline):
    proposal = Path(proposal).resolve()
    receipt = json.loads(Path(str(proposal)+'.receipt.json').read_text(encoding='utf-8-sig'))
    if (receipt.get('status') != 'verified-exact-rows' or receipt.get('proposal_rows') != 65536
            or receipt.get('candidate_file_sha256') != file_hash(proposal)
            or receipt.get('baseline_file_sha256') != file_hash(baseline)
            or receipt.get('baseline_file_bytes') != Path(baseline).stat().st_size
            or not receipt.get('baseline_semantics_sha256')
            or receipt.get('baseline_semantics_sha256') != receipt.get('candidate_preserved_semantics_sha256')):
        raise ValueError('Proposal asset lacks a matching exact-row verification receipt')
    return proposal


def prepare_inputs(config_path, baseline_path, proposal, label):
    config, _, _, _ = load_config(config_path)  # DO NOT use duplicate-alias --profile override
    baseline = json.loads(Path(baseline_path).read_text(encoding='utf-8-sig'))
    identifier = baseline['parameters']['--model-id']
    entry = config['_models'].get(identifier)
    if entry is None or entry['profile'] != baseline:
        raise ValueError('Exact baseline must match an existing catalog entry')
    if config.get('idle_seconds') != 300:
        raise ValueError('Preserve 300-second idle unload')
    deployment = Path(entry['deployment_root']).resolve()
    candidate = verified_proposal(proposal, deployment/baseline['modelPath']) if proposal else None
    if candidate is not None and not candidate.is_relative_to(deployment/'model'):
        raise ValueError('Proposal asset must stay in the existing deployment model directory')
    profiles = candidate_profiles(baseline, label, candidate)
    config = copy.deepcopy(config)
    config['_models'] = {p['parameters']['--model-id']: {'profile': p, 'deployment_root': str(deployment)}
                         for p in profiles.values()}
    # CPU-only identity hashing happens before the cumulative GPU clock starts.
    identity = {'engine_sha256': file_hash(deployment/baseline['enginePath']),
                'baseline_model_sha256': file_hash(deployment/baseline['modelPath']),
                'template_sha256': file_hash(deployment/baseline['parameters']['--chat-template']),
                'device_profile_sha256': file_hash(deployment/baseline['parameters']['--device-profile-path']),
                'proposal_model_sha256': file_hash(candidate) if candidate else None,
                'kv_dtype': baseline['parameters']['--kv-dtype'],
                'memory_policy': baseline['parameters']['--cuda-memory-policy']}
    return config, profiles, deployment, identity


def qualified_long_prompt(target, model, label, *, seed=37):
    """Use the shared renderer/count path, with explicit model/header routing."""
    return verification.long_prompt(target, model=model,
        headers={'X-Local-Qualification': label}, seed=seed)


def run_long_phase(trial, profiles, budget):
    """Separate current-128K context contract; no automatic 160K experiment."""
    import uuid
    context = int(profiles['baseline128k']['parameters']['--max-context'])
    result = {'decision': 'provisional', 'context': context, 'records': [],
              'full_output_tail_qualified': False, 'dependent_long_task_qualified': False,
              'reason': 'incomplete_long_acceptance'}
    fixtures = [{'id': f'long.retrieval.{i}', 'class': 'long_retrieval', 'prompt': '',
                 'oracle': {'kind': 'json', 'expected': {}}, 'timeout_s': 360, 'max_tokens': 8192,
                 'long_target': context - 8192 - 128, 'context': context} for i in (1, 2, 3)]
    dependent = copy.deepcopy(next(f for f in performance.make_manifest()['fixtures']
                                  if f['partition'] == 'heldout' and f['class'] == 'dependent_tool'))
    dependent.update(id='long.dependent', long_target=context-8192-512, context=context)
    dependent['timeout_s']=360
    tail = {'id': 'long.tail', 'class': 'output_tail', 'prompt':
            'Continue producing synthetic observation records until the output allowance is exhausted.',
            'oracle': {'kind': 'output_tail'}, 'timeout_s': 360, 'max_tokens': 8192,
            'long_target': context-8192-128, 'context': context}
    fixtures += [dependent, tail]
    try:
        for repeat, fixture in enumerate(fixtures, 1):
            budget.require(380)
            row = trial(fixture, 'baseline128k', 'baseline', repeat, 'long_context', uuid.uuid4().hex)
            result['records'].append(row)
            if not row['passed'] or row['status'] != 'ok' or not all(row['gates'].values()):
                result['reason'] = 'long_oracle_transport_or_resource_failure'
                break
            if fixture['class'] == 'dependent_tool':
                result['dependent_long_task_qualified'] = True
            if fixture['class'] == 'output_tail':
                result['full_output_tail_qualified'] = True
        if len(result['records']) == 5 and result['full_output_tail_qualified'] and result['dependent_long_task_qualified']:
            result.update(decision='qualified', reason=None)
    except BudgetExhausted:
        result['reason'] = 'insufficient_budget_for_full_long_acceptance'
    return result


def write_receipt(path, data):
    with Path(path).open('x', encoding='utf-8') as output:
        json.dump(data, output, sort_keys=True, indent=2, allow_nan=False)
        output.flush(); os.fsync(output.fileno())


def run_qualification(args):
    import uuid
    import hashlib
    if sys.platform != 'win32':
        raise ValueError('Live qualification requires the approved native Windows environment')
    folder = args.state_dir.resolve()
    # Exclusive state directory is deliberate: no silent resume or erased ledger.
    folder.mkdir(parents=True, exist_ok=False)
    if not args.memory_log.is_file():
        raise ValueError('Start the existing native memory monitor before qualification')
    label = 'performance-' + uuid.uuid4().hex
    config, profiles, deployment, identity = prepare_inputs(
        args.config, args.baseline_profile, args.proposal_model, label)
    proposal_first = getattr(args, 'proposal_first', False)
    if proposal_first:
        if 'proposal64k' not in profiles:
            raise ValueError('Proposal-first order requires a verified proposal asset')
        order = ['baseline128k', 'proposal64k'] + [
            name for name in profiles if name not in ('baseline128k', 'proposal64k')]
        profiles = {name: profiles[name] for name in order}
    # Deployment-scoped campaign survives output-directory changes.
    budget = Budget(deployment/'performance-gpu-budget.jsonl', args.budget_seconds,
                    resume=getattr(args,'resume_budget',False))
    write_receipt(folder/'budget.jsonl',{'campaign_ledger':str(budget.path),'spent_on_entry_s':budget.offset})
    summary = {'speed': {'decision': 'inconclusive'}, 'published': False}
    try:
        with qualification_session(config, profiles['baseline128k'], deployment, folder, label, budget) as owner:
            # Controller canonicalizes deployment-file flags during validation.
            profiles = {name: copy.deepcopy(owner.models[p['parameters']['--model-id']]['profile'])
                        for name, p in profiles.items()}
            hashes = {name: hashlib.sha256(json.dumps(p, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
                      for name, p in profiles.items()}
            write_receipt(folder/'manifest.json', {
                **performance.make_manifest(), 'run_id': label, 'candidate_order': list(profiles),
                'comparison_controls': {name: comparison_control(name) for name in profiles if name != 'baseline128k'},
                'priority_amendment': 'owner-approved proposal-first tuning order' if proposal_first else None,
                'profile_sha256': hashes, 'identity': identity,
                'tuning_pairs_per_fixture': 1, 'warmup_timeout_s': 30,
                'cache_contract': 'fresh paired nonce; no cross-request draft archives enabled',
                'speculation_counter_contract': 'Combined draft counters; no neural/copy/head attribution'})
            trial = Trials(owner, profiles, label, args.memory_log, folder, budget,
                           config['startup_timeout_seconds'])
            summary = run_plan(profiles, trial, lambda name: write_receipt(folder/'frozen.json',
                {'candidate': name, 'profile_sha256': hashes[name],
                 'control': comparison_control(name), 'control_profile_sha256': hashes[comparison_control(name)],
                 'run_id': label}),budget=budget)
            if ((summary.get('records') or getattr(args, 'resume_budget', False))
                    and summary.get('stopped') is None
                    and all(r['gates'].get('resource') is True for r in summary['records'])):
                summary['long_context'] = run_long_phase(trial, profiles, budget)
            summary.update(run_id=label, identity=identity, profile_sha256=hashes)
        # Only a successfully exited session may release the campaign claim.
        if not budget.closed:
            budget.checkpoint('closed')
    except BaseException as error:
        summary['error_type'] = type(error).__name__
        if not budget.closed:
            budget.checkpoint('interrupted', error_type=type(error).__name__)
        raise
    finally:
        summary['cleanup_verified'] = budget.closed
        summary['elapsed_gpu_wall_s'] = budget.elapsed
        write_receipt(folder/'summary.json', summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--resume-budget',action='store_true',help='Explicitly reuse a closed campaign; never resets total/phase spend')
    parser.add_argument('--proposal-first', action='store_true', help='Explicit tuning-order amendment; preserves profiles, gates and cumulative budget')
    for flag in ('config', 'baseline-profile', 'proposal-model', 'memory-log', 'state-dir'):
        parser.add_argument('--' + flag, type=Path)
    parser.add_argument('--budget-seconds', type=float, default=4500)
    args = parser.parse_args(argv)
    if not args.run:
        print('Inert: --run and explicit paths are required; no engine started.')
        return 0
    if any(getattr(args, key) is None for key in ('config', 'baseline_profile', 'memory_log', 'state_dir')):
        print('Refused: --run requires --config --baseline-profile --memory-log --state-dir', file=sys.stderr)
        return 2
    try:
        result = run_qualification(args)
    except (ValueError, OSError, BudgetExhausted) as error:
        print('Qualification refused: ' + type(error).__name__, file=sys.stderr)
        return 2
    print(json.dumps({'decision': result['speed']['decision'], 'state_dir': str(args.state_dir),
                      'published': False}, sort_keys=True))
    return {'promote': 0, 'reject': 1, 'inconclusive': 2}[result['speed']['decision']]


if __name__ == '__main__':
    raise SystemExit(main())
