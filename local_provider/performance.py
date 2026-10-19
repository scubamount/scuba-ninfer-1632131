"""Pure offline performance preregistration and scoring; no I/O or execution."""
from statistics import median,quantiles
import math

TASK_CLASSES = ('novel_code', 'exact_edit', 'structured', 'dependent_tool', 'reasoning')


def make_manifest():
    """Return fresh JSON-serializable fixtures/oracles; freeze before tuning.

    ``python_function`` oracles are caller-side specifications, never executable
    model output here. JSON oracles compare parsed values; exact_text compares
    bytes after UTF-8 encoding without newline normalization. Dependent-tool
    oracles require the expected call, a real injected result, then final JSON.
    """
    fixtures = []
    for partition in ('tuning', 'heldout'):
        for task_class in TASK_CLASSES:
            for variant in (1, 2):
                n = variant + (0 if partition == 'tuning' else 2)
                fixture = {'id': f'{partition}.{task_class}.{variant}',
                           'partition': partition, 'class': task_class,
                           'timeout_s': 120, 'max_tokens': 2048}
                if task_class == 'novel_code':
                    divisor = n + 1
                    fixture['prompt'] = (
                        'Write Python function def select_values(values): returning a new list '
                        f'of the integers divisible by {divisor}, preserving order and duplicates. '
                        'Do not mutate the input. Empty lists and negative integers are valid. '
                        'Use a single list comprehension in a return statement, no helpers. '
                        'Return only the function source, no fences.')
                    fixture['oracle'] = {'kind': 'python_function', 'function': 'select_values',
                        'input_unchanged': True, 'cases': [
                            {'args': [[]], 'expected': []},
                            {'args': [[-divisor, 1, 0, divisor, divisor, divisor + 1]],
                             'expected': [-divisor, 0, divisor, divisor]},
                            {'args': [[divisor * 3, -1, divisor * 2]],
                             'expected': [divisor * 3, divisor * 2]}]}
                elif task_class == 'exact_edit':
                    source = f'name=café\r\ncount={n}\r\nmode=safe\r\n'
                    shown = source if variant == 1 else ''.join(
                        f'{i}: {line}\r\n' for i, line in enumerate(source.splitlines(), 1))
                    fixture['source'] = shown
                    fixture['prompt'] = (
                        f'Change only count={n} to count={n + 7} in this '
                        + ('full file' if variant == 1 else 'numbered tool output')
                        + '. Return the complete file without line numbers or fences, preserving '
                        'Unicode, CRLF endings and the final newline:\n' + shown)
                    fixture['oracle'] = {'kind': 'exact_text',
                                         'expected': source.replace(f'count={n}', f'count={n + 7}')}
                elif task_class == 'structured':
                    fixture['prompt'] = (
                        f'A shipment has {n + 2} blue boxes and {n + 5} amber boxes. '
                        'Return only JSON with keys total and labels; total is the box count '
                        'and labels is the distinct color names in alphabetical order.')
                    fixture['oracle'] = {'kind': 'json',
                        'expected': {'total': 2 * n + 7, 'labels': ['amber', 'blue']}}
                elif task_class == 'dependent_tool':
                    key = f'batch-{n}'
                    fixture['prompt'] = (
                        f'Call read_batch for key {key}. Use the returned units and unit_cost '
                        'to calculate the cost; do not guess either value. After the tool result, '
                        'return only JSON with keys key and cost.')
                    fixture['tool'] = {'type': 'function', 'function': {
                        'name': 'read_batch', 'description': 'Read a synthetic batch.',
                        'parameters': {'type': 'object', 'properties': {
                            'key': {'type': 'string', 'enum': [key]}},
                            'required': ['key'], 'additionalProperties': False}}}
                    fixture['tool_result'] = {'units': n + 3, 'unit_cost': n + 8}
                    fixture['oracle'] = {'kind': 'dependent_tool',
                        'expected_call': {'name': 'read_batch', 'arguments': {'key': key}},
                        'expected': {'key': key, 'cost': (n + 3) * (n + 8)}}
                else:
                    fixture['prompt'] = (
                        f'A job starts at minute {n}. Step A takes {n + 2} minutes. '
                        f'After A, steps B ({n + 4} minutes) and C ({n + 7} minutes) run '
                        f'in parallel. Step D takes {n + 1} minutes and starts only after both '
                        'B and C finish. Return only JSON with finish_minute, the earliest '
                        'minute at which D can finish.')
                    fixture['oracle'] = {'kind': 'json',
                        'expected': {'finish_minute': n + (n + 2) + (n + 7) + (n + 1)}}
                fixtures.append(fixture)
    return {'version': 1, 'pairs_per_fixture': 3, 'retry_limit': 0,
            'sampling': {'temperature': 1, 'top_p': 0.95, 'top_k': 20,
                         'seed': 42, 'reasoning_effort': 'low'},
            'fixtures': fixtures}


def score_promotion(records):
    """Score one frozen candidate against baseline; return a JSON-safe receipt.

    Each input dict has ``fixture`` (heldout ID), ``class``, ``arm`` (baseline
    or candidate), ``repeat`` (1..3), strict-bool ``passed``, positive finite
    ``wall_s`` and manifest-matching ``timeout_s``, and ``status`` (ok, failed,
    timeout, truncated, cancelled, error). ``retries`` defaults to zero and must
    remain zero: this manifest disallows retries, not unreported extra attempts.
    ``passed`` is the caller's task-specific oracle verdict, not a model claim.

    ``gates`` must hold strict booleans for transport, terminal and resource;
    dependent_tool is additionally mandatory for that class. The caller must
    derive these from real protocol/resource receipts. Resource means original
    weights/KV, native environment/apps, <=16 GiB physical envelope, >=512 MiB
    free VRAM, strict dedicated residency and one engine/stream. This offline
    helper neither measures those conditions nor starts an engine.

    Exactly 60 heldout rows (30 pairs) are required. Never mix tuning results
    or multiple candidates here. Failures, bad evidence and over-time successes
    are charged the fixed full timeout; bad evidence also makes the decision
    inconclusive. Summaries retain attempted/passed/failed/expected denominators,
    charged latencies and separate successful-only wall medians. Unidentifiable
    rows remain counted in attempts and unscored_attempts; duplicates remain in
    their fixture summaries but invalidate coverage. No input is modified.

    Decisions are promote, reject, inconclusive; ``reasons`` are stable codes.
    The latter takes precedence for malformed/incomplete evidence, even when
    another known failure already blocks promotion. This is a speed receipt,
    not long-context qualification or permission to publish a profile. The
    caller separately freezes candidate order, records artifact identity/cache
    state, enforces the cumulative live GPU budget and retains raw receipts.
    """
    records = list(records)
    heldout = [f for f in make_manifest()['fixtures'] if f['partition'] == 'heldout']
    by_id = {f['id']: f for f in heldout}
    expected = {(f['id'], arm, repeat) for f in heldout
                for arm in ('baseline', 'candidate') for repeat in (1, 2, 3)}
    seen, valid, incomplete, mandatory = set(), [], set(), set()
    gate_ok, duration_ok = {}, {}

    def positive_finite(value):
        try:
            return type(value) in (int, float) and math.isfinite(value) and value > 0
        except OverflowError:
            return False

    for row in records:
        if not isinstance(row, dict):
            incomplete.add('invalid_identity')
            continue
        fixture_id = row.get('fixture')
        if not isinstance(fixture_id, str) or fixture_id not in by_id:
            incomplete.add('unregistered_fixture')
            continue
        if row.get('class') != by_id[fixture_id]['class']:
            incomplete.add('class_mismatch')
            continue
        if (row.get('arm') not in ('baseline', 'candidate') or
                type(row.get('repeat')) is not int or row['repeat'] not in (1, 2, 3)):
            incomplete.add('invalid_identity')
            continue
        key = (fixture_id, row['arm'], row['repeat'])
        if key in seen:
            incomplete.add('duplicate_record')
        seen.add(key)
        gates = row.get('gates')
        required = ('transport', 'terminal', 'resource') + (
            ('dependent_tool',) if row['class'] == 'dependent_tool' else ())
        if not isinstance(gates, dict):
            gates = {}
        if any(type(gates.get(name)) is not bool for name in required):
            incomplete.add('missing_gate_evidence')
        if any(gates.get(name) is False for name in required):
            mandatory.add(row['arm'] + '_mandatory_failure')
        gate_ok[id(row)] = all(gates.get(name) is True for name in required)
        duration_ok[id(row)] = all(positive_finite(row.get(name)) for name in ('wall_s', 'timeout_s'))
        if not duration_ok[id(row)]:
            incomplete.add('invalid_duration')
        elif row['timeout_s'] != by_id[fixture_id]['timeout_s']:
            incomplete.add('timeout_mismatch')
        if (type(row.get('passed')) is not bool or
                row.get('status') not in ('ok', 'failed', 'timeout', 'truncated', 'cancelled', 'error')):
            incomplete.add('invalid_outcome')
        if type(row.get('retries', 0)) is not int or row.get('retries', 0) != 0:
            incomplete.add('retry_limit_exceeded')
        valid.append(row)
    if seen != expected:
        incomplete.add('missing_records')

    def summarize(rows, expected_attempts):
        successful = [row for row in rows if row.get('passed') is True and
                      row.get('status') == 'ok' and gate_ok[id(row)] and duration_ok[id(row)]
                      and row['timeout_s'] == by_id[row['fixture']]['timeout_s']
                      and type(row.get('retries', 0)) is int and row.get('retries', 0) == 0
                      and row['wall_s'] <= by_id[row['fixture']]['timeout_s']]
        successful_ids = {id(row) for row in successful}
        invalid_durations = sum(not duration_ok[id(row)] for row in rows)
        times = [row['wall_s'] if id(row) in successful_ids else
                 by_id[row['fixture']]['timeout_s'] for row in rows]
        successful_times = [row['wall_s'] for row in successful]
        return {'attempted': len(rows), 'expected_attempts': expected_attempts,
                'passed': len(successful), 'failed': len(rows) - len(successful),
                'invalid_durations': invalid_durations,
                'charged_total_s': sum(times),
                'charged_median_s': median(times) if times else None,
                'charged_iqr_s': (quantiles(times,n=4,method='inclusive')[2]-quantiles(times,n=4,method='inclusive')[0]) if len(times)>=4 else None,
                'successful_wall_median_s': median(successful_times) if successful_times else None}

    fixtures = {}
    for fixture in heldout:
        fixtures[fixture['id']] = {
            arm: summarize([r for r in valid if r['fixture'] == fixture['id'] and r['arm'] == arm], 3)
            for arm in ('baseline', 'candidate')}
    classes = {}
    for task_class in TASK_CLASSES:
        summary: dict = {arm: summarize([r for r in valid if r['class'] == task_class and r['arm'] == arm], 6)
                   for arm in ('baseline', 'candidate')}
        baseline = summary['baseline']['charged_median_s']
        candidate = summary['candidate']['charged_median_s']
        ratio = candidate / baseline if baseline and candidate else None
        if ratio is not None and not positive_finite(ratio):
            incomplete.add('invalid_latency_ratio')
            ratio = None
        summary['ratio'] = ratio
        classes[task_class] = summary
    ratios = [s['ratio'] for s in classes.values() if s['ratio'] is not None]
    class_ratio = median(ratios) if len(ratios) == 5 and not incomplete else None
    variability=[]
    for summary in classes.values():
        arms=[summary[a] for a in ('baseline','candidate')]
        if all(a['charged_iqr_s'] is not None and a['charged_median_s'] for a in arms):
            variability.append(max(a['charged_iqr_s']/a['charged_median_s'] for a in arms))
    observed_variability=median(variability) if len(variability)==5 else None
    success_regression=any(s['candidate']['passed']<s['baseline']['passed'] for s in fixtures.values())
    if (not mandatory and not success_regression and not any(r>1.05 for r in ratios)
            and class_ratio is not None and class_ratio<=0.90
            and observed_variability is not None and 1-class_ratio<=observed_variability):
        incomplete.add('speedup_within_observed_variability')
    reasons = sorted(incomplete | mandatory)
    if success_regression:
        reasons.append('fixture_success_regression')
    if class_ratio is not None and class_ratio > 0.90:
        reasons.append('insufficient_speedup')
    if any(ratio > 1.05 for ratio in ratios):
        reasons.append('class_slowdown')
    pairs = sum((f['id'], 'baseline', repeat) in seen and
                (f['id'], 'candidate', repeat) in seen
                for f in heldout for repeat in (1, 2, 3))
    return {'decision': 'inconclusive' if incomplete else ('reject' if reasons else 'promote'),
            'reasons': reasons, 'attempts': len(records), 'expected_attempts': 60,
            'pairs': pairs, 'expected_pairs': 30, 'unscored_attempts': len(records) - len(valid),
            'fixtures': fixtures, 'classes': classes, 'median_class_ratio': class_ratio,
            'observed_variability_fraction':observed_variability}
