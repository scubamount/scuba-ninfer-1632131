"""Live, single-model server verification. No OmO, installation or application control."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import math
import random
import time
import urllib.request
import uuid

ROOT = Path(__file__).resolve().parent.parent
BASE = 'http://127.0.0.1:18081'
MODEL = 'swift-1.5-qwen3.8-27b-xxs'


def post(path, body, timeout=900, *, headers=None):
    request = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                     headers={**(headers or {}),'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def stream(messages, cap, log, *, model=None, headers=None, extra=None, timeout=900,
           allow_length=False):
    body = {'model': MODEL if model is None else model, 'messages': messages, 'max_tokens': cap,
            'stream': True, 'stream_options': {'include_usage': True},
            'timings_per_token': True, 'reasoning_effort': 'low',
            'temperature': 1, 'top_p': 0.95, 'top_k': 20, 'seed': 42}
    if extra:
        if set(extra) & {'model','messages','max_tokens','stream','stream_options','timings_per_token'}:
            raise ValueError('Extra fields cannot override measured request shape')
        body.update(extra)
    request = urllib.request.Request(BASE + '/v1/chat/completions',
                                     data=json.dumps(body).encode(),
                                     headers={**(headers or {}),'Content-Type': 'application/json'})
    start = time.perf_counter()
    first = None
    first_useful = None
    content = []
    reasoning = []
    calls = {}
    usage = timing = finish = None
    done = False
    with log.open('x', encoding='utf-8') as output:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            for line in response:
                text = line.decode('utf-8').strip()
                output.write(text + '\n')
                output.flush()
                if not text.startswith('data:'):
                    continue
                data = text[5:].strip()
                if data == '[DONE]':
                    done = True
                    break
                chunk = json.loads(data)
                if chunk.get('error'):
                    raise RuntimeError(str(chunk['error']))
                usage = chunk.get('usage') or usage
                timing = chunk.get('timings') or timing
                for choice in chunk.get('choices', []):
                    delta = choice.get('delta', {})
                    if first is None and any(delta.get(k) for k in ('content','reasoning_content','reasoning','tool_calls')):
                        first = time.perf_counter() - start
                    if first_useful is None and (delta.get('content') or delta.get('tool_calls')):
                        first_useful = time.perf_counter() - start
                    content.append(delta.get('content') or '')
                    reasoning.append(delta.get('reasoning_content') or delta.get('reasoning') or '')
                    for part in delta.get('tool_calls') or []:
                        index = part.get('index')
                        if type(index) is not int or index < 0:
                            raise RuntimeError('Invalid streamed tool-call index')
                        call = calls.setdefault(index, {'id':'','type':'function','function':{'name':'','arguments':''}})
                        call['id'] += part.get('id') or ''
                        for key in ('name','arguments'):
                            call['function'][key] += part.get('function', {}).get(key) or ''
                    finish = choice.get('finish_reason') or finish
    allowed = ('stop','tool_calls','length') if allow_length else ('stop','tool_calls')
    if not done or not usage or not timing or finish not in allowed:
        raise RuntimeError('Incomplete completion: require DONE, usage, timing and normal/tool stop')
    return {'content': ''.join(content), 'usage': usage, 'timings': timing,
            'reasoning_content': ''.join(reasoning), 'tool_calls':[calls[i] for i in sorted(calls)],
            'ttft_s': first, 'first_useful_s': first_useful,
            'wall_s': time.perf_counter() - start, 'finish_reason': finish}


def count(messages, *, model=None, headers=None, tools=None, timeout=900):
    body = {'model': MODEL if model is None else model, 'input': messages,
            'reasoning': {'effort': 'low'}}
    if tools is not None:
        # Input counting is Responses, while stream() uses Chat Completions.
        # Preserve each function/schema exactly, translating only its envelope.
        if any(t.get('type') != 'function' or not isinstance(t.get('function'), dict) for t in tools):
            raise ValueError('Counting requires Chat Completions function definitions')
        body['tools'] = [{'type': 'function', **t['function']} for t in tools]
    result = post('/v1/responses/input_tokens', body, headers=headers, timeout=timeout)
    return int(result['input_tokens'])


def long_prompt(target, *, model=None, headers=None, seed=37):
    rng = random.Random(seed)
    records = [f'Observation {i:05d}: rack={rng.randrange(100000):05d}; build={rng.getrandbits(48):012x}; mode={rng.randrange(999)}.\n'
               for i in range(18000)]
    keys = {'west': 'MAPLE-7319', 'center': 'TOPAZ-2846', 'east': 'DELTA-9052'}
    tag = uuid.uuid4().hex
    def make(n):
        chosen = records[:n]
        for fraction, (name, value) in zip((0.1,0.5,0.9), keys.items()):
            chosen[int(n*fraction)] = f'CANONICAL RETRIEVAL KEY {name} = {value}.\n'
        prompt = f'Unique uncached request {tag}\n' + ''.join(chosen)
        prompt += '\nReturn ONLY the JSON object with the three canonical retrieval keys, named west, center and east. No fences.'
        return [{'role':'user','content':prompt}]
    lo, hi, best, measured = 10, len(records), None, 0
    while lo <= hi:
        middle = (lo+hi)//2
        candidate = make(middle)
        n = count(candidate,model=model,headers=headers)
        if n <= target:
            best, measured, lo = candidate, n, middle+1
        else:
            hi = middle-1
    if best is None or not target-128 <= measured <= target:
        raise RuntimeError('Could not form the requested actual input length')
    return best, measured, keys


def evaluate_memory(samples, start, end, limits):
    rows = sorted((datetime.fromisoformat(s['utc']), s) for s in samples)
    before = [i for i, (t, _) in enumerate(rows) if t <= start]
    after = [i for i, (t, _) in enumerate(rows) if t >= end]
    if not before or not after:
        raise RuntimeError('Missing memory coverage across the long-context request')
    window = rows[before[-1]:after[0]+1]
    times = [start] + [t for t, _ in window] + [end]
    if max(abs((b-a).total_seconds()) for a, b in zip(times, times[1:])) > 10:
        raise RuntimeError('Memory coverage has a gap exceeding 10 seconds')
    pids = {p['pid'] for _, s in window for p in s['processes']}
    if len(pids) != 1 or any(len(s['processes']) != 1 for _, s in window):
        raise RuntimeError('Memory coverage must identify one continuous deployment process')
    pid = pids.pop()
    evidence = [(t, s, p) for t, s in rows[:after[0]+1]
                for p in s['processes'] if p['pid'] == pid]
    fields = ('working_set_bytes', 'peak_working_set_bytes', 'private_bytes', 'peak_pagefile_bytes')
    peaks = {}
    for field in fields:
        values = [p.get(field) for _, _, p in evidence]
        if any(not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in values):
            raise RuntimeError('Missing or invalid process memory metric: ' + field)
        peaks[field] = max(values)
    shared = [s['processes'][0].get('gpu_shared_bytes') for _, s in window]
    free = [s.get('free_vram_mib') for _, s, _ in evidence]
    if any(not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in shared + free):
        raise RuntimeError('Missing or invalid GPU memory metric')
    # Owner selected physical RAM, not virtual commit. Include sampled GPU-shared
    # RAM conservatively; overlapping resident pages may be counted twice.
    shared_peak = max([max(shared)] + [p['gpu_shared_bytes'] for _, _, p in evidence
                       if isinstance(p.get('gpu_shared_bytes'), (int, float))])
    summary = {'pid': pid, 'sample_count': len(evidence), 'request_sample_count': len(window),
               'covered_from': window[0][0].isoformat(), 'covered_until': window[-1][0].isoformat(),
               'process_peaks_bytes': peaks, 'gpu_shared_peak_bytes': shared_peak,
               'host_envelope_peak_bytes': max(peaks['working_set_bytes'], peaks['peak_working_set_bytes']) + shared_peak,
               'min_free_vram_mib': min(free),
               'limits': limits,
               'host_metric': 'Physical working-set high-water mark plus sampled GPU-shared RAM; conservative upper bound with possible overlap. Commit reported separately, not physical RAM.'}
    if summary['host_envelope_peak_bytes'] > limits['host_ram_limit_gib'] * 2**30:
        raise RuntimeError('Host-memory limit exceeded: ' + json.dumps(summary))
    if min(free) < limits['min_free_vram_mib']:
        raise RuntimeError('Free-VRAM limit exceeded: ' + json.dumps(summary))
    return summary


def memory_receipt(log, start, end, folder, limits):
    deadline = time.monotonic() + 15
    samples = []
    while time.monotonic() < deadline:
        lines = log.read_text(encoding='utf-8-sig').splitlines()
        samples = []
        for i, line in enumerate(lines):
            try:
                samples.append(json.loads(line))
            except json.JSONDecodeError:
                if i != len(lines)-1:
                    raise
        if samples and datetime.fromisoformat(samples[-1]['utc']) >= end:
            break
        time.sleep(0.5)
    (folder/'memory-samples.json').write_text(json.dumps(samples, indent=2), encoding='utf-8')
    summary = evaluate_memory(samples, start, end, limits)
    (folder/'memory-verdict.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


def input_budget(context, reserve):
    if not 0 < reserve < context:
        raise ValueError('Output reserve must be positive and below total context')
    return context - reserve


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--memory-log', type=Path, required=True,
                        help='Current pre-launch Monitor-Server.ps1 JSONL log; missing/stale evidence fails.')
    parser.add_argument('--base', default=BASE)
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--context', type=int, help='Must match the service; otherwise infer from model metadata.')
    parser.add_argument('--output-reserve', type=int, default=8192)
    parser.add_argument('--state-dir', type=Path, default=ROOT/'state'/'verification')
    return parser


def main():
    global BASE, MODEL
    args = make_parser().parse_args()
    BASE, MODEL = args.base.rstrip('/'), args.model
    if not args.memory_log.is_file():
        raise RuntimeError('Start Monitor-Server.ps1 before the server and provide its memory log')
    folder = args.state_dir / time.strftime('%Y%m%d-%H%M%S')
    folder.mkdir(parents=True, exist_ok=False)
    with urllib.request.urlopen(BASE + '/v1/models', timeout=20) as response:
        models = json.load(response)
    if MODEL not in [x['id'] for x in models['data']]:
        raise RuntimeError('Exact local model alias missing')
    advertised = next(x for x in models['data'] if x['id'] == MODEL)['context_window']
    context = args.context or advertised
    if context != advertised:
        raise RuntimeError('Requested context disagrees with service metadata')
    target = input_budget(context, args.output_reserve)
    (folder / 'models.json').write_text(json.dumps(models, indent=2), encoding='utf-8')
    short = stream([{'role':'user','content':'Reply with exactly SWIFT_OK and nothing else.'}], 2048, folder/'short.sse')
    if short['content'].strip() != 'SWIFT_OK':
        raise RuntimeError('Short completion returned unexpected content; raw SSE retained')
    (folder/'short.json').write_text(json.dumps(short,indent=2),encoding='utf-8')
    print('PASS short completion and SSE', json.dumps(short['timings']), flush=True)
    tool = {'type':'function','function':{'name':'get_test_value','description':'Read the local synthetic verification fixture.',
             'parameters':{'type':'object','properties':{'key':{'type':'string','enum':['alpha']}},'required':['key'],'additionalProperties':False}}}
    messages = [{'role':'user','content':'Call get_test_value with key alpha. After receiving the result, reply with only the returned integer.'}]
    response = post('/v1/chat/completions', {'model':MODEL,'messages':messages,'tools':[tool],
                    'reasoning_effort':'low','max_tokens':2048,'temperature':1,'top_p':0.95,'top_k':20})
    (folder/'tool-call.json').write_text(json.dumps(response,indent=2),encoding='utf-8')
    message = response['choices'][0]['message']
    calls = message.get('tool_calls') or []
    if len(calls)!=1 or calls[0]['function']['name']!='get_test_value' or json.loads(calls[0]['function']['arguments'])!={'key':'alpha'}:
        raise RuntimeError('Tool name/arguments incorrect')
    # The test handler genuinely reads this in-memory, non-sensitive fixture.
    fixtures = {'alpha':42}
    value = fixtures[json.loads(calls[0]['function']['arguments'])['key']]
    messages += [message, {'role':'tool','tool_call_id':calls[0]['id'],'content':json.dumps({'value':value})}]
    final = stream(messages,2048,folder/'tool-result.sse')
    if final['content'].strip()!='42':
        raise RuntimeError('Dependent tool-result response incorrect')
    print('PASS dependent tool round trip', flush=True)
    messages, measured, expected = long_prompt(target)
    (folder/'long-input.json').write_text(json.dumps({'messages':messages,'counted':measured}),encoding='utf-8')
    print('LONG CONTEXT rendered input tokens:', measured, 'output allowance:', args.output_reserve, flush=True)
    request_start = datetime.now(timezone.utc)
    result = stream(messages,args.output_reserve,folder/'long.sse')
    request_end = datetime.now(timezone.utc)
    actual = result['usage']['prompt_tokens']
    if actual > target or abs(actual-measured)>128:
        raise RuntimeError('Rendered input count disagrees with actual usage or exceeds reserved budget')
    parsed = json.loads(result['content'])
    result['three_position_recall_pass'] = parsed == expected
    (folder/'long.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    if not result['three_position_recall_pass']:
        raise RuntimeError('Long-context three-position recall failed')
    limits = {'context':context, 'host_ram_limit_gib':16, 'min_free_vram_mib':512}
    result['memory_gate'] = memory_receipt(args.memory_log, request_start, request_end, folder, limits)
    (folder/'long.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('PASS populated context', json.dumps(result), flush=True)
    print('VERIFICATION COMPLETE:', folder, flush=True)


if __name__=='__main__':
    main()
