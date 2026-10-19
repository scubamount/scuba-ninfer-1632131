"""Metadata-only inference accounting, with durable lifetime and controller sessions.

``prompt_tokens`` is total input, ``cached_tokens`` reused input, and
``prefill_tokens`` is ONLY the backend's processed prompt count (timings.prompt_n).
Never estimate missing counts from text or event counts. ``generated_tokens``
includes reasoning when the backend includes it; ``reasoning_tokens`` is a subset,
NEVER added again. NInfer decode excludes its first generated token (in prefill),
whereas llama.cpp uses predicted_n. Unknown engines have no inferred decode count.
Rates use SUM(successful paired counts)/SUM(their backend timing seconds), not
means of request rates. Failed tokens remain in totals but not speed/TTFT samples.
TTFT is admission-to-first generated event, INCLUDING queue/startup/prefill;
start_generation() separately records admission-to-backend-acquired time. A
nonstream response cannot reveal TTFT, so observe_json() leaves it unknown.
"""
from contextlib import closing, contextmanager
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import stat
import threading
import time
import uuid


TOKEN_FIELDS = ('prompt_tokens', 'cached_tokens', 'prefill_tokens',
                'generated_tokens', 'reasoning_tokens', 'decode_tokens')
TIME_FIELDS = ('wall_s', 'queue_startup_s', 'generation_wall_s', 'ttft_s',
               'first_useful_s', 'prefill_s', 'decode_s')
RATE_FIELDS = tuple(stage + suffix for stage in ('prefill', 'decode')
                    for suffix in ('_tps', '_rate_tokens', '_rate_s'))


def _number(value, *, integer=False):
    try:
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 10**15:
            return None
        if integer:
            return int(value) if value == int(value) else None
        return float(value)
    except (OverflowError, ValueError):
        return None


def _dict(value):
    return value if isinstance(value, dict) else {}


def _empty() -> dict:
    return dict(requests=0, succeeded=0, failed=0, wall_s=0.0,
                ttft_sum_s=0.0, ttft_count=0,
                prefill_rate_tokens=0, prefill_rate_s=0.0, prefill_rate_count=0,
                decode_rate_tokens=0, decode_rate_s=0.0, decode_rate_count=0,
                **{key: None for key in TOKEN_FIELDS + tuple('failed_' + key for key in TOKEN_FIELDS)})


def _add(total, row):
    total['requests'] += 1
    total['succeeded' if row['success'] else 'failed'] += 1
    total['wall_s'] += row['wall_s'] or 0
    for key in TOKEN_FIELDS:
        if row[key] is not None:
            total[key] = (total[key] or 0) + row[key]
            if not row['success']:
                total['failed_' + key] = (total['failed_' + key] or 0) + row[key]
    if row['success']:
        if row['ttft_s'] is not None:
            total['ttft_sum_s'] += row['ttft_s']
            total['ttft_count'] += 1
        for stage in ('prefill', 'decode'):
            count, seconds = row[stage + '_rate_tokens'], row[stage + '_rate_s']
            if count is not None and seconds is not None and seconds > 0:
                total[stage + '_rate_tokens'] += count
                total[stage + '_rate_s'] += seconds
                total[stage + '_rate_count'] += 1


def _display(total) -> dict:
    result = dict(total)
    for stage in ('prefill', 'decode'):
        seconds = total[stage + '_rate_s']
        rate = total[stage + '_rate_tokens'] / seconds if seconds else None
        result[stage + '_tps'] = rate if rate is not None and math.isfinite(rate) else None
    result['ttft_s'] = total['ttft_sum_s'] / total['ttft_count'] if total['ttft_count'] else None
    return result


class MetricsStore:
    """One store instance per controller; new instance means a new session UUID.

    Supply known_models from the controller's trusted catalog for strict allowlisting.
    Without it, the caller MUST resolve/validate the model against its catalog first;
    this module then enforces only a bounded identifier syntax. URLs/errors are never
    valid identifiers. Default disk bounds: 200 recent rows, 128 lifetime model rows,
    two 1-MiB JSONL files. Disk failures propagate to the controller; no silent loss.
    Symlinks, junctions and hardlinked files are refused. The state directory must
    remain controller-owned: this is not a sandbox against hostile directory swaps.
    """

    def __init__(self, state_dir, *, known_models=None, recent_limit=200, log_max_bytes=1024*1024):
        if type(recent_limit) is not int or not 1 <= recent_limit <= 1000:
            raise ValueError('Invalid metrics retention bound')
        if type(log_max_bytes) is not int or not 2048 <= log_max_bytes <= 16*1024*1024:
            raise ValueError('Invalid metrics log bound')
        self.recent_limit, self.log_max_bytes = recent_limit, log_max_bytes
        self.directory = Path(state_dir) if state_dir is not None else None
        if self.directory is not None:
            self._safe_path(self.directory, directory=True)
            self.directory.mkdir(parents=True, exist_ok=True)
        self.database = self.directory / 'metrics.sqlite3' if self.directory is not None else None
        self.known_models = frozenset(known_models) if known_models is not None else None
        self._memory = sqlite3.connect(':memory:', check_same_thread=False) if state_dir is None else None
        self.session_id = str(uuid.uuid4())
        self._session = {}
        self._active = {}
        self._lock = threading.RLock()
        with self._connect() as connection, connection:
            connection.executescript('''
                CREATE TABLE IF NOT EXISTS totals (model TEXT PRIMARY KEY, data TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS recent (id INTEGER PRIMARY KEY, data TEXT NOT NULL);
            ''')

    @contextmanager
    def _connect(self):
        if self._memory is not None:
            yield self._memory
        elif self.database is not None:
            self._check_paths()
            try:
                descriptor = os.open(self.database, os.O_WRONLY | os.O_CREAT | os.O_EXCL |
                                     getattr(os, 'O_NOFOLLOW', 0), 0o600)
            except FileExistsError:
                self._safe_path(self.database)
            else:
                os.close(descriptor)
            with closing(sqlite3.connect(self.database)) as connection:
                yield connection
        else:
            raise RuntimeError('Metrics store is closed')

    def close(self):
        """Release the optional in-memory database; file connections are short-lived."""
        with self._lock:
            if self._memory is not None:
                self._memory.close()
                self._memory = None

    def __del__(self):
        memory = getattr(self, '_memory', None)
        if memory is not None:
            memory.close()

    def _model(self, model):
        # Default mode assumes the controller already resolved its trusted catalog.
        if not isinstance(model, str) or re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._/-]{0,127}', model) is None:
            return 'unknown'
        return model if self.known_models is None or model in self.known_models else 'unknown'

    @staticmethod
    def _safe_path(path, *, directory=False):
        absolute = path.absolute()
        for component in (absolute,) + tuple(absolute.parents):
            if component.is_symlink() or getattr(component, 'is_junction', lambda: False)():
                raise ValueError('Unsafe metrics path')
        try:
            info = absolute.lstat()
        except FileNotFoundError:
            return
        if directory:
            valid = stat.S_ISDIR(info.st_mode)
        else:
            valid = stat.S_ISREG(info.st_mode) and info.st_nlink == 1
        if not valid:
            raise ValueError('Unsafe metrics path type')

    def _check_paths(self):
        if self.directory is None:
            return
        self._safe_path(self.directory, directory=True)
        for name in ('metrics.sqlite3', 'metrics.sqlite3-journal', 'metrics.sqlite3-wal',
                     'metrics.sqlite3-shm', 'metrics.jsonl', 'metrics.jsonl.1', 'metrics-incomplete'):
            self._safe_path(self.directory / name)

    def _log(self, encoded):
        if self.directory is None:
            return
        self._check_paths()
        log, backup = self.directory / 'metrics.jsonl', self.directory / 'metrics.jsonl.1'
        line = (encoded + '\n').encode('utf-8')
        if len(line) > self.log_max_bytes:
            raise ValueError('Metrics record exceeds bounded log size')
        if log.exists() and log.stat().st_size + len(line) > self.log_max_bytes:
            log.replace(backup)
        descriptor = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND |
                             getattr(os, 'O_NOFOLLOW', 0), 0o600)
        with os.fdopen(descriptor, 'ab') as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError('Unsafe metrics log')
            stream.write(line)

    def _publish(self, row):
        with self._lock:
            self._active[row['id']] = dict(row)
            while len(self._active) > 64:
                self._active.pop(next(iter(self._active)))

    def _record(self, row):
        with self._lock:
            with self._connect() as connection, connection:
                connection.execute('BEGIN IMMEDIATE')
                exists = connection.execute('SELECT 1 FROM totals WHERE model=?', (row['model'],)).fetchone()
                count = connection.execute('SELECT COUNT(*) FROM totals WHERE model != ?', ('unknown',)).fetchone()[0]
                if not exists and count >= 127:
                    row['model'] = 'unknown'
                encoded = json.dumps(row, allow_nan=False)
                old = connection.execute('SELECT data FROM totals WHERE model=?', (row['model'],)).fetchone()
                aggregate = json.loads(old[0]) if old else _empty()
                _add(aggregate, row)
                connection.execute('INSERT OR REPLACE INTO totals VALUES (?,?)',
                                   (row['model'], json.dumps(aggregate, allow_nan=False)))
                connection.execute('INSERT INTO recent(data) VALUES (?)', (encoded,))
                connection.execute('DELETE FROM recent WHERE id NOT IN (SELECT id FROM recent ORDER BY id DESC LIMIT ?)',
                                   (self.recent_limit,))
            _add(self._session.setdefault(row['model'], _empty()), row)
            self._active.pop(row['id'], None)
            self._log(encoded)

    def snapshot(self):
        with self._lock, self._connect() as connection:
            lifetime_models = {model: json.loads(data) for model, data in connection.execute('SELECT model,data FROM totals')}
            recent = [json.loads(data) for (data,) in connection.execute('SELECT data FROM recent ORDER BY id DESC')]
            models = {model: {'session': _display(self._session.get(model, _empty())), 'lifetime': _display(total)}
                      for model, total in lifetime_models.items()}
            lifetime, session = _empty(), _empty()
            for source, target in ((self._session, session), (lifetime_models, lifetime)):
                for value in source.values():
                    for key, number in value.items():
                        if number is not None:
                            target[key] = (target[key] or 0) + number
            session = _display(session)
            session['id'] = self.session_id
            return json.loads(json.dumps(dict(session=session, lifetime=_display(lifetime), models=models,
                                              recent=recent, active=list(self._active.values()),
                                              history_incomplete=bool(self.directory is not None and (self.directory / 'metrics-incomplete').exists())), allow_nan=False))


def mark_incomplete(state_dir):
    """Persist a conservative history-gap warning; never clear it automatically."""
    if state_dir is None:
        return
    directory = Path(state_dir)
    MetricsStore._safe_path(directory, directory=True)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'metrics-incomplete'
    MetricsStore._safe_path(path)
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL |
                             getattr(os, 'O_NOFOLLOW', 0), 0o600)
    except FileExistsError:
        return
    with os.fdopen(descriptor, 'wb') as stream:
        stream.write(b'1\n')


class RequestMetrics:
    """Collect allowlisted cumulative usage. Finish records once, including failures."""

    def __init__(self, store, model, path, clock=time.monotonic, *, engine=None):
        self.store, self.clock = store, clock
        self.started = clock()
        self._lock = threading.RLock()
        self.row: dict = {key: None for key in TOKEN_FIELDS + TIME_FIELDS + RATE_FIELDS}
        self.row.update(model=store._model(model),
                        path=path if isinstance(path, str) and path in (
                            '/v1/chat/completions', '/v1/completions', '/v1/responses', '/v1/messages') else 'unknown',
                        session_id=store.session_id, id=str(uuid.uuid4()),
                        engine=engine if engine in ('ninfer', 'llama.cpp') else 'unknown',
                        success=None, error_type=None, started_at=time.time(), completed_at=None)
        self.finished = False
        self.store._publish(self.row)

    def _elapsed(self):
        return _number(self.clock() - self.started)

    def start_generation(self):
        """Call after queue admission and backend startup, immediately before I/O."""
        with self._lock:
            if not self.finished and self.row['queue_startup_s'] is None:
                self.row['queue_startup_s'] = self._elapsed()
                self.store._publish(self.row)

    def _set(self, key, value, *, integer=True):
        number = _number(value, integer=integer)
        if number is not None:
            self.row[key] = max(self.row[key] or 0, number)

    def _usage(self, payload, *, nested=True):
        if nested:
            for name in ('response', 'message'):
                child = payload.get(name)
                if isinstance(child, dict):
                    self._usage(child, nested=False)
        usage = _dict(payload.get('usage'))
        if self.row['path'] == '/v1/messages':
            base = _number(usage.get('input_tokens'), integer=True)
            if base is not None:
                cache_read = _number(usage.get('cache_read_input_tokens', 0), integer=True)
                cache_create = _number(usage.get('cache_creation_input_tokens', 0), integer=True)
                if cache_read is not None and cache_create is not None:
                    self._set('prompt_tokens', base + cache_read + cache_create)
            self._set('cached_tokens', usage.get('cache_read_input_tokens'))
        else:
            self._set('prompt_tokens', usage.get('input_tokens'))
        self._set('generated_tokens', usage.get('output_tokens'))
        self._set('cached_tokens', _dict(usage.get('input_tokens_details')).get('cached_tokens'))
        self._set('reasoning_tokens', _dict(usage.get('output_tokens_details')).get('reasoning_tokens'))
        for key, source in (('prompt_tokens', 'prompt_tokens'), ('generated_tokens', 'completion_tokens')):
            self._set(key, usage.get(source))
        self._set('cached_tokens', _dict(usage.get('prompt_tokens_details')).get('cached_tokens'))
        self._set('reasoning_tokens', _dict(usage.get('completion_tokens_details')).get('reasoning_tokens'))
        timings = _dict(payload.get('timings'))
        for target, source in (('prefill_tokens', 'prompt_n'), ('cached_tokens', 'cache_n'),
                               ('generated_tokens', 'predicted_n')):
            self._set(target, timings.get(source))
        for target, source in (('prefill_s', 'prompt_ms'), ('decode_s', 'predicted_ms')):
            value = _number(timings.get(source))
            if value is not None:
                self._set(target, value / 1000, integer=False)
        predicted = _number(timings.get('predicted_n'), integer=True)
        if predicted is not None and self.row['engine'] in ('ninfer', 'llama.cpp'):
            self._set('decode_tokens', max(0, predicted - (1 if self.row['engine'] == 'ninfer' else 0)))
        # Pair count and time from the SAME receipt. A later count-only event
        # updates observed tokens, never borrows a stale earlier timing denominator.
        for stage, count_key, time_key in (('prefill', 'prompt_n', 'prompt_ms'),
                                           ('decode', 'predicted_n', 'predicted_ms')):
            count = _number(timings.get(count_key), integer=True)
            milliseconds = _number(timings.get(time_key))
            if stage == 'decode':
                if self.row['engine'] == 'unknown':
                    count = None
                elif count is not None and self.row['engine'] == 'ninfer':
                    count = max(0, count - 1)
            if count is not None and milliseconds is not None and milliseconds / 1000 > 0:
                seconds = milliseconds / 1000
                old_count = self.row[stage + '_rate_tokens']
                if old_count is None or count >= old_count:
                    self.row[stage + '_rate_tokens'] = count
                    self.row[stage + '_rate_s'] = seconds
                    rate = count / seconds
                    self.row[stage + '_tps'] = rate if math.isfinite(rate) else None

    def observe(self, event):
        """Accept parsed SSE dicts. Text is examined for presence, never retained."""
        with self._lock:
            if self.finished or not isinstance(event, dict):
                return
            self._usage(event)
            generated = useful = False
            choices = event.get('choices')
            for choice in choices if isinstance(choices, list) else ():
                delta = _dict(_dict(choice).get('delta'))
                content = delta.get('content')
                reasoning = delta.get('reasoning_content') or delta.get('reasoning')
                tools = delta.get('tool_calls')
                tool_output = any(isinstance(_dict(_dict(tool).get('function')).get('arguments'), str)
                                  and bool(_dict(_dict(tool).get('function')).get('arguments'))
                                  for tool in tools if isinstance(tool, dict)) if isinstance(tools, list) else False
                useful = useful or (isinstance(content, str) and bool(content)) or tool_output
                generated = generated or useful or (isinstance(reasoning, str) and bool(reasoning))
            event_type = event.get('type')
            delta = event.get('delta')
            if event_type in ('response.output_text.delta', 'response.function_call_arguments.delta'):
                useful = useful or (isinstance(delta, str) and bool(delta))
                generated = generated or useful
            elif event_type in ('response.reasoning_summary_text.delta', 'response.reasoning_text.delta'):
                generated = generated or (isinstance(delta, str) and bool(delta))
            elif event_type == 'content_block_delta':
                delta = _dict(delta)
                kind = delta.get('type')
                if kind in ('text_delta', 'input_json_delta'):
                    value = delta.get('text' if kind == 'text_delta' else 'partial_json')
                    useful = useful or (isinstance(value, str) and bool(value))
                    generated = generated or useful
                elif kind == 'thinking_delta':
                    value = delta.get('thinking')
                    generated = generated or (isinstance(value, str) and bool(value))
            if generated and self.row['ttft_s'] is None:
                self.row['ttft_s'] = self._elapsed()
            if useful and self.row['first_useful_s'] is None:
                self.row['first_useful_s'] = self._elapsed()
            self.store._publish(self.row)

    def observe_json(self, payload):
        with self._lock:
            if not self.finished and isinstance(payload, dict):
                self._usage(payload)
                self.store._publish(self.row)

    def finish(self, success, error_type=None):
        with self._lock:
            if self.finished:
                return
            wall = self._elapsed()
            queue = self.row['queue_startup_s']
            safe_error = error_type if isinstance(error_type, str) and error_type in (
                'timeout', 'cancelled', 'backend_error', 'client_disconnect', 'startup_error',
                'queue_timeout', 'invalid_response', 'error') else 'error'
            self.row.update(success=success is True, wall_s=wall, completed_at=time.time(),
                            error_type=None if success is True else safe_error,
                            generation_wall_s=wall - queue if wall is not None and queue is not None and wall >= queue else None)
            try:
                self.store._record(self.row)
            finally:
                # A failed append after DB commit must not double-count on retry.
                self.finished = True
                with self.store._lock:
                    self.store._active.pop(self.row['id'], None)
