"""Lazy, exclusively owned engine lifecycle. Importing starts no work.

The request owner must retain ``acquire()`` through the complete response,
including streaming, and call ``invalidate()`` before releasing a failed stream.
Engine output is drained, never recorded verbatim: logs contain lifecycle and
output byte-count metadata only, not prompts, responses, argv or environment.
"""
from contextlib import contextmanager
import copy
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid

from .backends import context_size, engine_kind, model_id
from .config import validate_profile


class BusyError(RuntimeError):
    """Work is active or the bounded queue cannot accept a request."""


class BackendError(RuntimeError):
    """The owned backend cannot safely serve a request."""


class Controller:
    def _validate(self, profile, deployment_root):
        def resolve(value):
            return (deployment_root / value).resolve()
        if self.config.get('host', '127.0.0.1') != '127.0.0.1':
            raise ValueError('Frontend host must be the literal loopback address 127.0.0.1')
        ports = [self.config.get('port', 18081), self.config.get('backend_port', 18082)]
        if any(type(port) is not int or not 1 <= port <= 65535 for port in ports) or ports[0] == ports[1]:
            raise ValueError('Frontend and backend require distinct valid TCP ports')
        for name, default in (('idle_seconds', 300), ('startup_timeout_seconds', 120),
                              ('queue_timeout_seconds', 1200), ('backend_timeout_seconds', 900)):
            value = self.config.get(name, default)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be a finite positive number')
        pending = self.config.get('max_pending', 8)
        if type(pending) is not int or pending < 0:
            raise ValueError('max_pending must be a nonnegative integer')
        for name in ('modelPath', 'enginePath'):
            value = profile.get(name)
            if not isinstance(value, str) or not value or not resolve(value).exists():
                raise ValueError(f'{name} does not name an existing deployment asset')
            if engine_kind(profile) == 'llama.cpp' and not resolve(value).is_relative_to(deployment_root):
                raise ValueError(f'{name} must remain under deployment_root')
        if not resolve(profile['enginePath']).is_file():
            raise ValueError('enginePath must name an executable file')
        parameters = profile.get('parameters')
        if not isinstance(parameters, dict):
            raise ValueError('Profile parameters must be a mapping')
        if any(not isinstance(flag, str) or not flag.startswith('-') or '=' in flag
               or any(character.isspace() for character in flag)
               or (value is not None and not isinstance(value, str))
               for flag, value in parameters.items()):
            raise ValueError('Parameters must map CLI flag names to strings or null')
        context_size(profile)
        model_id(profile)
        if engine_kind(profile) == 'llama.cpp':
            validate_profile(profile)
        for flag in ('--chat-template', '--device-profile-path'):
            if flag in parameters:
                value = parameters[flag]
                if not value:
                    raise ValueError(f'{flag} requires a deployment file')
                resolved = resolve(value)
                if not resolved.is_relative_to(deployment_root) or not resolved.is_file():
                    raise ValueError(f'{flag} must resolve to a file under deployment_root')
                parameters[flag] = str(resolved)
        environment = profile.get('environment', {})
        if not isinstance(environment, dict) or any(
                not isinstance(name, str) or not name or '=' in name or '\x00' in name
                or (value is not None and (not isinstance(value, str) or '\x00' in value))
                for name, value in environment.items()):
            raise ValueError('Environment must map variable names to strings or null')

    def __init__(self, config: dict, profile: dict, deployment_root: Path, state_dir: Path):
        self.config = dict(config)
        self.deployment_root = Path(deployment_root).resolve()
        self.state_dir = Path(state_dir)
        self._default_model = model_id(profile)
        self.models = copy.deepcopy(config.get('_models', {}))
        self.models[self._default_model] = {'profile': copy.deepcopy(profile),
                                            'deployment_root': str(self.deployment_root)}
        self._context_sources = copy.deepcopy(config.get('_context_sources', {}))
        self._context_modified = set(config.get('_context_modified', ()))
        self._context_store_sha256 = config.get('_context_store_sha256')
        for identifier, entry in self.models.items():
            root = Path(entry['deployment_root']).resolve()
            self._validate(entry['profile'], root)
            if model_id(entry['profile']) != identifier:
                raise ValueError('Model mapping key does not match profile id')
            entry['deployment_root'] = str(root)
        self.profile = self.models[self._default_model]['profile']
        if os.name == 'nt':
            # Dedicated daemon process owns a lifetime Job BEFORE child creation.
            # Windows inherits membership during CreateProcess: no assign gap.
            from .windows_job import ensure_process_job
            ensure_process_job()
        self.model_id = self._default_model
        self._condition = threading.Condition()
        self._lifecycle = threading.RLock()
        self._state = 'unloaded'
        self._process = None
        self._active = 0
        self._control_operation = None
        self._queue = []
        self._closed = False
        self._last_completed = None
        self._idle_seconds = float(config.get('idle_seconds', 300))
        self._backend_port = int(config.get('backend_port', 18082))
        self._startup_timeout = float(config.get('startup_timeout_seconds', 120))
        self._context = context_size(profile)
        self._error = None
        self._error_code = None
        self._startup_exit_code = None
        self._startup_diagnostic = None
        # One deadline per configured model: bounded, independent of client retries.
        self._startup_failures = {}
        self._log_path = None
        self._log_lock = threading.Lock()
        self._readers = []
        self._http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._reaper = threading.Thread(target=self._reap, name='engine-idle-reaper', daemon=True)
        self._reaper.start()

    def _idle_due(self):
        # Only evaluated while holding the condition lock.
        return (self._process is not None and not self._active and not self._queue
                and self._state == 'ready' and self._last_completed is not None
                and time.monotonic() - self._last_completed >= self._idle_seconds)

    def _reap(self):
        while True:
            with self._condition:
                if self._closed:
                    return
                due = self._idle_due()
                if not due:
                    self._condition.wait(timeout=0.05)
                    continue
            with self._lifecycle:
                with self._condition:
                    if self._closed:
                        return
                    if not self._idle_due():
                        continue
                    # Reserve unloading before new work can become active.
                    self._state = 'unloading'
                self._stop_owned()

    def status(self):
        with self._condition:
            alive = self._process is not None and self._process.poll() is None
            if self._process is not None and not alive and self._state == 'ready':
                self._state = 'error'
                self._error = 'Owned engine exited unexpectedly'
            elapsed = None if self._last_completed is None else max(0, time.monotonic() - self._last_completed)
            return {'state': self._state, 'active_requests': self._active,
                    'control_operation': self._control_operation,
                    'loaded_model': self.model_id if alive and self._state == 'ready' else None,
                    'catalog': [{'id': identifier, 'name': entry['profile'].get('name', identifier),
                                 'engine': engine_kind(entry['profile']),
                                 'context_size': context_size(entry['profile']),
                                 'runtime_context_size': self._context if alive and self._state == 'ready' and self.model_id == identifier else None,
                                 'context_editable': identifier in self._context_sources,
                                 'context_min': 8192 if engine_kind(entry['profile']) == 'llama.cpp' else 16384,
                                 'context_max': 131072 if engine_kind(entry['profile']) == 'llama.cpp' else 262144,
                                 'context_qualification': 'unqualified' if identifier in self._context_modified else 'profile-defined',
                                 'retry_after_seconds': max(0, self._startup_failures.get(identifier, 0) - time.monotonic())}
                                for identifier, entry in self.models.items()],
                    'queued_requests': len(self._queue),
                    'pid': self._process.pid if alive else None,
                    'model': self.model_id, 'context_size': self._context,
                    'profile_sha256': hashlib.sha256(json.dumps(self.profile, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
                    'idle_seconds': self._idle_seconds,
                    'idle_elapsed_seconds': elapsed, 'closed': self._closed,
                    'error': self._error,
                    'error_code': self._error_code,
                    'startup_exit_code': self._startup_exit_code,
                    'retry_after_seconds': max(0, self._startup_failures.get(self.model_id, 0) - time.monotonic())}

    def _resolve(self, value):
        return (self.deployment_root / value).resolve()

    def _command(self):
        parameters = dict(self.profile['parameters'])
        parameters.update({'--host': '127.0.0.1', '--port': str(self._backend_port)})
        command = [str(self._resolve(self.profile['enginePath']))]
        if engine_kind(self.profile) == 'llama.cpp':
            parameters['--parallel'] = '1'
            parameters['--model'] = str(self._resolve(self.profile['modelPath']))
        else:
            parameters['--max-concurrency'] = '1'
            command.append(str(self._resolve(self.profile['modelPath'])))
        for flag, value in parameters.items():
            command.append(flag)
            if value is not None:
                command.append(str(value))
        return command

    def _log(self, event, **metadata):
        if self._log_path is not None:
            with self._log_lock:
                with self._log_path.open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps({'event': event, **metadata}) + '\n')

    @staticmethod
    def _classify_startup_line(line):
        line = line.lower()
        if any(signature in line for signature in
               (b'memory admission failed', b'memory admission denied',
                b'strict could not admit max_context=')):
            return 'memory_admission'
        if any(signature in line for signature in
               (b'cuda out of memory', b'cuda error: out of memory',
                b'cudamalloc failed: out of memory')):
            return 'cuda_oom'
        if b'failed to load model' in line and b'no such file or directory' in line:
            return 'asset_missing'
        if b'address already in use' in line:
            return 'port_in_use'
        return None

    def _drain(self, stream, name, log_path, diagnostic=None):
        count = 0
        try:
            # read1 does not wait for a full buffer while a live child is quiet.
            read = getattr(stream, 'read1', stream.read)
            while block := read(4096):
                count += len(block)
                with self._condition:
                    if (name != 'stderr' or self._state != 'loading'
                            or diagnostic is not self._startup_diagnostic or diagnostic is None):
                        continue
                    parts = block.split(b'\n')
                    for index, part in enumerate(parts):
                        if not diagnostic['discarding']:
                            if len(diagnostic['buffer']) + len(part) > 4096:
                                diagnostic['buffer'].clear()
                                diagnostic['discarding'] = True
                            else:
                                diagnostic['buffer'].extend(part)
                        if index < len(parts) - 1:
                            if not diagnostic['discarding'] and diagnostic['code'] is None:
                                diagnostic['code'] = self._classify_startup_line(diagnostic['buffer'])
                            diagnostic['buffer'].clear()
                            diagnostic['discarding'] = False
        finally:
            with self._condition:
                if diagnostic is not None:
                    if (self._state == 'loading' and diagnostic is self._startup_diagnostic
                            and not diagnostic['discarding'] and diagnostic['code'] is None):
                        diagnostic['code'] = self._classify_startup_line(diagnostic['buffer'])
                    diagnostic['buffer'].clear()
            stream.close()
            with self._log_lock:
                with log_path.open('a', encoding='utf-8') as output:
                    output.write(json.dumps({'event': 'output', 'stream': name,
                                             'bytes': count}) + '\n')

    def _stop_owned(self):
        # Caller holds lifecycle, never the status/condition lock while waiting.
        with self._condition:
            child = self._process
            if child is None:
                return
            self._state = 'unloading'
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=3)
        else:
            child.wait()
        for reader in self._readers:
            reader.join(timeout=1)
        self._readers = []
        self._log('stopped', pid=child.pid, exit_code=child.returncode)
        with self._condition:
            self._process = None
            self._state = 'unloaded'
            self._condition.notify_all()

    def _ensure_ready(self, requested_model):
        with self._lifecycle:
            with self._condition:
                if self._closed:
                    raise BackendError('Controller is closed')
                if self.model_id == requested_model and self._process is not None and self._process.poll() is None and self._state == 'ready':
                    return
                if self._startup_failures.get(requested_model, 0) > time.monotonic():
                    raise BackendError('Backend startup cooldown is active')
            self._stop_owned()
            # The global request lease is already held; never change the selected
            # assets while the previous engine is alive.
            with self._condition:
                entry = self.models[requested_model]
                self.profile = entry['profile']
                self.deployment_root = Path(entry['deployment_root'])
                self.model_id = requested_model
                self._context = context_size(self.profile)
                self._state = 'loading'
                self._error = None
                self._error_code = None
                self._startup_exit_code = None
                diagnostic = {'code': None, 'buffer': bytearray(), 'discarding': False}
                self._startup_diagnostic = diagnostic
            failure_code = 'unknown'
            try:
                self.state_dir.mkdir(parents=True, exist_ok=True)
                self._log_path = self.state_dir / f'engine-{uuid.uuid4().hex}.jsonl'
                # A preexisting listener is never adopted or terminated.
                with socket.socket() as probe:
                    probe.settimeout(0.2)
                    if probe.connect_ex(('127.0.0.1', self._backend_port)) == 0:
                        failure_code = 'port_in_use'
                        raise BackendError('Backend port already has a listener; refusing adoption')
                with socket.socket() as probe:
                    if os.name != 'nt':
                        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    probe.bind(('127.0.0.1', self._backend_port))
                environment = os.environ.copy()
                for name, value in self.profile.get('environment', {}).items():
                    if value is None:
                        environment.pop(name, None)
                    else:
                        environment[name] = value
                child = subprocess.Popen(self._command(), cwd=self.deployment_root,
                                         env=environment, stdin=subprocess.DEVNULL,
                                         stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                         creationflags=(subprocess.CREATE_NEW_PROCESS_GROUP if os.name == 'nt' else 0))
                with self._condition:
                    self._process = child
                self._log('started', pid=child.pid)
                for name, stream in (('stdout', child.stdout), ('stderr', child.stderr)):
                    reader = threading.Thread(target=self._drain, args=(stream, name, self._log_path,
                                              diagnostic if name == 'stderr' else None), daemon=True)
                    self._readers.append(reader)
                    reader.start()
                deadline = time.monotonic() + self._startup_timeout
                while time.monotonic() < deadline:
                    with self._condition:
                        if self._closed:
                            raise BackendError('Controller is closed')
                    if child.poll() is not None:
                        raise BackendError('Owned engine exited during startup')
                    try:
                        remaining = deadline - time.monotonic()
                        with self._http.open(self.backend_url + '/v1/models', timeout=max(0.001, min(0.25, remaining))) as response:
                            metadata = json.loads(response.read(1024 * 1024))
                        models = metadata.get('data', [])
                        if engine_kind(self.profile) == 'llama.cpp':
                            valid = any(model.get('id') == self.model_id for model in models)
                            remaining = deadline - time.monotonic()
                            with self._http.open(self.backend_url + '/props', timeout=max(0.001, min(0.25, remaining))) as response:
                                props = json.loads(response.read(1024 * 1024))
                            valid = valid and props.get('default_generation_settings', {}).get('n_ctx') == self._context
                        else:
                            valid = any(model.get('id') == self.model_id and
                                        model.get('context_window') == self._context
                                        for model in models)
                        if not valid:
                            failure_code = 'metadata_mismatch'
                            raise BackendError('Backend model id/context does not match profile')
                        if child.poll() is not None:
                            raise BackendError('Owned engine exited during readiness')
                        with self._condition:
                            if self._closed:
                                raise BackendError('Controller is closed')
                            self._state = 'ready'
                            self._startup_failures.pop(requested_model, None)
                            diagnostic['buffer'].clear()
                            self._startup_diagnostic = None
                        return
                    except (urllib.error.URLError, TimeoutError, ConnectionError):
                        time.sleep(min(0.025, max(0, deadline - time.monotonic())))
                failure_code = 'startup_timeout'
                raise BackendError('Engine startup timed out')
            except BaseException as error:
                if isinstance(error, FileNotFoundError):
                    failure_code = 'asset_missing'
                elif isinstance(error, OSError) and error.errno == errno.EADDRINUSE:
                    failure_code = 'port_in_use'
                # Let an exited child's stderr reach EOF while still LOADING.
                # Never mistake the return code from our termination for its cause.
                exit_code = self._process.poll() if self._process is not None else None
                if exit_code is not None:
                    for reader in self._readers:
                        reader.join(timeout=1)
                with self._condition:
                    self._error_code = diagnostic['code'] or (
                        failure_code if failure_code != 'unknown' else
                        'engine_exit' if exit_code is not None else 'unknown')
                    self._startup_exit_code = exit_code
                    diagnostic['buffer'].clear()
                    self._startup_diagnostic = None
                self._stop_owned()
                with self._condition:
                    self._state = 'error'
                    self._error = 'Backend startup failed'
                    self._startup_failures[requested_model] = time.monotonic() + 30
                self._log('startup_failed', error_code=self._error_code,
                          startup_exit_code=self._startup_exit_code, retry_after_seconds=30)
                if isinstance(error, BackendError) or not isinstance(error, Exception):
                    raise
                raise BackendError('Backend startup failed') from None

    @property
    def backend_url(self):
        return f'http://127.0.0.1:{self._backend_port}'

    @contextmanager
    def acquire(self, model_id=None):
        requested_model = self._default_model if model_id is None else model_id
        if requested_model not in self.models:
            raise ValueError('Unknown model id')
        with self._condition:
            if self._closed:
                raise BackendError('Controller is closed')
            if self._control_operation == 'context':
                raise BusyError('Context save is reserved; retry after it completes')
            token = object()
            deadline = time.monotonic() + float(self.config.get('queue_timeout_seconds', 1200))
            waiting = self._active or self._queue or self._state == 'unloading'
            if waiting and len(self._queue) >= int(self.config.get('max_pending', 8)):
                raise BusyError('Backend request queue is full')
            self._queue.append(token)
            try:
                while self._active or self._queue[0] is not token or self._state == 'unloading':
                    if self._closed:
                        raise BackendError('Controller is closed')
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise BusyError('Backend request queue timed out')
                    self._condition.wait(remaining)
                if self._closed:
                    raise BackendError('Controller is closed')
                self._active = 1
            finally:
                self._queue.remove(token)
                self._condition.notify_all()
        try:
            self._ensure_ready(requested_model)
            yield self.backend_url
        finally:
            with self._condition:
                self._active = 0
                self._last_completed = time.monotonic()
                self._condition.notify_all()

    def load(self, model_id):
        """Readiness only, reserving the same exclusive lease as inference.

        Fail fast rather than jumping an existing FIFO waiter. New inference may
        queue behind this reservation; no synthetic generation or metrics event.
        """
        if not isinstance(model_id, str) or model_id not in self.models:
            raise ValueError('Unknown model id')
        with self._condition:
            if self._closed:
                raise BackendError('Controller is closed')
            if self._active or self._queue or self._state == 'unloading':
                raise BusyError('Cannot load while requests are active or queued')
            self._active = 1
            self._control_operation = 'load'
        try:
            self._ensure_ready(model_id)
        finally:
            # Startup cleanup finishes before releasing the shared lease.
            with self._condition:
                self._active = 0
                self._control_operation = None
                self._last_completed = time.monotonic()
                self._condition.notify_all()

    def save_context(self, model_id, context, expected_context):
        """Save and apply configuration under the global idle-only lease.

        Apply leaves the engine unloaded/lazy. Startup readiness remains a
        separate explicit Load or inference action and never qualifies quality.
        """
        from .context_settings import ContextConflict, save_settings, with_context
        if not isinstance(model_id, str) or model_id not in self.models:
            raise ValueError('Unknown model id')
        if model_id not in self._context_sources:
            raise ValueError('Model has no configured durable context source')
        if type(expected_context) is not int:
            raise ValueError('Expected context must be an integer')
        with self._condition:
            if self._closed:
                raise BackendError('Controller is closed')
            if self._active or self._queue or self._control_operation or self._state in ('loading', 'unloading'):
                raise BusyError('Cannot save context while work is active or queued')
            entry = self.models[model_id]
            if context_size(entry['profile']) != expected_context:
                raise ContextConflict('Selected context changed; refresh before saving')
            candidate = with_context(entry['profile'], context)
            self._active = 1
            self._control_operation = 'context'
        try:
            with self._lifecycle:
                # Wait for our child before changing runtime profile or disk.
                self._stop_owned()
                with self._condition:
                    self._state = 'unloaded'
                digest = save_settings(self.state_dir, self._context_sources, model_id,
                                       context, self._context_store_sha256)
                with self._condition:
                    entry['profile'] = candidate
                    self._context_store_sha256 = digest
                    self._context_modified.add(model_id)
                    # Selected profile identity is now the effective saved
                    # profile, not the old process or source-profile capacity.
                    self.profile = candidate
                    self.model_id = model_id
                    self.deployment_root = Path(entry['deployment_root'])
                    self._context = context
                    self._startup_failures.pop(model_id, None)
                    self._error = self._error_code = self._startup_exit_code = None
        finally:
            with self._condition:
                self._active = 0
                self._control_operation = None
                self._condition.notify_all()

    def unload(self):
        """Unload only when neither active nor queued work exists."""
        # Fail promptly during slow startup, before waiting for lifecycle.
        with self._condition:
            if self._active or self._queue:
                raise BusyError('Cannot unload while requests are active or queued')
        with self._lifecycle:
            with self._condition:
                if self._active or self._queue:
                    raise BusyError('Cannot unload while requests are active or queued')
                self._state = 'unloading'
            self._stop_owned()
            with self._condition:
                self._state = 'unloaded'
                self._error = None
                self._error_code = None
                self._startup_exit_code = None
                self._condition.notify_all()

    def invalidate(self):
        """Cancel owned backend work without releasing the caller's lease."""
        with self._lifecycle:
            self._stop_owned()
            with self._condition:
                self._state = 'error'
                self._error = 'Backend invalidated after request failure'
                self._condition.notify_all()

    def close(self):
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        with self._lifecycle:
            self._stop_owned()
        self._reaper.join(timeout=7)
