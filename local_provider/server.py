"""Loopback-only OpenAI HTTP boundary; model listing never acquires the engine."""
import http.client
import hashlib
import json
import os
from pathlib import Path
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit
from typing import Any, cast

WORK_PATHS = {'/v1/chat/completions', '/v1/responses', '/v1/responses/input_tokens',
              '/v1/messages', '/v1/messages/count_tokens'}
HOP_HEADERS = {'connection','keep-alive','proxy-authenticate','proxy-authorization',
               'te','trailer','transfer-encoding','upgrade','content-length','host',
               'authorization','cookie','x-api-key','x-local-qualification'}


class ProviderHTTPServer(ThreadingHTTPServer):
    """Dedicated listener state shared by its request handlers."""
    metrics: Any
    gpu: Any
    metrics_error: str | None
    qualification_run: str | None
    controller: Any
    work_lock: Any
    work_count: int
    stopping: bool
    context_saving: bool
    history_incomplete: bool


def create_server(config, profile, controller, *, metrics_store=None):
    from .backends import model_id, context_size
    models = getattr(controller, 'models', None) or config.get('_models') or {model_id(profile): {'profile':profile}}
    repo=Path(config.get('_repo_root',Path(__file__).resolve().parent.parent)).resolve()
    repo_id=hashlib.sha256(str(repo).casefold().encode()).hexdigest()
    code=hashlib.sha256()
    for source in sorted(Path(__file__).parent.glob('*.py')):
        code.update(source.name.encode());code.update(source.read_bytes())
    identity={'service':'local-inference-provider','controller_pid':os.getpid(),
              'repo_id':repo_id,'source_sha256':code.hexdigest(),
              'idle_seconds':config.get('idle_seconds',300)}
    default_status = {'model':model_id(profile), 'context':context_size(profile),
                      'profile_sha256':hashlib.sha256(json.dumps(profile,sort_keys=True).encode()).hexdigest()}
    metrics_directory = getattr(controller, 'state_dir', getattr(metrics_store, 'directory', None))
    initial_metrics_error = None
    if metrics_store is None:
        from .metrics import MetricsStore
        try:
            metrics_store = MetricsStore(metrics_directory, known_models=models)
        except Exception as error:
            # Optional telemetry cannot disable inference or its identity endpoint.
            initial_metrics_error = error
    def mark_failure(error):
        server.metrics_error = type(error).__name__
        server.history_incomplete = True
        try:
            from .metrics import mark_incomplete
            mark_incomplete(metrics_directory)
        except Exception:
            # Full/unwritable disks can prevent the marker; status still warns.
            pass
    class Handler(BaseHTTPRequestHandler):
        @property
        def owner(self) -> ProviderHTTPServer:
            return cast(ProviderHTTPServer, self.server)

        protocol_version = 'HTTP/1.1'
        def setup(self):
            super().setup()
            self.connection.settimeout(30)
        def log_message(self, *args):
            # Never log URLs, request bodies, headers or user prompts.
            pass
        def trusted(self):
            port = self.owner.server_port
            hosts = {f'127.0.0.1:{port}', f'localhost:{port}'}
            host = self.headers.get('Host', '').lower()
            origin = self.headers.get('Origin')
            return host in hosts and (origin is None or origin in {f'http://{h}' for h in hosts})
        def result(self, status, data):
            raw = json.dumps(data).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(raw)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Connection', 'close')
            self.end_headers()
            self.close_connection = True
            self.wfile.write(raw)
        def do_POST(self):
            if not self.trusted(): return self.result(403, {'error':'loopback_origin_required'})
            # Qualification owns this same listener/controller, never a second
            # engine. This public run label isolates ordinary agents; it is not
            # authentication and grants no new permission outside loopback.
            if self.owner.qualification_run is not None and self.headers.get('X-Local-Qualification') != self.owner.qualification_run:
                return self.result(503, {'error':'qualification_in_progress'})
            if self.headers.get('Transfer-Encoding'):
                return self.result(411, {'error':'content_length_required'})
            try:
                length = int(self.headers.get('Content-Length', '-1'))
            except ValueError:
                return self.result(400, {'error':'invalid_content_length'})
            if length < 0: return self.result(411, {'error':'content_length_required'})
            if length > config['max_request_bytes']:
                return self.result(413, {'error':'request_too_large'})
            if self.headers.get_content_type() != 'application/json':
                return self.result(415, {'error':'application_json_required'})
            try:
                raw = self.rfile.read(length)
                if len(raw) != length: raise ValueError('incomplete body')
                body = json.loads(raw)
                if not isinstance(body, dict): raise ValueError('object required')
            except (ValueError, TimeoutError):
                return self.result(400, {'error':'invalid_json_body'})
            if self.path == '/admin/context':
                if self.owner.qualification_run is not None:
                    return self.result(503, {'error':'qualification_in_progress'})
                if set(body) != {'model', 'context_size', 'expected_context_size'}:
                    return self.result(400, {'error':'invalid_context_request'})
                requested_model = body.get('model')
                if not isinstance(requested_model, str) or requested_model not in models:
                    return self.result(400, {'error':'unknown_model'})
                with self.owner.work_lock:
                    if self.owner.stopping:
                        return self.result(503, {'error':'shutting_down'})
                    if self.owner.work_count:
                        return self.result(409, {'error':'work_in_progress'})
                    self.owner.context_saving = True
                    self.owner.work_count += 1
                try:
                    controller.save_context(requested_model, body['context_size'], body['expected_context_size'])
                except Exception as error:
                    from .controller import BusyError
                    from .context_settings import ContextConflict
                    code = 409 if isinstance(error, (BusyError, ContextConflict)) else 400 if isinstance(error, ValueError) else 503
                    return self.result(code, {**controller.status(),
                                             'error':'context_busy_or_conflict' if code == 409 else 'invalid_context' if code == 400 else 'context_save_failed',
                                             'saved':False})
                finally:
                    with self.owner.work_lock:
                        self.owner.context_saving = False
                        self.owner.work_count -= 1
                return self.result(200, {'ok':True, 'saved':True, **identity, **controller.status()})
            if self.path == '/admin/load':
                requested_model = body.get('model')
                if not isinstance(requested_model, str) or requested_model not in models:
                    return self.result(400, {'error':'unknown_model'})
                with self.owner.work_lock:
                    if self.owner.stopping:
                        return self.result(503, {'error':'shutting_down'})
                    if self.owner.work_count:
                        return self.result(409, {'error':'work_in_progress'})
                    self.owner.work_count += 1
                try:
                    controller.load(requested_model)
                except Exception as error:
                    from .controller import BusyError
                    status = controller.status()
                    return self.result(409 if isinstance(error, BusyError) else 503,
                        {'error':'engine_busy' if isinstance(error, BusyError) else 'load_failed',
                         'error_code':status.get('error_code'),
                         'retry_after_seconds':next((entry['retry_after_seconds']
                             for entry in status.get('catalog', []) if entry['id'] == requested_model), 0)})
                finally:
                    with self.owner.work_lock:
                        self.owner.work_count -= 1
                return self.result(200, {'ok':True, **identity, **controller.status()})
            if self.path in {'/admin/unload', '/admin/shutdown'}:
                with self.owner.work_lock:
                    if self.owner.work_count:
                        return self.result(409, {'error':'work_in_progress'})
                    if self.path == '/admin/shutdown': self.owner.stopping = True
                    try:
                        controller.unload()
                    except Exception:
                        self.owner.stopping = False
                        return self.result(409, {'error':'engine_busy'})
                self.result(200, {'ok':True, 'state':'unloaded'})
                if self.path == '/admin/shutdown':
                    threading.Thread(target=self.owner.shutdown, daemon=True).start()
                return
            if self.path not in WORK_PATHS:
                return self.result(404, {'error':'not_found'})
            requested_model = body.get('model')
            if not isinstance(requested_model, str) or requested_model not in models:
                return self.result(400, {'error':'unknown_model'})
            with self.owner.work_lock:
                if self.owner.stopping: return self.result(503, {'error':'shutting_down'})
                if self.owner.context_saving: return self.result(409, {'error':'context_save_reserved'})
                if self.owner.work_count >= config['max_pending'] + 1:
                    return self.result(429, {'error':'queue_full'})
                self.owner.work_count += 1
            sent = False
            streaming = False
            measurement = None
            completed = False
            backend_acquired = False
            measurement_error = None
            response_error = False
            # Count endpoints are preprocessing, never an inference attempt.
            if self.owner.metrics is not None and self.path in {'/v1/chat/completions', '/v1/responses', '/v1/messages'}:
                try:
                    from .backends import engine_kind
                    from .metrics import RequestMetrics
                    kind = engine_kind(models[requested_model]['profile'])
                    measurement = RequestMetrics(self.owner.metrics, requested_model, self.path, engine=kind)
                    if self.path == '/v1/chat/completions':
                        # Add measurement metadata, preserving explicit client choices.
                        if kind == 'ninfer':
                            body.setdefault('timings_per_token', True)
                        if body.get('stream'):
                            options = body.setdefault('stream_options', {})
                            if isinstance(options, dict):
                                options.setdefault('include_usage', True)
                        raw = json.dumps(body).encode('utf-8')
                except Exception as error:
                    mark_failure(error)
            try:
                lease = controller.acquire(requested_model) if hasattr(controller, 'models') else controller.acquire()
                with lease as base:
                    backend_acquired = True
                    if measurement is not None:
                        try:
                            measurement.start_generation()
                        except Exception as error:
                            mark_failure(error)
                    upstream = None
                    try:
                        url = urlsplit(base)
                        if url.scheme != 'http' or url.hostname != '127.0.0.1':
                            raise RuntimeError('Backend must remain loopback')
                        upstream = http.client.HTTPConnection(url.hostname, url.port,
                            timeout=config['backend_timeout_seconds'])
                        headers = {k:v for k,v in self.headers.items()
                                   if k.lower() not in HOP_HEADERS and k.lower() != 'origin'}
                        headers['Accept-Encoding'] = 'identity'
                        upstream.request('POST', self.path, body=raw, headers=headers)
                        response = upstream.getresponse()
                        streaming = response.getheader('Content-Type','').startswith('text/event-stream')
                        payload = None
                        if not streaming:
                            payload = response.read(32*1024*1024+1)
                            declared = response.getheader('Content-Length')
                            if len(payload)>32*1024*1024 or (declared is not None and len(payload)!=int(declared)):
                                raise RuntimeError('Incomplete or oversized backend response')
                            if response.getheader('Content-Type','').startswith('application/json'):
                                decoded = json.loads(payload)
                                if isinstance(decoded, dict) and decoded.get('error'):
                                    response_error = True
                                if measurement is not None:
                                    try:
                                        measurement.observe_json(decoded)
                                    except Exception as error:
                                        mark_failure(error)
                        if not streaming and (response.status >= 500 or
                                              (200 <= response.status < 300 and response_error)):
                            controller.invalidate()
                        self.send_response(response.status)
                        for key,value in response.getheaders():
                            if key.lower() not in HOP_HEADERS and not key.lower().startswith('access-control-'):
                                self.send_header(key,value)
                        self.send_header('Connection','close')
                        self.end_headers(); self.close_connection = True; sent = True
                        if streaming:
                            terminal = False
                            received = 0
                            tail = bytearray()
                            while True:
                                block = response.readline(1024*1024)
                                if not block: break
                                received += len(block)
                                if not block.endswith(b'\n'):
                                    raise RuntimeError('Incomplete backend SSE line')
                                if block.startswith(b'data:'):
                                    data=block[5:].strip()
                                    if data==b'[DONE]':terminal=True
                                    elif data:
                                        event=json.loads(data)
                                        if event.get('error') or event.get('type') in {'error', 'response.failed'}:
                                            response_error = True
                                        if measurement is not None:
                                            try:
                                                measurement.observe(event)
                                            except Exception as error:
                                                mark_failure(error)
                                        if event.get('type') in {'message_stop','response.completed','response.incomplete','response.failed'}:
                                            terminal=True
                                if terminal:
                                    tail.extend(block)
                                    if len(tail)>1024*1024:raise RuntimeError('Oversized terminal frame')
                                else:
                                    self.wfile.write(block); self.wfile.flush()
                            declared = response.getheader('Content-Length')
                            if declared is not None and received!=int(declared):
                                raise RuntimeError('Truncated backend SSE framing')
                            if not terminal:
                                raise RuntimeError('Backend stream ended without terminal event')
                            # Failed 2xx streams still poison the owned engine.
                            # Stop it under this lease before exposing completion;
                            # ordinary 4xx validation errors leave it reusable.
                            if response.status >= 500 or (200 <= response.status < 300 and response_error):
                                controller.invalidate()
                            # Never announce completion until HTTP framing also
                            # finished. Clients stop reading after [DONE].
                            self.wfile.write(tail); self.wfile.flush()
                        else:
                            self.wfile.write(payload); self.wfile.flush()
                        completed = 200 <= response.status < 300 and not response_error
                        if not completed:
                            measurement_error = 'backend_error'
                    except Exception:
                        # Retain the lease until our owned engine has stopped. A
                        # disconnected client must not leave untracked GPU work.
                        controller.invalidate()
                        raise
                    finally:
                        if upstream is not None: upstream.close()
            except Exception as error:
                completed = False
                if isinstance(error, TimeoutError): measurement_error = 'timeout'
                elif isinstance(error, BrokenPipeError): measurement_error = 'client_disconnect'
                elif type(error).__name__ == 'BusyError': measurement_error = 'queue_timeout'
                elif not backend_acquired: measurement_error = 'startup_error'
                elif isinstance(error, (RuntimeError, ValueError, http.client.IncompleteRead)): measurement_error = 'invalid_response'
                else: measurement_error = 'backend_error'
                if not sent:
                    self.result(503, {'error':{'message':'Local engine unavailable; inspect status and engine log.',
                                              'type':'local_provider_error'}})
                elif streaming:
                    try:
                        self.wfile.write(b'data: {"error":{"message":"Backend stream interrupted","type":"local_provider_error"}}\n\n')
                        self.wfile.flush()
                    except OSError: pass
                self.close_connection = True
            finally:
                if measurement is not None:
                    try:
                        measurement.finish(completed, error_type=measurement_error)
                        self.owner.metrics_error = None
                    except Exception as error:
                        mark_failure(error)
                with self.owner.work_lock: self.owner.work_count -= 1
        def do_GET(self):
            if not self.trusted(): return self.result(403, {'error':'loopback_origin_required'})
            if self.path == '/v1/models':
                catalog = controller.status().get('catalog') or [
                    {'id':identifier, 'context_size':context_size(entry['profile'])}
                    for identifier, entry in models.items()]
                return self.result(200, {'object':'list','data':[{
                    'id':entry['id'],'object':'model','owned_by':'local',
                    'context_window':entry['context_size'],
                    'max_model_len':entry['context_size'],
                    'runtime_context_size':entry.get('runtime_context_size'),
                    'context_qualification':entry.get('context_qualification', 'profile-defined')}
                    for entry in catalog]})
            if self.path == '/metrics':
                if self.owner.metrics is None:
                    return self.result(503, {**identity, 'error':'metrics_unavailable',
                                             'metrics_error':self.owner.metrics_error,
                                             'history_incomplete':True})
                try:
                    snapshot = self.owner.metrics.snapshot()
                except Exception as error:
                    mark_failure(error)
                    return self.result(503, {**identity, 'error':'metrics_unavailable',
                                             'metrics_error':self.owner.metrics_error})
                return self.result(200, {**snapshot, **identity,
                                        'history_incomplete':self.owner.history_incomplete or snapshot.get('history_incomplete',False),
                                        'metrics_error':self.owner.metrics_error,
                                        'scope':'requests through this provider; backend ports excluded'})
            if self.path in {'/health','/status'}:
                from .backends import engine_kind
                status = controller.status()
                selected = status.get('model', default_status['model'])
                selected_profile = models.get(selected, {'profile':profile})['profile']
                display_name = selected_profile.get('name', selected)
                try:
                    gpu = self.owner.gpu.snapshot()
                except Exception:
                    from .gpu import unavailable
                    gpu = unavailable()
                return self.result(200, {**default_status,**status,**identity,
                                        'gpu':gpu,
                                        'history_incomplete':self.owner.history_incomplete,
                                        'engine':engine_kind(selected_profile),
                                        'model_display_name':display_name if isinstance(display_name, str) else selected,
                                        'context':status.get('context_size',status.get('context',default_status['context'])),
                                        'qualification_run':self.owner.qualification_run,
                                        'metrics_error':self.owner.metrics_error})
            return self.result(404, {'error':'not_found'})
    server = ProviderHTTPServer((config['host'], config['port']), Handler)
    from .gpu import GpuTelemetry
    server.gpu = GpuTelemetry()
    server.daemon_threads = True
    server.controller = controller
    server.work_lock = threading.Lock()
    server.work_count = 0
    server.stopping = False
    server.context_saving = False
    server.qualification_run = None
    server.metrics = metrics_store
    server.metrics_error = None
    server.history_incomplete = bool(metrics_directory is not None and (Path(metrics_directory)/'metrics-incomplete').exists())
    if initial_metrics_error is not None:
        mark_failure(initial_metrics_error)
    return server
