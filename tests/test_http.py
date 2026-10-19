"""Synthetic HTTP-boundary tests; fixture text is not model inference."""
import contextlib
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
import unittest
import urllib.error
import urllib.request
from unittest.mock import patch
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

class Backend(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if body.get('stream'):
            payload = b'data: {"choices":[{"delta":{"content":"fixture"}}]}\n\ndata: [DONE]\n\n'
            if body.get('backend_error'):
                event = {'error':{'message':'fixture backend failure'}}
                if body['backend_error'] == 'typed':
                    event = {'type':'error','message':'fixture backend failure'}
                elif body['backend_error'] == 'response.failed':
                    event = {'type':'response.failed','response':{'error':{'message':'fixture backend failure'}}}
                payload = b'data: ' + json.dumps(event).encode() + b'\n\ndata: [DONE]\n\n'
            if body.get('truncate'):payload=payload.split(b'data: [DONE]')[0]
            self.send_response(body.get('backend_status', 200)); self.send_header('Content-Type','text/event-stream')
        else:
            payload = json.dumps({'fixture':body,'authorization_received':self.headers.get('Authorization'),
                                  'qualification_header_received':self.headers.get('X-Local-Qualification')}).encode()
            if body.get('backend_error'):
                payload = json.dumps({'error':{'message':'fixture backend failure'}}).encode()
            self.send_response(body.get('backend_status', 200)); self.send_header('Content-Type','application/json')
        if body.get('premature_json'):payload=b'{"fixture":'
        self.send_header('Content-Length',str(len(payload)+(100 if body.get('premature_json') or body.get('advertise_extra') else 0))); self.end_headers()
        self.wfile.write(payload)
    def log_message(self,*args): pass

class ControllerFixture:
    def __init__(self,url): self.url=url; self.acquisitions=0; self.active=0; self.invalidations=0; self.selected=[]; self.selected_status={}
    def status(self): return {'state':'ready' if self.acquisitions else 'unloaded','active_requests':self.active,'queued_requests':0,'pid':None,**self.selected_status}
    @contextlib.contextmanager
    def acquire(self,model_id=None):
        self.selected.append(model_id)
        self.acquisitions+=1; self.active+=1
        try: yield self.url
        finally: self.active-=1
    def unload(self): return self.status()
    def invalidate(self): self.invalidations+=1
    def close(self): pass

class HTTPBoundaryTests(unittest.TestCase):
    def setUp(self):
        from local_provider.server import create_server
        self.backend=ThreadingHTTPServer(('127.0.0.1',0),Backend)
        self.bt=threading.Thread(target=self.backend.serve_forever,daemon=True); self.bt.start()
        self.ctl=ControllerFixture('http://127.0.0.1:'+str(self.backend.server_port))
        self.config={'host':'127.0.0.1','port':0,'max_pending':8,'max_request_bytes':1024,'backend_timeout_seconds':10}
        self.profile={'parameters':{'--model-id':'fixture-model','--max-context':'131072'}}
        self.server=create_server(self.config,self.profile,self.ctl)
        self.st=threading.Thread(target=self.server.serve_forever,daemon=True); self.st.start()
        self.base='http://127.0.0.1:'+str(self.server.server_port)
    def tearDown(self):
        self.server.shutdown();self.server.server_close();self.backend.shutdown();self.backend.server_close()
        self.st.join();self.bt.join()
    def request(self,path,body=None,headers=None):
        req=urllib.request.Request(self.base+path,data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json',**(headers or {})})
        return urllib.request.urlopen(req,timeout=5)
    def test_qualification_admission_blocks_ordinary_work_before_acquisition(self):
        # Public run label is admission isolation, never an authentication secret.
        self.server.qualification_run = 'fixture-run'
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.request('/v1/chat/completions', {'model':'fixture-model','messages':[]})
        self.assertEqual(error.exception.code, 503)
        self.assertEqual(json.load(error.exception), {'error':'qualification_in_progress'})
        self.assertEqual(self.ctl.acquisitions, 0)
        self.assertEqual(self.server.work_count, 0)

    def test_qualification_label_is_accepted_but_not_forwarded_to_engine(self):
        self.server.qualification_run = 'fixture-run'
        with self.request('/v1/chat/completions', {'model':'fixture-model','messages':[]},
                          {'X-Local-Qualification':'fixture-run'}) as response:
            data = json.load(response)
        self.assertIsNone(data['qualification_header_received'])
        self.assertEqual(self.ctl.acquisitions, 1)

    def test_qualification_is_visible_without_loading_and_blocks_unlabelled_admin(self):
        self.server.qualification_run = 'fixture-run'
        for path in ('/status','/health'):
            with self.request(path) as response:
                self.assertEqual(json.load(response)['qualification_run'], 'fixture-run')
        with self.request('/v1/models') as response:
            self.assertEqual(response.status, 200)
        for path in ('/admin/unload','/admin/shutdown'):
            with self.assertRaises(urllib.error.HTTPError) as error:
                self.request(path, {})
            self.assertEqual(error.exception.code, 503)
        self.assertEqual(self.ctl.acquisitions, 0)
        self.assertFalse(self.server.stopping)

    def test_listing_and_status_never_acquire_model(self):
        for path in ['/v1/models','/status','/health']:
            with self.request(path) as response: self.assertEqual(response.status,200)
        self.assertEqual(self.ctl.acquisitions,0)
    def test_status_context_tracks_selected_model(self):
        self.ctl.selected_status={'model':'fallback','context_size':65536}
        with self.request('/status') as response:data=json.load(response)
        self.assertEqual(data['model'],'fallback')
        self.assertEqual(data['context'],65536)
        self.assertEqual(self.ctl.acquisitions,0)

    def test_status_identifies_own_controller_without_loading(self):
        with self.request('/status') as response: data=json.load(response)
        self.assertEqual(data['service'],'local-inference-provider')
        self.assertGreater(data['controller_pid'],0)
        self.assertEqual(data['context'],131072)
        self.assertEqual(self.ctl.acquisitions,0)

    def enable_catalog(self):
        from local_provider.server import create_server
        self.server.shutdown(); self.server.server_close(); self.st.join()
        llama = {'engineType':'llama.cpp', 'parameters':{
            '--alias':'fixture-llama', '--ctx-size':'32768'}}
        self.config['_models'] = {
            'fixture-model': {'profile':self.profile, 'deployment_root':'/fixture/ninfer'},
            'fixture-llama': {'profile':llama, 'deployment_root':'/fixture/llama'}}
        self.ctl.models = self.config['_models']
        self.server = create_server(self.config, self.profile, self.ctl)
        self.st = threading.Thread(target=self.server.serve_forever, daemon=True); self.st.start()
        self.base = 'http://127.0.0.1:' + str(self.server.server_port)

    def test_catalog_lists_both_models_without_acquisition(self):
        self.enable_catalog()
        with self.request('/v1/models') as response: data = json.load(response)
        self.assertEqual({item['id']:item['context_window'] for item in data['data']},
                         {'fixture-model':131072, 'fixture-llama':32768})
        self.assertEqual([item['max_model_len'] for item in data['data']], [131072,32768])
        self.assertEqual(self.ctl.acquisitions, 0)

    def test_catalog_routes_requested_model_for_every_work_path(self):
        from local_provider.server import WORK_PATHS
        self.enable_catalog()
        for path in sorted(WORK_PATHS):
            for identifier in self.config['_models']:
                with self.subTest(path=path, model=identifier):
                    with self.request(path, {'model':identifier,'messages':[]}) as response:
                        self.assertEqual(json.load(response)['fixture']['model'],identifier)
                    self.assertEqual(self.ctl.selected[-1],identifier)
        self.assertEqual(self.ctl.active,0)
        self.assertEqual(self.server.work_count,0)

    def test_status_preserves_selected_controller_profile_identity(self):
        self.enable_catalog()
        selected = self.config['_models']['fixture-llama']['profile']
        expected = {'model':'fixture-llama', 'context':32768,
                    'profile_sha256':hashlib.sha256(json.dumps(selected,sort_keys=True).encode()).hexdigest()}
        self.ctl.selected_status = expected
        for path in ['/status','/health']:
            with self.request(path) as response: status = json.load(response)
            self.assertEqual({key:status[key] for key in expected},expected)
            self.assertEqual(status['service'],'local-inference-provider')
        self.assertEqual(self.ctl.acquisitions,0)

    def test_forward_real_http_and_strip_credentials(self):
        with self.request('/v1/chat/completions',{'model':'fixture-model','messages':[]}, {'Authorization':'Bearer fixture-not-a-secret'}) as r: data=json.load(r)
        self.assertEqual(data['fixture']['model'],'fixture-model')
        self.assertIsNone(data['authorization_received']); self.assertEqual(self.ctl.acquisitions,1)
        self.assertEqual(self.ctl.active,0)
    def test_stream_sse_and_done_are_preserved(self):
        with self.request('/v1/chat/completions',{'model':'fixture-model','stream':True}) as r: text=r.read().decode()
        self.assertIn('"content":"fixture"',text);self.assertIn('data: [DONE]',text)
        self.assertEqual(self.ctl.active,0)
    def test_unknown_model_does_not_load(self):
        with self.assertRaises(urllib.error.HTTPError) as cm: self.request('/v1/chat/completions',{'model':'unknown'})
        self.assertEqual(cm.exception.code,400);self.assertEqual(self.ctl.acquisitions,0)

    def test_catalog_rejects_unknown_or_nonstring_model_before_queue_or_lease(self):
        self.enable_catalog()
        self.config['max_pending'] = 0
        self.server.work_count = 1
        try:
            for model in ['unknown',None,[],{},3]:
                with self.subTest(model=model), self.assertRaises(urllib.error.HTTPError) as error:
                    self.request('/v1/chat/completions',{'model':model})
                self.assertEqual(error.exception.code,400)
                self.assertEqual(self.server.work_count,1)
        finally:
            self.server.work_count = 0
        self.assertEqual(self.ctl.acquisitions,0)

    def test_catalog_models_share_one_queue_limit(self):
        self.enable_catalog()
        self.config['max_pending'] = 0
        self.server.work_count = 1
        try:
            for model in self.config['_models']:
                with self.subTest(model=model), self.assertRaises(urllib.error.HTTPError) as error:
                    self.request('/v1/chat/completions',{'model':model})
                self.assertEqual(error.exception.code,429)
                self.assertEqual(self.server.work_count,1)
        finally:
            self.server.work_count = 0
        self.assertEqual(self.ctl.acquisitions,0)

    @contextlib.contextmanager
    def observe_failure_order(self, terminal):
        events = []
        original_invalidate = self.ctl.invalidate
        def invalidate():
            events.append(('invalidate', self.ctl.active))
            original_invalidate()
        handler = self.server.RequestHandlerClass
        original_setup = getattr(handler, 'setup')
        controller = self.ctl
        class ObservedWriter:
            def __init__(self, stream): self.stream = stream
            def __getattr__(self, name): return getattr(self.stream, name)
            def write(self, data):
                if terminal in data:
                    events.append(('terminal', controller.invalidations, controller.active))
                return self.stream.write(data)
        def setup(request):
            original_setup(request)
            request.wfile = ObservedWriter(request.wfile)
        with patch.object(handler, 'setup', setup), patch.object(self.ctl, 'invalidate', invalidate), \
             patch.object(self.server.metrics, '_log', wraps=self.server.metrics._log) as logged:
            yield events
        self.assertEqual(logged.call_count, 1)
        encoded = logged.call_args.args[0]
        self.assertNotIn('fixture backend failure', encoded)
        metadata = json.loads(encoded)
        self.assertFalse(metadata['success'])
        self.assertEqual(metadata['error_type'], 'backend_error')

    def test_sse_error_200_invalidates_before_terminal_and_lease_release(self):
        for error in (True, 'typed', 'response.failed'):
            with self.subTest(error=error), self.observe_failure_order(b'data: [DONE]') as events:
                before = self.ctl.invalidations
                with self.request('/v1/chat/completions',
                                  {'model':'fixture-model','stream':True,'backend_error':error}) as response:
                    text = response.read().decode()
                self.assertIn('fixture backend failure', text)
                self.assertIn('data: [DONE]', text)
                self.assertEqual(events, [('invalidate', 1), ('terminal', before + 1, 1)])
                self.assertEqual(self.ctl.active, 0)

    def test_json_error_200_invalidates_before_response_and_lease_release(self):
        with self.observe_failure_order(b'fixture backend failure') as events:
            with self.request('/v1/chat/completions',
                              {'model':'fixture-model','backend_error':True}) as response:
                self.assertEqual(response.status, 200)
                self.assertIn('error', json.load(response))
        self.assertEqual(events, [('invalidate', 1), ('terminal', 1, 1)])
        self.assertEqual(self.ctl.active, 0)

    def test_backend_validation_400_does_not_invalidate(self):
        for stream in (False, True):
            with self.subTest(stream=stream), self.assertRaises(urllib.error.HTTPError) as error:
                self.request('/v1/chat/completions', {'model':'fixture-model','stream':stream,
                             'backend_error':True,'backend_status':400})
            self.assertEqual(error.exception.code, 400)
            self.assertIn(b'fixture backend failure', error.exception.read())
        self.assertEqual(self.ctl.invalidations, 0)
        self.assertEqual(self.ctl.active, 0)

    def test_backend_500_invalidates_before_response_completion(self):
        for stream in (False, True):
            terminal = b'data: [DONE]' if stream else b'fixture backend failure'
            with self.subTest(stream=stream), self.observe_failure_order(terminal) as events:
                before = self.ctl.invalidations
                with self.assertRaises(urllib.error.HTTPError) as error:
                    self.request('/v1/chat/completions', {'model':'fixture-model','stream':stream,
                                 'backend_error':True,'backend_status':500})
                error.exception.read()
                self.assertEqual(events, [('invalidate', 1), ('terminal', before + 1, 1)])

    def test_queued_request_reloads_after_sse_error_before_reusing_engine(self):
        from local_provider.controller import Controller
        from local_provider.server import create_server
        first_acquired, first_may_run = threading.Event(), threading.Event()
        stopping, may_stop, queued = threading.Event(), threading.Event(), threading.Event()
        generations = []
        class QueueCondition(threading.Condition):
            def wait(self, timeout=None):
                queued.set()
                return super().wait(timeout)
        class SyntheticController(Controller):
            # Exercise the real acquire/invalidate queue and lease. Only engine
            # startup/termination are synthetic: no subprocess or inference.
            resident = False
            generation = 0
            def _validate(self, profile, deployment_root): pass
            def _reap(self): pass
            def _ensure_ready(self, requested_model):
                if not self.resident:
                    self.generation += 1
                    self.resident = True
                generations.append(self.generation)
                if len(generations) == 1:
                    first_acquired.set()
                    if not first_may_run.wait(5): raise RuntimeError('fixture wait expired')
            def _stop_owned(self):
                stopping.set()
                if not may_stop.wait(5): raise RuntimeError('fixture stop expired')
                self.resident = False
        ctl = SyntheticController({**self.config, 'backend_port':self.backend.server_port},
                                  self.profile, Path('.'), Path('.'))
        ctl._condition = QueueCondition()
        setattr(ctl, 'state_dir', None)  # Keep test telemetry in memory.
        self.addCleanup(ctl.close)
        self.server.shutdown(); self.server.server_close(); self.st.join()
        self.server = create_server(self.config, self.profile, ctl)
        self.st = threading.Thread(target=self.server.serve_forever, daemon=True); self.st.start()
        self.base = 'http://127.0.0.1:' + str(self.server.server_port)
        def request(stream=False, backend_error=False):
            with self.request('/v1/chat/completions', {'model':'fixture-model','stream':stream,
                              'backend_error':backend_error}) as response:
                return response.read()
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(request, True, True)
            try:
                self.assertTrue(first_acquired.wait(3))
                second = pool.submit(request)
                self.assertTrue(queued.wait(3))
                with ctl._condition:
                    self.assertEqual(len(ctl._queue), 1)
                first_may_run.set()
                self.assertTrue(stopping.wait(3))
                with ctl._condition:
                    self.assertEqual(ctl._active, 1)
                    self.assertEqual(len(ctl._queue), 1)
                self.assertEqual(generations, [1])
                self.assertFalse(first.done())  # Completion is withheld during stop.
                self.assertFalse(second.done())
            finally:
                first_may_run.set(); may_stop.set()
            self.assertIn(b'data: [DONE]', first.result(timeout=3))
            self.assertIn(b'fixture', second.result(timeout=3))
        self.assertEqual(generations, [1, 2])
        self.assertEqual(ctl.status()['active_requests'], 0)

    def test_missing_stream_terminal_invalidates_before_release(self):
        with self.request('/v1/chat/completions',{'model':'fixture-model','stream':True,'truncate':True}) as r:text=r.read().decode()
        self.assertIn('local_provider_error',text)
        self.assertEqual(self.ctl.invalidations,1)
        self.assertEqual(self.ctl.active,0)

    def test_stream_done_is_withheld_until_declared_length_is_complete(self):
        with self.request('/v1/chat/completions',{'model':'fixture-model','stream':True,'advertise_extra':True}) as r:text=r.read().decode()
        self.assertNotIn('data: [DONE]',text)
        self.assertIn('local_provider_error',text)
        self.assertEqual(self.ctl.invalidations,1)

    def test_short_json_body_is_a_failure_not_normal_eof(self):
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.request('/v1/chat/completions',{'model':'fixture-model','premature_json':True})
        self.assertEqual(cm.exception.code,503)
        self.assertEqual(self.ctl.invalidations,1)
    def test_cross_origin_and_rebinding_host_rejected(self):
        for headers in [{'Origin':'https://untrusted.invalid'},{'Host':'untrusted.invalid'}]:
            with self.assertRaises(urllib.error.HTTPError) as cm: self.request('/v1/chat/completions',{'model':'fixture-model'},headers)
            self.assertEqual(cm.exception.code,403)
        self.assertEqual(self.ctl.acquisitions,0)
    def test_oversized_body_rejected_before_acquire(self):
        with self.assertRaises(urllib.error.HTTPError) as cm: self.request('/v1/chat/completions',{'model':'fixture-model','padding':'x'*2000})
        self.assertEqual(cm.exception.code,413);self.assertEqual(self.ctl.acquisitions,0)

if __name__=='__main__': unittest.main()
