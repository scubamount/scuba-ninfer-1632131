"""Real loopback boundary checks; synthetic fixtures are not model acceptance."""
import json
import threading
import unittest
import urllib.error
import urllib.request
from test_http import ControllerFixture
from local_provider.server import create_server


class SnapshotFixture:
    def snapshot(self):
        return {'session': {'requests': 7}, 'lifetime': {'requests': 11},
                'models': {}, 'recent': []}


class MetricsEndpointTests(unittest.TestCase):
    def setUp(self):
        self.controller = ControllerFixture('http://127.0.0.1:1')
        config = {'host': '127.0.0.1', 'port': 0, 'max_pending': 8,
                  'max_request_bytes': 1024, 'backend_timeout_seconds': 2}
        profile = {'name':'Fixture display warning', 'parameters': {'--model-id': 'fixture-model', '--max-context': '131072'}}
        self.server = create_server(config, profile, self.controller,
                                    metrics_store=SnapshotFixture())
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = 'http://127.0.0.1:' + str(self.server.server_port)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def test_metrics_snapshot_has_checkout_identity_without_loading(self):
        with urllib.request.urlopen(self.base + '/metrics', timeout=3) as response:
            data = json.load(response)
            self.assertEqual(response.headers['Cache-Control'], 'no-store')
        self.assertEqual(data['session']['requests'], 7)
        self.assertEqual(data['lifetime']['requests'], 11)
        self.assertEqual(data['service'], 'local-inference-provider')
        self.assertEqual(len(data['repo_id']), 64)
        self.assertEqual(self.controller.acquisitions, 0)

    def test_status_preserves_model_display_warning_and_backend_identity(self):
        with urllib.request.urlopen(self.base + '/status', timeout=3) as response:
            data = json.load(response)
        self.assertEqual(data['model_display_name'], 'Fixture display warning')
        self.assertEqual(data['engine'], 'ninfer')

    def test_metrics_preserves_origin_rejection(self):
        request = urllib.request.Request(self.base + '/metrics',
                                         headers={'Origin': 'https://external.invalid'})
        with self.assertRaises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request, timeout=3)
        self.assertEqual(error.exception.code, 403)
        self.assertEqual(self.controller.acquisitions, 0)

    def test_metrics_remains_readable_during_qualification_without_acquiring(self):
        self.server.qualification_run = 'synthetic-run'
        with urllib.request.urlopen(self.base + '/metrics', timeout=3) as response:
            self.assertEqual(json.load(response)['session']['requests'], 7)
        self.assertEqual(self.controller.acquisitions, 0)


class MetricsForwardingTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from local_provider.metrics import MetricsStore
        self.directory = tempfile.TemporaryDirectory()
        from pathlib import Path
        self.store = MetricsStore(Path(self.directory.name).resolve(), known_models=['fixture-model'])
        class MetadataBackend(BaseHTTPRequestHandler):
            def do_POST(handler):
                body = json.loads(handler.rfile.read(int(handler.headers['Content-Length'])))
                report = {'usage': {'prompt_tokens':100, 'prompt_tokens_details':{'cached_tokens':20},
                                    'completion_tokens':11, 'completion_tokens_details':{'reasoning_tokens':3}},
                          'timings': {'prompt_n':80,'prompt_ms':40,'predicted_n':11,'predicted_ms':100}}
                streaming = body.get('stream', False)
                if streaming:
                    frames = [{'choices':[{'delta':{'content':'SYNTHETIC_CONTENT_SENTINEL'}}]}, report, report]
                    payload = b''.join(b'data: '+json.dumps(event).encode()+b'\n\n' for event in frames)+b'data: [DONE]\n\n'
                else:
                    payload = json.dumps({**report, 'echo':body}).encode()
                handler.send_response(body.get('fixture_status',200))
                handler.send_header('Content-Type','text/event-stream' if streaming else 'application/json')
                handler.send_header('Content-Length',str(len(payload)+(100 if body.get('truncate') else 0)))
                handler.end_headers()
                handler.wfile.write(payload)
            def log_message(handler, format, *args):
                pass
        self.backend = ThreadingHTTPServer(('127.0.0.1',0),MetadataBackend)
        self.bt = threading.Thread(target=self.backend.serve_forever,daemon=True)
        self.bt.start()
        self.controller = ControllerFixture('http://127.0.0.1:'+str(self.backend.server_port))
        config = {'host':'127.0.0.1','port':0,'max_pending':8,'max_request_bytes':4096,'backend_timeout_seconds':2}
        profile = {'parameters':{'--model-id':'fixture-model','--max-context':'131072'}}
        self.server = create_server(config,profile,self.controller,metrics_store=self.store)
        self.st = threading.Thread(target=self.server.serve_forever,daemon=True)
        self.st.start()
        self.base = 'http://127.0.0.1:'+str(self.server.server_port)

    def tearDown(self):
        self.server.shutdown();self.server.server_close();self.st.join()
        self.backend.shutdown();self.backend.server_close();self.bt.join()
        self.store.close();self.directory.cleanup()

    def post(self, *, streaming=True, path='/v1/chat/completions', **extra):
        body = {'model':'fixture-model','messages':[{'role':'user','content':'SYNTHETIC_PROMPT_SENTINEL'}],
                'stream':streaming, **extra}
        request = urllib.request.Request(self.base+path,data=json.dumps(body).encode(),
                                         headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(request,timeout=3) as response:
            return response.read()

    def test_real_stream_collector_deduplicates_usage_and_pairs_rates(self):
        self.assertIn(b'[DONE]',self.post())
        snapshot = self.store.snapshot()
        session = snapshot['session']
        self.assertEqual((session['requests'],session['succeeded'],session['generated_tokens']),(1,1,11))
        self.assertEqual((session['prefill_tokens'],session['cached_tokens'],session['reasoning_tokens']),(80,20,3))
        self.assertEqual(session['prefill_tps'],2000)
        self.assertEqual(session['decode_tps'],100)
        self.assertEqual(snapshot['active'],[])

    def test_nonstream_keeps_raw_content_out_of_database_and_logs(self):
        from pathlib import Path
        self.post(streaming=False)
        row = self.store.snapshot()['recent'][0]
        self.assertEqual(row['generated_tokens'],11)
        self.assertIsNone(row['ttft_s'])
        retained = b''.join(path.read_bytes() for path in Path(self.directory.name).iterdir() if path.is_file())
        self.assertNotIn(b'SYNTHETIC_PROMPT_SENTINEL',retained)
        self.assertNotIn(b'SYNTHETIC_CONTENT_SENTINEL',retained)

    def test_storage_failure_marks_permanent_history_gap(self):
        from pathlib import Path
        from unittest.mock import patch
        from local_provider.metrics import MetricsStore
        with patch.object(self.store, '_record', side_effect=OSError('synthetic failure')):
            self.post(streaming=False)
        with urllib.request.urlopen(self.base+'/metrics',timeout=3) as response:
            snapshot=json.load(response)
        self.assertEqual(snapshot['metrics_error'],'OSError')
        self.assertTrue(snapshot['history_incomplete'])
        self.assertTrue((Path(self.directory.name)/'metrics-incomplete').is_file())
        self.post(streaming=False)
        with urllib.request.urlopen(self.base+'/metrics',timeout=3) as response:
            resumed=json.load(response)
        self.assertIsNone(resumed['metrics_error'])
        self.assertTrue(resumed['history_incomplete'])
        self.assertEqual(resumed['session']['requests'],1)
        recovered=MetricsStore(Path(self.directory.name).resolve())
        try:self.assertTrue(recovered.snapshot()['history_incomplete'])
        finally:recovered.close()

    def test_corrupt_metrics_database_keeps_identity_status_available(self):
        from pathlib import Path
        root=Path(self.directory.name).resolve()
        self.store.database.write_bytes(b'synthetic invalid sqlite database')
        self.controller.state_dir=root
        config={'host':'127.0.0.1','port':0,'max_pending':8,'max_request_bytes':1024,'backend_timeout_seconds':2}
        profile={'parameters':{'--model-id':'fixture-model','--max-context':'131072'}}
        other=create_server(config,profile,self.controller)
        worker=threading.Thread(target=other.serve_forever,daemon=True);worker.start()
        try:
            address='http://127.0.0.1:'+str(other.server_port)
            with urllib.request.urlopen(address+'/status',timeout=3) as response:
                state=json.load(response)
            self.assertEqual(state['metrics_error'],'DatabaseError')
            self.assertTrue(state['history_incomplete'])
            with self.assertRaises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(address+'/metrics',timeout=3)
            self.assertEqual(error.exception.code,503);error.exception.close()
            self.assertEqual(self.store.database.read_bytes(),b'synthetic invalid sqlite database')
        finally:other.shutdown();other.server_close();worker.join()

    def test_truncated_stream_is_failed_and_not_a_success_rate_sample(self):
        self.assertNotIn(b'[DONE]',self.post(truncate=True))
        session = self.store.snapshot()['session']
        self.assertEqual((session['requests'],session['succeeded'],session['failed']),(1,0,1))
        self.assertIsNone(session['decode_tps'])
        self.assertEqual(self.controller.invalidations,1)

    def test_backend_http_failure_keeps_bounded_error_category(self):
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.post(streaming=False, fixture_status=500)
        error.exception.close()
        # HTTP headers can reach the client before final accounting commits.
        import time
        deadline=time.monotonic()+3
        while not self.store.snapshot()['recent'] and time.monotonic()<deadline:
            time.sleep(.01)
        self.assertEqual(self.store.snapshot()['recent'][0]['error_type'],'backend_error')

    def test_counting_endpoint_does_not_increment_inference_totals(self):
        self.post(streaming=False,path='/v1/responses/input_tokens')
        self.assertEqual(self.store.snapshot()['session']['requests'],0)

    def test_completed_request_has_numeric_wall_timestamp_for_recent_table(self):
        import time
        before = time.time()
        self.post(streaming=False)
        row = self.store.snapshot()['recent'][0]
        self.assertGreaterEqual(row['completed_at'],before)
        self.assertLessEqual(row['completed_at'],time.time())


if __name__ == '__main__':
    unittest.main()
