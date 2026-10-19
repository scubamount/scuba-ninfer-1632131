"""Synthetic real-HTTP SSE receipts; no model inference in these tests."""
import json
from pathlib import Path
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from local_provider import verification


class StreamMetricsTests(unittest.TestCase):
    def setUp(self):
        case = self
        class Backend(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def do_POST(self):
                case.body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                case.headers = dict(self.headers)
                if self.path == '/v1/responses/input_tokens':
                    size = (len(case.body['input'][0]['content'])
                            if getattr(case,'count_chars',False) else 1234)
                    raw = json.dumps({'input_tokens':size}).encode()
                    self.send_response(200)
                    self.send_header('Content-Type','application/json')
                    self.send_header('Content-Length',str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                events = [
                    {'choices':[{'delta':{'reasoning_content':'synthetic reasoning'},'finish_reason':None}]},
                    {'choices':[{'delta':{'tool_calls':[{'index':0,'id':'call_fixture','type':'function','function':{'name':'read_fixture','arguments':'{"key":'}}]},'finish_reason':None}]},
                    {'choices':[{'delta':{'tool_calls':[{'index':0,'function':{'arguments':'"value"}'}}]},'finish_reason':None}]},
                    {'choices':[{'delta':{},'finish_reason':getattr(case,'finish','tool_calls')}],
                     'usage':{'prompt_tokens':24,'completion_tokens':12,'completion_tokens_details':{'reasoning_tokens':4}},
                     'timings':{'prompt_n':24,'cache_n':0,'predicted_n':12,'predicted_ms':12}},
                ]
                raw = ''.join('data: '+json.dumps(x)+'\n\n' for x in events).encode()+b'data: [DONE]\n\n'
                self.send_response(200)
                self.send_header('Content-Type','text/event-stream')
                self.send_header('Content-Length',str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
        self.server = ThreadingHTTPServer(('127.0.0.1',0),Backend)
        self.thread = threading.Thread(target=self.server.serve_forever,daemon=True)
        self.thread.start()
        self.old_base = verification.BASE
        verification.BASE = 'http://127.0.0.1:'+str(self.server.server_port)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
    def tearDown(self):
        verification.BASE = self.old_base
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
    def test_output_tail_requires_explicit_length_acceptance(self):
        self.finish = 'length'
        with self.assertRaises(RuntimeError):
            verification.stream([],32,Path(self.tmp.name)/'refuse-tail.sse')
        result = verification.stream([],32,Path(self.tmp.name)/'tail.sse',allow_length=True)
        self.assertEqual(result['finish_reason'],'length')

    def test_rendered_count_uses_selected_model_and_admission(self):
        count = verification.count([{'role':'user','content':'synthetic'}],
                                   model='fixture-alternate',headers={'X-Local-Qualification':'fixture-run'})
        self.assertEqual(count,1234)
        self.assertEqual(self.body['model'],'fixture-alternate')
        self.assertEqual(self.headers['X-Local-Qualification'],'fixture-run')

    def test_populated_prompt_uses_selected_counter_and_distinct_document_seed(self):
        self.count_chars = True  # Synthetic monotone counter, not a tokenizer claim.
        options = {'model':'fixture-alternate','headers':{'X-Local-Qualification':'fixture-run'}}
        first,n,keys = verification.long_prompt(1500,seed=37,**options)
        second,m,_ = verification.long_prompt(1500,seed=38,**options)
        self.assertTrue(1372 <= n <= 1500)
        self.assertTrue(1372 <= m <= 1500)
        self.assertNotEqual(first[0]['content'],second[0]['content'])
        self.assertEqual(verification.count(first,**options),n)
        for name,value in keys.items():
            self.assertIn(name+' = '+value,first[0]['content'])

    def test_explicit_model_admission_and_tools_reach_real_request(self):
        tools = [{'type':'function','function':{'name':'read_fixture','parameters':{'type':'object'}}}]
        verification.stream([{'role':'user','content':'synthetic fixture'}],32,
                            Path(self.tmp.name)/'options.sse', model='fixture-alternate',
                            headers={'X-Local-Qualification':'fixture-run'},
                            extra={'tools':tools,'tool_choice':'auto'}, timeout=15)
        self.assertEqual(self.body['model'],'fixture-alternate')
        self.assertEqual(self.body['tools'],tools)
        self.assertEqual(self.headers['X-Local-Qualification'],'fixture-run')
        self.assertEqual(self.body['max_tokens'],32)
        self.assertTrue(self.body['timings_per_token'])

    def test_extra_cannot_override_measured_request_shape(self):
        for key in ('model','messages','max_tokens','stream','timings_per_token','stream_options'):
            with self.subTest(key=key), self.assertRaises(ValueError):
                verification.stream([],32,Path(self.tmp.name)/(key+'.sse'),extra={key:'fixture'})

    def test_complete_tool_call_receipt_preserves_fragments_and_reasoning(self):
        result = verification.stream([{'role':'user','content':'synthetic fixture'}],32,
                                     Path(self.tmp.name)/'tool.sse')
        self.assertEqual(result['finish_reason'],'tool_calls')
        self.assertEqual(result['tool_calls'],[{'id':'call_fixture','type':'function',
                                               'function':{'name':'read_fixture','arguments':'{"key":"value"}'}}])
        self.assertEqual(result['reasoning_content'],'synthetic reasoning')
        self.assertGreaterEqual(result['first_useful_s'],result['ttft_s'])
        self.assertEqual(result['usage']['completion_tokens'],12)


if __name__ == '__main__':
    unittest.main()
