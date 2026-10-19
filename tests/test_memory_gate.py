"""Synthetic sampler regression tests; these are not inference measurements."""
from datetime import datetime, timedelta, timezone
import unittest
import copy
import contextlib
import io
import json
from pathlib import Path
import tempfile
from unittest import mock
import local_provider.verification as verifier


class MemoryGateTests(unittest.TestCase):
    def setUp(self):
        self.start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        self.end = self.start + timedelta(seconds=2)
        self.limits = {'host_ram_limit_gib': 16, 'min_free_vram_mib': 512}

    def rows(self):
        return [{'utc': (self.start + timedelta(seconds=s)).isoformat(),
                 'free_vram_mib': 512, 'processes': [{'pid': 123,
                 'working_set_bytes': 2**30, 'peak_working_set_bytes': 16*2**30,
                 'private_bytes': 2**30, 'peak_pagefile_bytes': 2**30,
                 'gpu_shared_bytes': 0}]} for s in (-1, 0, 1, 2, 3)]

    def test_missing_samples_cannot_pass(self):
        self.assertTrue(callable(getattr(verifier, 'evaluate_memory', None)),
                        'Verification lacks its required memory gate')
        with self.assertRaisesRegex(RuntimeError, 'coverage'):
            verifier.evaluate_memory([], self.start, self.end, self.limits)

    def test_exact_memory_limits_pass(self):
        result = verifier.evaluate_memory(self.rows(), self.start, self.end, self.limits)
        self.assertEqual(result['host_envelope_peak_bytes'], 16*2**30)
        self.assertEqual(result['min_free_vram_mib'], 512)

    def test_each_resident_metric_one_byte_above_limit_fails(self):
        for metric in ('working_set_bytes','peak_working_set_bytes'):
            with self.subTest(metric=metric):
                rows = self.rows()
                rows[0]['processes'][0][metric] = 16*2**30+1
                with self.assertRaisesRegex(RuntimeError, 'Host-memory limit'):
                    verifier.evaluate_memory(rows, self.start, self.end, self.limits)

    def test_free_vram_one_mib_below_limit_fails(self):
        rows = self.rows()
        rows[2]['free_vram_mib'] = 511
        with self.assertRaisesRegex(RuntimeError, 'Free-VRAM limit'):
            verifier.evaluate_memory(rows, self.start, self.end, self.limits)

    def test_stale_gapped_missing_process_or_counter_evidence_fails(self):
        variants = []
        rows = self.rows(); rows.pop(); rows.pop(); rows.pop(); variants.append(rows)
        rows = self.rows(); rows[0]['utc'] = (self.start-timedelta(seconds=30)).isoformat(); del rows[1:3]; variants.append(rows)
        rows = self.rows(); rows[2]['processes'] = []; variants.append(rows)
        rows = self.rows(); rows[2]['processes'][0]['pid'] = 124; variants.append(rows)
        rows = self.rows(); rows[2]['processes'][0]['gpu_shared_bytes'] = None; variants.append(rows)
        for rows in variants:
            with self.subTest(rows=rows), self.assertRaises(RuntimeError):
                verifier.evaluate_memory(rows, self.start, self.end, self.limits)

    def test_shared_ram_upper_bound_crossing_limit_fails(self):
        rows = self.rows()
        for row in rows:
            row['processes'][0].update(working_set_bytes=15*2**30,
                peak_working_set_bytes=15*2**30, gpu_shared_bytes=2*2**30)
        with self.assertRaisesRegex(RuntimeError, 'Host-memory limit'):
            verifier.evaluate_memory(rows, self.start, self.end, self.limits)

    def test_real_main_cannot_announce_success_without_memory_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            log = root/'memory.jsonl'; log.write_text('')

            keys = {'west':'MAPLE-7319','center':'TOPAZ-2846','east':'DELTA-9052'}
            tool_message = {'role':'assistant','tool_calls':[{'id':'call_unit', 'type':'function',
                'function':{'name':'get_test_value','arguments':'{"key":"alpha"}'}}]}
            outputs = [{'content':'SWIFT_OK','timings':{}}, {'content':'42'},
                       {'content':json.dumps(keys),'usage':{'prompt_tokens':122880}}]
            console = io.StringIO()
            with mock.patch.object(verifier,'ROOT',root), mock.patch('sys.argv',['verify_server.py','--memory-log',str(log)]), \
                 mock.patch.object(verifier.urllib.request,'urlopen',return_value=io.StringIO(json.dumps({'data':[{'id':verifier.MODEL,'context_window':131072}]}))), \
                 mock.patch.object(verifier,'stream',side_effect=outputs), \
                 mock.patch.object(verifier,'post',return_value={'choices':[{'message':tool_message}]}), \
                 mock.patch.object(verifier,'long_prompt',return_value=([],122880,keys)), \
                 mock.patch.object(verifier.time,'monotonic',side_effect=[0,0,30]), \
                 mock.patch.object(verifier.time,'sleep'), contextlib.redirect_stdout(console):
                with self.assertRaisesRegex(RuntimeError,'memory coverage'):
                    verifier.main()
            self.assertNotIn('VERIFICATION COMPLETE',console.getvalue())


    def test_physical_ram_budget_reports_commit_separately(self):
        rows = self.rows()
        for row in rows:
            row['processes'][0].update(working_set_bytes=4*2**30, peak_working_set_bytes=4*2**30,
                private_bytes=17*2**30, peak_pagefile_bytes=18*2**30, gpu_shared_bytes=2**30)
        result = verifier.evaluate_memory(rows, self.start, self.end, self.limits)
        self.assertEqual(result['host_envelope_peak_bytes'], 5*2**30)
        self.assertEqual(result['process_peaks_bytes']['peak_pagefile_bytes'], 18*2**30)


if __name__ == '__main__':
    unittest.main()
