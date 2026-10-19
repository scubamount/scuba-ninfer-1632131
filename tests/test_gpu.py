"""GPU telemetry parser/cache and bounded fixture process; no real GPU required."""
import io
import json
import subprocess
import sys
import threading
import unittest
from unittest.mock import patch


def collect(gpu):
    """Only tests wait for the asynchronous sampler; HTTP never does."""
    gpu.snapshot()
    worker = gpu._worker
    if worker is not None:
        worker.join(4)
        if worker.is_alive():
            raise AssertionError('sampler did not quiesce')
    return gpu.snapshot()


class GpuTests(unittest.TestCase):
    def test_first_poll_never_waits_for_optional_gpu_query(self):
        from local_provider.gpu import GpuTelemetry
        import time
        gpu = GpuTelemetry()
        release = threading.Event()
        def query():
            release.wait(.3)
            return b'0, 100, 1, 99\n'
        with patch.object(gpu, '_query', side_effect=query):
            started = time.monotonic()
            try:
                gpu.snapshot()
                self.assertLess(time.monotonic() - started, .1)
            finally:
                release.set()
                worker = getattr(gpu, '_worker', None)
                if worker is not None:
                    worker.join(2)

    def test_numeric_devicewide_snapshot_cached_and_copied(self):
        from local_provider.gpu import GpuTelemetry
        clock = [0.0]
        gpu = GpuTelemetry(clock=lambda: clock[0])
        with patch.object(gpu, '_query', return_value=b'0, 16376, 1000, 15376\n') as query:
            first = collect(gpu)
            self.assertEqual((first['total_mib'], first['used_mib'], first['free_mib']),
                             (16376, 1000, 15376))
            self.assertEqual(first['scope'], 'device-wide; not model attribution')
            first['devices'].clear()
            clock[0] += 1
            self.assertEqual(len(gpu.snapshot()['devices']), 1)
            self.assertEqual(query.call_count, 1)
            clock[0] += 2
            collect(gpu)
            self.assertEqual(query.call_count, 2)

    def test_sample_age_stays_paired_when_poll_interleaves_publication(self):
        from local_provider.gpu import GpuTelemetry
        clock = [0.0]

        class InterleavedTelemetry(GpuTelemetry):
            observe_publication = False
            observed = None

            def __setattr__(self, name, value):
                if name == '_sample' and self.observe_publication:
                    # Poll immediately before the sample reference is replaced.
                    # Separate timestamp publication would already be visible.
                    self.observed = self.snapshot()
                super().__setattr__(name, value)

        gpu = InterleavedTelemetry(clock=lambda: clock[0])
        with patch.object(gpu, '_query', side_effect=(
                b'0, 100, 1, 99\n', b'0, 100, 2, 98\n')):
            collect(gpu)
            clock[0] = 100.0
            gpu.observe_publication = True
            fresh = collect(gpu)
        assert gpu.observed is not None
        self.assertEqual((gpu.observed['used_mib'], gpu.observed['age_seconds']),
                         (1, 100.0))
        self.assertEqual((fresh['used_mib'], fresh['age_seconds']), (2, 0.0))

    def test_sample_age_stays_paired_when_refresh_interleaves_snapshot_copy(self):
        from local_provider.gpu import GpuTelemetry
        import copy
        clock = [0.0]
        gpu = GpuTelemetry(clock=lambda: clock[0])
        with patch.object(gpu, '_query', side_effect=(
                b'0, 100, 1, 99\n', b'0, 100, 2, 98\n')):
            collect(gpu)
            clock[0] = 100.0
            # Keep snapshot from launching a worker; publish synchronously at
            # the exact point where it has captured the old sample reference.
            gpu._next_query = float('inf')
            deepcopy = copy.deepcopy

            def refresh_during_copy(sample):
                copied = deepcopy(sample)
                self.assertTrue(gpu._lock.acquire(blocking=False))
                gpu._refresh()
                return copied

            with patch('local_provider.gpu.copy.deepcopy', side_effect=refresh_during_copy):
                stale = gpu.snapshot()
            fresh = gpu.snapshot()
        self.assertEqual((stale['used_mib'], stale['age_seconds']), (1, 100.0))
        self.assertEqual((fresh['used_mib'], fresh['age_seconds']), (2, 0.0))

    def test_invalid_failed_or_unsupported_queries_are_unknown_not_zero(self):
        from local_provider.gpu import GpuTelemetry
        for output in (b'', b'0, N/A, 1, 2\n', b'0, 100, -1, 101\n',
                       b'0, 100, 101, 0\n', b'0, 100, 1, nan\n',
                       b'0, 100, 1, 99\n0, 100, 1, 99\n', b'private secret\n', b'x'*8193):
            with self.subTest(output=output[:40]):
                gpu = GpuTelemetry()
                with patch.object(gpu, '_query', return_value=output):
                    data = collect(gpu)
                self.assertIsNone(data['total_mib'])
                self.assertIsNone(data['free_mib'])
                self.assertIsNone(data['used_mib'])
                self.assertIsNone(data['sampled_at'])
                self.assertNotIn('private', json.dumps(data))
        gpu = GpuTelemetry()
        with patch.object(gpu, '_query', side_effect=FileNotFoundError('private')) as query:
            self.assertEqual(collect(gpu)['error_code'], 'unavailable')
            self.assertEqual(gpu.snapshot()['error_code'], 'unavailable')
            self.assertEqual(query.call_count, 1)

    def test_multiple_devices_are_not_summed_into_one_capacity(self):
        from local_provider.gpu import GpuTelemetry
        gpu = GpuTelemetry()
        with patch.object(gpu, '_query', return_value=b'0, 100, 1, 99\n1, 200, 2, 198\n'):
            data = collect(gpu)
        self.assertEqual(len(data['devices']), 2)
        self.assertIsNone(data['total_mib'])
        self.assertEqual(data['devices'][1]['free_mib'], 198)

    def test_real_cpu_sampler_fixture_is_reaped_on_timeout_and_output_is_capped(self):
        from local_provider.gpu import GpuTelemetry
        real_popen = subprocess.Popen
        children = []
        code = ["print('0, 100, 1, 99')"]
        def spawn(command, **kwargs):
            kwargs.pop('creationflags', None)
            child = real_popen([sys.executable, '-c', code[0]], **kwargs)
            children.append(child)
            return child
        with patch('local_provider.gpu.sys.platform', 'win32'), patch(
                'local_provider.gpu.subprocess.Popen', side_effect=spawn):
            self.assertEqual(collect(GpuTelemetry())['free_mib'], 99)
            code[0] = 'import time; time.sleep(30)'
            self.assertIsNone(collect(GpuTelemetry())['free_mib'])
            code[0] = "print('x' * 20000)"
            self.assertIsNone(collect(GpuTelemetry())['free_mib'])
        self.assertTrue(all(child.poll() is not None for child in children))
        self.assertTrue(all(child.stdout is not None and child.stdout.closed for child in children))

    def test_descendant_retaining_stdout_times_out_without_publishing_stale_counters(self):
        from local_provider.gpu import GpuTelemetry
        real_popen = subprocess.Popen
        children = []
        clock = [0.0]
        gpu = GpuTelemetry(clock=lambda: clock[0])
        # The direct child exits, but its descendant keeps stdout open until
        # this test releases stdin. No GPU, driver, or external utility is used.
        code = [
            "import subprocess, sys; "
            "subprocess.Popen([sys.executable, '-c', "
            "'import sys; sys.stdin.buffer.read()']); "
            "print('0, 100, 1, 99', flush=True)"
        ]
        def spawn(command, **kwargs):
            kwargs.pop('creationflags', None)
            kwargs['stdin'] = subprocess.PIPE
            child = real_popen([sys.executable, '-c', code[0]], **kwargs)
            children.append(child)
            return child
        with patch('local_provider.gpu.sys.platform', 'win32'), patch(
                'local_provider.gpu.subprocess.Popen', side_effect=spawn):
            try:
                gpu.snapshot()
                worker = gpu._worker
                assert worker is not None
                worker.join(1.6)
                self.assertIsNotNone(children[0].poll(), 'direct child must have exited')
                self.assertFalse(worker.is_alive(), 'pipe drain exceeded query deadline')
                data = gpu.snapshot()
                self.assertEqual(data['error_code'], 'unavailable')
                self.assertIsNone(data['sampled_at'])
                self.assertIsNone(data['age_seconds'])
                self.assertTrue(children[0].stdout.closed)
                self.assertEqual(gpu._next_query, 2)
                code[0] = "print('0, 100, 1, 99')"
                clock[0] = 3
                self.assertEqual(collect(gpu)['free_mib'], 99)
            finally:
                for child in children:
                    child.stdin.close()  # Release the descendant, including on RED.
                if gpu._worker is not None:
                    gpu._worker.join(3)
        self.assertTrue(all(child.stdout.closed for child in children))

    def test_concurrent_poll_returns_unknown_instead_of_waiting_or_spawning(self):
        from local_provider.gpu import GpuTelemetry
        entered, release = threading.Event(), threading.Event()
        gpu = GpuTelemetry()
        def query():
            entered.set()
            release.wait(2)
            return b'0, 100, 1, 99\n'
        with patch.object(gpu, '_query', side_effect=query) as run:
            worker = threading.Thread(target=gpu.snapshot)
            worker.start()
            try:
                self.assertTrue(entered.wait(1))
                self.assertIsNone(gpu.snapshot()['total_mib'])
                self.assertEqual(run.call_count, 1)
            finally:
                release.set()
                worker.join(2)
                if gpu._worker is not None:
                    gpu._worker.join(2)
        self.assertFalse(worker.is_alive())

    def test_subprocess_timeout_and_output_read_are_bounded_and_private(self):
        from local_provider.gpu import GpuTelemetry
        gpu = GpuTelemetry()
        class Child:
            def __init__(self):
                self.stdout = io.BytesIO(b'0, 100, 1, 99\n')
                self.returncode = 0
                self.killed = False
            def wait(self, timeout=None):
                if not self.killed:
                    raise subprocess.TimeoutExpired('private command', timeout or 0)
                return 0
            def kill(self): self.killed = True
            def poll(self): return 0 if self.killed else None
        child = Child()
        with patch('local_provider.gpu.sys.platform', 'win32'), patch(
                'local_provider.gpu.subprocess.Popen', return_value=child) as popen, patch(
                'local_provider.gpu._pipe_reader', return_value=lambda size: b''):
            self.assertIsNone(collect(gpu)['total_mib'])
            self.assertTrue(child.killed)
            kwargs = popen.call_args.kwargs
            self.assertEqual(kwargs['stderr'], subprocess.DEVNULL)
            self.assertEqual(kwargs['stdin'], subprocess.DEVNULL)
            self.assertFalse(kwargs.get('shell', False))
            self.assertIn('--query-gpu=index,memory.total,memory.used,memory.free', popen.call_args.args[0])
            self.assertTrue(child.stdout.closed)


if __name__ == '__main__':
    unittest.main()
