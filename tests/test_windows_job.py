"""Job ownership checks; native process-lifetime assertions run only on Windows."""
import importlib
import importlib.util
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
from concurrent.futures import ThreadPoolExecutor


class ProcessJobTests(unittest.TestCase):
    def test_ensure_is_once_per_process_even_with_concurrent_controllers(self):
        from local_provider import windows_job
        with mock.patch.object(windows_job, '_process_job', None, create=True), \
                mock.patch.object(windows_job, '_process_job_pid', None, create=True), \
                mock.patch.object(windows_job, 'Job') as factory:
            with ThreadPoolExecutor(max_workers=8) as workers:
                results = list(workers.map(lambda _: windows_job.ensure_process_job(), range(32)))
            self.assertEqual(results, [None] * 32, 'do not expose a closable lifetime job')
            factory.assert_called_once_with()
            factory.return_value._bind_current_process.assert_called_once_with()
            factory.return_value.close.assert_not_called()
            self.assertIs(windows_job._process_job, factory.return_value)
            self.assertEqual(windows_job._process_job_pid, os.getpid())

    def test_failed_binding_closes_empty_job_and_allows_retry(self):
        from local_provider import windows_job
        with mock.patch.object(windows_job, '_process_job', None, create=True), \
                mock.patch.object(windows_job, '_process_job_pid', None, create=True), \
                mock.patch.object(windows_job, 'Job') as factory:
            candidate = factory.return_value
            candidate._owns_current_process = False
            candidate._bind_current_process.side_effect = OSError('assignment refused')
            with self.assertRaisesRegex(OSError, 'assignment refused'):
                windows_job.ensure_process_job()
            candidate.close.assert_called_once_with()
            self.assertIsNone(windows_job._process_job)
            candidate._bind_current_process.side_effect = None
            windows_job.ensure_process_job()
            self.assertEqual(factory.call_count, 2)

    def test_creation_failure_leaves_no_singleton(self):
        from local_provider import windows_job
        with mock.patch.object(windows_job, '_process_job', None), \
                mock.patch.object(windows_job, '_process_job_pid', None), \
                mock.patch.object(windows_job, 'Job', side_effect=OSError('creation refused')):
            with self.assertRaisesRegex(OSError, 'creation refused'):
                windows_job.ensure_process_job()
            self.assertIsNone(windows_job._process_job)
            self.assertIsNone(windows_job._process_job_pid)

    def test_private_binding_uses_only_current_process_pseudo_handle(self):
        from local_provider import windows_job
        job = object.__new__(windows_job.Job)
        job._lock = threading.RLock()
        job._handle = 123
        job._owns_current_process = False
        job._kernel = mock.Mock()
        job._kernel.GetCurrentProcess.return_value = -1
        job._kernel.AssignProcessToJobObject.return_value = 1
        job._bind_current_process()
        job._bind_current_process()
        job._kernel.AssignProcessToJobObject.assert_called_once_with(123, -1)
        job._kernel.GetCurrentProcess.assert_called_once_with()
        job._kernel.OpenProcess.assert_not_called()
        job._kernel.CloseHandle.assert_not_called()
        self.assertTrue(job._owns_current_process)

    def test_binding_failure_keeps_empty_job_safe_to_close(self):
        from local_provider import windows_job
        job = object.__new__(windows_job.Job)
        job._lock = threading.RLock()
        job._handle = 123
        job._owns_current_process = False
        job._kernel = mock.Mock()
        job._kernel.AssignProcessToJobObject.return_value = 0
        with mock.patch.object(ctypes, 'WinError', return_value=OSError('native failure'), create=True), \
                mock.patch.object(ctypes, 'get_last_error', return_value=5, create=True):
            with self.assertRaisesRegex(OSError, 'native failure'):
                job._bind_current_process()
        self.assertFalse(job._owns_current_process)
        job.close()
        job._kernel.CloseHandle.assert_called_once_with(123)
        self.assertIsNone(job._handle)

    def test_current_process_job_cannot_be_closed_by_engine_unload(self):
        from local_provider import windows_job
        # No native handles here: exercise the safety guard without binding the
        # test runner itself to a kill-on-close job. Engine unload must never
        # close/disarm the process-lifetime job, even if handed it accidentally.
        job = object.__new__(windows_job.Job)
        job._lock = threading.RLock()
        job._handle = 123
        job._owns_current_process = True
        job._kernel = mock.Mock()
        with self.assertRaisesRegex(RuntimeError, 'process lifetime'):
            job.close()
        job._kernel.CloseHandle.assert_not_called()


ROOT = Path(__file__).resolve().parent.parent
SLEEPER = 'import time; time.sleep(120)'
CONTROLLER = '''
import json
from pathlib import Path
import subprocess
import sys
import time
import ctypes
from local_provider import windows_job

assert windows_job.ensure_process_job() is None
job = windows_job._process_job
assert windows_job.ensure_process_job() is None
assert windows_job._process_job is job
# Closing an individual engine must never close the process-lifetime job. Even
# accidental direct use is rejected instead of killing this helper process.
try:
    job.close()
except RuntimeError:
    pass
else:
    raise AssertionError('lifetime job was closable')
job._kernel.GetHandleInformation.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
job._kernel.GetHandleInformation.restype = ctypes.c_int
flags = ctypes.c_uint32()
assert job._kernel.GetHandleInformation(job._handle, ctypes.byref(flags))
assert flags.value & 1 == 0
# Deliberately permit inheritable handles: the job must itself be non-inheritable.
child = subprocess.Popen([sys.executable, '-c', sys.argv[2]], close_fds=False)
try:
    # Deliberately NO Job.assign(child.pid): Windows must inherit membership
    # atomically, before a controller could die between Popen and assignment.
    ready = Path(sys.argv[1])
    pending = ready.with_suffix('.tmp')
    pending.write_text(json.dumps({'pid': child.pid, 'job_inheritable': bool(flags.value & 1)}), encoding='utf-8')
    pending.replace(ready)
    time.sleep(120)
finally:
    if child.poll() is None:
        child.terminate()
    child.wait(timeout=10)
'''


def stop_fixture(process):
    if process.poll() is None:
        process.terminate()
    process.wait(timeout=10)


class PlatformSafetyTests(unittest.TestCase):
    def test_module_import_is_platform_safe(self):
        self.assertIsNotNone(importlib.util.find_spec('local_provider.windows_job'))
        module = importlib.import_module('local_provider.windows_job')
        self.assertTrue(callable(module.Job))
        # Execute a fresh module without touching this process's singleton.
        spec = importlib.util.spec_from_file_location('job_import_probe', module.__file__)
        fresh = importlib.util.module_from_spec(spec)
        with mock.patch.object(ctypes, 'WinDLL', create=True) as load_dll:
            spec.loader.exec_module(fresh)
        load_dll.assert_not_called()
        self.assertIsNone(fresh._process_job)

    @unittest.skipIf(os.name == 'nt', 'non-Windows constructor guard')
    def test_constructor_refuses_non_windows(self):
        from local_provider.windows_job import Job
        with self.assertRaises(OSError):
            Job()


class StructureLayoutTests(unittest.TestCase):
    @unittest.skipUnless(ctypes.sizeof(ctypes.c_void_p) == 8, '64-bit Windows ABI')
    def test_extended_limits_have_windows_64_bit_layout(self):
        from local_provider import windows_job
        basic = windows_job._JOBOBJECT_BASIC_LIMIT_INFORMATION
        extended = windows_job._JOBOBJECT_EXTENDED_LIMIT_INFORMATION
        self.assertEqual(ctypes.sizeof(basic), 64)
        self.assertEqual(basic.LimitFlags.offset, 16)
        self.assertEqual(basic.MinimumWorkingSetSize.offset, 24)
        self.assertEqual(basic.Affinity.offset, 48)
        self.assertEqual(ctypes.sizeof(windows_job._IO_COUNTERS), 48)
        self.assertEqual(ctypes.sizeof(extended), 144)
        self.assertEqual(extended.IoInfo.offset, 64)
        self.assertEqual(extended.ProcessMemoryLimit.offset, 112)
        self.assertEqual(extended.PeakJobMemoryUsed.offset, 136)
        info = windows_job._PROCESS_BASIC_INFORMATION
        self.assertEqual(ctypes.sizeof(info), 48)
        self.assertEqual(info.InheritedFromUniqueProcessId.offset, 40)


@unittest.skipUnless(os.name == 'nt', 'requires actual Windows Job Objects')
class NativeJobTests(unittest.TestCase):
    def setUp(self):
        self.kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        self.kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        self.kernel.OpenProcess.restype = ctypes.c_void_p
        self.kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        self.kernel.WaitForSingleObject.restype = ctypes.c_uint32
        self.kernel.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        self.kernel.TerminateProcess.restype = ctypes.c_int
        self.kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        self.kernel.CloseHandle.restype = ctypes.c_int
        self.kernel.GetHandleInformation.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        self.kernel.GetHandleInformation.restype = ctypes.c_int

    def sleeper(self):
        child = subprocess.Popen([sys.executable, '-c', SLEEPER])
        self.addCleanup(stop_fixture, child)
        return child

    def retain_child_handle(self, pid):
        # Retain this exact process object until after exit; never probe a reused PID.
        handle = self.kernel.OpenProcess(0x00100000 | 0x0001, False, pid)
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        return handle

    def close_child_handle(self, handle):
        if self.kernel.WaitForSingleObject(handle, 0) == 0x102:
            if not self.kernel.TerminateProcess(handle, 1):
                raise ctypes.WinError(ctypes.get_last_error())
            self.assertEqual(self.kernel.WaitForSingleObject(handle, 10000), 0)
        if not self.kernel.CloseHandle(handle):
            raise ctypes.WinError(ctypes.get_last_error())

    def test_close_kills_only_assigned_child_and_is_idempotent(self):
        from local_provider.windows_job import Job
        job = Job()
        self.addCleanup(job.close)
        flags = ctypes.c_uint32()
        self.assertTrue(self.kernel.GetHandleInformation(job._handle, ctypes.byref(flags)))
        self.assertEqual(flags.value & 1, 0, 'job handle must not be inherited')
        assigned, unrelated = self.sleeper(), self.sleeper()
        job.assign(assigned.pid)
        job.close()
        assigned.wait(timeout=10)
        self.assertIsNone(unrelated.poll(), 'unassigned process must survive')
        job.close()
        with self.assertRaises(RuntimeError):
            job.assign(unrelated.pid)
        self.assertIsNone(unrelated.poll())

    def test_rejects_current_dead_and_invalid_processes(self):
        from local_provider.windows_job import Job
        job = Job()
        self.addCleanup(job.close)
        with self.assertRaises(ValueError):
            job.assign(os.getpid())
        for pid in (0, -1, 1 << 32, True):
            with self.subTest(pid=pid), self.assertRaises(ValueError):
                job.assign(pid)
        dead = self.sleeper()
        stop_fixture(dead)
        with self.assertRaises(OSError):
            job.assign(dead.pid)

    def test_abrupt_controller_exit_kills_inherited_child_without_assign(self):
        from local_provider.windows_job import Job
        unrelated = self.sleeper()
        scratch = ROOT / 'state' / 'test-temp'
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='windows-job-', dir=scratch) as directory:
            ready = Path(directory) / 'ready.json'
            with (Path(directory) / 'controller.log').open('w', encoding='utf-8') as log:
                helper = subprocess.Popen(
                    [sys.executable, '-c', CONTROLLER, str(ready), SLEEPER],
                    cwd=ROOT, stdout=log, stderr=log,
                )
                child_handle = None
                try:
                    deadline = time.monotonic() + 15
                    while not ready.exists() and helper.poll() is None and time.monotonic() < deadline:
                        time.sleep(0.02)
                    self.assertTrue(ready.exists(), 'controller failed before readiness; inspect fixture log')
                    ownership = json.loads(ready.read_text(encoding='utf-8'))
                    pid = ownership['pid']
                    self.assertFalse(ownership['job_inheritable'])
                    child_handle = self.retain_child_handle(pid)
                    self.assertEqual(self.kernel.WaitForSingleObject(child_handle, 0), 0x102)
                    self.assertIsNone(helper.poll())
                    # This grandchild belongs to the disposable controller, not to us.
                    job = Job()
                    try:
                        with self.assertRaises(ValueError):
                            job.assign(pid)
                    finally:
                        job.close()
                    self.assertEqual(self.kernel.WaitForSingleObject(child_handle, 0), 0x102)
                    helper.terminate()  # Only our owned helper; no interpreter-wide kill.
                    helper.wait(timeout=10)
                    self.assertEqual(self.kernel.WaitForSingleObject(child_handle, 10000), 0)
                    self.assertIsNone(unrelated.poll(), 'unrelated fixture must survive controller death')
                finally:
                    try:
                        stop_fixture(helper)
                    finally:
                        # Release inherited fixture-file handles before removing
                        # the temporary directory, including on a failing test.
                        if child_handle is not None:
                            self.close_child_handle(child_handle)


if __name__ == '__main__':
    unittest.main()
