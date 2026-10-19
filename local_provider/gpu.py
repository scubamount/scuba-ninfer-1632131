"""Optional, bounded NVIDIA device-wide telemetry. No prompts or raw output persist."""
import copy
import os
import subprocess
import sys
import threading
import time


_LIMIT = 8192


def _pipe_reader(pipe):
    """Read only ready bytes; None means no data yet, b'' means EOF.

    Windows anonymous pipes cannot be selected. PeekNamedPipe avoids blocking
    on inherited writers without spawning an uncancellable reader thread.
    """
    fd = pipe.fileno()
    if os.name != 'nt':
        os.set_blocking(fd, False)
        def read(size):
            try:
                return os.read(fd, size)
            except BlockingIOError:
                return None
    else:
        import ctypes
        import msvcrt
        from ctypes import wintypes
        peek = ctypes.WinDLL('kernel32', use_last_error=True).PeekNamedPipe
        peek.argtypes = (wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                         ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p)
        peek.restype = wintypes.BOOL
        handle = msvcrt.get_osfhandle(fd)
        def read(size):
            available = wintypes.DWORD()
            if not peek(handle, None, 0, None, ctypes.byref(available), None):
                error = ctypes.get_last_error()
                if error in (109, 232):  # Broken/closing pipe: all writers closed.
                    return b''
                raise ctypes.WinError(error)
            if available.value:
                return os.read(fd, min(size, available.value))
            return None
    return read


def unavailable():
    return {'source': 'nvidia-smi', 'scope': 'device-wide; not model attribution',
            'total_mib': None, 'used_mib': None, 'free_mib': None, 'devices': [],
            'sampled_at': None, 'age_seconds': None, 'error_code': 'unavailable'}


class GpuTelemetry:
    """At most one 1-second query per 2 seconds, failures cached too.

    Concurrent readers never wait for the sampler. Small stale samples carry
    their actual age; an unavailable sample never substitutes zeros.
    """
    def __init__(self, *, clock=time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._worker = None
        # Publish counters and their monotonic timestamp as one reference.
        # Published samples are never mutated; readers copy their captured pair.
        self._sample = (unavailable(), None)
        self._next_query = float('-inf')

    def _query(self):
        if sys.platform != 'win32':
            raise OSError('Unsupported telemetry platform')
        deadline = time.monotonic() + 1
        child = subprocess.Popen(
            ['nvidia-smi', '--query-gpu=index,memory.total,memory.used,memory.free',
             '--format=csv,noheader,nounits'], stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        try:
            assert child.stdout is not None
            read = _pipe_reader(child.stdout)
            raw = bytearray()
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired('nvidia-smi', 1)
                chunk = read(_LIMIT + 1 - len(raw))
                if chunk is None:
                    time.sleep(min(.01, remaining))
                    continue
                if not chunk:
                    break
                raw.extend(chunk)
                if len(raw) > _LIMIT:
                    raise ValueError('Oversized telemetry')
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired('nvidia-smi', 1)
            child.wait(timeout=remaining)
            if time.monotonic() > deadline:
                raise subprocess.TimeoutExpired('nvidia-smi', 1)
            if child.returncode != 0:
                raise OSError('Telemetry query failed')
            return bytes(raw)
        finally:
            try:
                if child.poll() is None:
                    child.kill()  # Only this optional sampler, never an engine/app.
                    child.wait(timeout=1)
            finally:
                if child.stdout is not None:
                    child.stdout.close()

    @staticmethod
    def _parse(raw):
        if len(raw) > _LIMIT:
            raise ValueError('Oversized telemetry')
        devices = []
        seen = set()
        for line in raw.decode('ascii').splitlines():
            columns = [value.strip() for value in line.split(',')]
            if len(columns) != 4 or any(not value.isdecimal() for value in columns):
                raise ValueError('Invalid telemetry')
            index, total, used, free = map(int, columns)
            if index in seen or total <= 0 or max(used, free) > total or used + free > total:
                raise ValueError('Invalid device counters')
            seen.add(index)
            devices.append({'index': index, 'total_mib': total, 'used_mib': used, 'free_mib': free})
        if not devices:
            raise ValueError('Missing telemetry')
        sample = unavailable()
        sample.update(devices=devices, error_code=None, sampled_at=time.time())
        # Avoid silently adding different GPUs' capacity into one device's budget.
        if len(devices) == 1:
            sample.update({key: devices[0][key] for key in ('total_mib', 'used_mib', 'free_mib')})
        return sample

    def _refresh(self):
        try:
            try:
                sample = self._parse(self._query())
            except Exception:
                sample = unavailable()
            sample_clock = self._clock() if sample['sampled_at'] is not None else None
            self._sample = (sample, sample_clock)
        finally:
            self._next_query = self._clock() + 2
            self._lock.release()

    def snapshot(self):
        now = self._clock()
        if now >= self._next_query and self._lock.acquire(blocking=False):
            if now < self._next_query:
                self._lock.release()
            else:
                # Optional driver/utility stalls must never stall identity or
                # controls, even on the first poll. One sampler owns this lock.
                self._next_query = float('inf')
                try:
                    self._worker = threading.Thread(target=self._refresh,
                        name='gpu-telemetry', daemon=True)
                    self._worker.start()
                except Exception:
                    self._sample = (unavailable(), None)
                    self._next_query = self._clock() + 2
                    self._lock.release()
        published_sample, sample_clock = self._sample
        sample = copy.deepcopy(published_sample)
        if sample['sampled_at'] is not None and sample_clock is not None:
            sample['age_seconds'] = max(0, self._clock() - sample_clock)
        return sample
