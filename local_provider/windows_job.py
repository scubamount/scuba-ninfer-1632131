"""Windows-only process-lifetime ownership with atomic child job inheritance.

Importing this module never loads a Windows DLL or creates a job. Call
ensure_process_job() before any controller Popen: normal Windows CreateProcess
inheritance then assigns children before they run, with no post-spawn race.
The lifetime job is unnamed and non-inheritable; only the controller holds its
handle, so controller death closes the last handle and kills its descendants.
"""
import ctypes
import os
import threading


_process_job_lock = threading.Lock()
_process_job = None
_process_job_pid = None


def ensure_process_job():
    """Bind this controller process once; retain its job until process death.

    One dedicated daemon process owns its engine children. Model idle/unload and
    individual Controller.close() must NEVER close/disarm this job: its members
    include the controller itself. Deliberately return no closable ownership
    object and register no atexit cleanup; the kernel closes the handle on exit.

    https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects
    Windows 11 supports nesting inside an external parent's job. Neither this
    job nor child creation requests breakaway from that job hierarchy.
    """
    global _process_job, _process_job_pid
    with _process_job_lock:
        pid = os.getpid()
        if _process_job is not None and _process_job_pid == pid:
            return
        candidate = Job()
        try:
            candidate._bind_current_process()
        except BaseException:
            # Assignment failure leaves an empty job. Never close a job whose
            # assignment succeeded, even if an asynchronous exception follows.
            if not candidate._owns_current_process:
                candidate.close()
            raise
        _process_job = candidate
        _process_job_pid = pid


# Fixed-width Windows types also make layout inspection safe on non-Windows hosts.
_DWORD = ctypes.c_uint32
_LONG = ctypes.c_int32
_HANDLE = ctypes.c_void_p
_SIZE_T = ctypes.c_size_t


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ('PerProcessUserTimeLimit', ctypes.c_int64),
        ('PerJobUserTimeLimit', ctypes.c_int64),
        ('LimitFlags', _DWORD),
        ('MinimumWorkingSetSize', _SIZE_T),
        ('MaximumWorkingSetSize', _SIZE_T),
        ('ActiveProcessLimit', _DWORD),
        ('Affinity', _SIZE_T),
        ('PriorityClass', _DWORD),
        ('SchedulingClass', _DWORD),
    ]


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in (
        'ReadOperationCount', 'WriteOperationCount', 'OtherOperationCount',
        'ReadTransferCount', 'WriteTransferCount', 'OtherTransferCount',
    )]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ('BasicLimitInformation', _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ('IoInfo', _IO_COUNTERS),
        ('ProcessMemoryLimit', _SIZE_T),
        ('JobMemoryLimit', _SIZE_T),
        ('PeakProcessMemoryUsed', _SIZE_T),
        ('PeakJobMemoryUsed', _SIZE_T),
    ]


class _PROCESS_BASIC_INFORMATION(ctypes.Structure):
    _fields_ = [
        ('ExitStatus', _LONG),
        ('PebBaseAddress', ctypes.c_void_p),
        ('AffinityMask', _SIZE_T),
        ('BasePriority', _LONG),
        ('UniqueProcessId', _SIZE_T),
        ('InheritedFromUniqueProcessId', _SIZE_T),
    ]


class Job:
    """One unnamed, non-inheritable kill-on-close job.

    assign(pid) accepts only a live direct child of this Python process. The
    caller must supply the PID of its retained Popen, never a discovered PID.
    Ownership checks and assignment use the same retained process handle, not a
    process-name lookup or a snapshot that could race PID reuse.
    """

    def __init__(self):
        if os.name != 'nt':
            raise OSError('Windows Job Objects require Windows')
        self._lock = threading.RLock()
        self._handle = None
        self._owns_current_process = False
        self._kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        self._ntdll = ctypes.WinDLL('ntdll', use_last_error=True)
        kernel = self._kernel
        kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
        kernel.CreateJobObjectW.restype = _HANDLE
        kernel.SetHandleInformation.argtypes = [_HANDLE, _DWORD, _DWORD]
        kernel.SetHandleInformation.restype = ctypes.c_int
        kernel.SetInformationJobObject.argtypes = [_HANDLE, ctypes.c_int, ctypes.c_void_p, _DWORD]
        kernel.SetInformationJobObject.restype = ctypes.c_int
        kernel.OpenProcess.argtypes = [_DWORD, ctypes.c_int, _DWORD]
        kernel.OpenProcess.restype = _HANDLE
        kernel.WaitForSingleObject.argtypes = [_HANDLE, _DWORD]
        kernel.WaitForSingleObject.restype = _DWORD
        kernel.AssignProcessToJobObject.argtypes = [_HANDLE, _HANDLE]
        kernel.AssignProcessToJobObject.restype = ctypes.c_int
        kernel.GetCurrentProcess.argtypes = []
        kernel.GetCurrentProcess.restype = _HANDLE
        kernel.CloseHandle.argtypes = [_HANDLE]
        kernel.CloseHandle.restype = ctypes.c_int
        self._ntdll.NtQueryInformationProcess.argtypes = [
            _HANDLE, ctypes.c_int, ctypes.c_void_p, _DWORD, ctypes.POINTER(_DWORD),
        ]
        self._ntdll.NtQueryInformationProcess.restype = _LONG
        self._ntdll.RtlNtStatusToDosError.argtypes = [_LONG]
        self._ntdll.RtlNtStatusToDosError.restype = _DWORD

        # NULL security attributes already prohibit inheritance. Explicitly
        # clearing HANDLE_FLAG_INHERIT defends that lifetime-critical property.
        self._handle = kernel.CreateJobObjectW(None, None)
        if not self._handle:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            if not kernel.SetHandleInformation(self._handle, 1, 0):
                raise ctypes.WinError(ctypes.get_last_error())
            limits = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            limits.BasicLimitInformation.LimitFlags = 0x00002000  # KILL_ON_JOB_CLOSE
            if not kernel.SetInformationJobObject(
                self._handle, 9, ctypes.byref(limits), ctypes.sizeof(limits),
            ):
                raise ctypes.WinError(ctypes.get_last_error())
        except BaseException:
            self.close()
            raise

    def _bind_current_process(self):
        """Private lifetime factory operation, never an arbitrary-PID API."""
        with self._lock:
            if self._handle is None:
                raise RuntimeError('Cannot bind a process to a closed job')
            if self._owns_current_process:
                return
            process = self._kernel.GetCurrentProcess()  # Pseudo-handle; do not close.
            # Arm the close guard before the syscall: closing after successful
            # assignment would terminate this process, including on interruption.
            self._owns_current_process = True
            if not self._kernel.AssignProcessToJobObject(self._handle, process):
                self._owns_current_process = False
                raise ctypes.WinError(ctypes.get_last_error())

    def assign(self, pid):
        """Assign a live owned child, raising rather than leaving it unowned.

        NtQueryInformationProcess(ProcessBasicInformation) reports the parent
        on the opened process object itself. A direct-child check deliberately
        rejects the controller, ancestors, siblings, and other controllers'
        children. The controller must terminate/wait its Popen on any failure.
        """
        with self._lock:
            if self._handle is None:
                raise RuntimeError('Cannot assign a process to a closed job')
            if type(pid) is not int or not 0 < pid <= 0xffffffff or pid == os.getpid():
                raise ValueError('Expected the PID of an owned child process')
            # PROCESS_TERMINATE | PROCESS_SET_QUOTA | PROCESS_QUERY_INFORMATION
            # | SYNCHRONIZE. These rights apply only to the exact supplied PID.
            process = self._kernel.OpenProcess(0x00100501, False, pid)
            if not process:
                raise ctypes.WinError(ctypes.get_last_error())
            try:
                result = self._kernel.WaitForSingleObject(process, 0)
                if result == 0xffffffff:
                    raise ctypes.WinError(ctypes.get_last_error())
                if result != 0x00000102:  # WAIT_TIMEOUT means still running.
                    raise OSError('Owned child is no longer running')
                info = _PROCESS_BASIC_INFORMATION()
                length = _DWORD()
                status = self._ntdll.NtQueryInformationProcess(
                    process, 0, ctypes.byref(info), ctypes.sizeof(info), ctypes.byref(length),
                )
                if status < 0:
                    raise ctypes.WinError(self._ntdll.RtlNtStatusToDosError(status))
                if length.value != ctypes.sizeof(info):
                    raise OSError('Unexpected process ownership information size')
                if info.UniqueProcessId != pid or info.InheritedFromUniqueProcessId != os.getpid():
                    raise ValueError('Process is not a direct child of this controller')
                if not self._kernel.AssignProcessToJobObject(self._handle, process):
                    raise ctypes.WinError(ctypes.get_last_error())
            finally:
                if not self._kernel.CloseHandle(process):
                    raise ctypes.WinError(ctypes.get_last_error())

    def close(self):
        """Close once; Windows terminates any processes still assigned to it."""
        with self._lock:
            if self._owns_current_process:
                raise RuntimeError('Current-process job must remain open for process lifetime')
            if self._handle is not None:
                if not self._kernel.CloseHandle(self._handle):
                    raise ctypes.WinError(ctypes.get_last_error())
                self._handle = None
