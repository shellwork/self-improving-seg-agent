"""OS-level sandbox for executing candidate refinement programs (Linux Landlock, no root needed).

After `restrict_process()` the calling process (and its children) can
  - read files only below the Python installation (sys.prefix / sys.base_prefix) and a few system
    library directories -- NOT the project tree, the data directory, /proc, /sys or /tmp;
  - write no files at all (except /dev/null);
  - open no TCP connections, bind no TCP ports;
  - (kernel ABI >= 6) not signal processes outside the sandbox, not use abstract unix sockets.
This is the actual guard against a candidate reading annotations; the AST check in evaluator.py is only
a fast first filter that gives the agent readable error messages.

The restriction is irreversible for the process, so it must be applied in a dedicated worker process.
"""
from __future__ import annotations

import ctypes
import os
import sys

_SYS_create_ruleset, _SYS_add_rule, _SYS_restrict_self = 444, 445, 446  # x86_64 and aarch64 share these
_PR_SET_NO_NEW_PRIVS = 38
_CREATE_RULESET_VERSION = 1
_RULE_PATH_BENEATH = 1

# filesystem access rights
EXECUTE, WRITE_FILE, READ_FILE, READ_DIR = 1 << 0, 1 << 1, 1 << 2, 1 << 3
_FS_ABI1 = (1 << 13) - 1          # bits 0..12
_FS_REFER, _FS_TRUNCATE, _FS_IOCTL_DEV = 1 << 13, 1 << 14, 1 << 15
_NET_BIND_TCP, _NET_CONNECT_TCP = 1 << 0, 1 << 1
_SCOPE_ABSTRACT_UNIX, _SCOPE_SIGNAL = 1 << 0, 1 << 1

READ_ONLY = EXECUTE | READ_FILE | READ_DIR
SYSTEM_READ_DIRS = ["/usr/lib", "/usr/lib64", "/lib", "/lib64", "/usr/share/zoneinfo"]


class SandboxError(RuntimeError):
    pass


class _RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64), ("handled_access_net", ctypes.c_uint64),
                ("scoped", ctypes.c_uint64)]


class _PathBeneathAttr(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


_libc = ctypes.CDLL(None, use_errno=True)
_libc.syscall.restype = ctypes.c_long


def _syscall(*args):
    r = _libc.syscall(*args)
    if r < 0:
        e = ctypes.get_errno()
        raise SandboxError(f"landlock syscall {args[0]} failed: {os.strerror(e)}")
    return r


def abi_version() -> int:
    r = _libc.syscall(_SYS_create_ruleset, None, ctypes.c_size_t(0), ctypes.c_uint32(_CREATE_RULESET_VERSION))
    return int(r) if r > 0 else 0


def default_read_paths() -> list[str]:
    paths = {os.path.realpath(p) for p in (sys.prefix, sys.base_prefix, sys.exec_prefix)}
    paths.update(SYSTEM_READ_DIRS)
    return sorted(p for p in paths if os.path.isdir(p))


def restrict_process(read_paths: list[str] | None = None, forbidden_roots: list[str] = ()) -> int:
    """Apply the sandbox to the current process. Returns the Landlock ABI used. Fails closed."""
    abi = abi_version()
    if abi < 1:
        raise SandboxError("Landlock is not available on this kernel; refusing to run candidates unsandboxed")
    read_paths = read_paths or default_read_paths()
    for p in read_paths:  # never whitelist anything that contains the project / data tree
        rp = os.path.realpath(p)
        for f in forbidden_roots:
            rf = os.path.realpath(f)
            if rf == rp or rf.startswith(rp.rstrip("/") + "/") or rp.startswith(rf.rstrip("/") + "/"):
                raise SandboxError(f"read path {rp} overlaps forbidden root {rf}")
    fs = _FS_ABI1 | (_FS_REFER if abi >= 2 else 0) | (_FS_TRUNCATE if abi >= 3 else 0) | \
        (_FS_IOCTL_DEV if abi >= 5 else 0)
    net = (_NET_BIND_TCP | _NET_CONNECT_TCP) if abi >= 4 else 0
    scoped = (_SCOPE_ABSTRACT_UNIX | _SCOPE_SIGNAL) if abi >= 6 else 0
    attr = _RulesetAttr(fs, net, scoped)
    size = ctypes.sizeof(_RulesetAttr) if abi >= 6 else (16 if abi >= 4 else 8)
    rfd = _syscall(_SYS_create_ruleset, ctypes.byref(attr), ctypes.c_size_t(size), ctypes.c_uint32(0))
    try:
        rules = [(p, READ_ONLY) for p in read_paths] + [("/dev/null", READ_FILE | WRITE_FILE)]
        for path, access in rules:
            if not os.path.exists(path):
                continue
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                if not os.path.isdir(path):
                    access &= READ_FILE | WRITE_FILE | EXECUTE | (_FS_TRUNCATE if abi >= 3 else 0)
                pb = _PathBeneathAttr(access & fs, fd)
                _syscall(_SYS_add_rule, ctypes.c_int(rfd), ctypes.c_int(_RULE_PATH_BENEATH), ctypes.byref(pb),
                         ctypes.c_uint32(0))
            finally:
                os.close(fd)
        if _libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
            raise SandboxError("prctl(NO_NEW_PRIVS) failed")
        _syscall(_SYS_restrict_self, ctypes.c_int(rfd), ctypes.c_uint32(0))
    finally:
        os.close(rfd)
    return abi
