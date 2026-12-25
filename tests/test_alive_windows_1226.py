"""12/26: on Windows a program that cannot be asked (access denied) counts as running; only one that is not there is gone. The look for spots
removes at once what a program that is gone left in the temporary folder, and must not take a running render's frames for that."""
import ctypes
import os

from contour.track import matte_rev as MR


class _K32:
    def __init__(self, handle, exit_code=259, ok=1):
        self.handle, self.exit_code, self.ok, self.closed = handle, exit_code, ok, []

    def OpenProcess(self, access, inherit, pid):
        assert access == 0x1000 and inherit is False
        return self.handle

    def GetExitCodeProcess(self, h, ref):
        ref._obj.value = self.exit_code
        return self.ok

    def CloseHandle(self, h):
        self.closed.append(h)


def _windows(monkeypatch, k32, last_error):
    monkeypatch.setattr(os, "name", "nt")
    monkeypatch.setattr(ctypes, "WinDLL", lambda name, use_last_error=False: k32, raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: last_error, raising=False)


def test_a_program_that_runs(monkeypatch):
    k = _K32(handle=77)
    _windows(monkeypatch, k, 0)
    assert MR._alive(4321) is True and k.closed == [77]


def test_a_program_that_ended(monkeypatch):
    k = _K32(handle=77, exit_code=0)
    _windows(monkeypatch, k, 0)
    assert MR._alive(4321) is False and k.closed == [77]


def test_no_such_program(monkeypatch):
    _windows(monkeypatch, _K32(handle=0), 87)          # ERROR_INVALID_PARAMETER: no program of this number
    assert MR._alive(4321) is False


def test_a_program_that_cannot_be_asked_runs(monkeypatch):
    _windows(monkeypatch, _K32(handle=0), 5)           # ERROR_ACCESS_DENIED
    assert MR._alive(4321) is True


def test_what_cannot_be_asked_at_all_counts_as_running(monkeypatch):
    monkeypatch.setattr(os, "name", "nt")

    def boom(*a, **k):
        raise OSError("no kernel32")
    monkeypatch.setattr(ctypes, "WinDLL", boom, raising=False)
    assert MR._alive(4321) is True
