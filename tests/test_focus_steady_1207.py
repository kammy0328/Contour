"""12/07 (the user: 초점이 맞았다가 안 맞았다가 맞는 인물 - 보정이 들어갔다 풀렸다 들어가면 안 되고 자연스럽게 이어져야): the focus gate's weight
over a shot that goes in focus, out and in again: no frame-to-frame jump, a frame or two judged soft (or sharp) alone does not move it, frames
whose face could not be scored (lost in the blur) go by their neighbours."""
import types

import numpy as np
import pytest

from contour.retouch import engine as RE

T = 120


def series():
    s = np.full(T, 1.5)                       # sharp
    s[40:80] = -0.6                           # out of focus
    s[15] = -0.8                              # one frame judged soft alone (a blink, motion blur)
    s[60] = 1.6                               # one frame judged sharp in the soft stretch
    return s


@pytest.fixture
def gate(monkeypatch):
    sc = series()
    none = set(range(55, 62))                 # landmarks lost in the blur
    monkeypatch.setattr(RE, "FOCUS_GATE", (1.05, 1.25))
    monkeypatch.setattr(RE, "_focus_r", lambda px, lm, t: None if t in none else float(sc[t]))
    st = types.SimpleNamespace(final=np.zeros((1, T, 17, 3)), present=np.ones((1, T), bool), face=np.zeros((1, T, 68, 3), np.float32),
                               connected=lambda a, b: True)
    px = types.SimpleNamespace(sx=1.0, sy=1.0)
    return lambda t: RE._focus_w(types.SimpleNamespace(), st, 0, t, px)


def test_in_out_in_runs_on_smoothly(gate):
    w = np.array([gate(t) for t in range(T)])
    assert w[:10].min() > 0.99 and w[100:].min() > 0.99, "in focus: the whole retouch"
    assert w[50:70].max() < 0.01, "out of focus (with the frames lost in the blur and the one judged sharp): none"
    assert np.abs(np.diff(w)).max() < 0.2, "no jump from one frame to the next"
    assert w[13:18].min() > 0.99, "one frame judged soft alone does not take it off"
    down = w[25:55]
    assert np.all(np.diff(down) <= 1e-9) and np.sum((down > 0.05) & (down < 0.95)) >= 6, "fades out over several frames"


def test_old_behaviour_switch(gate, monkeypatch):
    monkeypatch.setattr(RE, "FOCUS_STEADY", 0)
    w = np.array([gate(t) for t in range(T)])
    assert w[15] < 0.99 and np.abs(np.diff(w)).max() > 0.5, "frames t-1..t+1 alone (before 12/07) jump"
