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
    none = set(range(55, 62)) | set(range(76, 86)) | set(range(0, 4))   # landmarks lost in the blur (and on the way back into focus); the shot's start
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


def test_unscored_frames_follow_their_neighbours(gate):
    w = np.array([gate(t) for t in range(T)])
    assert np.abs(np.diff(w[70:100])).max() < 0.2, "frames with no score on the way back: no step where the scores start again"
    assert w[0] > 0.99, "no score at the shot's start: the sharp frames after it"


def test_unscored_soft_stretch_stays_off(monkeypatch):
    sc = np.full(60, -0.7)
    sc[:5] = 1.5
    monkeypatch.setattr(RE, "FOCUS_GATE", (1.05, 1.25))
    monkeypatch.setattr(RE, "_focus_r", lambda px, lm, t: float(sc[t]) if (t < 5 or 15 <= t < 22) else None)   # SUNRISE c001 p1 f242..f267
    st = types.SimpleNamespace(final=np.zeros((1, 60, 17, 3)), present=np.ones((1, 60), bool), face=np.zeros((1, 60, 68, 3), np.float32),
                               connected=lambda a, b: True)
    px = types.SimpleNamespace(sx=1.0, sy=1.0)
    w = np.array([RE._focus_w(types.SimpleNamespace(), st, 0, t, px) for t in range(60)])
    assert w[25:45].max() < 0.01, "after the soft frames, frames with no score do not come back on"
    assert np.abs(np.diff(w)).max() < 0.2


def test_long_unscored_gap_between_soft_and_sharp(monkeypatch):
    n = 200
    sc = np.where(np.arange(n) < 60, -0.7, 1.5)
    monkeypatch.setattr(RE, "FOCUS_GATE", (1.05, 1.25))
    monkeypatch.setattr(RE, "_focus_r", lambda px, lm, t: None if 40 <= t < 140 else float(sc[t]))
    st = types.SimpleNamespace(final=np.zeros((1, n, 17, 3)), present=np.ones((1, n), bool), face=np.zeros((1, n, 68, 3), np.float32),
                               connected=lambda a, b: True)
    px = types.SimpleNamespace(sx=1.0, sy=1.0)
    w = np.array([RE._focus_w(types.SimpleNamespace(), st, 0, t, px) for t in range(n)])
    assert w[:30].max() < 0.01 and w[160:].min() > 0.99 and np.abs(np.diff(w)).max() < 0.05
