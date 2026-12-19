"""(1.27.1, the user 11/27: the delivery's checks made by the app after every render) core.renderqa: the file, the frames in their places, the faces'
retouch frame by frame, what changes on one frame only."""
import subprocess
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from contour.core import media as MD
from contour.core import renderqa as RQ


def _frames(n=8, H=90, W=160, shift=2, seed=3):
    rng = np.random.default_rng(seed)
    base = cv2.GaussianBlur(rng.uniform(40, 220, (H, W + n * shift + 10)).astype(np.float32), (0, 0), 2.0)
    return [np.ascontiguousarray(base[:, 10 + i * shift:10 + i * shift + W]) for i in range(n)]


def test_a_blink_of_one_frame_is_found_and_a_steady_retouch_is_not():
    src = _frames()
    assert RQ.one_frame_changes(src, [s.copy() for s in src]) == []
    steady = [s + 5.0 for s in src]                              # the same retouch on every frame
    assert RQ.one_frame_changes(src, steady) == []
    blink = [s.copy() for s in src]
    blink[4][20:40, 60:100] += 8.0
    got = RQ.one_frame_changes(src, blink)
    assert [g["t"] for g in got] == [4]
    assert 60 <= got[0]["x"] <= 100 and 20 <= got[0]["y"] <= 40 and got[0]["level"] > 4


def test_each_flow_between_two_frames_is_made_once_and_the_findings_are_the_same(monkeypatch):
    """(1.38.5) the check of frame t and of frame t+1 ask for the same two flows: made once, with the findings of making them every time."""
    src = _frames(n=9)
    out = [s + 5.0 for s in src]
    out[3][20:40, 60:100] += 8.0
    out[6][50:70, 20:60] -= 9.0
    made = []
    real = RQ._flow

    def counted(a, b):
        made.append(1)
        return real(a, b)

    monkeypatch.setattr(RQ, "_flow", counted)
    got = RQ.one_frame_changes(src, out)
    n_now = len(made)

    # the way it was: every frame makes its four flows itself
    from contour.retouch import temporal as TM
    want = []
    D = [out[i] - src[i] for i in range(len(src))]
    for t in range(1, len(src) - 1):
        ds = []
        for k in (t - 1, t + 1):
            fw, bw = real(src[t], src[k]), real(src[k], src[t])
            tr = TM._trust(fw, bw, TM.STEADY_FB)
            ds.append(tr * TM._pull(D[k], fw) + (1.0 - tr) * D[t])
        a, b, c = ds[0], D[t], ds[1]
        med = np.maximum(np.minimum(a, b), np.minimum(np.maximum(a, b), c))
        r = np.abs(D[t] - med)
        m = (cv2.GaussianBlur(r, (0, 0), 1.0) > RQ.FLICK_LEVEL).astype(np.uint8)
        k_, lab, stats, cen = cv2.connectedComponentsWithStats(m, 8)
        for i in range(1, k_):
            if stats[i, cv2.CC_STAT_AREA] >= RQ.FLICK_PX:
                want.append(dict(t=int(t), px=int(stats[i, cv2.CC_STAT_AREA]), level=round(float(np.percentile(r[lab == i], 95)), 2),
                                 x=int(cen[i][0]), y=int(cen[i][1])))
    assert got == want and sorted({g["t"] for g in got}) == [3, 6]
    assert n_now == 2 * (len(src) - 1)                           # one each way between neighbours (it was 4 for every checked frame: 28)


def test_a_face_whose_retouch_falls_out_for_a_frame():
    ser = {0: [0.5, 0.52, 0.49, 0.05, 0.5, 0.51, 0.5, None, 0.48]}
    f = RQ.series_findings(ser)
    assert any(e["kind"] == "drop" and e["t"] == 3 for e in f)
    assert not any(e["t"] in (0, 1, 2, 5, 6, 8) for e in f)
    assert RQ.series_findings({1: [0.05, 0.06, 0.05, None, 0.04]}) == [], "a face hardly retouched at all has nothing to fall out"


def test_face_series_reads_the_boxes():
    src = _frames(3)
    out = [s.copy() for s in src]
    out[1][10:20, 10:20] += 4.0
    ser = RQ.face_series(src, out, {7: [(10, 10, 20, 20), (10, 10, 20, 20), None]})
    assert ser[7][0] == 0.0 and ser[7][1] == pytest.approx(4.0, abs=0.01) and ser[7][2] is None


def _write(path, frames):
    H, W = frames[0].shape
    p = subprocess.Popen([MD.ffmpeg_bin(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{W}x{H}", "-framerate", "24000/1001",
                          "-i", "-", "-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le", str(path)], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.clip(f + 0.5, 0, 255).astype(np.uint8).tobytes())
    p.stdin.close()
    assert p.wait() == 0


def test_check_of_a_file(tmp_path):
    src = _frames(10, 96, 160)
    _write(tmp_path / "src.mov", src)
    out = [s.copy() for s in src]
    out[5][20:50, 60:110] += 12.0
    _write(tmp_path / "ok.mov", src)
    _write(tmp_path / "blink.mov", out)
    _write(tmp_path / "short.mov", src[:9])
    cut = SimpleNamespace(info=MD.probe(str(tmp_path / "src.mov")), targets=lambda: [])
    prj = SimpleNamespace(cut_dir=lambda c: tmp_path / "cut")
    tr = SimpleNamespace(store=None)
    good = RQ.check(prj, cut, tr, str(tmp_path / "ok.mov"), 0, 10)
    assert good["ok"], good["problems"]
    bad = RQ.check(prj, cut, tr, str(tmp_path / "blink.mov"), 0, 10)
    assert not bad["ok"] and any("한 프레임" in p for p in bad["problems"]) and [e["t"] for e in bad["flicker"]] == [5]
    assert (tmp_path / "cut" / "qa" / "blink" / "report.json").exists() and list((tmp_path / "cut" / "qa" / "blink").glob("flicker_f00005.jpg"))
    short = RQ.check(prj, cut, tr, str(tmp_path / "short.mov"), 0, 10)
    assert any("프레임 수" in p for p in short["problems"])


def test_streaming_check_finds_what_the_whole_lists_find_1207(tmp_path):
    """(지시서 §4-1) the check reads the source and the file frame by frame: its blinks and faces' series are those of the lists read whole."""
    src = _frames(14, 96, 160)
    out = [s.copy() for s in src]
    out[4][20:50, 60:110] += 12.0
    out[9][30:60, 20:70] -= 9.0
    for t in range(14):
        out[t][10:40, 100:140] += 3.0 + 0.2 * t
    _write(tmp_path / "src.mov", src)
    _write(tmp_path / "out.mov", out)
    info = MD.probe(str(tmp_path / "src.mov"))
    cut = SimpleNamespace(info=info, targets=lambda: [])
    rep = RQ.check(SimpleNamespace(cut_dir=lambda c: tmp_path / "cut"), cut, SimpleNamespace(store=None), str(tmp_path / "out.mov"), 0, 14)
    S = RQ._read_all(info, 0, 14, 160, 96)
    O = RQ._read_all(MD.probe(str(tmp_path / "out.mov")), 0, 14, 160, 96)
    assert rep["flicker"] == RQ.one_frame_changes(S, O) and sorted({e["t"] for e in rep["flicker"]}) == [4, 9]
    assert rep["complete"] and rep["frames"] == 14


def test_a_cancelled_or_cut_short_check_is_not_passed_1207(tmp_path, monkeypatch):
    """(지시서 §4-2) cancelled, no frame, or the file read only in part: not passed, not complete."""
    src = _frames(10, 96, 160)
    _write(tmp_path / "src.mov", src)
    _write(tmp_path / "ok.mov", src)
    cut = SimpleNamespace(info=MD.probe(str(tmp_path / "src.mov")), targets=lambda: [])
    prj = SimpleNamespace(cut_dir=lambda c: tmp_path / "cut")
    tr = SimpleNamespace(store=None)
    n_ = [0]

    def stop():
        n_[0] += 1
        return n_[0] > 3
    r = RQ.check(prj, cut, tr, str(tmp_path / "ok.mov"), 0, 10, cancelled=stop)
    assert not r["ok"] and not r["complete"] and any("취소" in p for p in r["problems"])
    r = RQ.check(prj, cut, tr, str(tmp_path / "ok.mov"), 0, 0)
    assert not r["ok"] and not r["complete"]
    real = MD.FrameReader

    class Short(real):                     # the decoder stops after 6 frames of the file
        def __init__(self, info, *a, **k):
            super().__init__(info, *a, **k)
            self.k = 0
            self.short = str(getattr(info, "path", "")).endswith("ok.mov")

        def read(self):
            self.k += 1
            return None if self.short and self.k > 6 else super().read()
    monkeypatch.setattr(MD, "FrameReader", Short)
    r = RQ.check(prj, cut, tr, str(tmp_path / "ok.mov"), 0, 10)
    assert not r["ok"] and not r["complete"] and r["frames"] == 6 and any("끝까지" in p for p in r["problems"])
