"""tools/regress/rg.py's compare (the PC's regression set) on small made-up files: the same result is 동일, a frame whose retouch is gone or
that jumps is 회귀, a small change of the retouch is 변화, a source that changed is 입력 바뀜; the gate passes only when nothing went back and
every change was approved from that run."""
import importlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

W, H, N = 160, 120, 8
A, B = 2, 7
BOX = (80.0, 60.0, 40.0)           # a face's centre and width: the compare looks at 0.8 of the width round the centre


def _ffmpeg():
    from contour.core import media as M
    M.configure_ffmpeg()
    return M.ffmpeg_bin()


def _write(path, frames):
    ff = _ffmpeg()
    p = subprocess.Popen([ff, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb48le", "-s", f"{W}x{H}", "-r", "24", "-i", "-",
                          "-c:v", "prores_ks", "-profile:v", "4", "-pix_fmt", "yuv444p10le", str(path)], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.astype("<u2").tobytes())
    p.stdin.close()
    assert p.wait() == 0


def _source():
    rng = np.random.default_rng(7)
    base = rng.uniform(0.25, 0.75, (H, W, 3))
    out = []
    for t in range(N):
        f = np.roll(base, t, axis=1).copy()
        out.append((f * 65535).astype(np.uint16))
    return out


def _retouch(f, amount=1.0, extra=0.0):
    g = f.astype(np.float64) / 65535
    cx, cy, wf = BOX
    r = int(0.6 * wf)
    sl = (slice(int(cy - r), int(cy + r)), slice(int(cx - r), int(cx + r)))
    tile = g[sl]
    smooth = (np.roll(tile, 1, 0) + np.roll(tile, -1, 0) + np.roll(tile, 1, 1) + np.roll(tile, -1, 1) + tile) / 5
    g[sl] = tile + amount * (smooth - tile) + extra
    return (np.clip(g, 0, 1) * 65535).astype(np.uint16)


@pytest.fixture
def rg(tmp_path, monkeypatch):
    monkeypatch.setenv("RG_ROOT", str(tmp_path))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "regress"))
    try:
        m = importlib.reload(importlib.import_module("rg"))
    finally:
        sys.path.pop(0)
    src = _source()
    _write(tmp_path / "src.mov", src)
    m._src = src
    return m


def _case(m, where: Path, frames, source, run="r1", code="tree1"):
    where.mkdir(parents=True, exist_ok=True)
    _write(where / "out.mov", frames)
    meta = dict(ok=True, case="c1", code=code, run=run, width=W, height=H, a=A, b=B, offset=0, fps=[24, 1], source=str(source),
                source_sig={"path": str(source), "bytes": 1, "mtime": 1}, boxes={"0": {str(i): list(BOX) for i in range(B - A)}}, spots=[],
                s_per_frame=1.0)
    (where / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return meta


def _approved(m):
    return [_retouch(f) for f in m._src[A:B]]


def test_same(rg, tmp_path):
    _case(rg, rg.BASE / "c1", _approved(rg), tmp_path / "src.mov", run="r0")
    _case(rg, rg.RUNS / "r1" / "c1", _approved(rg), tmp_path / "src.mov")
    r = rg.compare_case(rg._ffmpeg(), "c1", "r1", "baseline")
    assert r["verdict"] == "동일", r
    assert r["align"]["shift"] == 0


def test_retouch_gone_on_a_frame(rg, tmp_path):
    _case(rg, rg.BASE / "c1", _approved(rg), tmp_path / "src.mov", run="r0")
    fr = _approved(rg)
    fr[2] = rg._src[A + 2].copy()                    # f4: no retouch (보정 풀림)
    _case(rg, rg.RUNS / "r1" / "c1", fr, tmp_path / "src.mov")
    r = rg.compare_case(rg._ffmpeg(), "c1", "r1", "baseline")
    assert r["verdict"] == "회귀", r
    assert any("f4" in n and "빠지거나" in n for n in r["notes"]), r["notes"]


def test_small_change(rg, tmp_path):
    _case(rg, rg.BASE / "c1", _approved(rg), tmp_path / "src.mov", run="r0")
    fr = [_retouch(f, amount=0.9) for f in rg._src[A:B]]
    _case(rg, rg.RUNS / "r1" / "c1", fr, tmp_path / "src.mov")
    r = rg.compare_case(rg._ffmpeg(), "c1", "r1", "baseline")
    assert r["verdict"] == "변화", r


def test_spill(rg, tmp_path):
    _case(rg, rg.BASE / "c1", _approved(rg), tmp_path / "src.mov", run="r0")
    fr = []
    for f in _approved(rg):
        g = f.copy()
        g[:30, :] = np.clip(g[:30, :].astype(np.int32) + 3000, 0, 65535).astype(np.uint16)    # the top of the picture changed: far from the face
        fr.append(g)
    _case(rg, rg.RUNS / "r1" / "c1", fr, tmp_path / "src.mov")
    r = rg.compare_case(rg._ffmpeg(), "c1", "r1", "baseline")
    assert r["verdict"] == "회귀", r
    assert any("얼굴 밖" in n for n in r["notes"]), r["notes"]


def test_source_changed(rg, tmp_path):
    m0 = _case(rg, rg.BASE / "c1", _approved(rg), tmp_path / "src.mov", run="r0")
    m1 = _case(rg, rg.RUNS / "r1" / "c1", _approved(rg), tmp_path / "src.mov")
    m1["source_sig"] = dict(m0["source_sig"], bytes=2)
    (rg.RUNS / "r1" / "c1" / "meta.json").write_text(json.dumps(m1), encoding="utf-8")
    assert rg.compare_case(rg._ffmpeg(), "c1", "r1", "baseline")["verdict"] == "입력 바뀜"


def test_gate(rg, tmp_path):
    (rg.RUNS / "r1").mkdir(parents=True)
    rep = {"code": "tree1", "cases": [{"case": "c1", "verdict": "동일"}, {"case": "c2", "verdict": "변화"}]}
    (rg.RUNS / "r1" / "report.json").write_text(json.dumps(rep), encoding="utf-8")
    assert not rg.gate("r1")                         # c2 changed and nobody approved it
    (rg.BASE / "c2").mkdir(parents=True)
    (rg.BASE / "c2" / "meta.json").write_text(json.dumps({"run": "r1"}), encoding="utf-8")
    assert rg.gate("r1")                             # approved from this run
    rep["cases"].append({"case": "c3", "verdict": "회귀"})
    (rg.RUNS / "r1" / "report.json").write_text(json.dumps(rep), encoding="utf-8")
    assert not rg.gate("r1")
    rec = json.loads((rg.PASSED / "tree1.json").read_text(encoding="utf-8"))
    assert rec["regressed"] == ["c3 회귀"] and not rec["passed"]


def test_cases_file():
    """Every case names a project of the file, a range, and constants the file defines."""
    p = Path(__file__).resolve().parents[1] / "tools" / "regress" / "cases.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    ids = [c["id"] for c in d["cases"]]
    assert len(ids) == len(set(ids))
    from contour.core.params import PARAMS
    keys = {p_.key for p_ in PARAMS}
    from contour.retouch import engine as EN
    for c in d["cases"]:
        assert c["project"] in d["projects"], c
        assert 0 <= c["frames"][0] < c["frames"][1], c
        for k in c.get("consts", []):
            assert k in d["consts"], c
        for vals in c.get("vals", {}).values():
            assert set(vals) <= keys, (c["id"], set(vals) - keys)
        if c.get("preset"):
            assert c["preset"] in d["presets"], c
    for name, pre in d.get("presets", {}).items():
        assert set(pre.get("amounts", {})) <= keys, (name, set(pre.get("amounts", {})) - keys)
    for name, cs in d["consts"].items():
        for k in cs:
            assert hasattr(EN, k), (name, k)


def test_one_frame_patch(rg, tmp_path):
    _case(rg, rg.BASE / "c1", _approved(rg), tmp_path / "src.mov", run="r0")
    fr = _approved(rg)
    g = fr[2].astype(np.int32)
    g[50:70, 70:90] += 2500                          # f4: a patch on one frame only (튐)
    fr[2] = np.clip(g, 0, 65535).astype(np.uint16)
    _case(rg, rg.RUNS / "r1" / "c1", fr, tmp_path / "src.mov")
    r = rg.compare_case(rg._ffmpeg(), "c1", "r1", "baseline")
    assert r["verdict"] == "회귀", r
    assert any("f4" in n and "튐" in n for n in r["notes"]), r["notes"]


def test_strength_swing(rg, tmp_path):
    _case(rg, rg.BASE / "c1", _approved(rg), tmp_path / "src.mov", run="r0")
    fr = _approved(rg)
    fr[2] = _retouch(rg._src[A + 2], amount=0.7)     # f4 weaker, though more than the floor for 보정 풀림
    _case(rg, rg.RUNS / "r1" / "c1", fr, tmp_path / "src.mov")
    r = rg.compare_case(rg._ffmpeg(), "c1", "r1", "baseline")
    assert r["verdict"] == "회귀", r
    assert any("세기" in n for n in r["notes"]), r["notes"]


def test_sheet(rg, tmp_path):
    """A sheet: a row a person (원본 | 승인 | 새 결과 | 차이 x8); a source of the cut's own colour space (log) goes through its view."""
    import cv2
    _case(rg, rg.BASE / "c1", _approved(rg), tmp_path / "src.mov", run="r0")
    m = _case(rg, rg.RUNS / "r1" / "c1", [_retouch(f, amount=0.9) for f in rg._src[A:B]], tmp_path / "src.mov")
    out = tmp_path / "s.jpg"
    rg.sheet(rg._ffmpeg(), "c1", "r1", "baseline", 1, out)
    img = cv2.imread(str(out))
    assert img is not None and img.shape[0] == 480 and img.shape[1] >= 4 * 400
    seen = []
    from contour.core import colour as CO

    class Stub:
        def to_display(self, rgb, vs):
            seen.append(vs.input_cs)
            return rgb
    m["view"] = {"input_cs": "ARRI LogC4", "display": "", "view": ""}
    (rg.RUNS / "r1" / "c1" / "meta.json").write_text(json.dumps(m), encoding="utf-8")
    real = CO.manager
    CO.manager = lambda *a, **k: Stub()
    try:
        rg.sheet(rg._ffmpeg(), "c1", "r1", "baseline", 1, out)
    finally:
        CO.manager = real
    assert seen and seen[0] == "ARRI LogC4"


def test_person_protected_now(rg, tmp_path):
    """A person the new code protects (a late focus check) while the approved result retouched it: 변화 with a note, not 회귀."""
    m0 = _case(rg, rg.BASE / "c1", _approved(rg), tmp_path / "src.mov", run="r0")
    m0["roles"] = {"0": ["target", ""]}
    (rg.BASE / "c1" / "meta.json").write_text(json.dumps(m0), encoding="utf-8")
    m1 = _case(rg, rg.RUNS / "r1" / "c1", [f.copy() for f in rg._src[A:B]], tmp_path / "src.mov")     # no retouch at all
    m1["roles"] = {"0": ["protect", "defocus"]}
    (rg.RUNS / "r1" / "c1" / "meta.json").write_text(json.dumps(m1), encoding="utf-8")
    r = rg.compare_case(rg._ffmpeg(), "c1", "r1", "baseline")
    assert r["verdict"] == "변화", r
    assert any("p0" in n and "defocus" in n for n in r["notes"]), r["notes"]


def test_protected_in_both_is_same(rg, tmp_path):
    """A person protected in the approved result too (no roles written then) does not make a same result a change."""
    _case(rg, rg.BASE / "c1", _approved(rg), tmp_path / "src.mov", run="r0")
    m1 = _case(rg, rg.RUNS / "r1" / "c1", _approved(rg), tmp_path / "src.mov")
    m1["roles"] = {"0": ["target", ""], "1": ["protect", ""]}
    (rg.RUNS / "r1" / "c1" / "meta.json").write_text(json.dumps(m1), encoding="utf-8")
    assert rg.compare_case(rg._ffmpeg(), "c1", "r1", "baseline")["verdict"] == "동일"
