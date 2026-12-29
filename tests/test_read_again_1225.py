"""(12/25, BEEP c020 in R54: a read of the original failed once with memory short, a stage swallowed it and the frame came out other) a reader goes on
after a read error; a passing error inside a stage makes the frame again; what is left out after the last try is said."""
import ast
import os
import stat
import subprocess
import sys

import numpy as np
import pytest

from contour.core import media as M
from contour.core import memguard as MG
from test_body_skin import scene, body, B           # noqa: F401
from test_memguard_render_1205 import _render, _same


@pytest.fixture
def clip(tmp_path):
    p = str(tmp_path / "a.mov")
    subprocess.run([M.ffmpeg_bin(), "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=128x72:r=24:d=1", "-c:v", "prores_ks", "-pix_fmt", "yuv422p10le", p], check=True)
    return M.probe(p)


def _all(info, start, n):
    with M.FrameReader(info, start, n, "rgb24") as r:
        return [f[0].copy() if isinstance(f, (list, tuple)) else f.copy() for f in r]


@pytest.mark.skipif(os.name == "nt", reason="a shell script stands in for ffmpeg")
def test_reader_goes_on_after_a_read_error(clip, tmp_path, monkeypatch):
    plain = _all(clip, 3, 12)
    real, mark, nb = M.ffmpeg_bin(), tmp_path / "failed", 128 * 72 * 3
    fake = tmp_path / "ff.sh"
    fake.write_text('#!/bin/bash\nif [ ! -e "%s" ]; then touch "%s"; "%s" "$@" | head -c %d; echo "Error during demuxing: Invalid argument" >&2; exit 1; fi\nexec "%s" "$@"\n'
                    % (mark, mark, real, nb * 5 + 100, real))
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(M, "READ_AGAIN", (0.0, 0.0))
    monkeypatch.setattr(M, "ffmpeg_bin", lambda: str(fake))
    got = _all(clip, 3, 12)
    assert mark.exists() and len(got) == len(plain) == 12
    assert all(np.array_equal(a, b) for a, b in zip(plain, got))


def test_a_file_that_ends_is_not_read_again(clip, monkeypatch):
    monkeypatch.setattr(M, "READ_AGAIN", (30.0,))
    assert len(_all(clip, 20, 12)) == 4


def _stage_fails(monkeypatch, times, err):
    """a stage inside the frame's own masks fails `times` times, below a handler that goes on without it"""
    from contour.retouch import engine as RE
    orig, hit = RE._steady, {"n": 0}

    def bad(*a, **k):
        if hit["n"] < times:
            hit["n"] += 1
            raise err
        return orig(*a, **k)
    monkeypatch.setattr(RE, "_steady", bad)
    return hit


@pytest.mark.parametrize("threads", ["1", "3"])
def test_a_failed_read_inside_a_stage_makes_the_frame_again(scene, body, monkeypatch, threads):
    from contour.core.frames import FrameError
    monkeypatch.setenv("CONTOUR_RENDER_THREADS", threads)
    prj, _ = scene
    cut, tr, _ = body
    B.body_on(cut, skin=100, blemish=100, size=B.SPOT_SIZE)
    plain, _, _ = _render(prj, cut, tr)
    hit = _stage_fails(monkeypatch, 1, FrameError("원본에서 프레임 3을 읽지 못했습니다"))
    done, rep, _ = _render(prj, cut, tr)
    assert hit["n"] == 1 and _same(plain, done)
    assert not any("빠졌을" in w for w in rep.warnings)
    assert MG._strict["n"] == 0


def test_what_stays_out_is_said(scene, body, monkeypatch):
    from contour.core.frames import FrameError
    monkeypatch.setenv("CONTOUR_RENDER_THREADS", "1")
    prj, _ = scene
    cut, tr, _ = body
    B.body_on(cut, skin=100, blemish=100, size=B.SPOT_SIZE)
    _stage_fails(monkeypatch, 10 ** 9, FrameError("원본에서 프레임 3을 읽지 못했습니다"))
    _, rep, _ = _render(prj, cut, tr)
    assert any("빠졌을" in w for w in rep.warnings)


def test_other_errors_stay_with_the_stage():
    MG.strict_begin()
    try:
        try:
            raise ValueError("a stage's own")
        except Exception:
            MG.up()
        with pytest.raises(MemoryError):
            try:
                raise MemoryError()
            except Exception:
                MG.up()
    finally:
        MG.strict_end()
    try:
        raise MemoryError()
    except Exception:
        MG.up()                          # (outside a render: as ever)


@pytest.mark.parametrize("name", ["engine", "skin", "bodytone", "bodyskin", "legbruise", "eyeclean", "bodyspots", "autospots"])
def test_every_broad_handler_lets_passing_errors_up(name):
    p = os.path.join(os.path.dirname(__file__), "..", "contour", "retouch", name + ".py")
    bad = [h.lineno for h in ast.walk(ast.parse(open(p, encoding="utf-8").read())) if isinstance(h, ast.ExceptHandler)
           and (h.type is None or getattr(h.type, "id", "") == "Exception") and ast.unparse(h.body[0]) != "_up()"]
    assert not bad, bad
