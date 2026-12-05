"""(12/05) a render whose frame runs out of memory makes that frame again in low mode and writes the same frames; one that starts with too
little memory free goes in low mode from the start, the same frames too."""
import numpy as np
import pytest

from test_body_skin import scene, body, _Recorder, B           # noqa: F401  (the analysed scene and its opened cut)


def _render(prj, cut, tr):
    from contour.core.project import OutputSettings
    from contour.warp.render import render_cut
    rec = _Recorder()
    said = []
    rep = render_cut(prj, cut, tr, OutputSettings(format="prores_422_hq", out_dir=str(prj.path) + "_out", include_audio=False),
                     ext_writer=rec, progress=lambda f, m: said.append(m))
    assert rep.frames == B.N and not rep.cancelled
    return rec.frames, rep, said


def _same(a, b):
    return len(a) == len(b) and all(all(np.array_equal(x, y) for x, y in zip(fa, fb)) for fa, fb in zip(a, b))


@pytest.fixture(params=["1", "3"], ids=["serial", "threads3"])
def threads(request, monkeypatch):
    monkeypatch.setenv("CONTOUR_RENDER_THREADS", request.param)
    return request.param


def test_out_of_memory_frame_is_made_again(scene, body, monkeypatch, threads):
    from contour.core import memguard as MG
    from contour.retouch import engine as RE
    prj, _ = scene
    cut, tr, _ = body
    monkeypatch.setattr(MG, "_setting", lambda: False)
    B.body_on(cut, skin=100, blemish=100, size=B.SPOT_SIZE)
    plain, rep0, _ = _render(prj, cut, tr)
    assert not MG.low()
    orig = RE.apply_planes
    hit = {"n": 0}

    def short(*a, **k):
        if hit["n"] < 2:                         # the first two retouches find the memory gone
            hit["n"] += 1
            raise MemoryError("Unable to allocate 380. MiB")
        return orig(*a, **k)
    monkeypatch.setattr(RE, "apply_planes", short)
    seq = iter([0.6, 0.7] + [8.0] * 10000)
    monkeypatch.setattr(MG, "wait_for", lambda need, timeout=0, tell=None, cancel=None, step=1.0: (tell and tell("메모리 부족 테스트"), True)[1])
    done, rep, said = _render(prj, cut, tr)
    assert hit["n"] == 2
    assert _same(plain, done), "the frames are the same"
    assert any("메모리 부족 대응" in w for w in rep.warnings)
    assert "메모리 부족 대응" in rep.accel
    assert not MG.low() and not MG.squeezed(), "low mode and the small caches were this render's"


def test_too_little_memory_at_the_start(scene, body, monkeypatch, threads):
    from contour.core import memguard as MG
    prj, _ = scene
    cut, tr, _ = body
    monkeypatch.setattr(MG, "_setting", lambda: False)
    B.body_on(cut, skin=100, blemish=100, size=B.SPOT_SIZE)
    plain, _, _ = _render(prj, cut, tr)
    monkeypatch.setattr(MG, "free_gb", lambda: 2.5)                 # little free: low mode from the start
    seen = {}
    from contour.core import perf as PF
    orig = PF.prep_threads

    def spy(*a, **k):
        seen["low"] = MG.low()
        return orig(*a, **k)
    monkeypatch.setattr(PF, "prep_threads", spy)
    done, rep, _ = _render(prj, cut, tr)
    assert _same(plain, done)
    assert any("메모리 부족 대응" in w and "남은 메모리 2.5 GB" in w and "한 사람" in w for w in rep.warnings)
    assert seen.get("low") is True
    assert not MG.low()
    monkeypatch.setattr(MG, "free_gb", lambda: 4.1)                 # some free (the test scene is small): fewer side by side, not low mode
    seen.clear()
    done2, rep2, _ = _render(prj, cut, tr)
    assert _same(plain, done2)
    assert any("동시 처리를 줄이고" in w for w in rep2.warnings) and seen.get("low") is False
    from contour.core import memguard as MG2
    assert not MG2.reduced(), "reduced was this render's"


def test_critical_memory_pauses_new_frames(scene, body, monkeypatch, threads):
    from contour.core import memguard as MG
    prj, _ = scene
    cut, tr, _ = body
    monkeypatch.setattr(MG, "_setting", lambda: False)
    B.body_on(cut, skin=100, blemish=100, size=B.SPOT_SIZE)
    plain, _, _ = _render(prj, cut, tr)
    calls = {"n": 0}
    lv = MG.level

    def level(free=None):
        calls["n"] += 1
        return "critical" if 3 <= calls["n"] <= 6 else lv(12.0)   # critical for a moment in the middle of the render
    monkeypatch.setattr(MG, "level", level)
    waits = []
    monkeypatch.setattr(MG, "wait_for", lambda need, timeout=0, tell=None, cancel=None, step=1.0: (waits.append(need), True)[1])
    done, rep, _ = _render(prj, cut, tr)
    assert _same(plain, done)
    assert waits and "대기" in rep.accel and any("메모리 부족 대응" in w for w in rep.warnings)
