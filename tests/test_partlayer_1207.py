"""12/07 (지시서 §2 부위 레이어): a layer a model (SAM 3.1's and the student's apart, the state saying who made it); what a render needs and the
layer does not hold (a damaged file, a larger range, a person added) found and made alone; the student with faces lost (free) does not call SAM
3.1's whole-picture finder on itself: SAM 3.1 looks where it is here, else those frames are kept as not looked at."""
import json

import numpy as np
import pytest

from contour.track import partlayer as PL

N = 10


class Store:
    has_face = True

    def __init__(self, pids=(3,)):
        self.pids = np.array(pids)
        self.face = np.zeros((len(pids), N, 68, 3), np.float32)


class Px:
    w, h, n, sx, sy = 640, 480, N, 1.0, 1.0

    def frame(self, t):
        return np.zeros((480, 640, 3), np.uint8)


class Cut:
    name = "c1"


class Tr:
    def __init__(self, pids=(3,)):
        self.store = Store(pids)
        self.proxy = Px()
        self.cut = Cut()
        self.project = None


def finder(model):
    class F:
        MODEL = model

        def __init__(self):
            self.stats = dict(crops=0, encode_s=0.0, find_s=0.0)

        def parts_many(self, rgb, boxes):
            self.stats["crops"] += len(boxes)
            out = []
            for _ in boxes:
                m = np.zeros((len(PL.PHRASES), PL.KEEP, PL.KEEP), np.uint8)
                m[0, 60:220, 60:220] = 255 if model == "student" else 200
                out.append(m)
            return out
    return F()


@pytest.fixture
def layer(tmp_path, monkeypatch):
    cs = np.tile(np.array([[320.0, 240.0]], np.float32), (N, 1))
    ss = np.full(N, 160.0, np.float32)
    ss[6] = np.nan                       # 9 frames with the face, one without
    monkeypatch.setattr(PL, "face_boxes", lambda st, p, k: (cs, ss))
    monkeypatch.setenv("DIAP_PARTS_DIR", str(tmp_path))
    monkeypatch.setattr(PL, "DATA_FILE", tmp_path / "phrases.npz")
    (tmp_path / "phrases.npz").write_bytes(b"x")
    return tmp_path


def test_each_model_its_own_layer(layer, monkeypatch):
    tr = Tr()
    monkeypatch.setattr(PL, "part_model", lambda: "sam31")
    PL.build(tr, finder=finder("sam31"))
    monkeypatch.setattr(PL, "part_model", lambda: "student")
    assert not PL.has(tr), "the student's layer is not there yet"
    PL.build(tr, finder=finder("student"))
    assert json.loads((layer / "c1" / "state.json").read_text())["model"] == "sam31"
    assert json.loads((layer / "c1_student" / "state.json").read_text())["model"] == "student"
    assert PL.has(tr) and int(PL.get(tr, 3, 2)[1][0].max()) == 255
    monkeypatch.setattr(PL, "part_model", lambda: "sam31")
    assert PL.has(tr) and int(PL.get(tr, 3, 2)[1][0].max()) == 200, "the preview and the render read the layer of the model in use"


def test_missing_frames_people_and_damage(layer, monkeypatch):
    monkeypatch.setattr(PL, "part_model", lambda: "sam31")
    tr = Tr(pids=(3, 5))
    PL.build(tr, finder=finder("sam31"), persons={3}, frames=range(0, 5))
    assert PL.missing(tr, {3}, range(0, 5)) == []
    assert set(PL.missing(tr, {3}, range(0, 8))) == {(5, 3), (7, 3)}, "the range made larger (frame 6 has no face: not missing)"
    assert (2, 5) in PL.missing(tr, {3, 5}, range(0, 5)), "a person added"
    f = layer / "c1" / "000002.npz"
    f.write_bytes(f.read_bytes()[:100])
    assert (2, 3) in PL.missing(tr, {3}, range(0, 5)), "a damaged file"
    r = PL.build(tr, finder=finder("sam31"), persons={3, 5}, frames=sorted({t for t, _ in PL.missing(tr, {3, 5}, range(0, 8))}))
    assert PL.missing(tr, {3, 5}, range(0, 8)) == [] and r["crops"] == 3 + 7      # (person 3: 2 again, 5, 7; person 5: 0..4, 5, 7)


def test_the_student_with_lost_faces(layer, monkeypatch):
    """(지시서: 정상 포즈 9개, 랜드마크 없는 프레임 1개, free=True, PartNet: AttributeError) no SAM 3.1 here: the frame is kept as not looked at"""
    monkeypatch.setattr(PL, "part_model", lambda: "student")
    monkeypatch.setattr(PL, "ready", lambda: False)
    tr = Tr()
    r = PL.build(tr, finder=finder("student"), free=True)
    assert r["crops"] == 9 and r["free"] == 0
    with np.load(str(layer / "c1_student" / "000006.npz")) as z:
        assert "u3" in z.files
    st = json.loads((layer / "c1_student" / "state.json").read_text())
    assert st["made_by"] == {"parts": "student", "free": "none"}


def test_hybrid_asks_sam_only_where_the_student_is_unsure(monkeypatch, layer):
    """(지시서 §5, opt-in 'hybrid') the student's answer where it is sure, SAM 3.1's where it is not; its own layer folder"""
    sure = np.zeros((len(PL.PHRASES), PL.KEEP, PL.KEEP), np.uint8)
    sure[:, :100] = 255                                    # 0 / 255: sure
    unsure = np.full((len(PL.PHRASES), PL.KEEP, PL.KEEP), 140, np.uint8)
    calls = []

    class Stu:
        def __init__(self, *a):
            pass

        def parts_many(self, rgb, boxes):
            return [sure.copy() if b[0] == 0 else unsure.copy() for b in boxes]

    class Sam:
        def parts(self, rgb, box):
            calls.append(tuple(box))
            return np.full_like(sure, 7)
    import contour.learn.partnet as PN
    monkeypatch.setattr(PN, "PartStudent", Stu)
    monkeypatch.setattr(PL, "PartFinder", Sam)
    h = PL.HybridFinder()
    out = h.parts_many(np.zeros((10, 10, 3), np.uint8), [(0, 0, 50), (5, 5, 50)])
    assert int(out[0].max()) == 255 and int(out[1].max()) == 7 and calls == [(5, 5, 50)] and h.stats["sam"] == 1
    assert PL.sureness(sure) == 1.0 and PL.sureness(unsure) < PL.HYBRID_SURE
    assert PL.dir_for(Tr(), "hybrid").name == "c1_hybrid"
