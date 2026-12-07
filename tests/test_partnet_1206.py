"""(12/06) The part student (learn/partnet.py): a small network taught by SAM 3.1's part layers. partlayer.part_model picks who makes a new part
layer (the student when it is shipped, SAM 3.1 when asked for and downloaded), make_finder gives it, and build records which one made the layer.
The student answers as SAM 3.1's finder does: uint8 (10, KEEP, KEEP) per box."""
import json

import numpy as np
import pytest


def _student(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from contour.learn import partnet as PN
    torch.manual_seed(0)
    m = PN.build(False)
    p = tmp_path / "partnet_v1.onnx"
    r = PN.export(m, str(p))
    assert r["ok"], r
    return p


def test_the_student_answers_as_the_finder(tmp_path):
    from contour.learn import partnet as PN
    from contour.track import partlayer as PL
    st = PN.PartStudent(str(_student(tmp_path)), providers=["CPUExecutionProvider"])
    rgb = np.random.default_rng(1).integers(0, 255, (360, 640, 3), dtype=np.uint8)
    out = st.parts_many(rgb, [(100, 40, 200), (-30, -30, 120), (500, 200, 300)])     # boxes running past the picture are cropped as the finder's
    assert len(out) == 3 and all(o.shape == (len(PL.PHRASES), PL.KEEP, PL.KEEP) and o.dtype == np.uint8 for o in out)
    assert st.parts(rgb, (100, 40, 200)).shape == out[0].shape
    assert st.stats["crops"] == 4 and st.MODEL == "student"


def test_the_crop_is_black_past_the_picture():
    from contour.learn import partnet as PN
    rgb = np.full((100, 100, 3), 200, np.uint8)
    c = PN.crop(rgb, (-50, 0, 100), size=64)
    assert c.shape == (64, 64, 3)
    assert c[:, :28].max() == 0 and c[:, 36:].min() == 200


def test_part_model_picks_sam_when_downloaded_else_the_student(tmp_path, monkeypatch):
    from contour.track import partlayer as PL
    monkeypatch.delenv("DIAP_PART_MODEL", raising=False)
    monkeypatch.setattr(PL, "STUDENT_FILE", tmp_path / "none.onnx")
    monkeypatch.setattr(PL, "ready", lambda: True)
    assert PL.part_model() == "sam31"                       # no student
    p = tmp_path / "s.onnx"
    p.write_bytes(b"x")
    monkeypatch.setattr(PL, "STUDENT_FILE", p)
    assert PL.part_model() == "sam31" and PL.can_build()   # auto: SAM 3.1 while it is there
    monkeypatch.setenv("DIAP_PART_MODEL", "student")
    assert PL.part_model() == "student"                     # asked for
    monkeypatch.delenv("DIAP_PART_MODEL")
    monkeypatch.setattr(PL, "ready", lambda: False)
    assert PL.part_model() == "student" and PL.can_build()  # SAM 3.1 not downloaded: the student
    monkeypatch.setattr(PL, "STUDENT_FILE", tmp_path / "none.onnx")
    assert not PL.can_build()


def test_build_with_the_student_records_it(tmp_path, monkeypatch):
    """partlayer.build with the student as its finder: the layer's frames are written as with SAM 3.1 and state.json says who made them; no free
    faces (the student cannot look over a whole picture)."""
    from contour.track import partlayer as PL

    class Store:
        has_face = True
        pids = np.array([3])
        face = np.zeros((1, 6, 68, 3), np.float32)

    n = 6
    cs = np.tile(np.array([[320.0, 240.0]], np.float32), (n, 1))
    ss = np.full(n, 160.0, np.float32)
    ss[4] = np.nan                                   # a frame without the face: no free look with the student
    monkeypatch.setattr(PL, "face_boxes", lambda st, p, k: (cs, ss))

    class Px:
        w, h, n, sx, sy = 640, 480, 6, 1.0, 1.0

        def frame(self, t):
            return np.zeros((480, 640, 3), np.uint8)

    class Cut:
        name = "c1"

    class Tr:
        store = Store()
        proxy = Px()
        cut = Cut()
        project = None

    class Student:
        MODEL = "student"

        def __init__(self):
            self.stats = dict(crops=0, encode_s=0.0, find_s=0.0)

        def parts_many(self, rgb, boxes):
            self.stats["crops"] += len(boxes)
            out = []
            for _ in boxes:
                m = np.zeros((len(PL.PHRASES), PL.KEEP, PL.KEEP), np.uint8)
                m[0, 60:220, 60:220] = 255
                out.append(m)
            return out

    monkeypatch.setenv("DIAP_PARTS_DIR", str(tmp_path))
    tr = Tr()
    r = PL.build(tr, finder=Student(), free=True)
    st = json.loads((tmp_path / "c1_student" / "state.json").read_text(encoding="utf-8"))     # (12/07: the student's layer in a folder of its own)
    assert st["model"] == "student" and r["crops"] == 5 and r["free"] == 0 and r["filled"] == 0
    assert PL.has(tr)


def test_the_shipped_student_runs():
    """The part student shipped with the app (weights kept in fp16, worked in fp32): ten parts in 0..1 at the input's size."""
    from contour.track import partlayer as PL
    if not PL.student_ready():
        pytest.skip("no student in this tree")
    import onnxruntime as ort
    s = ort.InferenceSession(str(PL.STUDENT_FILE), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).normal(0, 1, (1, 3, 320, 320)).astype(np.float32)
    o = s.run(None, {"image": x})[0]
    assert o.shape == (1, len(PL.PHRASES), 320, 320) and np.isfinite(o).all() and 0 <= o.min() and o.max() <= 1
