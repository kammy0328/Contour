"""The parts round a face, found on the picture itself: skin, face, hair, clothing, hand, lips, nose, ear, eye, eyebrow.

(12/03, MG SUNRISE second feedback, 29 slides: the retouch on hair, collars, lips, a nostril, a hand, a dog's nose; a bright rim along the jaw; the
neck's retouch coming and going.) The face's masks are built from the landmarks, a colour model and a face parser. On heads thrown back or in
profile against an evening sky the landmarks slide, the parser sees a silhouette and the colour of a lit collar or a fringe is the skin's own: the
masks took what was not skin and missed the neck. SAM 3.1's finder (Meta, SAM License; the same models the person matte and the clothes use) finds
each of these parts by its name on a crop round the face, landmarks or not. This layer keeps what it found, a frame and a person at a time, in the
cut's cache folder; the retouch (engine.PART_MASKS, off unless a project asks for it) makes the skin's and the neck's masks from it.

The phrases' encodings are shipped (data/sam31_text_parts.npz, tools/sam31_phrases.py), so the 700 MB text encoder is never downloaded."""
from __future__ import annotations

import json
import threading
import os
import time
from collections import OrderedDict
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import cv2
import numpy as np

VERSION = 1
PHRASES = ("skin", "face", "hair", "clothing", "hand", "lips", "nose", "ear", "eye", "eyebrow")
DATA_FILE = Path(__file__).resolve().parent / "data" / "sam31_text_parts.npz"
MODELS = ("seg_sam31", "seg_sam31_find")
REGION = 3.0            # the crop's side, of the face's size (the larger of the jaw's width and 1.2 times bridge to chin)
DOWN = 0.15             # of the crop's side: the crop sits this much below the face's middle (the neck is in)
SCORE = 0.25            # an instance the finder is at least this sure of counts
KEEP = 288              # the finder's own mask size: what is stored
MIN_FACE_PX = 40        # proxy px: smaller faces are left alone
FREE_SCORE = 0.5        # a face the finder finds on a frame where a person's landmarks are missing counts from this score
FREE_SKIN = 0.25        # ... when at least this share of it is skin (a dog's face has none)
FREE_NEAR = 90          # frames: such a face is given to the person whose landmarks were last (or are next) seen within this many frames
_LRU = 48


def _base_dir(tracker) -> Path:
    import os
    root = os.environ.get("DIAP_PARTS_DIR", "")
    if root:
        name = "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in str(getattr(tracker.cut, "name", "") or "cut"))
        return Path(root) / name
    return Path(tracker.project.cache_dir(tracker.cut)) / "parts"


def _model_of(d: Path) -> str:
    try:
        return str(json.loads(_state_file(d).read_text(encoding="utf-8")).get("model", "sam31") or "sam31")
    except Exception:
        return ""


def dir_for(tracker, model: Optional[str] = None) -> Path:
    """The cut's part layer folder for the model that makes it (model: part_model() when None): in the cut's cache folder; under DIAP_PARTS_DIR
    (a folder per cut name) when that is set (test renders that leave the project's folders alone).

    (12/07, 지시서 §2) a folder a model: SAM 3.1's in parts, the student's in parts_student. Before, a layer made by SAM 3.1 and then by the
    student (the setting changed) was one folder whose frames were SAM 3.1's and whose state said 'student'. A folder made before 12/07 by the
    other model is taken as that model's (its state.json says which)."""
    model = model or part_model()
    base = _base_dir(tracker)
    own = _model_of(base)
    if model == "student":
        alt = base.with_name(base.name + "_student")
        return base if (own == "student" and not _state_file(alt).is_file()) else alt
    if model == "hybrid":
        return base.with_name(base.name + "_hybrid")
    return base.with_name(base.name + "_sam31") if own == "student" else base


def models_missing() -> list:
    from . import models as M
    return [k for k in MODELS if not M.is_downloaded(k)]


def ready() -> bool:
    try:
        return DATA_FILE.is_file() and not models_missing()
    except Exception:
        return False


# (12/06) the part student (learn/partnet.py): a small network taught by SAM 3.1's answers, the same ten parts round a face in some tens of ms
# (SAM 3.1: about 0.7 s). Shipped with the app; used where settings.part_model says, and where SAM 3.1 is not downloaded.
STUDENT_FILE = Path(__file__).resolve().parent / "data" / "partnet_v1.onnx"


def student_ready() -> bool:
    return STUDENT_FILE.is_file()


def part_model() -> str:
    """'student' or 'sam31': which makes a new part layer. settings.part_model 'auto' (default): SAM 3.1 when downloaded, else the student
    (v1 on held-out footage: skin and face as SAM 3.1's, eyes, brows and backlit hair less sure); 'student' asks for it. DIAP_PART_MODEL overrides."""
    import os
    v = os.environ.get("DIAP_PART_MODEL", "")
    if not v:
        try:
            from ..core.settings import settings
            v = getattr(settings(), "part_model", "auto") or "auto"
        except Exception:
            v = "auto"
    if v == "student" and student_ready():
        return "student"
    if v == "hybrid" and student_ready() and ready():
        return "hybrid"
    if ready() or not student_ready():
        return "sam31"
    return "student"


def can_build() -> bool:
    """A part layer can be made now (the student shipped, or SAM 3.1 downloaded)."""
    return DATA_FILE.is_file() and (student_ready() or ready())


def make_finder():
    """The finder part_model() names."""
    m = part_model()
    if m == "student":
        from ..learn.partnet import PartStudent
        return PartStudent(str(STUDENT_FILE))
    if m == "hybrid":
        return HybridFinder()
    return PartFinder()


HYBRID_SURE = 0.85      # (12/07, j3084c) the student's sureness (mean |p - 0.5| x 2 over skin, face and hair) under which SAM 3.1 looks at the face too
_SURE_PARTS = ("skin", "face", "hair")


def sureness(m: np.ndarray) -> float:
    """How sure a part answer is: the mean of |p - 0.5| x 2 over skin, face and hair (uint8 0..255 parts as stored)."""
    p = m[[PHRASES.index(n) for n in _SURE_PARTS]].astype(np.float32) / 255.0
    return float(np.mean(np.abs(p - 0.5) * 2.0))


class HybridFinder:
    """(12/07, 지시서 §5 혼합 실행 후보; settings.part_model 'hybrid', opt-in) the student for every face, SAM 3.1 for the faces it is unsure of
    (sureness < HYBRID_SURE). On three cuts (105 faces, j3084c): SAM 3.1 looked at 23 %, 0.19 s a face against SAM 3.1's 0.79, agreement with
    SAM 3.1 skin 0.93, face 0.91 (the student alone 0.80, 0.81; the dark cut with the dog 0.48 skin alone)."""
    MODEL = "hybrid"

    def __init__(self):
        from ..learn.partnet import PartStudent
        self.student = PartStudent(str(STUDENT_FILE))
        self._sam = None
        self.stats = dict(crops=0, sam=0, encode_s=0.0, find_s=0.0)

    @property
    def sam(self):
        if self._sam is None:
            self._sam = PartFinder()
        return self._sam

    # (faces on a whole picture: SAM 3.1's, for build's free look)
    @property
    def seg(self):
        return self.sam.seg

    @property
    def finder(self):
        return self.sam.finder

    @property
    def phr(self):
        return self.sam.phr

    def parts_many(self, rgb: np.ndarray, boxes: list) -> list:
        out = self.student.parts_many(rgb, boxes)
        self.stats["crops"] += len(boxes)
        for i, (m, b) in enumerate(zip(out, boxes)):
            if sureness(m) < HYBRID_SURE:
                out[i] = self.sam.parts(rgb, b)
                self.stats["sam"] += 1
        return out

    def parts(self, rgb: np.ndarray, box) -> np.ndarray:
        return self.parts_many(rgb, [box])[0]


def face_size(lm: np.ndarray) -> float:
    L = np.asarray(lm, np.float32)[:, :2]
    return max(float(np.hypot(*(L[16] - L[0]))), 1.2 * float(np.hypot(*(L[8] - L[27]))))


def region(lm: np.ndarray, w: int, h: int) -> Optional[Tuple[int, int, int]]:
    """(x0, y0, side) of the square crop round a face (landmarks in the picture's px), inside the picture."""
    L = np.asarray(lm, np.float32)[:, :2]
    if not np.isfinite(L[[0, 8, 16, 27]]).all():
        return None
    return region_of(L[np.isfinite(L).all(1)].mean(0), face_size(lm), w, h)


def region_of(c, wf: float, w: int, h: int) -> Optional[Tuple[int, int, int]]:
    if not (np.isfinite(c).all() and wf >= 8):
        return None
    s = int(min(REGION * wf, w, h))
    if s < 16:
        return None
    x0 = int(np.clip(c[0] - s / 2.0, 0, w - s))
    y0 = int(np.clip(c[1] - s / 2.0 + DOWN * s, 0, h - s))
    return x0, y0, s


GAP = 12                # frames: a face without landmarks for no longer than this, between frames that have them, is looked at where they put it
SIZE_OFF = 1.5          # a face this many times larger or smaller than the frames round it (landmarks gone wrong on a frame) is placed by those frames
EDGE_FADE = 0.08        # x the crop's side: the parts count less and less towards the crop's edge (spread: "inside")


def face_boxes(st, p: int, k) -> Tuple[np.ndarray, np.ndarray]:
    """(centres (N, 2), sizes (N,)) of a person's face through the cut in proxy px, NaN where there is nothing to go by: from the landmarks, a size
    off the frames round it (SIZE_OFF) dropped, gaps of GAP frames or fewer filled along the line between their ends."""
    N = st.face.shape[1]
    F = st.face[p, :, :, :2].astype(np.float32) * np.asarray(k, np.float32)
    ok = np.isfinite(F).all((1, 2)) & np.asarray(st.present[p], bool)
    c = np.full((N, 2), np.nan, np.float32)
    s = np.full(N, np.nan, np.float32)
    for t in np.flatnonzero(ok):
        c[t] = F[t].mean(0)
        s[t] = face_size(F[t])
    for t in np.flatnonzero(ok):
        a, b = max(0, t - 3), min(N, t + 4)
        nb = np.r_[s[a:t], s[t + 1:b]]
        nb = nb[np.isfinite(nb)]
        if len(nb) >= 2:
            m = float(np.median(nb))
            if m > 0 and not (1.0 / SIZE_OFF <= float(s[t]) / m <= SIZE_OFF):
                ok[t] = False
    c[~ok] = np.nan
    s[~ok] = np.nan
    idx = np.flatnonzero(ok)
    for i in range(len(idx) - 1):
        a, b = int(idx[i]), int(idx[i + 1])
        if 1 < b - a <= GAP + 1:
            for t in range(a + 1, b):
                if not st.present[p, t]:
                    continue
                u = (t - a) / float(b - a)
                c[t] = c[a] + (c[b] - c[a]) * u
                s[t] = s[a] + (s[b] - s[a]) * u
    return c, s


class PartFinder:
    """SAM 3.1's encoder and finder with the parts' phrases."""

    def __init__(self):
        from .infer import Finder31, Segmenter31
        self.seg = Segmenter31()
        self.finder = Finder31()
        d = np.load(str(DATA_FILE))
        self.phr = [(ph, d[ph + "__text"].astype(np.float32), d[ph + "__text_pad"].astype(bool)) for ph in PHRASES]
        self.stats = dict(crops=0, encode_s=0.0, find_s=0.0)

    BOUND = True        # (12/04) the encoder's outputs kept on the GPU for the phrases' finder runs (onnxruntime I/O binding), CUDA only

    def _bound_ok(self) -> bool:
        if not self.BOUND or getattr(self, "_bound_off", False) or os.environ.get("DIAP_PARTS_BOUND", "1") == "0":
            return False
        try:
            e, f = getattr(self.seg.enc, "_s", None), getattr(self.finder.sess, "_s", None)
            return e is not None and f is not None and getattr(self.seg.enc, "_ran", False) and getattr(self.finder.sess, "_ran", False) \
                and e.get_providers()[0] == "CUDAExecutionProvider" and f.get_providers()[0] == "CUDAExecutionProvider" \
                and not getattr(self.seg.enc, "_rtx", False) and not getattr(self.finder.sess, "_rtx", False)
        except Exception:
            return False

    def _parts_bound(self, rgb: np.ndarray, box: Tuple[int, int, int]) -> np.ndarray:
        return self._find_bound(self._encode_bound(rgb, box))

    def parts_many(self, rgb: np.ndarray, boxes: list) -> list:
        """parts() of several crops of one picture: the next crop encoded while this one's phrases are found (the encoder and the finder are
        two sessions; j3026c: 1.27 -> 1.09 s a crop, the same numbers). One crop, or without the GPU way: parts() one by one."""
        if len(boxes) < 2 or not self._bound_ok():
            return [self.parts(rgb, b) for b in boxes]
        from concurrent.futures import ThreadPoolExecutor
        t0 = time.time()
        try:
            with ThreadPoolExecutor(1, thread_name_prefix="parts-enc") as ex:
                nxt = ex.submit(self._encode_bound, rgb, boxes[0])
                out = []
                for k in range(len(boxes)):
                    ov = nxt.result()
                    if k + 1 < len(boxes):
                        nxt = ex.submit(self._encode_bound, rgb, boxes[k + 1])
                    out.append(self._find_bound(ov))
                    del ov
        except Exception as e:
            self._bound_off = True
            import sys
            sys.stderr.write("PARTS BOUND off: %s\n" % str(e)[:300])
            return [self.parts(rgb, b) for b in boxes]
        self.stats["crops"] += len(boxes)
        self.stats["find_s"] += time.time() - t0
        return out

    def _encode_bound(self, rgb: np.ndarray, box: Tuple[int, int, int]) -> dict:
        """parts() with the encoder's three maps (about 120 MB) left on the GPU between the 10 phrases instead of sent back each time;
        the same numbers (j3026d: 0 of 0..255 apart on 074's crops)."""
        x0, y0, s = box
        seg = self.seg
        img = rgb[int(y0):int(np.ceil(y0 + s)), int(x0):int(np.ceil(x0 + s))]
        interp = cv2.INTER_AREA if max(img.shape[:2]) > seg.SIZE else cv2.INTER_LINEAR
        x = cv2.resize(img, (seg.SIZE, seg.SIZE), interpolation=interp).astype(np.float32) / 255.0 * 2.0 - 1.0
        x = x.transpose(2, 0, 1)[None]
        x = np.ascontiguousarray(x.astype(np.float16) if "float16" in seg.enc_in.type else x.astype(np.float32))
        es = seg.enc._s
        io = es.io_binding()
        io.bind_cpu_input(seg.enc_in.name, x)
        for n in seg.enc_out:
            io.bind_output(n, "cuda")
        lk = getattr(seg.enc, "_rtx_lock", None)
        if lk is not None:
            with lk:
                es.run_with_iobinding(io)
        else:
            es.run_with_iobinding(io)
        return dict(zip(seg.enc_out, io.get_outputs()))

    def _find_bound(self, ov: dict) -> np.ndarray:
        fs = self.finder.sess._s
        outs = [o.name for o in fs.get_outputs()]
        sig = lambda v: 1.0 / (1.0 + np.exp(-np.asarray(v, np.float32)))
        out = np.zeros((len(self.phr), KEEP, KEEP), np.uint8)
        base = self.finder.const
        for i, (_, text, pad) in enumerate(self.phr):
            io2 = fs.io_binding()
            cst = dict(base, text=text, text_pad=pad)
            for n in self.finder.names:
                if n in ov:
                    io2.bind_ortvalue_input(n, ov[n])
                else:
                    io2.bind_cpu_input(n, np.ascontiguousarray(cst[n]))
            for n in outs:
                io2.bind_output(n, "cpu")
            fs.run_with_iobinding(io2)
            r_ = dict(zip(outs, [v.numpy() for v in io2.get_outputs()]))
            logits, presence, masks = r_[outs[0]], r_[outs[1]], r_[outs[3]]
            sc = sig(logits[0]) * float(sig(presence.reshape(-1)[0]))
            m = None
            for k in np.argsort(-sc):
                if sc[k] < SCORE:
                    break
                lg = masks[0, k].astype(np.float32)
                m = lg if m is None else np.maximum(m, lg)
            if m is not None:
                if m.shape != (KEEP, KEEP):
                    m = cv2.resize(m, (KEEP, KEEP), interpolation=cv2.INTER_LINEAR)
                out[i] = np.round(255.0 / (1.0 + np.exp(-np.clip(m, -30, 30)))).astype(np.uint8)
        return out

    def parts(self, rgb: np.ndarray, box: Tuple[int, int, int]) -> np.ndarray:
        """rgb uint8 (H, W, 3), box (x0, y0, side) -> uint8 (len(PHRASES), KEEP, KEEP): each part's share (0..255) over the box."""
        x0, y0, s = box
        t0 = time.time()
        if self._bound_ok():
            try:
                out = self._parts_bound(rgb, box)
                self.stats["crops"] += 1
                self.stats["find_s"] += time.time() - t0
                return out
            except Exception as e:
                # (once: the plain way for the rest of this finder's life)
                self._bound_off = True
                import sys
                sys.stderr.write("PARTS BOUND off: %s\n" % str(e)[:300])
        enc = self.seg.encode(rgb, (x0, y0, x0 + s, y0 + s))
        t1 = time.time()
        out = np.zeros((len(self.phr), KEEP, KEEP), np.uint8)
        base = dict(self.finder.const)
        try:
            for i, (_, text, pad) in enumerate(self.phr):
                self.finder.const = dict(base, text=text, text_pad=pad)
                m = None
                for f in self.finder.find(enc, SCORE):
                    lg = np.asarray(f["lg"], np.float32)
                    m = lg if m is None else np.maximum(m, lg)
                if m is not None:
                    if m.shape != (KEEP, KEEP):
                        m = cv2.resize(m, (KEEP, KEEP), interpolation=cv2.INTER_LINEAR)
                    out[i] = np.round(255.0 / (1.0 + np.exp(-np.clip(m, -30, 30)))).astype(np.uint8)
        finally:
            self.finder.const = base
        self.stats["crops"] += 1
        self.stats["encode_s"] += t1 - t0
        self.stats["find_s"] += time.time() - t1
        return out


def _find_faces(pf: "PartFinder", rgb: np.ndarray) -> list:
    """The faces on a whole picture: [(cx, cy, size, score)] in its px (size: the larger of the box's width and 0.85 of its height)."""
    h, w = rgb.shape[:2]
    enc = pf.seg.encode(rgb)
    base = dict(pf.finder.const)
    out = []
    try:
        _, text, pad = pf.phr[PHRASES.index("face")]
        pf.finder.const = dict(base, text=text, text_pad=pad)
        for f in pf.finder.find(enc, FREE_SCORE):
            x0, y0, x1, y1 = [float(v) for v in f["box"]]
            out.append(((x0 + x1) / 2.0, (y0 + y1) / 2.0, max(x1 - x0, 0.85 * (y1 - y0)), float(f["score"])))
    finally:
        pf.finder.const = base
    return out


def _replace(tmp: Path, fn: Path, tries: int = 40, wait: float = 0.25) -> None:
    """tmp put in fn's place; on a shared drive (Y:) a file just written can be held a moment by the share or a scanner and the
    replace refused (12/04, MG SUNRISE: a folder's rename refused once, fine a few seconds later): tried again for up to 10 s."""
    for i in range(tries):
        try:
            tmp.replace(fn)
            return
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(wait)


def _file(d: Path, t: int) -> Path:
    return d / ("%06d.npz" % int(t))


def _state_file(d: Path) -> Path:
    return d / "state.json"


def state(tracker) -> dict:
    try:
        return json.loads(_state_file(dir_for(tracker)).read_text(encoding="utf-8"))
    except Exception:
        return {}


def has(tracker) -> bool:
    """A layer of this version made by the model in use (its state says so). Whether it holds every frame and person: missing()."""
    s = state(tracker)
    return bool(s) and int(s.get("version", 0)) == VERSION and tuple(s.get("phrases", ())) == PHRASES \
        and str(s.get("model", "sam31") or "sam31") == part_model()


def _keys(fn: Path) -> Optional[set]:
    """The names a frame's file holds ('m3', 'b3', ...), None when it is not there or cannot be read (cut short, damaged: a zip's directory is at
    its end)."""
    import zipfile
    from ..core import memguard as MG

    def rd():
        with zipfile.ZipFile(str(fn)) as z:
            return {n[:-4] for n in z.namelist() if n.endswith(".npy")}
    try:
        # (12/25) read again when the disk or the network fails: a good file that could not be read for a moment was taken for a damaged
        # one and made again (ZB1 on the NAS: "비어 있거나 손상된 107곳을 채움")
        return MG.read_again(rd, "부위 레이어 " + Path(fn).name)
    except Exception as e_:
        if type(e_).__name__ == "FrameError":
            raise
        return None


def _row_read(fn) -> dict:
    """A frame's file of the layer, read again when the disk or the network fails it (memguard.read_again)."""
    from ..core import memguard as MG

    def rd():
        with np.load(str(fn)) as z:
            return {n: z[n] for n in z.files}
    return MG.read_again(rd, "부위 레이어 " + Path(fn).name)


def missing(tracker, persons: Optional[set] = None, frames=None) -> list:
    """(12/07, 지시서 §2) [(t, pid)] the layer should hold and does not: a person's frames with a face large enough (as build looks at them) whose
    file is missing, damaged, or has no parts for them. Frames looked at and found without a face (free: n<pid>) or without one to look at in the
    tracks are not missing. A larger work range or a person added: their frames are missing, and build fills those alone."""
    st = tracker.store
    px = tracker.proxy
    if st is None or not getattr(st, "has_face", False):
        return []
    d = dir_for(tracker)
    k = np.array([px.sx, px.sy], np.float32)
    N = st.face.shape[1]
    out = []
    keys: Dict[int, Optional[set]] = {}
    for p in range(st.face.shape[0]):
        pid = int(st.pids[p])
        if persons is not None and pid not in persons:
            continue
        cs, ss = face_boxes(st, p, k)
        for t in (range(N) if frames is None else frames):
            t = int(t)
            if t < 0 or t >= N or not np.isfinite(ss[t]) or ss[t] < MIN_FACE_PX:
                continue
            if region_of(cs[t], float(ss[t]), int(px.w), int(px.h)) is None:
                continue
            if t not in keys:
                keys[t] = _keys(_file(d, t))
            kk = keys[t]
            if kk is None or ("m%d" % pid) not in kk:
                out.append((t, pid))
    return out


def build(tracker, progress: Optional[Callable[[float, str], None]] = None, cancel: Optional[Callable[[], bool]] = None,
          persons: Optional[set] = None, frames=None, redo: bool = False, finder: Optional[PartFinder] = None, free: bool = False) -> Optional[dict]:
    """The cut's part layer: every frame's faces (people with landmarks on that frame) looked at once. Frames already there are kept (redo: made again).
    persons: only these ids. frames: only these. free: on a frame where a person has no landmarks (the tracker lost the face: a dog's head in front of
    it, a profile) the faces the finder finds on the whole picture are looked at too; one that no tracked face explains is given to the person whose
    face was last seen nearest (engine.PART_FREE works on it).
    -> dict(frames, crops, free, seconds, empty: [(t, pid)] where no skin was found) or None (cancelled, nothing to do)."""
    st = tracker.store
    px = tracker.proxy
    if st is None or not getattr(st, "has_face", False) or not DATA_FILE.is_file():
        return None
    pf = finder
    model_ = (getattr(pf, "MODEL", "sam31") if pf is not None else part_model()) or "sam31"
    d = dir_for(tracker, model_)
    d.mkdir(parents=True, exist_ok=True)
    try:
        old = json.loads(_state_file(d).read_text(encoding="utf-8"))
    except Exception:
        old = {}
    if old and (int(old.get("version", 0)) != VERSION or tuple(old.get("phrases", ())) != PHRASES
                or str(old.get("model", "sam31") or "sam31") != model_):
        redo = True
    P, N = st.face.shape[0], st.face.shape[1]
    w, h = int(px.w), int(px.h)
    k = np.array([px.sx, px.sy], np.float32)
    todo: Dict[int, list] = {}
    lack: Dict[int, list] = {}              # frames where a person has no face to go by: [(pid, p)]
    few: list = []                          # people seen on too few frames to be looked for elsewhere (FREE_MIN_SEEN)
    tracks = {}
    for p in range(P):
        pid = int(st.pids[p])
        cs, ss = face_boxes(st, p, k)
        tracks[p] = (cs, ss)
        if persons is not None and pid not in persons:
            continue
        seen_ = np.flatnonzero(np.isfinite(ss))
        if free and len(seen_) < FREE_MIN_SEEN:
            # (009: "person 1" was the dog's face, taken for a face on one frame; the finder then found the dog's head for it on other frames,
            # and the dog's muzzle, skin to the finder, was smoothed) a person whose face the tracks hold on fewer frames than this is not
            # looked for where the tracks have nothing; faces found for them before are taken out
            few.append(pid)
            seen_ = seen_[:0]
        for t in (range(N) if frames is None else frames):
            t = int(t)
            if t < 0 or t >= N:
                continue
            if not np.isfinite(ss[t]):
                if free and len(seen_):
                    if int(np.min(np.abs(seen_ - t))) <= FREE_NEAR:
                        lack.setdefault(t, []).append((pid, p))
                continue
            if ss[t] < MIN_FACE_PX:
                continue
            box = region_of(cs[t], float(ss[t]), w, h)
            if box is not None:
                todo.setdefault(t, []).append((pid, box, None))
    n_out = 0
    for pid in few:
        for fn in sorted(d.glob("[0-9]" * 6 + ".npz")):
            try:
                with np.load(str(fn)) as z:
                    if ("f%d" % pid) not in z.files:
                        continue
                    row = {n: z[n] for n in z.files if n not in ("f%d" % pid, "g%d" % pid, "b%d" % pid, "m%d" % pid)}
                tmp = fn.with_suffix(".part.npz")
                np.savez_compressed(str(tmp), **row)
                _replace(tmp, fn)
                n_out += 1
            except Exception:
                continue
    if n_out:
        tracker.__dict__.pop("_part_lru", None)
    if not todo and not lack:
        return dict(frames=0, crops=0, free=0, filled=0, dropped=n_out, seconds=0.0, empty=[], stats={}) if n_out else None
    pf = pf or make_finder()
    student = getattr(pf, "MODEL", "sam31") == "student"
    seeker = pf                      # what finds faces on a whole picture (free): SAM 3.1's finder (the hybrid's own)
    free_by = "sam31" if not student else ""
    if student and lack:
        # (12/07, 지시서 §2) the student looks at a face's box only: it cannot find faces on the whole picture (before: free with the student
        # called SAM 3.1's own _find_faces on it, AttributeError). Where SAM 3.1 is here its finder looks for them and makes those frames'
        # parts (marked s<pid>); else those frames are kept as not looked at (u<pid>) and said in the state
        if ready():
            try:
                seeker = PartFinder()
                free_by = "sam31"
            except Exception:
                seeker = None
        else:
            seeker = None
        if seeker is None:
            free_by = "none"
    t_start = time.time()
    done, empty, n_free = 0, [], 0
    ts = sorted(set(todo) | set(lack))
    for i, t in enumerate(ts):
        if cancel and cancel():
            return None
        fn = _file(d, t)
        have = {}
        if fn.is_file() and not redo:
            try:
                with np.load(str(fn)) as z:
                    have = {n: z[n] for n in z.files}
            except Exception:
                have = {}
        need = [(pid, box, fr_) for pid, box, fr_ in todo.get(t, []) if ("m%d" % pid) not in have]
        look = [(pid, p) for pid, p in lack.get(t, []) if ("m%d" % pid) not in have and ("n%d" % pid) not in have]
        if look and seeker is None:
            for pid, p in look:
                have["u%d" % pid] = np.zeros(1, np.uint8)               # (not looked at: no model here finds faces on a whole picture)
            look = []
            if not need:
                tmp = fn.with_suffix(".part.npz")
                np.savez_compressed(str(tmp), **have)
                _replace(tmp, fn)
        if need or look:
            rgb = np.ascontiguousarray(np.asarray(px.frame(t)))
            if look:
                # the faces no tracked face explains, each to the person whose own face was seen nearest in time (and, among those, in place)
                found = []
                for cx, cy, sz, sc in _find_faces(seeker, rgb):
                    if sz < MIN_FACE_PX:
                        continue
                    if any(np.isfinite(tracks[q][1][t]) and np.hypot(cx - tracks[q][0][t, 0], cy - tracks[q][0][t, 1]) < 0.6 * max(sz, float(tracks[q][1][t]))
                           for q in tracks):
                        continue
                    found.append((cx, cy, sz, sc))
                for pid, p in look:
                    have["n%d" % pid] = np.zeros(1, np.uint8)           # (looked at: not again)
                    cs, ss = tracks[p]
                    near = np.flatnonzero(np.isfinite(ss))
                    if not len(near) or not found:
                        continue
                    u = int(near[np.argmin(np.abs(near - t))])
                    if abs(u - t) > FREE_NEAR:
                        continue
                    j = int(np.argmin([np.hypot(f[0] - cs[u, 0], f[1] - cs[u, 1]) / max(f[2], 1.0) + abs(np.log(max(f[2], 1.0) / max(float(ss[u]), 1.0)))
                                       for f in found]))
                    cx, cy, sz, sc = found.pop(j)
                    box = region_of(np.array([cx, cy], np.float32), float(sz), w, h)
                    if box is not None:
                        need.append((pid, box, np.array([cx, cy, sz], np.float32)))
            def parts_of(f_, boxes_):
                if not boxes_:
                    return []
                return f_.parts_many(rgb, boxes_) if hasattr(f_, "parts_many") else [f_.parts(rgb, b_) for b_ in boxes_]
            own_ = [i_ for i_, (_, _, fr_) in enumerate(need) if fr_ is None or seeker is pf]
            oth_ = [i_ for i_, (_, _, fr_) in enumerate(need) if not (fr_ is None or seeker is pf)]
            ms_ = [None] * len(need)
            for i_, m_ in zip(own_, parts_of(pf, [need[i_][1] for i_ in own_])):
                ms_[i_] = m_
            for i_, m_ in zip(oth_, parts_of(seeker, [need[i_][1] for i_ in oth_])):
                ms_[i_] = m_
            for i_, ((pid, box, fr_), m) in enumerate(zip(need, ms_)):
                if i_ in oth_:
                    have["s%d" % pid] = np.zeros(1, np.uint8)        # (made by SAM 3.1 in a student's layer: a face found without landmarks)
                if fr_ is not None:
                    # a face found without landmarks counts when it has skin (the share of the part "face" that is the part "skin")
                    fa, sk = m[PHRASES.index("face")] > 127, m[PHRASES.index("skin")] > 127
                    if not fa.any() or float((fa & sk).sum()) < FREE_SKIN * float(fa.sum()):
                        continue
                    have["f%d" % pid] = fr_
                    n_free += 1
                have["b%d" % pid] = np.array(box, np.int32)
                have["m%d" % pid] = m
                done += 1
                if int(m[0].max()) < 128:
                    empty.append((int(t), int(pid)))
            tmp = fn.with_suffix(".part.npz")
            np.savez_compressed(str(tmp), **have)
            _replace(tmp, fn)
        if progress and (i % 8 == 0 or i == len(ts) - 1):
            progress((i + 1) / float(len(ts)), "얼굴 주변 영역 %d / %d" % (i + 1, len(ts)))
    n_fill = 0
    if free and lack and seeker is not None:
        n_fill = _fill_free(d, px, seeker, tracks, lack, w, h, cancel)
        if n_fill is None:
            return None
    made_ = dict(old.get("made_by", {})) if (old and not redo) else {}
    made_["parts"] = model_
    if free:
        made_["free"] = free_by
    tmp_ = _state_file(d).with_suffix(".tmp")
    tmp_.write_text(json.dumps(dict(version=VERSION, phrases=list(PHRASES), frames=int(N), size=[w, h], region=REGION, down=DOWN,
                                    score=SCORE, model=model_, made_by=made_,
                                    made=time.strftime("%Y-%m-%d %H:%M:%S")), ensure_ascii=False), encoding="utf-8")
    _replace(tmp_, _state_file(d))
    tracker.__dict__.pop("_part_lru", None)
    return dict(frames=len(ts), crops=done, free=n_free, filled=n_fill, dropped=n_out, seconds=round(time.time() - t_start, 1), empty=empty, stats=dict(pf.stats))


FREE_MIN_SEEN = 8       # frames with landmarks a person needs in the cut for faces to be looked for where they have none (one frame: a false face)
FREE_OFF = 0.7          # a face found without landmarks this many face sizes off where the frames round it have the face is another face (a dog's head)
FREE_HOLD = 6           # frames: past the last face found (or before the first) the face is taken to stay where it was for this long
FREE_FILL_SKIN = 0.02   # a frame filled in counts when this share of its crop is skin


def _fill_free(d: Path, px, pf: "PartFinder", tracks: dict, lack: dict, w: int, h: int, cancel=None) -> Optional[int]:
    """(12/03, MG SUNRISE 009: the finder lost the face behind the dog on f70..73, f82..88, f107..108 between frames where it had it, and took the
    dog's head for it on two: the skin's retouch dropped out there) A person's frames without landmarks, once the finder has been over them: a face
    found far off where the frames round it have it (FREE_OFF) is dropped; a frame with no face, within GAP of faces on both sides (found, or
    with landmarks), is given the face along the line between them, at a cut's end or with a face on one side only where it was for FREE_HOLD
    frames; the parts are looked at there and kept when there is skin (marked g<pid>). -> frames filled, None when cancelled."""
    by: Dict[int, list] = {}
    for t, rows in lack.items():
        for pid, p in rows:
            by.setdefault((pid, p), []).append(int(t))
    n_fill = 0
    cache: Dict[int, dict] = {}

    def row_of(t):
        if t not in cache:
            fn = _file(d, t)
            r = {}
            if fn.is_file():
                try:
                    with np.load(str(fn)) as z:
                        r = {n: z[n] for n in z.files}
                except Exception:
                    r = {}
            cache[t] = r
        return cache[t]

    for (pid, p), ts in by.items():
        cs, ss = tracks[p]
        known: Dict[int, tuple] = {int(t): (float(cs[t, 0]), float(cs[t, 1]), float(ss[t])) for t in np.flatnonzero(np.isfinite(ss))}
        found: Dict[int, tuple] = {}
        for t in ts:
            r = row_of(t)
            f = r.get("f%d" % pid)
            if f is not None and ("m%d" % pid) in r and ("g%d" % pid) not in r:
                found[t] = tuple(float(v) for v in f[:3])
        drop = []
        for t, f in found.items():
            nb = [v for u, v in list(known.items()) + list(found.items()) if u != t and abs(u - t) <= GAP // 2]
            if len(nb) >= 3:
                m = np.median(np.array(nb, np.float32), 0)
                if np.hypot(f[0] - m[0], f[1] - m[1]) > FREE_OFF * float(m[2]) or not (1.0 / SIZE_OFF <= f[2] / max(float(m[2]), 1.0) <= SIZE_OFF):
                    drop.append(t)
        for t in drop:
            found.pop(t)
        have = dict(known)
        have.update(found)
        if not have:
            continue
        ks = np.array(sorted(have))
        for t in sorted(ts):
            if cancel and cancel():
                return None
            r = row_of(t)
            if t in found or (("g%d" % pid) in r and t not in drop):
                continue
            i = int(np.searchsorted(ks, t))
            a = int(ks[i - 1]) if i > 0 else None
            b = int(ks[i]) if i < len(ks) else None
            if a is not None and t - a > GAP:
                a = None
            if b is not None and b - t > GAP:
                b = None
            if a is not None and b is not None:
                u = (t - a) / float(b - a)
                f = tuple(have[a][j] + (have[b][j] - have[a][j]) * u for j in range(3))
            elif a is not None and t - a <= FREE_HOLD:
                f = have[a]
            elif b is not None and b - t <= FREE_HOLD:
                f = have[b]
            else:
                f = None
            new = {k_: v for k_, v in r.items() if k_ not in ("f%d" % pid, "b%d" % pid, "m%d" % pid, "g%d" % pid)} if t in drop else dict(r)
            ok = False
            if f is not None and f[2] >= MIN_FACE_PX:
                box = region_of(np.array(f[:2], np.float32), float(f[2]), w, h)
                if box is not None:
                    m = pf.parts(np.ascontiguousarray(np.asarray(px.frame(t))), box)
                    if float((m[PHRASES.index("skin")] > 127).mean()) >= FREE_FILL_SKIN:
                        new["f%d" % pid] = np.array(f, np.float32)
                        new["b%d" % pid] = np.array(box, np.int32)
                        new["m%d" % pid] = m
                        new["g%d" % pid] = np.zeros(1, np.uint8)
                        ok = True
                        n_fill += 1
            if ok or t in drop:
                new["n%d" % pid] = np.zeros(1, np.uint8)
                fn = _file(d, t)
                tmp = fn.with_suffix(".part.npz")
                np.savez_compressed(str(tmp), **new)
                _replace(tmp, fn)
                cache[t] = new
    return n_fill


_LOCK = threading.Lock()


def get(tracker, pid: int, t: int, free: bool = False) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """(box (x0, y0, side) in proxy px, uint8 (len(PHRASES), KEEP, KEEP)) of a person on a frame, None when the layer does not hold it."""
    with _LOCK:
        d_ = dir_for(tracker)
        if tracker.__dict__.get("_part_dir") != d_:            # (12/07: the model in use changed: its own layer)
            tracker.__dict__.pop("_part_lru", None)
            tracker.__dict__["_part_dir"] = d_
        lru = tracker.__dict__.get("_part_lru")
        if lru is None:
            lru = tracker.__dict__["_part_lru"] = OrderedDict()
            tracker.__dict__["_part_has"] = has(tracker)
        if not tracker.__dict__.get("_part_has"):
            return None
        key = int(t)
        if key in lru:
            lru.move_to_end(key)
            row = lru[key]
        else:
            row = {}
            fn = _file(d_, t)
            if fn.is_file():
                try:
                    row = _row_read(fn)
                except Exception as e_:
                    if type(e_).__name__ == "FrameError":     # (12/25) the disk or the network: the frame again, not a frame without its parts
                        raise
                    row = {}
            lru[key] = row
            while len(lru) > _LRU:
                lru.popitem(last=False)
    b, m = row.get("b%d" % int(pid)), row.get("m%d" % int(pid))
    if b is None or m is None or m.shape[0] != len(PHRASES):
        return None
    if row.get("f%d" % int(pid)) is not None and not free:
        return None                 # (a face found without landmarks is for whoever asks for those: get_free)
    return b, m


def get_free(tracker, pid: int, t: int) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """(box, parts, (cx, cy, size) in proxy px) of a face found on a frame where the person has no landmarks; None when there is none."""
    g = get(tracker, pid, t, free=True)
    if g is None:
        return None
    f = tracker.__dict__["_part_lru"].get(int(t), {}).get("f%d" % int(pid))
    return None if f is None else (g[0], g[1], np.asarray(f, np.float32))


def spread(box, m: np.ndarray, shape, names=PHRASES) -> Dict[str, np.ndarray]:
    """The stored parts laid on a picture of shape (h, w), in the px the box is in: {name: float32 0..1}, 0 outside the box."""
    h, w = int(shape[0]), int(shape[1])
    x0, y0, s = [int(v) for v in box]
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(w, x0 + s), min(h, y0 + s)
    out = {}
    for n in names:
        a = np.zeros((h, w), np.float32)
        if xb > xa and yb > ya:
            c = cv2.resize(m[PHRASES.index(n)], (s, s), interpolation=cv2.INTER_LINEAR)
            a[ya:yb, xa:xb] = c[ya - y0:yb - y0, xa - x0:xb - x0].astype(np.float32) * (1.0 / 255.0)
        out[n] = a
    # (12/03, 001 f210, 002 f15: skin that runs on past the crop, a bare chest, a haze the finder takes for skin, ended on the crop's straight
    # edge: a mask's line) "inside": 1 well inside the crop, falling to 0 over EDGE_FADE of its side at its edges; not at a side that is the
    # picture's own edge
    ins = np.zeros((h, w), np.float32)
    if xb > xa and yb > ya:
        fw = max(2.0, EDGE_FADE * s)
        big = np.float32(1e6)
        xs = np.arange(xa, xb, dtype=np.float32)
        ys = np.arange(ya, yb, dtype=np.float32)
        dx = np.minimum(xs - x0 + 0.5 if x0 > 0 else np.full_like(xs, big), x0 + s - xs - 0.5 if x0 + s < w else np.full_like(xs, big))
        dy = np.minimum(ys - y0 + 0.5 if y0 > 0 else np.full_like(ys, big), y0 + s - ys - 0.5 if y0 + s < h else np.full_like(ys, big))
        u = np.clip(np.minimum(dy[:, None], dx[None, :]) / fw, 0.0, 1.0)
        ins[ya:yb, xa:xb] = u * u * (3.0 - 2.0 * u)
    out["inside"] = ins
    return out


def maps(tracker, pid: int, t: int, shape, free: bool = False) -> Optional[Dict[str, np.ndarray]]:
    """The parts of a person on a frame at the proxy's shape, None when the layer does not hold them. free: the parts round a face found without
    landmarks count too (a frame whose landmarks the layer did not trust and the engine made good: the caller checks the skin lies on its face)."""
    g = get(tracker, pid, t, free=free)
    if g is None:
        return None
    return spread(g[0], g[1], shape)
