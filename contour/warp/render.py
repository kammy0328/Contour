"""Full-resolution render: native-plane decode -> warp -> ProRes/EXR encode (+ mattes)."""
from __future__ import annotations

import json
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import os
import numpy as np

from . import field as F
from ..retouch import engine as RE
from ..core import media as M
from ..core.colour import PASSTHROUGH, manager
from ..core.project import OutputSettings, Project, safe_name, Cut

Progress = Optional[Callable[[float, str], None]]


@dataclass
class RenderReport:
    out_path: str = ""
    matte_paths: List[str] = field(default_factory=list)
    frames: int = 0
    seconds: float = 0.0
    warnings: List[str] = field(default_factory=list)
    cancelled: bool = False
    accel: str = ""                       # how the warp ran (GPU / CPU, and why)
    qa: Optional[dict] = None             # (1.27.1) the check of the rendered file (core.renderqa.check), when made
    stages: dict = field(default_factory=dict)   # (12/07) {stage: {seconds, count}} (core.perf.StageClock): decode, prepare, apply, steady, warp, encode, preview, qa


def output_base(project: Project, cut: Cut, out: OutputSettings) -> Path:
    folder = Path(out.out_dir) if out.out_dir else (Path(project.path).parent / "DIAP_Renders")
    ver = int(getattr(cut, "version", 1) or 1)
    try:
        name = out.name_pattern.format(cut=cut.name, project=project.name, date=time.strftime("%Y%m%d"), version=ver)
    except (KeyError, IndexError):
        name = cut.name
    if "{version}" not in out.name_pattern:
        name = f"{name}_v{ver}"            # every render carries the cut's work version
    return folder / safe_name(name)


def _proc_format(cut: Cut, out: OutputSettings) -> str:
    rgb_needed = out.format == "exr_half" or cut.info.is_float or bool(out.output_cs)
    if rgb_needed:
        return "gbrpf32le"
    if out.format in ("prores_4444", "prores_4444_xq"):
        return "yuv444p10le"
    return "yuv422p10le"


def _matrix_name(info: M.MediaInfo) -> str:
    return M.swscale_matrix(info) if M.swscale_matrix(info) in ("bt709", "bt601", "bt2020") else "bt709"


class _Lookahead:
    """Sequential reader with a sliding window of decoded frames (for temporal background fill)."""

    def __init__(self, reader: M.FrameReader, start: int, end: int, behind: int, ahead: int):
        self.r = reader
        self.start, self.end = start, end
        self.buf: "OrderedDict[int, List[np.ndarray]]" = OrderedDict()
        self.next_read = start
        self.behind, self.ahead = behind, ahead

    def _fill_to(self, f: int):
        while self.next_read <= min(f, self.end - 1):
            p = self.r.read()
            if p is None:
                self.end = self.next_read
                break
            self.buf[self.next_read] = [np.array(x, copy=True) for x in p]
            self.next_read += 1

    def get(self, f: int) -> Optional[List[np.ndarray]]:
        if f < self.start or f >= self.end:
            return None
        self._fill_to(f)
        return self.buf.get(f)

    def advance(self, t: int):
        self._fill_to(t + self.ahead)
        for k in list(self.buf):
            if k < t - self.behind:
                del self.buf[k]
            else:
                break


def preview_rgb(planes, pf: str, maxv: float, width: int = 480) -> np.ndarray:
    """A small 8-bit RGB picture of output planes (as written, in the source encoding) for the render page."""
    import cv2
    if pf == "gbrpf32le":
        g, b, r = planes[:3]
        h, w = g.shape
        tw, th = width, max(2, int(round(width * h / w)))
        rgb = np.dstack([cv2.resize(np.asarray(x, np.float32), (tw, th), interpolation=cv2.INTER_AREA)
                         for x in (r, g, b)])
        return (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
    y = np.asarray(planes[0], np.float32)
    h, w = y.shape
    tw, th = width, max(2, int(round(width * h / w)))
    sc = (float(maxv) + 1.0) / 256.0                 # code values in 8-bit steps
    Y = (cv2.resize(y, (tw, th), interpolation=cv2.INTER_AREA) / sc - 16.0) / 219.0
    U = (cv2.resize(np.asarray(planes[1], np.float32), (tw, th), interpolation=cv2.INTER_AREA) / sc - 128.0) / 224.0
    V = (cv2.resize(np.asarray(planes[2], np.float32), (tw, th), interpolation=cv2.INTER_AREA) / sc - 128.0) / 224.0
    rgb = np.dstack([Y + 1.5748 * V, Y - 0.1873 * U - 0.4681 * V, Y + 1.8556 * U])
    return (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)


def pace_text(done: int, total: int, elapsed: float) -> str:
    """"12/40 · 프레임당 9.4초 · 남은 시간 4분 23초": where a render is, its pace and what is left. Frames a second when
    it is that fast; seconds a frame when a frame takes a second or more (a 4K frame with four faces takes nine: the
    line said "0.1 fps" from the first frame to the last), and hours when it is that long."""
    if done <= 0 or elapsed <= 0:
        return f"{max(0, done)}/{total}"          # nothing to tell a pace from yet
    fps = done / max(elapsed, 1e-3)
    eta = max(0, total - done) / max(fps, 1e-3)
    pace = f"{fps:.1f} fps" if fps >= 1.0 else f"프레임당 {1.0 / max(fps, 1e-6):.1f}초"
    left = f"{int(eta // 3600)}시간 {int(eta % 3600 // 60)}분" if eta >= 3600 else f"{int(eta // 60)}분 {int(eta % 60)}초"
    return f"{done}/{total} · {pace} · 남은 시간 {left}"


READ_WORKERS = 8          # (1.28) frames side by side when the analysis is read from what a render saved (retouch.prepcache)


def render_cut(project: Project, cut: Cut, tracker, out: OutputSettings, progress: Progress = None,
               cancel: Optional[Callable[[], bool]] = None, ext_writer=None,
               preview: Optional[Callable[[int, np.ndarray], None]] = None) -> RenderReport:
    """ext_writer: write the frames into this (an edited timeline's output) instead of a file of its own;
    it is neither closed nor aborted here, and no mattes are written.
    preview(frame, rgb): about once a second, a small picture of the frame just written.

    (1.26.3) For its time a render sets ffmpeg's threads (one a reader: the frame and a piece of each face and body are read at once; three for the
    ProRes writer) and reads the pictures of the people's skin colour models side by side first, as the 2611 IWALY batches did (core/perf.py)."""
    from ..core import perf as PF
    keep_ = (M.READER_THREADS, M.ENCODE_THREADS)
    M.READER_THREADS, M.ENCODE_THREADS = PF.ff_decode_threads(), PF.ff_encode_threads()
    consts_before = dict(RE.APPLIED)
    strict_ = False
    try:
        if project is not None and cut is not None:
            RE.use_consts(project.engine_consts(cut))   # (11/30) the project's and the cut's own constants, saved with the project
        try:
            from ..track import focus as FCS
            # (11/30) a cut analysed before the focus check: its soft people protected. A render writes nothing into the project
            # (the project is saved with the user's next change, or by whoever rendered it)
            FCS.late_check(cut, tracker)
        except Exception:
            import traceback
            traceback.print_exc()
        from ..core import memguard as MG_
        MG_.strict_begin()                # (12/25) memory gone or a frame of the original not read: the frame again, not a stage left out in silence
        strict_ = True
        try:
            pre_w = _layers_ready(cut, tracker, progress, cancel) if cut is not None else []
            if cut is not None and getattr(tracker, "__dict__", None) is not None and not (cancel and cancel()):
                tracker.__dict__["_layers_ready_for"] = (id(cut), tuple(cut.work_range))
        except Exception:
            import traceback
            traceback.print_exc()
            pre_w = []
        try:
            if cut is not None and tracker is not None:
                def low_pre(reason):
                    if MG_.set_low(True, reason):
                        pre_w.append("메모리 부족 대응: " + reason + " → 한 사람·한 프레임씩, 미리 만들기 끔, 캐시 축소 (결과는 같고 느려짐)")
                    MG_.squeeze()
                _memory_start(cut, cut.info.width, cut.info.height, pre_w, low_pre)
        except Exception:
            import traceback
            traceback.print_exc()
        auto_back, auto_note = _auto_spots(cut, tracker, out, progress, cancel)
        try:
            rep = _render_cut(project, cut, tracker, out, progress, cancel, ext_writer, preview)
            for w_ in reversed(pre_w):
                if w_ not in rep.warnings:
                    rep.warnings.insert(0, w_)
        finally:
            from ..retouch import autospots as AS
            AS.restore(auto_back)
            _drop_kept(tracker)
            (getattr(tracker, "__dict__", None) or {}).pop("_layers_ready_for", None)
        if auto_note:
            rep.warnings.append(auto_note)
        if MG_.missed():
            rep.warnings.append("읽기·메모리 오류로 보정 일부가 빠졌을 수 있음 (%d번): 다시 렌더하세요. %s" % (len(MG_.missed()), MG_.missed()[0]))
        try:
            rep.accel = (rep.accel + " · " if rep.accel else "") + PF.summary()
        except Exception:
            pass
        return rep
    finally:
        M.READER_THREADS, M.ENCODE_THREADS = keep_
        RE.use_consts(consts_before)
        if strict_:
            MG_.strict_end()
        try:
            # (12/05) low mode and the small caches are this render's: the next starts from what the computer has then
            from ..core import memguard as MG
            if os.environ.get("DIAP_LOW_MEMORY", "") != "1":
                MG.set_low(False)
            MG.set_reduced(False)
            MG.restore()
        except Exception:
            pass


AS_REUSE = True       # (12/20) the frames the look for spots prepares are kept for the render (see _auto_spots)


class _MarksReader:
    """A saved-analysis reader whose frames take the marks of now (engine.marks_again), passed on to a writer when there is one."""

    def __init__(self, inner, cut, tracker, writer=None):
        self.inner, self.cut, self.tracker, self.writer = inner, cut, tracker, writer
        self.off = False

    @property
    def hit(self):
        return self.inner.hit

    @property
    def miss(self):
        return self.inner.miss

    def summary(self) -> str:
        return self.inner.summary()

    def get(self, t: int):
        ok, rf = self.inner.get(t)
        if ok:
            rf = RE.marks_again(rf, self.cut, self.tracker)
            if self.writer is not None and not self.off:
                try:
                    self.writer.put(t, rf)
                except Exception:
                    self.off = True
        return ok, rf


def _again(fn, cancel=None):
    """fn(), again (memguard.RETRIES times, after a short wait) when memory ran out or a frame of the original was not read."""
    from ..core import memguard as MG
    for k in range(int(MG.RETRIES) + 1):
        try:
            return fn()
        except Exception as e:
            if k >= int(MG.RETRIES) or not (MG.on() and MG.is_passing(e)) or (cancel and cancel()):
                raise
            print("made again:", repr(e)[:200], flush=True)
            MG.squeeze()
            MG.wait_for(MG.LOW_GB, timeout=MG.WAIT_AGAIN_S, cancel=cancel)


def _drop_kept(tracker) -> None:
    kept_ = getattr(tracker, "_as_prep", None) if tracker is not None else None
    if kept_ is None:
        return
    try:
        del tracker._as_prep
    except Exception:
        pass
    import shutil
    shutil.rmtree(kept_[3], ignore_errors=True)


def _auto_spots(cut: Cut, tracker, out: OutputSettings, progress: Progress = None, cancel: Optional[Callable[[], bool]] = None):
    """(12/16) retouch.autospots: the spots found and followed through the shot put on the cut's people as followed face marks for this render
    (given back after it). Returns (what to give back, a line for the report or "")."""
    from ..retouch import autospots as AS
    if not AS.AUTO_SPOTS or cut is None or tracker is None or getattr(tracker, "store", None) is None \
            or not getattr(tracker.store, "has_face", False):
        return [], ""
    try:
        a, b = cut.work_range
        if int(b) - int(a) < int(AS.THERE_MIN):
            # (12/20) a range shorter than a track needs frames (THERE_MIN): nothing could be found, the look is not made (the regression set's
            # short ranges paid a whole look for none: 33.7 s a frame against 7.9 on wannago t248)
            return [], ""
        persons = sorted(int(p_.id) for p_ in cut.targets())
        old = AS.load(tracker)
        data, note = old, ""
        if not AS.current(old, a, b, persons, cut):
            pf = _proc_format(cut, out)
            from ..retouch import prepcache as PCACHE
            from ..retouch import rawahead as RA
            w_ = []
            pc = PCACHE.reader_for_render(cut, a, b, w_)
            # (12/20) the look prepares every frame of the range, as the render does after it (most of a render's time: c026 from a saved analysis
            # 2.5 s a frame against 8..14): the frames it prepares are kept (AS_REUSE: a folder beside the analysis, removed after the render) and
            # the render takes them with the marks put on since (engine.marks_again) instead of preparing them again; the raw masks made ahead
            # meanwhile as the render makes them (retouch.rawahead)
            keep_w, keep_d = None, ""
            if pc is None and AS_REUSE:
                try:
                    keep_d = str(AS.work_dir(tracker) / ("autospots_prep_%s_%x" % (AS.tag(), id(tracker))))
                    if PCACHE._room(str(Path(keep_d).parent)):
                        keep_w = PCACHE.Writer(keep_d, PCACHE._meta(cut, a, b, "autospots"))
                except Exception:
                    keep_w = None
            ra = None
            if pc is None:
                try:
                    ra = RA.start_for_render(cut, tracker, a, b)
                except Exception:
                    ra = None
            keep_off = [False]
            ra_stat = [None]
            pw_stat = None
            if pc is None:
                # (12/26) the pictures of the people's skin colour models read side by side first, as the render does before it prepares a frame
                # (engine.prewarm_models, 1.26.3). The look ran before that: the thread that made its first frame read them one after the other,
                # "40 s a person" (WANNA GO teaser, 4 people, 6 frames: 162 of the look's 173 s, against 43 s for the whole render without the
                # look; IWALY c057: 118 of 133 s). The same pictures into the same pool: the models are the ones made before
                try:
                    from ..core import memguard as MG_
                    if not MG_.low() and not (cancel and cancel()):
                        if progress is not None:
                            progress(0.0, "피부색 모델 준비 중")
                        pw_stat = RE.prewarm_models(cut, tracker)
                except Exception:
                    import traceback
                    traceback.print_exc()

            def prep(t_):
                if pc is not None:
                    ok_, rf_ = pc.get(t_)
                    if ok_:
                        return RE.late(rf_, tracker)
                rf_ = _again(lambda: RE.prepare(cut, tracker, t_), cancel)
                if keep_w is not None and not keep_off[0]:
                    try:
                        keep_w.put(t_, rf_)
                    except Exception:
                        keep_off[0] = True
                return rf_
            rd = M.FrameReader(cut.info, a, b - a, pf, prefetch=2)
            disp_ = None
            try:
                if (cut.input_cs or PASSTHROUGH) != PASSTHROUGH:     # (log footage: the lids' spots are looked for on the picture the retouch sees)
                    v_ = _vs_for(cut)
                    v_.exposure = 0.0
                    disp_ = (manager(), v_, cut.info.color_range)
            except Exception:
                disp_ = None
            try:
                data = AS.scan(cut, tracker, rd.read, pf, a, b, prep, progress, cancel, disp_, cut.info.color_range)
            finally:
                rd.close()
                if ra is not None:
                    try:
                        ra_stat[0] = RA.stop_for_render(tracker)
                    except Exception:
                        pass
                if keep_w is not None:
                    try:
                        if keep_w.close(data is not None and not keep_off[0]).get("published"):
                            with open(os.path.join(keep_d, "meta.json"), encoding="utf-8") as f_:
                                tracker._as_prep = (PCACHE.Reader(keep_d, json.load(f_)), int(a), int(b), keep_d)
                    except Exception:
                        import traceback
                        traceback.print_exc()
            if data is None:
                return [], ""
            try:
                # (12/25) how the frames were made, kept with the look's times: made ahead in threads (hit), in line (miss), not made ahead for
                # want of memory (held) or for an error (failed). WANNA GO teaser: 173 s of preparing for 6 frames the render alone made in 40
                data.setdefault("timing", {})["ahead"] = ra_stat[0] if ra_stat[0] is not None else "none"
                if pw_stat is not None:
                    data["timing"]["prewarm"] = pw_stat      # (12/26: the pictures of the skin colour models read first; frames, seconds)
                data["made_from"] = AS.made_from(cut)
            except Exception:
                pass
            data = AS.keep_choices(old, data)
            note = "자동 잡티: %d곳 찾음 (%.0f초)" % (len(data["tracks"]), data.get("seconds", 0))
            try:
                AS.save(tracker, data)
            except Exception as e_:          # (a read-only analysis folder: used for this render, looked for again next time)
                note += " (저장 못 함: " + str(e_)[:60] + ")"
        back = AS.put_marks(cut, tracker, data)
        n_rm = sum(1 for tr in data.get("tracks", []) if AS.removed(tr))
        n_kp = len(data.get("tracks", [])) - n_rm
        return back, (note + " · " if note else "자동 잡티: ") + "지움 %d, 유지 %d" % (n_rm, n_kp)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return [], "자동 잡티: 찾지 못해 건너뜀 (" + str(e)[:120] + ")"


def _memory_start(cut: Cut, W: int, H: int, warn: List[str], low_now: Callable[[str], None]) -> None:
    """The measure of memory a render starts with (12/05, core.memguard): low mode (low_now(reason)) when one frame's work does not fit what is
    free, fewer side by side (reduced) when a render at full width would not fit; said in warn.

    graded (j3039b: low mode from 5 GB free took 2.4x the time, where fewer side by side was enough): under need_low one at a time
    everywhere; between need_low and need_full fewer side by side (perf: people by the memory free, no masks side by side under
    TIGHT_GB, nothing made ahead, the gate's frames by its room), said once; above it as before.

    (12/26) Taken before the look for spots too (render_cut): the look prepares every frame as the render does, and since it came (1.39.0)
    it did so before this measure, at full width whatever was free (j3039b/j3040b: 8 GB free went to 0.04 GB with 4 people side by side and
    5 frames made ahead). The render's own measure after the look stands as it was; what was decided before it is not said twice."""
    from ..core import memguard as MG
    if not MG.on():
        return
    people_ = sum(1 for p_ in cut.targets()) or 1
    free0 = MG.free_gb()
    need_full = 4.0 + 0.4 * people_ + 0.42 * W * H / 1e6     # (perf.FrameGate: what a render holds between frames and a frame on the whole picture)
    need_low = MG.LOW_START_GB + 0.25 * people_ + 0.06 * W * H / 1e6
    if MG.low():
        low_now(MG.why() or "저메모리 모드 (DIAP_LOW_MEMORY)")
    elif 0 <= free0 < need_low:
        low_now(f"남은 메모리 {free0:.1f} GB")
    elif 0 <= free0 < need_full:
        said = MG.reduced()
        MG.set_reduced(True)
        MG.squeeze()                     # (the decoded frames' cache small: room for a second frame retouched at once)
        if not said:
            warn.append(f"메모리 부족 대응: 남은 메모리 {free0:.1f} GB → 동시 처리를 줄이고 미리 만들기 끔 (결과는 같음)")


def _layers_ready(cut: Cut, tracker, progress: Progress = None, cancel: Optional[Callable[[], bool]] = None) -> List[str]:
    """What a frame's preparation reads beside the tracks, made where the cut has none yet: the face layer, the look for skin-coloured clothes, the
    part layer. Returns the lines for the report.

    (12/25) Called before the look for spots too: that look prepares every frame of the range and the render takes those frames as they are
    (AS_REUSE). It ran before these layers were made, so the first render of a cut that had none prepared its frames without them (other masks
    than every render after it, and than the delivery's), and said that the layer had been made."""
    warn: List[str] = []
    # the face layer (parsing, steady skin colour) for cuts analysed before it existed
    try:
        from ..track import facelayer as FL, faceparse as FP
        if tracker is not None and getattr(tracker, "store", None) is not None and FP.available() \
                and getattr(tracker.store, "has_face", False) and not FL.path_for(tracker).exists():
            FL.build(tracker, (lambda f, m: progress(0.0, m)) if progress else None, cancel)
    except Exception:
        import traceback
        traceback.print_exc()
    # body skin (1.23): the cut looked at for clothing the body parser takes for skin, when the app has not done it
    # yet (a render right after a body value went on, a batch render, a cut whose matte was made again since)
    # A render never downloads a model: when SAM 3.1 is not on this computer the look is left out and said.
    try:
        from ..track import skincloth as SC
        if tracker is not None and getattr(tracker, "store", None) is not None:
            need_ = SC.needed(tracker, cut)
            if need_:
                miss_ = SC.models_missing()
                if miss_:
                    warn.append("몸 피부: SAM 3.1 모델이 없어 피부색 옷 확인을 건너뛰고 몸 파서의 구분만으로 "
                                        "보정했습니다 (설정 > 모델 관리)")
                else:
                    SC.run(tracker, need_, (lambda f, m: progress(0.0, m)) if progress else None, cancel)
    except Exception as e:
        import traceback
        traceback.print_exc()
        warn.append("몸 피부: 피부색 옷을 확인하지 못해 몸 파서의 구분만으로 보정했습니다 (" + str(e)[:140] + ")")
    # (12/04, 1.30.0) a cut whose constants use the part layer (PART_MASKS) and has none (a new project, or one made by a job that kept it
    # elsewhere): before, the render went on with the old masks and said nothing. Now the layer is made first, the work range's frames and
    # the targets only, faces without landmarks too when PART_FREE is on; with SAM 3.1 missing, it is said
    try:
        if getattr(RE, "PART_MASKS", None) is not None and tracker is not None and getattr(tracker, "store", None) is not None \
                and getattr(tracker.store, "has_face", False):
            from ..track import partlayer as PLY
            a_, b_ = cut.work_range
            tg_ = {int(p_.id) for p_ in cut.targets()} or None
            # (12/07, 지시서 §2) also a layer that does not hold every frame and person of this render (a larger work range, a person added, a
            # frame's file damaged): those alone are made
            miss_ = [] if not PLY.has(tracker) else PLY.missing(tracker, tg_, range(a_, b_))
            if not PLY.has(tracker) or miss_:
                if not PLY.can_build():
                    warn.append("부위 레이어: SAM 3.1 모델이 없어 부위 레이어 없이 렌더했습니다. 납품 때와 마스크가 다를 수 있습니다 (설정 > 모델 관리)")
                else:
                    if miss_:
                        warn.append("부위 레이어: 비어 있거나 손상된 %d곳을 채움" % len(miss_))
                    r_ = PLY.build(tracker, (lambda f, m: progress(0.0, m)) if progress else None, cancel, persons=tg_,
                                   frames=sorted({t_ for t_, _ in miss_}) if miss_ else range(a_, b_),
                                   free=getattr(RE, "PART_FREE", None) is not None)
                    if r_ is None and not (cancel and cancel()):
                        warn.append("부위 레이어를 만들지 못했습니다. 부위 레이어 없이 렌더했습니다")
    except Exception as e:
        import traceback
        traceback.print_exc()
        warn.append("부위 레이어: 만들지 못해 레이어 없이 렌더했습니다 (" + str(e)[:140] + ")")
    return warn


def _render_cut(project: Project, cut: Cut, tracker, out: OutputSettings, progress: Progress = None,
               cancel: Optional[Callable[[], bool]] = None, ext_writer=None,
               preview: Optional[Callable[[int, np.ndarray], None]] = None) -> RenderReport:
    """ext_writer: write the frames into this (an edited timeline's output) instead of a file of its own;
    it is neither closed nor aborted here, and no mattes are written.
    preview(frame, rgb): about once a second, a small picture of the frame just written."""
    rep = RenderReport()
    t_start = time.time()
    from ..core import perf as _PF
    clock = _PF.StageClock()
    # (made by render_cut before the look for spots as a rule, which says so on the tracker: not looked through a second time then, a part
    # layer's every frame is asked for on the NAS)
    if (getattr(tracker, "__dict__", None) or {}).pop("_layers_ready_for", None) != (id(cut), tuple(cut.work_range)):
        for w_ in _layers_ready(cut, tracker, progress, cancel):
            if w_ not in rep.warnings:
                rep.warnings.append(w_)
    info = cut.info
    a, b = cut.work_range
    n = b - a
    W, H = info.width, info.height
    pf = _proc_format(cut, out)
    is_exr = out.format == "exr_half"
    base = output_base(project, cut, out)
    if ext_writer is None:
        base.parent.mkdir(parents=True, exist_ok=True)
    layout = M.plane_layout(pf, W, H)
    subs = layout.subsample
    maxv = layout.max_value
    grid_step = max(2, int(round(W / 480)))
    # one way since 1.22.2: the warp (an older cut's 'separate' mode, its background fill from the neighbouring
    # frames included, was removed; such a cut renders with the warp)
    need_alpha = out.matte_person
    cm = manager()
    in_cs = cut.input_cs or PASSTHROUGH
    convert_cs = bool(out.output_cs) and in_cs != PASSTHROUGH and out.output_cs != in_cs
    # log footage: the retouch runs on the display picture the operator sees, its change is carried back into the log
    disp_ = None
    if in_cs != PASSTHROUGH:
        _v = _vs_for(cut)
        _v.exposure = 0.0
        disp_ = (cm, _v, cut.info.color_range)

    # ---------------- writers
    writer = None
    exr_dir = None
    seq_offset = info.seq_start if info.kind == "sequence" else 0
    tc = info.tc_at(a) if info.timecode else ""
    if ext_writer is not None:
        writer = ext_writer
        rep.out_path = getattr(ext_writer, "path", "")
    elif is_exr:
        exr_dir = Path(M.unique_path(str(base)))
        writer = M.SequenceWriter(str(exr_dir), exr_dir.name, W, H, seq_offset + a)
        rep.out_path = str(exr_dir)
    else:
        path = M.unique_path(str(base) + ".mov")
        audio = None
        if out.include_audio and info.has_audio and info.kind == "video":
            audio = (info.path, (a + info.offset) / info.fps, n / info.fps)
        writer = M.FrameWriter(path, W, H, info.fps_num, info.fps_den, pf, out.format, info, timecode=tc,
                               audio_from=audio)
        rep.out_path = path
    matte_writers: Dict[str, object] = {}
    for kind, on in (("person", out.matte_person), ("warp", out.matte_warp)):
        if not on or ext_writer is not None:
            continue
        if is_exr:
            d = Path(str(exr_dir) + f"_matte_{kind}")
            matte_writers[kind] = M.SequenceWriter(str(d), d.name, W, H, seq_offset + a, gray=True)
            rep.matte_paths.append(str(d))
        else:
            mp = M.unique_path(str(base) + f"_matte_{kind}.mov")
            matte_writers[kind] = M.FrameWriter(mp, W, H, info.fps_num, info.fps_den, "gray16le", "prores_4444",
                                                info, timecode=tc, gray=True)
            rep.matte_paths.append(mp)

    # ---------------- reading
    reader = M.FrameReader(info, a, n, pf, prefetch=4)
    look = _Lookahead(reader, a, b, behind=0, ahead=0)
    matter = None
    if need_alpha:
        try:
            from ..track.infer import Matter
            matter = Matter()
        except Exception as e:
            rep.warnings.append(f"매트 모델을 불러오지 못해 분석용 매트를 사용합니다: {e}")
    matte_scale = (tracker.matte.w / W, tracker.matte.h / H)
    store = tracker.store
    mtx = _matrix_name(info)

    alpha_cache: "OrderedDict[int, np.ndarray]" = OrderedDict()

    def people_alpha_full(f: int) -> Optional[np.ndarray]:
        if f in alpha_cache:
            return alpha_cache[f]
        al = tracker.matte.get(f)
        if al is None:
            return None
        res = cv2.resize(np.asarray(al), (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        alpha_cache[f] = res
        while len(alpha_cache) > 60:
            alpha_cache.popitem(last=False)
        return res

    def to_rgb_small(planes, max_side=1920):
        s = min(1.0, max_side / max(W, H))
        size = (max(2, int(W * s) // 2 * 2), max(2, int(H * s) // 2 * 2))
        if pf == "gbrpf32le":
            g, b_, r = planes
            rgb = np.dstack([r, g, b_])
            if in_cs != PASSTHROUGH:
                rgb = cm.to_display(rgb, _vs_for(cut))
            return cv2.resize(np.clip(rgb, 0, 1), size, interpolation=cv2.INTER_AREA)
        return np.clip(M.yuv_to_rgb(planes, layout, mtx, info.color_range, out_size=size), 0, 1)

    def target_alpha(f: int, planes) -> np.ndarray:
        if matter is not None:
            small = to_rgb_small(planes)
            al = matter(small.astype(np.float32))
            al = cv2.resize(al, (W, H), interpolation=cv2.INTER_LINEAR)
        else:
            al = people_alpha_full(f)
            if al is None:
                al = np.zeros((H, W), np.float32)
        lab = tracker.labels(f)
        if lab is None:
            return al * 0
        tgt_idx = [store.index(p.id) for p in cut.targets() if store.has(p.id)]
        mask = np.isin(lab, tgt_idx).astype(np.uint8)
        mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST).astype(np.float32)
        mask = cv2.GaussianBlur(mask, (0, 0), 1.5)
        return np.clip(al * mask, 0, 1)

    # ---------------- speed: frames in parallel (warp mode) and the warp on the GPU when that is faster here
    import os
    import threading
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    from ..core import perf as PF
    parallel = not out.matte_person
    n_workers = max(1, min(4, (os.cpu_count() or 2) // 2)) if parallel else 1
    if parallel and os.environ.get("CONTOUR_RENDER_THREADS", "").isdigit():
        n_workers = max(1, int(os.environ["CONTOUR_RENDER_THREADS"]))
    prep_lock = threading.Lock()
    warper = [None, False]                 # GPU warper (None = CPU), decided
    gate = PF.FrameGate(n_workers if parallel else 1, people=sum(1 for p_ in cut.targets()) or 1, megapixels=W * H / 1e6)

    def do_warp(planes_, fr_):
        with clock("warp"):
            return do_warp_(planes_, fr_)

    def do_warp_(planes_, fr_):
        if warper[0] is not None:
            try:
                return warper[0].warp_planes(planes_, subs, fr_, maxv)
            except Exception as e:
                warper[0] = None
                rep.warnings.append(f"GPU 워프 오류로 CPU로 전환: {e.__class__.__name__}")
        return F.warp_planes(planes_, subs, fr_, maxv)

    # the knee tone through time (1.26): the pictures are prepared a few ahead, in a thread of their own, and a picture is worked on when the pictures round it
    # have been looked at (retouch.engine.KneeLook); off, every picture is prepared by the one that works on it
    # (11/28) the frames' analysis saved before (retouch.prepcache, CONTOUR_PREP_CACHE / _MODE read): a frame found there is not prepared again,
    # and nothing is prepared ahead for it; a frame not found is prepared as ever
    from ..retouch import prepcache as PCACHE
    pc_reader = PCACHE.reader_for_render(cut, a, b, rep.warnings)
    pc_writer = PCACHE.writer_for_render(cut, a, b, rep.warnings) if pc_reader is None else None
    if pc_reader is None and pc_writer is None:            # (1.28) 설정 > 렌더할 때 분석 저장: the cut's own folder
        pc_reader, pc_writer = PCACHE.for_project_render(project, cut, a, b, rep.warnings)
    kept_ = getattr(tracker, "_as_prep", None) if tracker is not None else None
    if pc_reader is None and kept_ is not None and int(kept_[1]) == int(a) and int(kept_[2]) == int(b):
        # (12/20) the frames the look for spots prepared (_auto_spots), with the marks of now: a frame not there is prepared as ever. A writer
        # for the cut's own folder (설정 > 렌더할 때 분석 저장) is given every frame as the render takes it
        pc_reader = _MarksReader(kept_[0], cut, tracker, pc_writer)
    # (1.28) from the saved analysis nothing is prepared in the frames' lock, so more frames go side by side: 8 on 18 cores (c026, 4 people,
    # 35 frames: 4 at once 3.16, 6 2.64, 8 2.46 s a frame, every frame the same); the gate still takes slots away when memory runs short
    if pc_reader is not None and parallel and not os.environ.get("CONTOUR_RENDER_THREADS", "").isdigit():
        n_ra = max(1, min(READ_WORKERS, (os.cpu_count() or 2) // 2))
        if n_ra > n_workers:
            n_workers = n_ra
            gate = PF.FrameGate(n_workers, people=sum(1 for p_ in cut.targets()) or 1, megapixels=W * H / 1e6)

    # (12/05) other programs open, or a computer with little memory: core.memguard. Low mode (one at a time everywhere, small caches) from the
    # start when one frame's work does not fit what is free; out of memory in a frame: that frame again in low mode after a wait; memory
    # critical: no new frame until the frames under way finish. The frames come out the same, only slower.
    from ..retouch import rawahead as RA
    from ..core import memguard as MG
    people_ = sum(1 for p_ in cut.targets()) or 1
    mg_ = {"oom": 0, "waits": 0, "waited": False}

    def tell(msg):
        if progress:
            try:
                progress(rep.frames / max(1, n), msg)
            except Exception:
                pass

    def low_now(reason):
        if MG.set_low(True, reason):
            rep.warnings.append("메모리 부족 대응: " + reason + " → 한 사람·한 프레임씩, 미리 만들기 끔, 캐시 축소 (결과는 같고 느려짐)")
        gate.to_one()
        if tracker is not None:
            RA.stop_for_render(tracker)      # (frames made ahead hold memory; made in line from here)
        MG.squeeze()

    _memory_start(cut, W, H, rep.warnings, low_now)

    # (12/07, 지시서 §4-3) the skin colour models' pictures read ahead (engine.prewarm_models) after the saved analysis is looked for and the
    # memory's measure is taken: a render from a complete saved analysis makes no model (a frame it misses makes its own as ever), and the
    # pictures read ahead no longer count against the memory the render starts with. Before, they were read first of all
    rep.prewarm = {}
    if tracker is not None and pc_reader is None and not MG.low():
        try:
            if progress is not None:
                progress(0.0, "피부색 모델 준비 중")
            rep.prewarm = RE.prewarm_models(cut, tracker)
        except Exception:
            import traceback
            traceback.print_exc()
    elif pc_reader is not None:
        rep.prewarm = dict(frames=0, skipped="saved analysis")

    def with_retry(t_, fn):
        """fn() again after a wait in low mode when it ran out of memory (memguard.RETRIES times)."""
        tries = 0
        while True:
            try:
                return fn()
            except Exception as e:
                if not (MG.on() and MG.is_passing(e)) or tries > MG.RETRIES or (cancel and cancel()):
                    raise
                tries += 1
                print("frame", t_, "made again:", repr(e)[:200], flush=True)
                if tries > MG.RETRIES:
                    MG.strict_off_for_good()     # (the last time: a stage that fails is left out as outside a render, and the report says so)
                    continue
                if not MG.is_oom(e):             # (the original not read, after the reader's own tries: core.media.READ_AGAIN)
                    mg_["read"] = mg_.get("read", 0) + 1
                    time.sleep(1.0)
                    continue
                mg_["oom"] += 1
                low_now(f"프레임 {t_}에서 메모리 부족")
                MG.wait_for(MG.LOW_GB, timeout=MG.WAIT_S if not mg_["waited"] else MG.WAIT_AGAIN_S, tell=tell, cancel=cancel)
                mg_["waited"] = True

    pc_off = [False]

    def prepare_(t_):
        with clock("prepare"):
            rf_p = RE.prepare(cut, tracker, t_)
        if pc_writer is not None and not pc_off[0]:
            try:
                pc_writer.put(t_, rf_p)
            except Exception as e:          # noqa: BLE001  (the render goes on without saving; said once)
                pc_off[0] = True
                rep.warnings.append("분석 저장 오류: " + str(e)[:120])
        return rf_p

    def prep_frame(t_):
        if pc_reader is not None:
            with clock("prepare"):
                ok_, rf_c = pc_reader.get(t_)
                if ok_:
                    return RE.late(rf_c, tracker)      # (what goes by the tracks alone is set as prepare() sets it now)
        return prepare_(t_)

    # (the knee look takes its frames from the saved analysis too: what it does to them, the knees' strength through time, is done as ever)
    knee_look = None
    if parallel and n_workers > 1 and getattr(RE.BTN, "KNEE_ENV", False):
        knee_look = RE.KneeLook(lambda t_: with_retry(t_, lambda: prep_frame(t_)), lambda t_: F.build_input(cut, tracker, t_), prep_lock, a, b, tracker.proxy)

    # the raw frames (each frame's masks on their own, most of the serial stage) made ahead in helper processes when the environment asks for them
    # (CONTOUR_RAW_PROCS): retouch.rawpool. What a frame gets is the same; a frame no helper made is made here as before.
    from ..retouch import rawpool as RP
    raw_pool = RP.start_for_render(project, cut, tracker, a, b) if pc_reader is None else None
    # (1.27) without helper processes: the next frames' own masks made ahead in threads of this process, where the computer has
    # the memory and the cores (retouch.rawahead, core.perf.raw_ahead). The same masks; the serial stage waits on them less.
    from ..retouch import rawahead as RA
    raw_ahead = RA.start_for_render(cut, tracker, a, b) if raw_pool is None and pc_reader is None else None

    # the retouch of each frame done in helper processes when the environment asks for them (CONTOUR_APPLY_PROCS): retouch.applypool
    from ..retouch import applypool as AP
    apply_pool = AP.start_for_render(subs, maxv, pf, disp_, info.color_range) if parallel and n_workers > 1 else None

    def stop_raw(ok=False):
        if pc_writer is not None and not getattr(rep, "_pc_closed", False):
            rep._pc_closed = True
            try:
                pc_writer.close(ok and not rep.cancelled and not pc_off[0])
            except Exception as e:          # noqa: BLE001
                rep.warnings.append("분석 저장 오류: " + str(e)[:120])
        if pc_reader is not None and not getattr(rep, "_pc_said", False):
            rep._pc_said = True
            rep.accel = (rep.accel + " · " if rep.accel else "") + f"저장된 분석 {pc_reader.hit}/{pc_reader.hit + pc_reader.miss}"
            try:
                bad_ = pc_reader.summary()          # (12/07) frames of the folder that could not be read: prepared again, said once for the cut
                if bad_:
                    rep.warnings.append(bad_)
            except Exception:
                pass
        if apply_pool is not None:
            try:
                sa_ = apply_pool.close()
                rep.apply_pool = sa_
                rep.accel = (rep.accel + " · " if rep.accel else "") + f"보정 도우미 {sa_.get('helpers')}개 ({sa_.get('done')}/{sa_.get('done', 0) + sa_.get('local', 0)})"
            except Exception:
                pass
        if raw_ahead is not None:
            sr_ = RA.stop_for_render(tracker)
            if sr_ is not None:
                try:
                    rep.raw_ahead = sr_
                except Exception:
                    pass
        st_ = RP.stop_for_render(tracker) if raw_pool is not None else None
        if st_ is not None:
            try:
                rep.raw_pool = st_
            except Exception:
                pass
            rep.accel = (rep.accel + " · " if rep.accel else "") + f"준비 도우미 {st_.get('helpers')}개 ({st_.get('taken')}/{st_.get('taken', 0) + st_.get('local', 0)})"

    # (1.27.1) the retouch held steady through time (retouch.temporal): a frame's retouch made the median of its own and its neighbours', so what
    # fools a stage on one frame only does not blink. The frames are warped and written after it, in order.
    from ..retouch import temporal as TM
    steadier = TM.Steadier(subs, maxv) if TM.STEADY else None
    held_fr = {}

    knee_got = {}

    def process(t_, planes_):
        with gate.frame(t_):
            try:
                return with_retry(t_, lambda: _process(t_, planes_))
            finally:
                knee_got.pop(t_, None)

    def _process(t_, planes_):
        t_p = time.perf_counter()
        if knee_look is not None:
            if t_ not in knee_got:             # (handed on once: a frame made again takes what it was given)
                knee_got[t_] = knee_look.get(t_)
            rf_, fi_ = knee_got[t_]
        elif pc_reader is not None:
            ok_, rf_ = pc_reader.get(t_)       # (read and unpacked side by side: the folder is not the tracker)
            if ok_:
                rf_ = RE.late(rf_, tracker)        # (the tracks' landmarks only: read without the lock)
            with prep_lock:
                if not ok_:
                    rf_ = RE.prepare(cut, tracker, t_)
                fi_ = F.build_input(cut, tracker, t_)
        else:
            with prep_lock:                    # tracker caches are not shared between threads
                rf_ = RE.prepare(cut, tracker, t_)
                if pc_writer is not None and not pc_off[0]:
                    try:
                        pc_writer.put(t_, rf_)
                    except Exception as e:          # noqa: BLE001
                        pc_off[0] = True
                        rep.warnings.append("분석 저장 오류: " + str(e)[:120])
                fi_ = F.build_input(cut, tracker, t_)
        clock.add("prepare" if knee_look is None else "prepare_wait", time.perf_counter() - t_p)   # (the wait for the lock with it: what the serial stage costs a frame)
        t_a = time.perf_counter()
        if rf_ is not None and not rf_.empty():
            # (1.27) how many frames are retouched at once goes by the memory the computer has left (perf.FrameGate): told
            # here whether the whole frame is worked on (a body effect) or the people's pieces
            try:
                gate.hint(any(RE.roi_job_ok(j_) is not True for j_ in rf_.jobs))
            except Exception:
                gate.hint(True)
            with gate.apply(t_):
                res_ = apply_pool.apply(t_, planes_, rf_) if apply_pool is not None else None
                if res_ is None:
                    RE.masks_f32(rf_)
                    res_ = RE.apply_planes(planes_, subs, maxv, pf, rf_, 1.0, disp_, info.color_range)
            planes_ = res_
        if RE.FRAME_SMOOTH:
            planes_ = RE.frame_smooth(planes_, subs, maxv, pf, t_, info.color_range)    # (12/02) skin smoothing by hand on frames without a face
        if RE.FRAME_SPOTS:
            planes_ = RE.frame_spots(planes_, subs, maxv, pf, t_, info.color_range)     # (12/02) spots by hand on frames without a face
        clock.add("apply", time.perf_counter() - t_a)
        with clock("warp"):
            fr_ = F.compute_field(fi_, W, H, grid_step)
        if not warper[1] and not fr_.empty():
            with prep_lock:
                if not warper[1]:
                    from .gpu import choose
                    warper[0], line = choose(planes_, subs, fr_, maxv)
                    rep.accel = line
                    warper[1] = True
        if steadier is not None:
            return planes_, fr_, None              # warped after the steadying
        return planes_, fr_, do_warp(planes_, fr_)

    def emit(t_, src_, planes_, fr_, outp_=None, alpha_out_=None):
        """a retouched frame in order: through the steadier (when on), then warped and written"""
        if steadier is None:
            write_frame(t_, outp_ if outp_ is not None else do_warp(planes_, fr_), fr_, alpha_out_)
            return
        held_fr[t_] = fr_
        with clock("steady"):
            out_ = list(steadier.push(t_, src_, planes_))
        for tt_, pl_ in out_:
            f_ = held_fr.pop(tt_)
            write_frame(tt_, do_warp(pl_, f_), f_)

    def emit_end():
        if steadier is not None:
            with clock("steady"):
                out_ = list(steadier.flush())
            for tt_, pl_ in out_:
                f_ = held_fr.pop(tt_)
                write_frame(tt_, do_warp(pl_, f_), f_)

    last_preview = [0.0]

    def write_frame(t_, outp_, fr_, alpha_out_=None):
        if convert_cs and pf == "gbrpf32le":
            g, b_, r = outp_
            rgb = cm.convert(np.dstack([r, g, b_]), in_cs, out.output_cs)
            outp_ = [rgb[..., 1].copy(), rgb[..., 2].copy(), rgb[..., 0].copy()]
        with clock("encode"):
            writer.write(outp_)
        if preview is not None and time.time() - last_preview[0] >= 1.0:
            last_preview[0] = time.time()
            try:
                preview(int(t_), preview_rgb(outp_, pf, maxv))
            except Exception:
                pass
        if "person" in matte_writers:
            am = alpha_out_ if alpha_out_ is not None else np.zeros((H, W), np.float32)
            _write_matte(matte_writers["person"], am, is_exr, seq_offset + t_)
        if "warp" in matte_writers:
            if fr_.empty():
                wm = np.zeros((H, W), np.float32)
            else:
                D = F.upsample(fr_)
                wm = np.clip(np.hypot(D[..., 0], D[..., 1]) / 3.0, 0, 1)
            _write_matte(matte_writers["warp"], wm, is_exr, seq_offset + t_)
        rep.frames += 1
        if progress:
            note_ = gate.summary()              # (said while it renders too: why this render takes fewer frames at once than the computer's cores allow)
            progress(rep.frames / max(1, n), "렌더 " + pace_text(rep.frames, n, time.time() - t_start) + (" · " + note_ if note_ else ""))

    if parallel and n_workers > 1:
        pool = ThreadPoolExecutor(max_workers=n_workers)
        pending: "deque" = deque()
        if knee_look is not None:
            knee_look.start()
        try:
            for t in range(a, b):
                if cancel and cancel():
                    rep.cancelled = True
                    break
                with clock("decode"):
                    look.advance(t)
                    planes = look.get(t)
                if planes is None:
                    rep.warnings.append(f"프레임 {t}에서 디코딩이 끝났습니다.")
                    break
                if MG.on() and MG.level() == "critical":
                    # (12/05) no new frame while memory is critical: the frames under way finish first, then a wait for memory
                    while pending and MG.level() == "critical":
                        t0_, s0_, fut = pending.popleft()
                        pl0, fr0, outp0 = fut.result()
                        emit(t0_, s0_, pl0, fr0, outp0)
                    if MG.level() == "critical":
                        mg_["waits"] += 1
                        low_now(f"남은 메모리 {max(0.0, MG.free_gb()):.1f} GB")
                        MG.wait_for(MG.LOW_GB, timeout=MG.WAIT_S if not mg_["waited"] else MG.WAIT_AGAIN_S, tell=tell, cancel=cancel)
                        mg_["waited"] = True
                src_copy = [np.array(p_, copy=True) for p_ in planes] if steadier is not None else None
                pending.append((t, src_copy, pool.submit(process, t, planes)))
                while len(pending) > (2 if MG.low() else (gate.slots * 2 + 1 if MG.reduced() else n_workers * 2)) \
                        or (pending and pending[0][2].done()):
                    t0_, s0_, fut = pending.popleft()
                    pl0, fr0, outp0 = fut.result()
                    emit(t0_, s0_, pl0, fr0, outp0)
            while pending and not rep.cancelled:
                t0_, s0_, fut = pending.popleft()
                pl0, fr0, outp0 = fut.result()
                emit(t0_, s0_, pl0, fr0, outp0)
            if not rep.cancelled:
                emit_end()
        except Exception:
            if knee_look is not None:
                knee_look.stop()
            stop_raw()
            gate.close()
            pool.shutdown(wait=False, cancel_futures=True)
            reader.close()
            if writer and ext_writer is None:
                writer.abort()
            for w in matte_writers.values():
                w.abort()
            raise
        if knee_look is not None:
            knee_look.stop()
        # (12/07, 지시서 §4-4: a render cancelled 30 s in took 19 s to stop, finishing the frames under way) cancelled: the frames under way are
        # not waited for (nothing of theirs is written)
        pool.shutdown(wait=not rep.cancelled, cancel_futures=True)
        gate.close()
        a_range = range(0)
    else:
        a_range = range(a, b)

    try:
        for i, t in enumerate(a_range):
            if cancel and cancel():
                rep.cancelled = True
                break
            with clock("decode"):
                look.advance(t)
                planes = look.get(t)
            if planes is None:
                rep.warnings.append(f"프레임 {t}에서 디코딩이 끝났습니다.")
                break
            if MG.on() and MG.level() == "critical":
                mg_["waits"] += 1
                low_now(f"남은 메모리 {max(0.0, MG.free_gb()):.1f} GB")
                MG.wait_for(MG.LOW_GB, timeout=MG.WAIT_S if not mg_["waited"] else MG.WAIT_AGAIN_S, tell=tell, cancel=cancel)
                mg_["waited"] = True
            src_copy = [np.array(p_, copy=True) for p_ in planes] if steadier is not None else None

            def one_(t_=t, planes_=planes):
                rf_ = prep_frame(t_)
                with clock("apply"):
                    return RE.apply_planes(planes_, subs, maxv, pf, rf_, 1.0, disp_, info.color_range) if rf_ is not None else planes_
            planes = with_retry(t, one_)
            if RE.FRAME_SMOOTH:
                planes = RE.frame_smooth(planes, subs, maxv, pf, t, info.color_range)
            if RE.FRAME_SPOTS:
                planes = RE.frame_spots(planes, subs, maxv, pf, t, info.color_range)
            with clock("prepare"):
                fi = F.build_input(cut, tracker, t)
            with clock("warp"):
                fr = F.compute_field(fi, W, H, grid_step)
            alpha_out = None
            if not warper[1] and not fr.empty():
                from .gpu import choose
                warper[0], line = choose(planes, subs, fr, maxv)
                rep.accel = line
                warper[1] = True
            if steadier is not None and not out.matte_person:
                emit(t, src_copy, planes, fr)
                continue
            outp = do_warp(planes, fr)
            if out.matte_person:
                ta = target_alpha(t, planes)
                alpha_out = np.clip(F.warp_planes([ta], [(1, 1)], fr, 1.0)[0], 0, 1) if not fr.empty() else ta
            write_frame(t, outp, fr, alpha_out)
        if not rep.cancelled:
            emit_end()
    except Exception:
        stop_raw()
        reader.close()
        if writer and ext_writer is None:
            writer.abort()
        for w in matte_writers.values():
            w.abort()
        raise
    stop_raw(ok=rep.frames >= n)
    reader.close()
    if not rep.cancelled and rep.frames < n:
        # the source ended early: a shorter file is not this cut (in an edited timeline every later shot would move)
        if writer and ext_writer is None:
            writer.abort()
        for w in matte_writers.values():
            w.abort()
        raise RuntimeError(f"원본에서 {rep.frames}/{n} 프레임만 읽혀 렌더를 중단했습니다 (파일이 잘렸거나 메타데이터의 프레임 "
                           f"수가 실제와 다릅니다). 원본을 다시 내보낸 뒤 렌더하세요.")
    if writer and ext_writer is None:
        if rep.cancelled:
            writer.abort()
        else:
            writer.close()
    for w in matte_writers.values():
        if rep.cancelled:
            w.abort()
        else:
            w.close()
    rep.seconds = time.time() - t_start
    rep.stages = clock.report()
    rep.__dict__.pop("_clock", None)
    if mg_["oom"] or mg_["waits"] or MG.low():
        rep.accel = (rep.accel + " · " if rep.accel else "") + (f"메모리 부족 대응 (다시 처리 {mg_['oom']}번, 대기 {mg_['waits']}번)"
                                                                  if (mg_["oom"] or mg_["waits"]) else "저메모리 모드")
    if parallel and n_workers > 1:
        rep.accel = (rep.accel + " · " if rep.accel else "") + (f"프레임 {n_workers}개 동시 처리" if not MG.low() else "한 프레임씩")
        if gate.summary():
            rep.accel += " (" + gate.summary() + ")"
    return rep


def _write_matte(w, alpha: np.ndarray, is_exr: bool, frame_no: int) -> None:
    if is_exr:
        w.write([alpha.astype(np.float32)])
    else:
        w.write([np.clip(alpha * 65535 + 0.5, 0, 65535).astype(np.uint16)])


def _vs_for(cut: Cut):
    from ..core.colour import ViewSettings
    from ..core.settings import settings
    s = settings()
    return ViewSettings(input_cs=cut.input_cs or PASSTHROUGH, display=s.display, view=s.view, lut_path=cut.lut_path)
