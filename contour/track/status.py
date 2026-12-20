"""Beauty status of a cut, decided from its analysis.

none   리터칭 불필요   nobody, or nobody whose face is seen (back, far away, a hand over it all along)
small  얼굴 작음       faces seen, but all smaller than SMALL_FACE px wide (a retouch would not show)
good   적용 양호       every retouched face followed most of the time with confident tracking
bad    인식 불량       a retouched face lost often, tracking unsure, or (transitions) two shots mixed

The user can override it (status["user"]) and mark the cut as checked (status["reviewed"]).
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

SMALL_FACE = 60          # px, face width (jaw to jaw) on a 1920 wide source (scaled for larger ones)
FACE_OK = 0.8            # share of a person's frames with a usable face
TRACK_OK = 0.3           # share of a person's frames with confident body tracking (neck, shoulders)
LABEL = {"none": "리터칭 불필요", "small": "얼굴 작음", "good": "적용 양호", "bad": "인식 불량", "pending": "분석 전",
         "skip": "제외"}


def body_edited(cut, pids=None) -> bool:
    """Body or proportion edits (which follow the body tracking) on these people (any person: None)."""
    try:
        from ..core.params import BODY_KEYS, SHAPE_KEYS, default
    except Exception:
        return False
    keys = set(BODY_KEYS) | set(SHAPE_KEYS)
    for pid, pp in (cut.params or {}).items():
        try:
            if pids is not None and int(pid) not in pids:
                continue
        except (TypeError, ValueError):
            pass
        for k, c in pp.amounts.items():
            if k not in keys:
                continue
            d = default(k)
            if abs(c.base - d) > 1e-6 or any(abs(v - d) > 1e-6 for v in c.keys.values()):
                return True
        if getattr(pp, "body_sculpt", None):
            return True
    return False


def effective(cut) -> str:
    st = cut.status or {}
    if st.get("work") == "skip":
        return "none"                       # marked 작업 불필요 by the user
    v = st.get("user") or st.get("auto") or ("none" if cut.tl.get("kind") in ("gap",) else "pending")
    # the body tracking is unsure for someone: a problem only once that body is being reshaped
    if v == "good" and not st.get("user") and st.get("body_weak") and body_edited(cut, set(st["body_weak"])):
        return "bad"
    return v


def reason(cut) -> str:
    st = cut.status or {}
    if effective(cut) == "bad" and st.get("auto") == "good" and st.get("body_weak"):
        return st.get("body_reason", "몸 추적 약함")
    return st.get("reason", "")


STILL_RES = 0.010       # body points' deviation from one rigid motion (p90, share of the body's size)
STILL_FACE_RES = 0.004   # (12/19) a still figure whose face points move past one rigid motion by this (of the face width, p90) is a person
STILL_BIG_FACE = 0.10    # (12/19) a still figure whose face is this wide in the frame (of its width) is a person (a close-up)
STILL_BIG_BODY = 0.35    # (12/19) a still figure whose body is this tall (of the frame's height) is a person
STILL_NONE_LIVE = True   # (12/19) when every figure seen long enough is still, none is taken for a picture
STILL_ROW_TOP = 0.1      # (12/19) a faceless still figure whose body top is this near (of its height) to a person's, as tall, is in the row
STILL_ROW = True         # (12/19) two or more still figures in a row (same size, same height, seen together) are a posing group
STILL_FRAMES = 14       # seen at least this long before a figure can be called a picture


def still_pictures(st, frame_w: float = 0.0, frame_h: float = 0.0) -> set:
    """Ids of figures that never move on their own: people on posters, photos, screens. The person detector
    finds them like anyone else; their body points follow one rigid motion (the camera's) through the whole
    shot, within the models' own repeatability, which a living person (breathing, swaying, talking) does not."""
    out = set()
    if st is None:
        return out
    K = st.final[:, :, :17, :]
    for p, pid in enumerate(st.pids):
        pres = np.nonzero(st.present[p])[0]
        ref = None
        res = []
        for t in pres:
            if t > 0 and ref is not None and (st.jump[t - 1] if t - 1 < len(st.jump) else False):
                ref = None
            k = K[p, t]
            ok = np.isfinite(k[:, :2]).all(1) & (np.nan_to_num(k[:, 2]) > 0.5)
            if ok.sum() < 4:
                continue
            if ref is None:
                ref = (k, ok)
                continue
            m = ok & ref[1]
            if m.sum() < 4:
                continue
            A, _ = cv2.estimateAffinePartial2D(ref[0][m, :2].astype(np.float32), k[m, :2].astype(np.float32))
            if A is None:
                continue
            q = ref[0][m, :2] @ A[:, :2].T + A[:, 2]
            size = max(float(np.ptp(k[m, :2], 0).max()), 1.0)
            res.append(float(np.median(np.linalg.norm(q - k[m, :2], axis=1)) / size))
        if len(res) + 1 >= STILL_FRAMES and float(np.quantile(res, 0.9)) < STILL_RES:
            out.add(int(pid))
    if out:
        out -= _live_peers(st, out)
    if out and frame_h > 0 and STILL_BIG_BODY:
        # (12/19, ZB1 KJW LIVE 007, 010, 017: players of the orchestra holding still, one a silhouette in the foreground, one half hidden: no
        # face to tell by) a figure this tall in the frame is someone standing in the shot, not a print on its wall
        for p, pid in enumerate(st.pids):
            if int(pid) not in out:
                continue
            K = st.final[p, :, :, :2][st.present[p]]
            K = K[np.isfinite(K).all((1, 2))] if len(K) else K
            if len(K) and float(np.median(K[:, :, 1].max(1) - K[:, :, 1].min(1))) >= STILL_BIG_BODY * frame_h:
                out.discard(int(pid))
    if out:
        out -= _live_faces(st, out, frame_w)
    if out and STILL_NONE_LIVE:
        # (12/19, ILLIT c028: four members holding a pose through a whole wide shot) a picture is told from the people round it; when no one in
        # the shot moves at all there is no one to tell it from, and a shot of nothing but prints is rarer than a group holding still
        seen = {int(pid) for p, pid in enumerate(st.pids) if int(np.count_nonzero(st.present[p])) + 1 >= STILL_FRAMES}
        if seen and seen <= out:
            out = set()
    return out


def _live_faces(st, cand: set, frame_w: float) -> set:
    """(12/19, ILLIT POP HOLIDAY c007 c011 c028 c033 c049: members posing still for a second or two were called pictures and left out of the
    retouch, five cuts) of the figures that kept still, those whose own face says they are people: the face's points move on their own (a blink,
    the lips: STILL_FACE_RES of the face width past one rigid motion, p90), the face is big in the frame (STILL_BIG_FACE of its width: a
    close-up), or two or more of them stand in a row (the same size, the same height, seen together: a posing group; posters are rarely hung as
    a row of faces at people's height, and taking a person for a picture costs far more than the reverse)"""
    keep = set()
    geo = {}
    for p, pid in enumerate(st.pids):
        pid = int(pid)
        if pid not in cand:
            continue
        F = st.face[p, :, :, :2]
        ts = [int(t) for t in np.nonzero(st.present[p])[0] if np.isfinite(F[t]).all()]
        if not ts:
            continue
        ws = [float(np.hypot(*(F[t, 16] - F[t, 0]))) for t in ts]
        wf = float(np.median(ws))
        tops = [float(np.min(F[t, :, 1])) for t in ts]
        geo[pid] = (float(np.median(tops)), wf, set(ts))
        if frame_w > 0 and STILL_BIG_FACE and wf >= STILL_BIG_FACE * frame_w:
            keep.add(pid)
            continue
        if STILL_FACE_RES and len(ts) >= STILL_FRAMES:
            ref, res = F[ts[0]], []
            for t in ts[1:]:
                A, _ = cv2.estimateAffinePartial2D(ref.astype(np.float32), F[t].astype(np.float32))
                if A is None:
                    continue
                q = ref @ A[:, :2].T + A[:, 2]
                res.append(float(np.median(np.linalg.norm(q - F[t], axis=1))) / max(wf, 1.0))
            if res and float(np.quantile(res, 0.9)) > STILL_FACE_RES:
                keep.add(pid)
                continue
    if STILL_ROW:
        # (12/19, ILLIT c049 p2: a member with her back half turned, no face found, standing in the row) a figure with no face is judged by its
        # body: as tall as a figure taken for a person and standing on the same line
        body = {}
        for p, pid in enumerate(st.pids):
            K = st.final[p, :, :, :2][st.present[p]]
            K = K[np.isfinite(K).all((1, 2))] if len(K) else K
            if len(K):
                y0 = np.nanmin(K[:, :, 1], 1)
                y1 = np.nanmax(K[:, :, 1], 1)
                body[int(pid)] = (float(np.median(y0)), float(np.median(y1 - y0)), set(int(t) for t in np.nonzero(st.present[p])[0]))
        for c in cand:
            if c in geo or c in keep or c not in body:
                continue
            tc, hc, sc = body[c]
            for pid, (tp, hp, sp) in body.items():
                if pid == c or (pid in cand and pid not in keep) or hc <= 0 or hp <= 0 or len(sc & sp) < 3:
                    continue
                if max(hc, hp) / min(hc, hp) <= PEER_FACE and abs(tc - tp) <= STILL_ROW_TOP * max(hc, hp):
                    keep.add(c)
                    break
        for c in list(geo):
            if c in keep:
                continue
            tc, wc, sc = geo[c]
            for pid, (tp, wp, sp) in geo.items():
                if pid == c or len(sc & sp) < 3 or wc <= 0 or wp <= 0:
                    continue
                if max(wc, wp) / min(wc, wp) <= PEER_FACE and abs(tc - tp) <= PEER_TOP * max(wc, wp):
                    keep.add(c)
                    break
    return keep


PEER_FACE = 1.33        # face width ratio of two people standing in one row
PEER_TOP = 1.0          # head heights apart, in face widths


def _live_peers(st, cand: set) -> set:
    """Of the figures that kept still, those standing in a row with someone who moves: a face the same size, the
    head at the same height, seen at the same time. Members posing still for a few seconds next to the others are
    as rigid as a print (ILLIT 018II7RF: two of four members side by side were called pictures and dropped out of the
    retouch), and taking a real person for a picture costs far more than retouching a face on a poster. Posters on
    a wall are smaller or higher than the people in front of them (2611 cut 008)."""
    geo = {}
    for p, pid in enumerate(st.pids):
        K = st.final[p, :, :17]
        F = st.face[p, :, :, :2]
        tops, wfs, ts = [], [], []
        for t in np.nonzero(st.present[p])[0]:
            k = K[t]
            ok = np.isfinite(k[:, :2]).all(1) & (np.nan_to_num(k[:, 2]) > 0.5)
            if ok.sum() < 4 or not np.isfinite(F[t]).all():
                continue
            tops.append(float(k[ok, 1].min()))
            wfs.append(float(np.hypot(*(F[t, 16] - F[t, 0]))))
            ts.append(int(t))
        if len(ts) >= 3:
            geo[int(pid)] = (float(np.median(tops)), float(np.median(wfs)), set(ts))
    keep = set()
    for c in cand:
        if c not in geo:
            continue
        tc, wc, sc = geo[c]
        for pid, (tp, wp, sp) in geo.items():
            if pid in cand or wc <= 0 or wp <= 0:
                continue
            if len(sc & sp) < 3:
                continue
            if max(wc, wp) / min(wc, wp) <= PEER_FACE and abs(tc - tp) <= PEER_TOP * max(wc, wp):
                keep.add(c)
                break
    return keep


def face_widths(st, p: int) -> np.ndarray:
    f = st.face[p, :, :, :2]
    ok = st.present[p] & np.isfinite(f).all((1, 2)) & (st.face_vis[p] >= 0.5)
    w = np.full(st.n, np.nan, np.float32)
    if ok.any():
        w[ok] = np.hypot(*(f[ok, 16] - f[ok, 0]).T)
    return w


def evaluate(cut, tracker, make_targets: bool = False) -> dict:
    """Sets cut.status["auto"/"reason"/"metrics"]; with make_targets every person whose face is seen well
    becomes a beauty target (group shots: all members)."""
    st = tracker.store if tracker is not None else None
    res = dict(auto="none", reason="", metrics={})
    face_ok, small_face, track_ok = FACE_OK, SMALL_FACE, TRACK_OK
    try:
        from ..learn.statuscal import rules
        r_ = rules()
        if r_:
            face_ok, small_face, track_ok = r_["face_ok"], r_["small"], r_["track_ok"]
    except Exception:
        pass
    # face size in source pixels, judged against an HD frame: on a 4K source a 60 px face is half as large on
    # screen, and its retouch shows as little
    small_face *= max(1.0, float(getattr(cut.info, "width", 1920) or 1920) / 1920.0)
    kind = cut.tl.get("kind", "clip")
    if kind == "gap":
        res["reason"] = "검정/빈 구간"
    elif st is None or not st.present.any():
        res["reason"] = "인물 없음"
    elif not getattr(st, "has_face", False):
        res.update(auto="bad", reason="얼굴 분석 없음 (다시 분석 필요)")
    else:
        a, b = cut.work_range
        span = max(1, b - a)
        rows = []
        still = {q.id for q in cut.persons if getattr(q, "still", False)}
        yn = getattr(st, "raw", {}).get("face_yunet")
        for p, pid in enumerate(st.pids):
            if int(pid) in still:
                continue                    # a poster or photo: not someone the shot is about
            pres = st.present[p]
            n = int(pres.sum())
            if n < max(3, 0.15 * span):
                continue
            w = face_widths(st, p)
            seen = np.isfinite(w)
            med = float(np.nanmedian(w)) if seen.any() else 0.0
            # frames the face should have been followed in: where it was, or where the separate face detector
            # (YuNet) saw one. A face behind a cushion, a hand or a turned head is not a miss.
            exp = seen.copy()
            if yn is not None and p < yn.shape[0]:
                det = pres & (np.nan_to_num(yn[p, :, 0, 2]) > 0)
                # only a face on this person's own head (the detector's search box also reaches a neighbour's)
                hd = st.final[p, :, :5, :2]
                ok_h = np.isfinite(hd).all(2) & (np.nan_to_num(st.final[p, :, :5, 2]) > 0.3)
                for t in np.nonzero(det)[0]:
                    pts = hd[t][ok_h[t]]
                    if len(pts) >= 2:
                        spread = max(float(np.ptp(pts, 0).max()), 1.0)
                        if np.linalg.norm(pts.mean(0) - yn[p, t, 0, :2]) > 1.2 * spread:
                            det[t] = False
                exp |= det
            rows.append(dict(pid=int(pid), frames=n, face_share=float(seen.sum() / n), face_px=round(med, 1),
                             face_hit=float(seen.sum() / max(1, int(exp.sum()))),
                             track=float((st.auto_conf[p][pres] >= cut.tracking.conf_threshold).mean())))
        res["metrics"] = dict(persons=rows)
        faces = [r for r in rows if r["face_share"] >= 0.2]
        if not faces:
            res["reason"] = "얼굴이 보이는 인물 없음"
        elif all(r["face_px"] < small_face for r in faces):
            res.update(auto="small", reason=f"얼굴 폭 {max(r['face_px'] for r in faces):.0f}px 이하")
        else:
            main = [r for r in faces if r["face_px"] >= small_face]
            if make_targets:
                ids = {r["pid"] for r in main}
                for q in cut.persons:
                    # pictures, people only the finder saw and tracks it never confirmed stay as analysis left
                    # them (protected) until the user makes them targets
                    if q.id in ids and q.role != "ignore" and not getattr(q, "still", False) \
                            and not getattr(q, "hold", ""):
                        q.role = "target"
            tg = {q.id for q in cut.persons if q.role == "target"}
            judged = [r for r in main if r["pid"] in tg] or main
            # the people the shot is about decide: the largest faces, or anyone on screen most of the shot.
            # A dancer at the back who is followed badly is noted, but does not fail the cut.
            big = max(r["face_px"] for r in judged)
            major = [r for r in judged if r["face_px"] >= 0.6 * big or r["frames"] >= 0.6 * span]
            hit = lambda r: r.get("face_hit", r["face_share"])
            # the face decides the retouch; the body tracking only matters for body edits (effective() turns
            # body_weak into a warning once the body of that person is reshaped)
            weak = [r for r in major if hit(r) < face_ok]
            minor_weak = [r for r in judged if r not in major and hit(r) < face_ok]
            body_weak = [r for r in major if r["track"] < track_ok]
            if body_weak:
                r = min(body_weak, key=lambda r: r["track"])
                res["body_weak"] = [r_["pid"] for r_ in body_weak]
                res["body_reason"] = f"인물 {r['pid'] + 1}: 몸 추적 신뢰 {r['track'] * 100:.0f}% (몸매 보정 확인)"
            if kind == "transition":
                res.update(auto="bad", reason="트랜지션 (두 샷이 겹침)")
            elif weak:
                r = min(weak, key=lambda r: hit(r))
                why = [f"얼굴 인식 {hit(r) * 100:.0f}%"]
                if r["track"] < track_ok:
                    why.append(f"추적 신뢰 {r['track'] * 100:.0f}%")
                res.update(auto="bad", reason=f"인물 {r['pid'] + 1}: " + ", ".join(why))
            else:
                res.update(auto="good", reason=f"얼굴 {len(judged)}명 · 주요 인물 최소 인식 "
                                               f"{min(hit(r) for r in major) * 100:.0f}%"
                                               + (f" · 작은 인물 {len(minor_weak)}명 약함" if minor_weak else ""))
    s = dict(cut.status or {})
    s.pop("body_weak", None)
    s.pop("body_reason", None)
    s.update(res)
    cut.status = s
    return s


def set_user(cut, value: Optional[str]) -> None:
    s = dict(cut.status or {})
    if value:
        s["user"] = value
    else:
        s.pop("user", None)
    cut.status = s


def set_reviewed(cut, on: bool) -> None:
    s = dict(cut.status or {})
    s["reviewed"] = bool(on)
    cut.status = s
