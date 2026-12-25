"""How steadily the spots stay cleaned through a shot (12/06).

    python spotkeep.py run CODE RUN [ID ...]     render the stretches of SETS with the code CODE (rg.py's code zips) -> runs/RUN/keep_<id>/
    python spotkeep.py measure RUN [ID ...]      -> runs/RUN/keep.json and keep_<id>/lapse_*.jpg

A spot is looked for on the source, not in what the engine did: on the face's skin (the landmarks' outline and a band above the brows, without the
eyes, brows, nose's base and mouth), a small dark dip (a closing's lift of the luma, about a spot's size, over SPOT_MIN 8-bit levels). The dips are
linked through the shot (carried by the landmarks' move from frame to frame). On each frame the result's dip at the same place is measured: cleaned
when it is less than half the source's. A track the engine takes as a spot is one cleaned on at least TARGET of its frames; on such a track a lapse
is a run of two or more frames where the dip is still there in the source and not cleaned (what the user sees as 보정 풀림). Each lapse is given with
the face's turn (how far the nose stands from the face's middle) and the skin's brightness, to see whether they come with side views or dark frames.

Projects are read from rg.py's snapshots (never the projects themselves)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(r"Y:\DIAP_TEST\PC\DIAP_Test\regress")
sys.path.insert(0, str(ROOT))
import rg  # noqa: E402

SPOT_MIN = 3.0          # 8-bit levels: a source dip this deep is a spot candidate
TARGET = 0.4            # a track cleaned on this share of its frames is one the engine takes as a spot
LINK = 0.035            # x the face's width: the same spot on the next frame
MIN_WF = 140            # px: smaller faces are not measured
CLEAN = 0.75            # treated: the result's dip under this share of the source's (a spot slider of 40 takes a spot part way)
MISSED_DIP = 6.0        # 8-bit levels: a track this deep the engine leaves is reported as missed

# id: (project, cut, a, b, regress case whose consts and values are used)
SETS = {
    "c038_profile": ("beep", "c038", 25, 61, "beep_c038_profile_spot"),
    "c020_turn": ("beep", "c020", 40, 76, "beep_c020_forehead_a"),
    "prep012_dark": ("beep_prep", "012_A_0003C035_261106_213321_p1DVA", 8, 40, "prep_012_dark"),
    "prep051_dark": ("beep_prep", "051_A_0009C003_261107_181435_p1DVA", 20, 52, "prep_051_dark"),
    "s017_pimple": ("sunrise", "017_260824_MG_SUNRISE_MAIN_CLEAN_4K_PRORES44", 200, 248, "sunrise_c017_pimple"),
    "s008": ("sunrise", None, 0, 36, "sunrise_c008_lip"),
}


def say(*a):
    rg.say("spotkeep", *a)


# ------------------------------------------------------------------------------------------------ render
def one(sid: str, tag: str, run: str):
    out_dir = rg.RUNS / run / ("keep_" + sid)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"set": sid, "code": tag}
    try:
        code = rg.setup_code(tag)
        cases = rg.load_cases(code)
        proj, cutname, a, b, cid = SETS[sid]
        case = next(c for c in cases["cases"] if c["id"] == cid)
        cutname = cutname or case["cut"]
        rg.read_only()
        from contour.core.project import Project, Curve, OutputSettings
        from contour.warp import render as RD
        from contour.ui.session import EditSession
        from contour.track.store import TrackStore
        pdef = cases["projects"][proj]
        sp = rg.SNAP / proj / Path(pdef["path"]).name
        prj = Project.load(str(sp))
        cut = next(c for c in prj.cuts if c.name == cutname)
        rg.relink_cut(cut, pdef)
        for pid, vals in (case.get("vals") or {}).items():
            pp = cut.params_for(int(pid))
            for k, v in vals.items():
                pp.amounts[k] = Curve(base=float(v))
        b = min(b, int(cut.work_range[1]))
        cut.in_frame, cut.out_frame = a, b
        s = EditSession()
        s.project = prj
        s.open_cut(cut)
        for f in out_dir.glob("*.mov"):
            f.unlink()
        o = OutputSettings(format="prores_4444_xq", out_dir=str(out_dir), name_pattern="out", include_audio=False)
        t0 = time.perf_counter()
        rep = RD.render_cut(prj, cut, s.tracker, o)
        if rep.out_path and os.path.basename(rep.out_path) != "out.mov":
            os.replace(rep.out_path, out_dir / "out.mov")
        st = TrackStore.load(prj.cut_dir(cut) / "tracks.npz")
        lm = {}
        for p in cut.persons:
            try:
                ix = st.index(int(p.id))
            except Exception:
                continue
            if not st.has_face:
                continue
            arr = np.full((b - a, 68, 2), np.nan, np.float32)
            for t in range(a, b):
                L = st.face[ix, t][:, :2]                          # (the track store keeps the picture's px)
                if np.isfinite(L).all():
                    arr[t - a] = L
            lm[str(p.id)] = arr
        np.savez_compressed(out_dir / "lm.npz", **lm)
        meta.update(ok=True, lm_pic=True, seconds=round(time.perf_counter() - t0, 1), a=a, b=b, source=cut.info.path, offset=int(cut.info.offset or 0),
                    fps=[cut.info.fps_num, cut.info.fps_den], width=int(cut.info.width), height=int(cut.info.height), cut=cutname,
                    warnings=[str(w)[:200] for w in (rep.warnings or [])][:10])
        s.open_cut(None)
    except Exception:
        meta.update(ok=False, error=traceback.format_exc()[-3000:])
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    say(sid, "ok" if meta.get("ok") else "FAILED", meta.get("seconds"), meta.get("error", "")[-500:])


def run_all(tag: str, run: str, only=None):
    code = rg.setup_code(tag)
    cases = rg.load_cases(code)
    for sid, (proj, _c, _a, _b, cid) in SETS.items():
        if only and sid not in only:
            continue
        case = next(c for c in cases["cases"] if c["id"] == cid)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("CONTOUR_PREP_CACHE", "CONTOUR_ENGINE_CONST", "DIAP_PARTS_DIR"))}
        env["CONTOUR_ENGINE_CONST"] = json.dumps(rg.consts_of(cases, case))
        if (rg.SNAP / proj / "parts").is_dir():
            env["DIAP_PARTS_DIR"] = str(rg.SNAP / proj / "parts")
        say("render", sid, tag, run)
        subprocess.run([sys.executable, os.path.abspath(__file__), "one", sid, tag, run], env=env, check=False)


def fix_lm(run: str, tag: str, undo: bool = False):
    """(K1_base) landmarks thought to be in the analysis picture's px; undo (K2_base): the division by the proxy's scale taken back (the store
    keeps the picture's px)"""
    code = rg.setup_code(tag)
    cases = rg.load_cases(code)
    from contour.core.project import Project
    from contour.core.frames import frames_for
    for sid, (proj, cutname, _a, _b, cid) in SETS.items():
        d = rg.RUNS / run / ("keep_" + sid)
        mp = d / "meta.json"
        if not mp.exists():
            continue
        m = json.loads(mp.read_text(encoding="utf-8"))
        if not m.get("ok") or (m.get("lm_pic") and not undo) or (undo and m.get("lm_undone")):
            continue
        case = next(c for c in cases["cases"] if c["id"] == cid)
        prj = Project.load(str(rg.SNAP / proj / Path(cases["projects"][proj]["path"]).name))
        cut = next(c for c in prj.cuts if c.name == (cutname or case["cut"]))
        px = frames_for(prj, cut)
        lm = dict(np.load(d / "lm.npz"))
        f_ = np.float32([px.sx, px.sy]) if undo else 1.0 / np.float32([px.sx, px.sy])
        np.savez_compressed(d / "lm.npz", **{k: v * f_ for k, v in lm.items()})
        m["lm_pic"] = True
        m["lm_undone"] = bool(undo)
        m["lm_scale"] = [float(px.sx), float(px.sy)]
        mp.write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
        say("fix_lm", sid, px.sx, px.sy)


# ------------------------------------------------------------------------------------------------ measure
def _luma(f):
    """gbrp16le (3, h, w) -> 8-bit levels luma (G, B, R planes)"""
    g, b_, r = (f[i].astype(np.float32) * (255.0 / 65535.0) for i in range(3))
    return 0.5 * g + 0.25 * r + 0.25 * b_


def _skin(shape, L, wf):
    import cv2
    m = np.zeros(shape, np.uint8)
    jaw = L[0:17]
    up = (L[17:27] - L[30]) * 1.35 + L[30]                 # a band above the brows
    cv2.fillPoly(m, [np.vstack([jaw, up[::-1]]).astype(np.int32)], 1)
    cut = np.zeros(shape, np.uint8)
    for idx, k in ((range(36, 42), 0.07), (range(42, 48), 0.07), (range(17, 22), 0.05), (range(22, 27), 0.05), (range(31, 36), 0.06),
                   (range(48, 60), 0.06)):
        pts = L[list(idx)].astype(np.int32)
        cv2.fillPoly(cut, [cv2.convexHull(pts)], 1)
        cv2.polylines(cut, [pts], True, 1, max(1, int(2 * k * wf)))
    m[cut > 0] = 0
    return cv2.erode(m, np.ones((3, 3), np.uint8), iterations=max(1, int(0.02 * wf)))


def _dip(Y, r):
    import cv2
    low = cv2.GaussianBlur(Y, (0, 0), max(0.8, r / 3.0))
    k = max(1, int(round(2 * r)))
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    return np.maximum(cv2.morphologyEx(low, cv2.MORPH_CLOSE, se) - low, 0.0)


def _carry(La, Lb, p):
    """p (2,) carried from landmarks La to Lb by the similarity that best takes La to Lb"""
    ok = np.isfinite(La).all(1) & np.isfinite(Lb).all(1)
    A, B = La[ok].astype(np.float64), Lb[ok].astype(np.float64)
    ma, mb = A.mean(0), B.mean(0)
    a, b_ = A - ma, B - mb
    s = np.sqrt((b_ ** 2).sum() / max((a ** 2).sum(), 1e-9))
    H = a.T @ b_
    U, _, Vt = np.linalg.svd(H)
    R = (U @ Vt).T
    return mb + s * (R @ (np.asarray(p, np.float64) - ma))


def _tile(path, src, out, tts, tr, meta_t):
    """source | result at each of the frames tts, round the track's place on each (picture px), 256 px tiles"""
    import cv2
    tiles = []
    for tt in tts:
        if tt not in tr:
            tt = min(tr, key=lambda u: abs(u - tt))
        x, y = tr[tt][0], tr[tt][1]
        R_ = max(8, int(0.12 * meta_t[tt][0]))
        for fr in (src[tt], out[tt]):
            h, w = fr.shape[1:]
            xa, ya = int(np.clip(x - R_, 0, w - 2 * R_)), int(np.clip(y - R_, 0, h - 2 * R_))
            c = (fr[[2, 0, 1], ya:ya + 2 * R_, xa:xa + 2 * R_] >> 8).astype(np.uint8).transpose(1, 2, 0)
            c = cv2.resize(np.ascontiguousarray(c), (256, 256))
            cv2.circle(c, (128, 128), 20, (255, 255, 0), 1)
            tiles.append(c)
    cv2.imwrite(str(path), np.hstack(tiles)[:, :, ::-1])


def measure(run: str, only=None):
    import cv2
    ff = rg._ffmpeg()
    res = {}
    for sid in SETS:
        if only and sid not in only:
            continue
        d = rg.RUNS / run / ("keep_" + sid)
        try:
            m = json.loads((d / "meta.json").read_text(encoding="utf-8"))
            if not m.get("ok"):
                res[sid] = {"error": "render failed"}
                continue
            if not m.get("lm_pic"):
                res[sid] = {"error": "landmarks in the analysis picture's px: fix_lm first"}
                continue
            for f in list(d.glob("lapse_*.jpg")) + list(d.glob("missed_*.jpg")):
                f.unlink()
            w, h, a, b = m["width"], m["height"], m["a"], m["b"]
            n = b - a
            fps = m["fps"][0] / max(1, m["fps"][1])
            pre = min(2, a + m["offset"])
            src = list(rg._frames(ff, m["source"], w, h, ss=max(0.0, (m["offset"] + a - pre) / fps), n=n + pre + 2))
            out = list(rg._frames(ff, str(d / "out.mov"), w, h))
            sub = (slice(None), slice(0, h, 16), slice(0, w, 16))
            errs = [float(np.median(np.abs(out[0][sub].astype(np.int32) - s_[sub].astype(np.int32)))) for s_ in src[:pre + 3]]
            src = src[int(np.argmin(errs)):]
            lms = dict(np.load(d / "lm.npz"))
            per_set = {"tracks": [], "lapses": [], "missed": []}
            for pid, LM in lms.items():
                obs = {}                                    # t -> list of (x, y, src dip, out dip)
                meta_t = {}
                for i in range(min(n, len(out), len(src))):
                    L = LM[i]
                    if not np.isfinite(L).all():
                        continue
                    wf = float(np.hypot(*(L[16] - L[0])))
                    if wf < MIN_WF:
                        continue
                    sc = min(1.0, 420.0 / wf)
                    x0, y0 = int(max(0, L[:, 0].min() - 0.15 * wf)), int(max(0, L[:, 1].min() - 0.45 * wf))
                    x1, y1 = int(min(w, L[:, 0].max() + 0.15 * wf)), int(min(h, L[:, 1].max() + 0.1 * wf))
                    if x1 - x0 < 16 or y1 - y0 < 16:
                        continue
                    Ys = cv2.resize(_luma(src[i][:, y0:y1, x0:x1]), None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
                    Yo = cv2.resize(_luma(out[i][:, y0:y1, x0:x1]), None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
                    Lc = (L - [x0, y0]) * sc
                    wfc = wf * sc
                    sk = _skin(Ys.shape, Lc, wfc)
                    # only the skin's own colour (hair over the forehead, a brim, the background inside the outline are not skin): Lab within
                    # reach of the face's median, the luma not far under it (a spot is darker by a few levels, a strand by tens)
                    rgb_ = cv2.resize(((src[i][[2, 0, 1], y0:y1, x0:x1] >> 8).astype(np.uint8)).transpose(1, 2, 0), (Ys.shape[1], Ys.shape[0]),
                                      interpolation=cv2.INTER_AREA)
                    lab = cv2.cvtColor(np.ascontiguousarray(rgb_), cv2.COLOR_RGB2LAB).astype(np.float32)
                    if (sk > 0).sum() < 200:
                        continue
                    med = np.median(lab[sk > 0], axis=0)
                    dab = np.hypot(lab[..., 1] - med[1], lab[..., 2] - med[2])
                    okc = (dab < 10) & (lab[..., 0] > med[0] - 30) & (lab[..., 0] < med[0] + 40)
                    okc = cv2.morphologyEx(okc.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                    okc = cv2.erode(cv2.morphologyEx(okc, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), np.ones((3, 3), np.uint8))
                    sk = sk & okc
                    r = 0.012 * wfc
                    ds, do = _dip(Ys, r), _dip(Yo, r)
                    pk = (ds >= cv2.dilate(ds, np.ones((5, 5), np.uint8))) & (ds > SPOT_MIN) & (sk > 0)
                    # a spot is round and small: half its dip's depth reached within a short way of the peak all round, not a strand
                    half = ds > 0.5 * cv2.dilate(ds, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(6 * r) | 1, int(6 * r) | 1)))
                    nlab, lab_, st_, _ = cv2.connectedComponentsWithStats(half.astype(np.uint8), connectivity=8)
                    big = np.zeros(nlab, bool)
                    big[1:] = (st_[1:, cv2.CC_STAT_AREA] > np.pi * (1.6 * r) ** 2) | (np.maximum(st_[1:, cv2.CC_STAT_WIDTH], st_[1:, cv2.CC_STAT_HEIGHT]) > 4.0 * r)
                    pk &= ~big[lab_]
                    ys_, xs_ = np.nonzero(pk)
                    win = max(1, int(round(0.8 * r)))
                    lst = []
                    for yy, xx in zip(ys_, xs_):
                        so = float(do[max(0, yy - win):yy + win + 1, max(0, xx - win):xx + win + 1].max())
                        lst.append((x0 + (xx + 0.5) / sc, y0 + (yy + 0.5) / sc, float(ds[yy, xx]), so))
                    lst = sorted(lst, key=lambda q: -q[2])[:40]
                    obs[i] = lst
                    nose = L[27:36, 0].mean()
                    turn = float((nose - (L[0, 0] + L[16, 0]) / 2.0) / max(wf, 1.0))
                    bright = float(Ys[sk > 0].mean()) if (sk > 0).any() else float("nan")
                    meta_t[i] = (wf, round(turn, 3), round(bright, 1))
                # link
                tracks = []
                live = []
                for i in sorted(obs):
                    used = set()
                    nxt = []
                    for tr in live:
                        tl = max(tr)
                        if i - tl > 3:
                            continue
                        gx, gy = _carry(LM[tl], LM[i], tr[tl][:2])
                        lim = LINK * meta_t[i][0]
                        bj, bd = -1, lim
                        for j, q in enumerate(obs[i]):
                            dd = float(np.hypot(q[0] - gx, q[1] - gy))
                            if j not in used and dd <= bd:
                                bj, bd = j, dd
                        if bj >= 0:
                            used.add(bj)
                            tr[i] = obs[i][bj]
                        nxt.append(tr)
                    for j, q in enumerate(obs[i]):
                        if j not in used:
                            tr = {i: q}
                            tracks.append(tr)
                            nxt.append(tr)
                    live = nxt
                for tr in tracks:
                    if len(tr) < 4:
                        continue
                    ts = sorted(tr)
                    cl = {t: tr[t][3] < CLEAN * tr[t][2] for t in ts}
                    share = sum(cl.values()) / float(len(ts))
                    if share < TARGET:
                        dipm = float(np.median([tr[t][2] for t in ts]))
                        if dipm >= MISSED_DIP and len(ts) >= 6:
                            # a strong dip the engine leaves on most frames: a spot it does not take (or a shade, a pore: the crop says)
                            t = ts[len(ts) // 2]
                            per_set["missed"].append(dict(pid=pid, first=a + ts[0], last=a + ts[-1], frames=len(ts), share=round(share, 2),
                                                          dip=round(dipm, 1), at=[round(tr[t][0]), round(tr[t][1])],
                                                          turn=meta_t[t][1], bright=meta_t[t][2], wf=round(meta_t[t][0])))
                            if len(list(d.glob("missed_*.jpg"))) < 10:
                                _tile(d / ("missed_p%s_f%d.jpg" % (pid, a + t)), src, out, [ts[0], t, ts[-1]], tr, meta_t)
                        continue
                    lap, cur = [], []
                    for t in ts:
                        if not cl[t]:
                            cur.append(t)
                        else:
                            if len(cur) >= 2:
                                lap.append(cur)
                            cur = []
                    if len(cur) >= 2:
                        lap.append(cur)
                    per_set["tracks"].append(dict(pid=pid, first=a + ts[0], last=a + ts[-1], frames=len(ts), share=round(share, 2),
                                                  cut=round(1.0 - float(np.median([tr[t][3] / max(tr[t][2], 1e-3) for t in ts])), 2),
                                                  at=[round(tr[ts[0]][0]), round(tr[ts[0]][1])], turn=meta_t[ts[0]][1], bright=meta_t[ts[0]][2],
                                                  dip=round(float(np.median([tr[t][2] for t in ts])), 1), lapses=len(lap)))
                    for lp in lap:
                        per_set["lapses"].append(dict(pid=pid, frames=[a + t for t in lp], at=[round(tr[lp[0]][0]), round(tr[lp[0]][1])],
                                                      dip=round(float(np.mean([tr[t][2] for t in lp])), 1),
                                                      left=round(float(np.mean([tr[t][3] for t in lp])), 1),
                                                      turn=[meta_t[t][1] for t in lp], bright=[meta_t[t][2] for t in lp],
                                                      turn_ok=float(np.median([meta_t[t][1] for t in ts if cl[t]] or [0])),
                                                      bright_ok=float(np.median([meta_t[t][2] for t in ts if cl[t]] or [0]))))
                        if len(list(d.glob("lapse_*.jpg"))) < 8:
                            _tile(d / ("lapse_p%s_f%d.jpg" % (pid, a + lp[0])), src, out, [max(min(ts), lp[0] - 1), lp[0], lp[-1]], tr, meta_t)
            T = per_set["tracks"]
            per_set["summary"] = dict(tracks=len(T), lapses=len(per_set["lapses"]), missed=len(per_set["missed"]),
                                      lapse_frames=int(sum(len(l["frames"]) for l in per_set["lapses"])),
                                      cleaned=round(float(np.mean([t["share"] for t in T])) if T else float("nan"), 3))
            res[sid] = per_set
            say("measure", sid, per_set["summary"])
        except Exception:
            res[sid] = {"error": traceback.format_exc()[-1500:]}
    (rg.RUNS / run / "keep.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        run_all(sys.argv[2], sys.argv[3], sys.argv[4:] or None)
    elif cmd == "one":
        one(sys.argv[2], sys.argv[3], sys.argv[4])
    elif cmd == "fix_lm":
        fix_lm(sys.argv[2], sys.argv[3])
    elif cmd == "undo_lm":
        fix_lm(sys.argv[2], sys.argv[3], undo=True)
    elif cmd == "measure":
        measure(sys.argv[2], sys.argv[3:] or None)
