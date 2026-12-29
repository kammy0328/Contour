r"""DIAP regression set (회귀 검수 세트): the frames of past jobs where a problem was fixed, rendered again with the code of now and held against
the result the user approved, so a fix for a new job does not bring an old job's problem back.

Runs on the PC (Y:\DIAP_TEST\PC\DIAP_Test\regress, DIAP's own python, the GPU). The cases are tools/regress/cases.json of the code that is tested.

    python rg.py snap                      freeze the cases' inputs: the project file (the cases' cuts only), the cuts' analysis and proxies
                                           into snap\<project key>\ (once; a case whose input is there already is left alone)
                                           and, for a project with "parts" (the folder of its cuts' part layers, track.partlayer), the cuts' layers
                                           into snap\<project key>\parts\ (a run reads them from there: DIAP_PARTS_DIR)
    python rg.py run CODE RUN [CASES]      render every case (or those named, a,b,c) with the code CODE (code\CODE.zip: tools/regress/pack.py) into runs\RUN\
    python rg.py one CASE CODE RUN         one case (run starts one process a case: the engine reads a project's constants when it is imported)
    python rg.py compare RUN [BASE]        RUN against the approved results (BASE, default baseline): verdicts, sheets, runs\RUN\report.html / .json
    python rg.py approve RUN [CASE ...]    RUN's results of these cases (all when none named) become the approved ones; written down in approvals.json
    python rg.py gate RUN                  passed\<tree>.json: RUN has no 회귀 and every case is 동일 or was approved from RUN

Verdicts (each case, every frame of it, against the approved result):
    동일     no pixel more than SAME_LEVEL (8-bit levels) apart
    회귀     a fixed thing went back: the retouch of a person is gone or much weaker on a frame (보정 풀림, 보정 덜됨), it jumps more from frame to
             frame (떨림, 튐), or it reaches out over more of the picture than the person's face (마스크 번짐)
    변화     changed, none of the above: the sheet is looked at and the change approved or not (a better result is a change too)
    입력 바뀜 the case's frozen source is not the one the approved result was made from: not the engine's doing
Nothing here writes into a job's project or folder: projects are read from the snapshot, and the snapshot is read-only to a run."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("RG_ROOT", r"Y:\DIAP_TEST\PC\DIAP_Test\regress"))
SNAP = ROOT / "snap"
CODE_DIR = ROOT / "code"
# (12/13, C: ran full) the runs' renders can go elsewhere (the user: the NAS test folder): RG_RUNS. Snapshots, baseline and code stay under ROOT
RUNS = Path(os.environ["RG_RUNS"]) if os.environ.get("RG_RUNS") else ROOT / "runs"
BASE = ROOT / "baseline"
PASSED = ROOT / "passed"
APP = os.environ.get("DIAP_APP", "") or r"C:\Program Files\Diap\app"
MODEL_SOURCES = [APP, r"Y:\DIAP_TEST\PC\DIAP_Test\iwaly_batch\code_code_j2825b"]

SAME_LEVEL = 1.0          # 8-bit levels: rounding of the 10-bit file and of the filters
PRESENT_MIN = 0.6         # a person's retouch on a frame at least this share of the approved one's ...
PRESENT_FLOOR = 0.3       # ... where the approved one changed the face by at least this much on average (levels)
STEADY_GAIN = 1.5         # a person's retouch strength may swing from one frame to the next by this factor of the approved one's swing ...
STEADY_ADD = 0.3          # ... plus this many levels (or 15 % of the strength)
SPIKE_GAIN = 3.0          # a frame whose difference to the approved result is this many times the range's median ...
SPIKE_ADD = 1.0           # ... plus this many levels stands out: a patch on one frame
SPILL_LEVEL = 4.0         # outside the people's face boxes: pixels changed more than this ...
SPILL_GAIN = 1.5          # ... may grow by this factor ...
SPILL_ADD = 0.0005        # ... plus this share of the picture
SPOT_LEVEL = 3.0          # a noted spot (where a fix was made) whose pixels moved more than this is named in the report


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_cases(code_dir: Path | None = None) -> dict:
    """cases.json of the code under test (its own tools/regress), else the one beside this file."""
    for p in ([code_dir / "tools" / "regress" / "cases.json"] if code_dir else []) + [Path(__file__).with_name("cases.json")]:
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    raise FileNotFoundError("cases.json")


# ------------------------------------------------------------------------------------------------ code
def setup_code(tag: str) -> Path:
    r"""code\<tag>.zip unpacked once into code\<tag>\, the model files copied from the installed app; that code first on the module path."""
    code = CODE_DIR / tag
    if not (code / "contour").exists():
        tmp = CODE_DIR / (tag + ".part")
        shutil.rmtree(tmp, ignore_errors=True)
        with zipfile.ZipFile(CODE_DIR / (tag + ".zip")) as z:
            z.extractall(tmp)
        for rel in ("contour/track/data", "assets/onnx", "assets/fonts"):
            dd = tmp / rel
            dd.mkdir(parents=True, exist_ok=True)
            for base in MODEL_SOURCES:
                sd = Path(base) / rel
                if sd.is_dir():
                    for f in sd.iterdir():
                        if f.suffix in (".onnx", ".ttf", ".npz", ".data") and not (dd / f.name).exists():
                            shutil.copy2(f, dd / f.name)
        for k in range(8):          # (12/29) the NAS refused the rename right after the model files were copied (WinError 5): tried again
            try:
                tmp.rename(code)
                break
            except PermissionError:
                if k == 7:
                    raise
                time.sleep(5)
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["CONTOUR_NO_UPDATE"] = "1"
    sys.path.insert(0, r"Y:\DIAP_TEST\PC\DIAP_Test\worker")
    try:
        import cudapath
        cudapath.setup()
    except Exception:
        pass
    sys.path[:] = [p for p in sys.path if "Program Files" not in p or ("python" in p.lower() and "app" not in p.lower())]
    for k in [k for k in sys.modules if k == "contour" or k.startswith("contour.")]:
        del sys.modules[k]
    sys.path.insert(0, str(code))
    os.chdir(code)
    import contour
    assert os.path.dirname(contour.__file__).startswith(str(code)), contour.__file__
    return code


def read_only():
    from contour.core import settings as SE
    from contour.core.project import Project
    from contour.track import analyze as AN
    SE.AppSettings.save = lambda self: None
    Project.save = lambda self, *a, **k: None
    AN.CutTracker.save = lambda self, *a, **k: None
    s = SE.settings()
    s.keep_analysis = False                      # no saved analysis read or written: every frame prepared by the code under test
    s.rtx = "off"                                # CUDA only (TensorRT RTX decides the analysis' margins otherwise)
    s.render_qa = False
    s.collect_learning_data = s.self_learning = False
    if hasattr(SE, "_scratch"):                  # (1.39.2: scratch files follow the cache folder; a test run's go to TEMP, which the jobs set, not
        SE._scratch[str(getattr(s, "cache_dir", "") or "").strip()] = None       # to a folder under the user's own cache)
    return {k: getattr(s, k, None) for k in ("gpu", "accuracy", "render_parallel", "face_model", "cloth_model", "unified_model", "proxy_mode")}


# ------------------------------------------------------------------------------------------------ snapshot
def _fsig(p: str) -> dict:
    try:
        st = os.stat(p)
        return {"path": p, "bytes": st.st_size, "mtime": int(st.st_mtime)}
    except OSError:
        return {"path": p, "missing": True}


def _parts_name(cut_name: str) -> str:
    """A cut's folder under a part layer root (track.partlayer.dir_for with DIAP_PARTS_DIR)."""
    return "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in str(cut_name or "cut"))


def snap(cases: dict):
    """The projects' files as they are now, the cases' cuts only. A source that is gone where the project says is looked for under
    the project's 'relink' folders by its file name (IWALY: the batch's local copies are deleted after delivery, the originals are in toBT)."""
    from contour.core.project import Project
    SNAP.mkdir(parents=True, exist_ok=True)
    by_prj = {}
    for c in cases["cases"]:
        by_prj.setdefault(c["project"], set()).add(c["cut"])
    for key, cuts in sorted(by_prj.items()):
        pdef = cases["projects"][key]
        dst = SNAP / key / (Path(pdef["path"]).name)
        done = dst / "snap.json"
        old = json.loads(done.read_text(encoding="utf-8")) if done.exists() else {"cuts": {}}
        want = [n for n in sorted(cuts) if n not in old["cuts"]]
        if not want:
            say("snap", key, "there")
            continue
        src = Path(pdef["path"])
        d = json.loads((src / "project.json").read_text(encoding="utf-8"))
        prj = Project.load(str(src))
        keep = {}
        for cd in d["cuts"]:
            name = cd["name"]
            if name not in want and name not in old["cuts"]:
                continue
            keep[cd["id"]] = cd
        dst.mkdir(parents=True, exist_ok=True)
        for cid, cd in keep.items():
            if cd["name"] in old["cuts"]:
                continue
            cut = prj.cut(cid)
            sd, dd = src / "cuts" / cid, dst / "cuts" / cid
            if dd.exists():
                shutil.rmtree(dd)
            shutil.copytree(sd, dd, ignore=shutil.ignore_patterns("prep_cache*", "render*", "*.tmp", "learn*"))
            px = Path(prj.proxy_dir(cut))
            n_px = 0
            if px.resolve() != (sd / "cache").resolve():
                (dd / "cache").mkdir(parents=True, exist_ok=True)
                for f in list(px.glob("proxy_*.u8")) + [px / "proxy_meta.json"]:
                    if f.exists():
                        shutil.copy2(f, dd / "cache" / f.name)
                        n_px += 1
            srcf = cd["info"]["path"]
            if not os.path.exists(srcf):
                for r in pdef.get("relink", []):
                    cand = os.path.join(r, os.path.basename(srcf))
                    if os.path.exists(cand):
                        say("relink", cd["name"], srcf, "->", cand)
                        cd["source"] = cd["info"]["path"] = srcf = cand
                        break
            n_parts = 0
            if pdef.get("parts"):          # (12/03, MG SUNRISE) the cut's part layer (PART_MASKS): kept outside the project folder by the job
                ps, pd = Path(pdef["parts"]) / _parts_name(cd["name"]), SNAP / key / "parts" / _parts_name(cd["name"])
                if not ps.is_dir():
                    raise FileNotFoundError("part layer of %s: %s" % (cd["name"], ps))
                if pd.exists():
                    shutil.rmtree(pd)
                shutil.copytree(ps, pd)
                n_parts = sum(1 for f in pd.iterdir() if f.suffix == ".npz")
            old["cuts"][cd["name"]] = {"id": cid, "source": _fsig(srcf), "proxy_files": n_px, "parts_files": n_parts,
                                       "mb": round(sum(f.stat().st_size for f in dd.rglob("*") if f.is_file()) / 2 ** 20, 1)}
            say("snap", key, cd["name"], old["cuts"][cd["name"]])
        d2 = dict(d)
        ids = {v["id"] for v in old["cuts"].values()}
        d2["cuts"] = [keep.get(cd["id"], cd) for cd in d["cuts"] if cd["id"] in ids]
        (dst / "project.json").write_text(json.dumps(d2, ensure_ascii=False, indent=1), encoding="utf-8")
        old["from"] = str(src)
        old["at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        done.write_text(json.dumps(old, ensure_ascii=False, indent=1), encoding="utf-8")


RELINK_ROOTS = [r"Y:\_삭제"]      # (12/23) where finished jobs' folders are put before they are deleted


def relink_cut(cut, pdef: dict) -> None:
    """(12/23) A source moved after the snapshot was made (a finished job's originals put in Y:\\_삭제 before deleting): looked for
    by its file name under the project's 'relink' folders; the cut read from there (the snapshot is not changed)."""
    from contour.core.frames import source_present
    if source_present(cut.info):
        return
    src = cut.info.path or cut.source
    cands = [os.path.join(r, os.path.basename(src)) for r in pdef.get("relink", [])]
    cands += [os.path.join(r, os.path.splitdrive(src)[1].lstrip("\\/")) for r in RELINK_ROOTS]      # the same path under Y:\_삭제
    for cand in cands:
        if os.path.exists(cand):
            say("relink", cut.name, src, "->", cand)
            cut.source = cut.info.path = cand
            return


# ------------------------------------------------------------------------------------------------ one case
def consts_of(cases: dict, case: dict) -> dict:
    out = {}
    for c in case.get("consts", []) if isinstance(case.get("consts"), list) else [case.get("consts") or {}]:
        out.update(cases.get("consts", {}).get(c, {}) if isinstance(c, str) else c)
    return out


def one(case_id: str, tag: str, run: str):
    out_dir = RUNS / run / case_id
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"case": case_id, "code": tag, "run": run, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        code = setup_code(tag)
        cases = load_cases(code)
        case = next(c for c in cases["cases"] if c["id"] == case_id)
        app_settings = read_only()
        from contour.core import settings as SE
        from contour.core.project import Project, Curve, OutputSettings
        from contour.retouch import engine as EN
        from contour.warp import render as RD
        from contour.ui.session import EditSession
        from contour.track.store import TrackStore
        meta.update(app=SE.APP_VERSION, consts=EN.ENV_CONSTS, settings=app_settings)
        pdef = cases["projects"][case["project"]]
        sp = SNAP / case["project"] / Path(pdef["path"]).name
        prj = Project.load(str(sp))
        cut = next((c for c in prj.cuts if c.name == case["cut"]), None)
        if cut is None:              # (12/29) said as it is: two cases added without their snapshot failed with a bare StopIteration
            raise LookupError("cut %s is not in the snapshot of project %s (%s): run 'rg.py snap <code>'" % (case["cut"], case["project"], sp))
        relink_cut(cut, pdef)
        pre = cases.get("presets", {}).get(case.get("preset", "")) if case.get("preset") else None
        if pre:            # a batch's values that were only in memory (2611 IWALY: iwaly_cut.py over every target of the cut)
            from contour.core.params import default as _default, skin_basic_values
            for person in cut.targets():
                pp = cut.params_for(person.id)
                if pre.get("reset", True):
                    for k in list(pp.amounts):
                        pp.amounts[k] = Curve(base=float(_default(k)))
                if pre.get("skin_basic"):
                    lvl, rem = pre["skin_basic"]
                    for k, v in skin_basic_values(lvl, rem).items():
                        pp.amounts[k] = Curve(base=float(v))
                    pp.skin_basic = {"level": lvl, "remove": list(rem)}
                for k, v in (pre.get("amounts") or {}).items():
                    pp.amounts[k] = Curve(base=float(v))
                for k, v in (pre.get("attrs") or {}).items():
                    setattr(pp, k, v)
        meta["targets"] = [int(p_.id) for p_ in cut.targets()]
        for pid, vals in (case.get("vals") or {}).items():
            pp = cut.params_for(int(pid))
            for k, v in vals.items():
                pp.amounts[k] = Curve(base=float(v))
        a, b = int(case["frames"][0]), int(case["frames"][1])
        cut.in_frame, cut.out_frame = a, b
        s = EditSession()
        s.project = prj
        s.open_cut(cut)
        for f in out_dir.glob("*.mov"):
            f.unlink()
        o = OutputSettings(format="prores_4444_xq", out_dir=str(out_dir), name_pattern="out", include_audio=False)
        t0 = time.perf_counter()
        rep = RD.render_cut(prj, cut, s.tracker, o)
        el = time.perf_counter() - t0
        if rep.cancelled or not rep.out_path or not os.path.exists(rep.out_path):
            raise RuntimeError("no file: %s %s" % (rep.out_path, str(rep.warnings)[:400]))
        if os.path.basename(rep.out_path) != "out.mov":
            os.replace(rep.out_path, out_dir / "out.mov")
        # the people's faces on these frames (from the cut's tracks): the boxes the compare looks in
        boxes = {}
        st = TrackStore.load(prj.cut_dir(cut) / "tracks.npz")
        pids = case.get("persons") or [p.id for p in cut.persons]      # (every person: one the render protects shows on the sheet too)
        for pid in pids:
            try:
                ix = st.index(int(pid))
            except Exception:
                continue
            for t in range(a, b):
                L = st.face[ix, t][:, :2] if st.has_face else None
                if L is None or not np.isfinite(L).all():
                    continue
                wf = float(np.hypot(*(L[16] - L[0])))
                c = L.mean(0)
                boxes.setdefault(str(pid), {})[str(t - a)] = [float(c[0]), float(c[1]), wf]
        meta["roles"] = {str(q.id): [q.role, getattr(q, "hold", "")] for q in cut.persons}     # (after the render: a late focus check may protect)
        snapj = json.loads((sp / "snap.json").read_text(encoding="utf-8"))
        meta.update(ok=True, seconds=round(el, 1), frames=int(rep.frames), s_per_frame=round(el / max(1, b - a), 2),
                    warnings=[str(w)[:200] for w in (rep.warnings or [])][:10], accel=getattr(rep, "accel", ""),
                    source=cut.info.path, offset=int(cut.info.offset or 0), a=a, b=b, fps=[cut.info.fps_num, cut.info.fps_den],
                    width=int(cut.info.width), height=int(cut.info.height), boxes=boxes, spots=case.get("spots", []),
                    source_sig=snapj["cuts"][cut.name]["source"], vals=case.get("vals") or {}, view=s.view_settings(cut).to_dict(),
                    parts_dir=os.environ.get("DIAP_PARTS_DIR", ""),
                    project_consts=prj.engine_consts(cut) if hasattr(prj, "engine_consts") else {})
        s.open_cut(None)
    except Exception:
        meta.update(ok=False, error=traceback.format_exc()[-4000:])
    meta["ended"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    say(case_id, "ok" if meta.get("ok") else "FAILED", meta.get("seconds"), meta.get("error", "")[-600:])


def run_all(tag: str, run: str, only=None):
    code = setup_code(tag)
    cases = load_cases(code)
    (RUNS / run).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:                             # (12/29) the inputs of cases added since the last snapshot are frozen first (what is there is left alone)
        read_only()
        snap(cases)
    except Exception:
        say("snap failed", traceback.format_exc()[-800:])
    for case in cases["cases"]:
        if only and case["id"] not in only:
            continue
        env = {k: v for k, v in os.environ.items() if not k.startswith(("CONTOUR_PREP_CACHE", "CONTOUR_ENGINE_CONST", "BR_", "IWALY_", "DIAP_PARTS_DIR"))}
        env["CONTOUR_ENGINE_CONST"] = json.dumps(consts_of(cases, case))
        if (SNAP / case["project"] / "parts").is_dir():          # the frozen part layers of the project's cuts
            env["DIAP_PARTS_DIR"] = str(SNAP / case["project"] / "parts")
        say("case", case["id"], case["project"], case["cut"], case["frames"])
        subprocess.run([sys.executable, os.path.abspath(__file__), "one", case["id"], tag, run], env=env, check=False)
    tree = (code / "TREE").read_text().strip() if (code / "TREE").exists() else tag
    (RUNS / run / "run.json").write_text(json.dumps({"code": tag, "tree": tree, "seconds": round(time.time() - t0), "ended": time.strftime("%Y-%m-%d %H:%M:%S")}),
                                         encoding="utf-8")
    say("run done", run, round(time.time() - t0), "s")


# ------------------------------------------------------------------------------------------------ compare
def _ffmpeg():
    from contour.core import media as M
    M.configure_ffmpeg()
    return M.ffmpeg_bin()


def _frames(ff, path, w, h, ss=None, n=None):
    """gbrp16le frames (3, h, w) uint16 of a file, in order: the planes are G, B, R."""
    import numpy as np
    cmd = [ff, "-v", "error"]
    if ss is not None:
        cmd += ["-ss", "%.6f" % ss]
    cmd += ["-i", path, "-fps_mode", "passthrough"]
    if n is not None:
        cmd += ["-frames:v", str(n)]
    cmd += ["-f", "rawvideo", "-pix_fmt", "gbrp16le", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=0x08000000 if os.name == "nt" else 0)
    sz = w * h * 3 * 2
    try:
        while True:
            buf = p.stdout.read(sz)
            if len(buf) < sz:
                break
            yield np.frombuffer(buf, np.uint16).reshape(3, h, w)
    finally:
        p.kill()
        try:                        # (12/26) its pipe closed and its end taken: three ffmpeg a case were left for Python to clear away
            p.stdout.close()
            p.wait(timeout=10)
        except Exception:
            pass


def _lv(x):
    """uint16 planes -> float32 8-bit levels"""
    return x.astype(np.float32) * (255.0 / 65535.0)


def _box(c, wf, k, w, h):
    r = k * wf
    return max(0, int(c[0] - r)), max(0, int(c[1] - r)), min(w, int(c[0] + r)), min(h, int(c[1] + r))


def compare_case(ff, case_id: str, run: str, base: str) -> dict:
    rd = RUNS / run / case_id
    bd = BASE / case_id if base == "baseline" else RUNS / base / case_id
    m = json.loads((rd / "meta.json").read_text(encoding="utf-8")) if (rd / "meta.json").exists() else {"ok": False, "error": "not run"}
    res = {"case": case_id, "s_per_frame": m.get("s_per_frame"), "notes": []}
    if not m.get("ok"):
        res.update(verdict="실패", notes=["렌더 실패: " + (m.get("error") or "")[-300:]])
        return res
    if not (bd / "meta.json").exists():
        res.update(verdict="기준 없음", notes=["승인된 결과가 아직 없음 (첫 실행)"])
        return res
    bm = json.loads((bd / "meta.json").read_text(encoding="utf-8"))
    if bm.get("source_sig") != m.get("source_sig") or (bm.get("a"), bm.get("b")) != (m.get("a"), m.get("b")):
        res.update(verdict="입력 바뀜", notes=["원본 파일 또는 프레임 범위가 승인 때와 다름"])
        return res
    w, h, a, b = m["width"], m["height"], m["a"], m["b"]
    n = b - a
    fps = m["fps"][0] / max(1, m["fps"][1])
    # the source from two frames before, to find where its frames line up with the result (outside the faces they are the same)
    pre = min(2, a + m["offset"])
    src_it = _frames(ff, m["source"], w, h, ss=max(0.0, (m["offset"] + a - pre) / fps), n=n + pre + 2)
    new_it, base_it = _frames(ff, str(rd / "out.mov"), w, h), _frames(ff, str(bd / "out.mov"), w, h)
    src_buf = [next(src_it, None) for _ in range(pre + 3)]
    per = []
    shift = pre
    spill_new = spill_base = 0
    worst = (-1.0, 0)
    for i in range(n):
        nf, bf = next(new_it, None), next(base_it, None)
        if nf is None or bf is None:
            res["notes"].append("프레임 수가 다름 (%d번째에서 끝남)" % i)
            break
        if i == 0:
            sub = (slice(None), slice(0, h, 16), slice(0, w, 16))
            errs = [float(np.median(np.abs(bf[sub].astype(np.int32) - s_[sub].astype(np.int32)))) if s_ is not None else 1e9 for s_ in src_buf]
            shift = int(np.argmin(errs))
            res["align"] = {"shift": shift - pre, "median": round(errs[shift] / 257.0, 2)}
            src_q = src_buf[shift:]
        sf = src_q.pop(0) if src_q else None
        nxt = next(src_it, None)
        if nxt is not None:
            src_q.append(nxt)
        nv, bv = _lv(nf), _lv(bf)
        d = np.abs(nv - bv).max(0)
        fr = {"t": a + i, "max": round(float(d.max()), 2), "p999": round(float(np.percentile(d[::2, ::2], 99.9)), 2),
              "area2": int((d > 2).sum())}
        if fr["max"] > worst[0]:
            worst = (fr["max"], i)
        if sf is not None:
            sv = _lv(sf)
            cn, cb = (nv - sv), (bv - sv)
            an, ab = np.abs(cn).max(0), np.abs(cb).max(0)
            outside = np.ones((h, w), bool)
            for pid, bx in m.get("boxes", {}).items():
                if str(i) not in bx:
                    continue
                cx, cy, wf = bx[str(i)]
                x0, y0, x1, y1 = _box((cx, cy), wf, 0.8, w, h)
                X0, Y0, X1, Y1 = _box((cx, cy), wf, 1.3, w, h)
                outside[Y0:Y1, X0:X1] = False
                if x1 <= x0 or y1 <= y0:
                    continue
                pn, pb = float(an[y0:y1, x0:x1].mean()), float(ab[y0:y1, x0:x1].mean())
                key = "p" + pid
                fr.setdefault("persons", {})[key] = {"amount": round(pn, 3), "amount_base": round(pb, 3),
                                                     "apart": round(float(np.percentile(d[y0:y1, x0:x1], 99)), 3)}
            spill_new += int((an[outside] > SPILL_LEVEL).sum())
            spill_base += int((ab[outside] > SPILL_LEVEL).sum())
        for sp in m.get("spots", []):
            if int(sp[0]) == a + i:
                x0, y0, x1, y1 = _box((sp[1], sp[2]), sp[3] / 2.0, 1.0, w, h)
                fr.setdefault("spots", []).append({"at": sp[:3], "max": round(float(d[y0:y1, x0:x1].max()), 2),
                                                   "mean": round(float(d[y0:y1, x0:x1].mean()), 3)})
        per.append(fr)
    res["frames"] = per
    res["worst_frame"] = a + worst[1]
    res["spill"] = {"new": spill_new, "base": spill_base}
    # verdict
    hard = []
    # a person the code under test does not retouch (protected: out of focus, ...) while the approved result did is named, not a regression:
    # the sheet shows it and the user approves it or not
    off = set()
    for pid, (role, hold) in (m.get("roles") or {}).items():
        if role == "target":
            continue
        key = "p" + pid
        off.add(key)
        if "roles" in bm:
            was = (bm["roles"].get(pid) or ["target"])[0] == "target"
        else:                                   # (an approved result from before roles were written: did it retouch the person?)
            was = any(fr.get("persons", {}).get(key, {}).get("amount_base", 0) >= PRESENT_FLOOR
                      and fr["persons"][key]["amount"] < PRESENT_MIN * fr["persons"][key]["amount_base"] for fr in per)
        if was:
            res["notes"].append("%s: 이번 코드에서 보정 안 함 (%s%s)" % (key, role, ", " + hold if hold else ""))
    for fr in per:
        for key, q in fr.get("persons", {}).items():
            if key in off:
                continue
            if q["amount_base"] >= PRESENT_FLOOR and q["amount"] < PRESENT_MIN * q["amount_base"]:
                hard.append("f%d %s 보정이 빠지거나 약해짐 (%.2f → %.2f 레벨)" % (fr["t"], key, q["amount_base"], q["amount"]))
    # through time, robust to the face moving: (1) the retouch's strength may not swing from frame to frame more than the approved one's;
    # (2) a single frame may not stand out from the approved result far more than the frames round it (a patch on one frame: 튐)
    for key in sorted({k for fr in per for k in fr.get("persons", {})} - off):
        ser = [(fr["t"], fr["persons"][key]) for fr in per if key in fr.get("persons", {})]
        for (t0, q0), (t1, q1) in zip(ser, ser[1:]):
            dn, db = abs(q1["amount"] - q0["amount"]), abs(q1["amount_base"] - q0["amount_base"])
            if t1 == t0 + 1 and dn > STEADY_GAIN * db + max(STEADY_ADD, 0.15 * q1["amount_base"]):
                hard.append("f%d %s 보정 세기가 앞 프레임에서 튐 (%.2f → %.2f, 승인 결과는 %.2f → %.2f)"
                            % (t1, key, q0["amount"], q1["amount"], q0["amount_base"], q1["amount_base"]))
        ap = [q["apart"] for _, q in ser]
        if len(ap) >= 3:
            med = float(np.median(ap))
            for (t, q) in ser:
                if q["apart"] > SPIKE_GAIN * med + SPIKE_ADD:
                    hard.append("f%d %s 이 프레임만 승인 결과와 크게 다름 (%.2f, 다른 프레임 중앙값 %.2f): 한 프레임 튐"
                                % (t, key, q["apart"], med))
    if spill_new > SPILL_GAIN * spill_base + SPILL_ADD * w * h * max(1, len(per)):
        hard.append("얼굴 밖으로 바뀐 넓이가 늘어남 (%d → %d px)" % (spill_base, spill_new))
    for fr in per:
        for sp in fr.get("spots", []):
            if sp["max"] > SPOT_LEVEL:
                res["notes"].append("f%d 고친 자리 (%d, %d)가 달라짐: 최대 %.1f 레벨" % (fr["t"], sp["at"][1], sp["at"][2], sp["max"]))
    mx = max((fr["max"] for fr in per), default=0.0)
    if hard:
        res["verdict"] = "회귀"
        res["notes"] = hard + res["notes"]
    elif mx <= SAME_LEVEL and len(per) == n and not any("보정 안 함" in x for x in res["notes"]):
        res["verdict"] = "동일"
    else:
        res["verdict"] = "변화"
        res["notes"].insert(0, "최대 차이 %.1f 레벨 (f%d)" % (mx, res["worst_frame"]))
    return res


def sheet(ff, case_id: str, run: str, base: str | None, t_rel: int, out: Path):
    """원본 | 승인 결과 | 새 결과 | 새 − 승인 x8 (or 원본 | 결과 | 결과 − 원본 x8 with no approved one), a row a person and a noted spot. A log source
    is shown through the cut's view (its input colour space to the display, as the app's viewer), the difference taken there."""
    import numpy as np
    import cv2
    rd = RUNS / run / case_id
    m = json.loads((rd / "meta.json").read_text(encoding="utf-8"))
    w, h, a = m["width"], m["height"], m["a"]
    fps = m["fps"][0] / max(1, m["fps"][1])

    def nth(path, k, ss=None, n=None):
        for j, f in enumerate(_frames(ff, path, w, h, ss=ss, n=n)):
            if j == k:
                return f
        return None
    nf = nth(str(rd / "out.mov"), t_rel)
    bd = (BASE / case_id) if base == "baseline" else (RUNS / base / case_id if base else None)
    bf = nth(str(bd / "out.mov"), t_rel) if bd is not None and (bd / "out.mov").exists() else None
    sh = 0
    try:
        rep = json.loads((RUNS / run / "report.json").read_text(encoding="utf-8"))
        sh = next((r.get("align", {}).get("shift", 0) for r in rep["cases"] if r["case"] == case_id), 0)
    except Exception:
        pass
    sf = nth(m["source"], 0, ss=max(0.0, (m["offset"] + a + t_rel + sh) / fps), n=1)
    vs = None
    try:
        from contour.core.colour import PASSTHROUGH, ViewSettings, manager
        v_ = ViewSettings.from_dict(m.get("view"))
        if v_.input_cs and v_.input_cs != PASSTHROUGH:
            vs = (manager(), v_)           # a log source: the sheet shows it as the app's viewer does (Rec.709), not its code values
    except Exception:
        vs = None

    def to8(f, box):
        if f is None:
            return None
        x0, y0, x1, y1 = box
        c = f[[2, 0, 1], y0:y1, x0:x1].transpose(1, 2, 0)          # gbrp -> rgb
        if vs is None:
            return np.ascontiguousarray((c >> 8).astype(np.uint8))
        d = vs[0].to_display(c.astype(np.float32) / 65535.0, vs[1])
        return np.ascontiguousarray((np.clip(d, 0, 1) * 255 + 0.5).astype(np.uint8))
    rows = []
    regions = []
    for pid, bx in m.get("boxes", {}).items():
        if str(t_rel) in bx:
            cx, cy, wf = bx[str(t_rel)]
            regions.append(("p" + pid, _box((cx, cy), wf, 0.8, w, h)))
    for sp in m.get("spots", []):
        if int(sp[0]) == a + t_rel:
            regions.append(("spot", _box((sp[1], sp[2]), sp[3] / 2.0, 1.0, w, h)))
    if not regions:
        regions.append(("frame", (0, 0, w, h)))
    for name, box in regions:
        S, N, B = to8(sf, box), to8(nf, box), to8(bf, box)
        tiles = [("원본", S), ("승인", B), ("새 결과", N)] if B is not None else [("원본", S), ("결과", N)]
        ref = B if B is not None else S
        diff = None
        if N is not None and ref is not None:
            diff = np.clip((N.astype(np.int16) - ref.astype(np.int16)) * 8 + 128, 0, 255).astype(np.uint8)
        tiles.append(("차이 x8", diff))
        row = []
        for lab, img in tiles:
            t = np.zeros((box[3] - box[1], box[2] - box[0], 3), np.uint8) if img is None else img
            t = cv2.resize(t, (int(480 * t.shape[1] / max(1, t.shape[0])), 480), interpolation=cv2.INTER_AREA)
            cv2.putText(t, "%s %s f%d%s" % (lab, name, a + t_rel, " 709" if vs is not None else ""), (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 0), 2)
            row.append(t)
        rows.append(np.hstack(row))
    wmax = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, wmax - r.shape[1]), (0, 0))) for r in rows]
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])


def compare(run: str, base: str = "baseline"):
    meta = json.loads((RUNS / run / "run.json").read_text(encoding="utf-8"))
    code = setup_code(meta["code"])
    cases = load_cases(code)
    ff = _ffmpeg()
    out = {"run": run, "base": base, "code": meta["code"], "tree": meta.get("tree", meta["code"]), "at": time.strftime("%Y-%m-%d %H:%M:%S"), "cases": []}
    for case in cases["cases"]:
        if not (RUNS / run / case["id"]).exists():
            continue
        try:
            r = compare_case(ff, case["id"], run, base)
        except Exception:
            r = {"case": case["id"], "verdict": "실패", "notes": ["비교 실패: " + traceback.format_exc()[-400:]]}
        r["issue"] = case.get("issue", "")
        r["project"], r["cut"], r["range"] = case["project"], case["cut"], case["frames"]
        out["cases"].append(r)
        say(case["id"], r["verdict"], "; ".join(r.get("notes", []))[:300])
    try:
        out["keep"] = keep_compare(run)
    except Exception:
        out["keep"] = {"error": traceback.format_exc()[-600:]}
    (RUNS / run / "report.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in out["cases"]:
        if r["verdict"] in ("회귀", "변화", "기준 없음"):
            t = (r.get("worst_frame") or r["range"][0]) - r["range"][0]
            if r["verdict"] == "기준 없음":
                t = (r["range"][1] - r["range"][0]) // 2
            try:
                p = RUNS / run / "sheets" / ("%s.jpg" % r["case"])
                sheet(ff, r["case"], run, None if r["verdict"] == "기준 없음" else base, t, p)
                r["sheet"] = "sheets/%s.jpg" % r["case"]
            except Exception:
                r.setdefault("notes", []).append("시트 실패: " + traceback.format_exc()[-300:])
    (RUNS / run / "report.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    html(out, RUNS / run / "report.html")
    n = {}
    for r in out["cases"]:
        n[r["verdict"]] = n.get(r["verdict"], 0) + 1
    say("compare", run, n)
    return out


# ------------------------------------------------------------------------------------------------ spot hold (spotkeep.py)
KEEP_DROP = 0.05        # the share of frames a spot stays cleaned on, lower than the approved by more than this: 회귀
KEEP_LAPSE = 3          # frames: more frames of lapses (보정 풀림) than the approved by more than this: 회귀


def keep_compare(run: str) -> dict:
    """spotkeep.py measure RUN's keep.json against the approved one (baseline/keep.json): per set the share cleaned, the lapses' frames and
    the spots left, and a verdict as the cases have. {} when RUN has no keep.json (spotkeep not run)."""
    kp = RUNS / run / "keep.json"
    if not kp.exists():
        return {}
    cur = json.loads(kp.read_text(encoding="utf-8"))
    bp = BASE / "keep.json"
    base = json.loads(bp.read_text(encoding="utf-8")) if bp.exists() else {}
    out = {}
    for sid, r in cur.items():
        b = base.get(sid) or {}
        if "error" in r:
            out[sid] = {"verdict": "실패", "notes": [str(r["error"])[-300:]]}
            continue
        s, sb = r.get("summary", {}), b.get("summary")
        e = {"cleaned": s.get("cleaned"), "lapse_frames": s.get("lapse_frames"), "missed": s.get("missed"), "tracks": s.get("tracks")}
        if not sb:
            e.update(verdict="기준 없음", notes=[])
        else:
            e["base"] = {k: sb.get(k) for k in ("cleaned", "lapse_frames", "missed", "tracks")}
            notes, bad = [], False
            c, cb = s.get("cleaned"), sb.get("cleaned")
            if c is not None and cb is not None and c == c and cb == cb:
                notes.append("유지 %.0f%% (기준 %.0f%%)" % (100 * c, 100 * cb))
                bad |= c < cb - KEEP_DROP
            lf, lfb = int(s.get("lapse_frames", 0)), int(sb.get("lapse_frames", 0))
            notes.append("풀림 %d프레임 (기준 %d)" % (lf, lfb))
            bad |= lf > lfb + KEEP_LAPSE
            ms, msb = int(s.get("missed", 0)), int(sb.get("missed", 0))
            notes.append("놓친 잡티 %d (기준 %d)" % (ms, msb))
            bad |= ms > msb
            nan_ = lambda x: x is None or x != x
            same_c = (nan_(c) and nan_(cb)) or (not nan_(c) and not nan_(cb) and abs(c - cb) < 1e-9)
            same = same_c and lf == lfb and ms == msb
            e.update(verdict="회귀" if bad else ("동일" if same else "변화"), notes=notes)
        out[sid] = e
    return out


def keep_approve(run: str):
    """RUN's keep.json as the approved spot hold (baseline/keep.json; the one before it kept in baseline_old)."""
    kp = RUNS / run / "keep.json"
    dst = BASE / "keep.json"
    if dst.exists():
        old = ROOT / "baseline_old" / ("keep_%s.json" % time.strftime("%Y%m%d_%H%M%S"))
        old.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(dst, old)
    BASE.mkdir(parents=True, exist_ok=True)
    shutil.copy2(kp, dst)
    say("keep approved", run)


def html(rep: dict, path: Path):
    import html as H
    col = {"동일": "#3a7", "변화": "#c90", "회귀": "#d33", "입력 바뀜": "#888", "실패": "#d33", "기준 없음": "#58c"}
    rows = []
    for r in rep["cases"]:
        img = '<br><a href="%s"><img src="%s" style="max-width:100%%"></a>' % (r["sheet"], r["sheet"]) if r.get("sheet") else ""
        rows.append('<tr><td><b>%s</b><br><small>%s %s f%d~%d</small></td><td style="color:%s;font-weight:bold">%s</td><td>%s<br><small>%s</small>%s</td><td>%s</td></tr>'
                    % (H.escape(r["case"]), r["project"], r["cut"], r["range"][0], r["range"][1] - 1, col.get(r["verdict"], "#fff"), r["verdict"],
                       H.escape(r.get("issue", "")), "<br>".join(H.escape(x) for x in r.get("notes", [])), img, r.get("s_per_frame") or ""))
    n = {}
    for r in rep["cases"]:
        n[r["verdict"]] = n.get(r["verdict"], 0) + 1
    keep_rows = ""
    kp_ = rep.get("keep") or {}
    if kp_:
        if "error" in kp_:
            keep_rows = "<h3>잡티 유지</h3><p>%s</p>" % H.escape(str(kp_["error"]))
        else:
            keep_rows = "<h3>잡티 유지 (spotkeep)</h3><table><tr><th>세트</th><th>판정</th><th>내용</th></tr>%s</table>" % "".join(
                '<tr><td><b>%s</b></td><td style="color:%s;font-weight:bold">%s</td><td>%s</td></tr>'
                % (H.escape(sid), col.get(e["verdict"], "#fff"), e["verdict"], "<br>".join(H.escape(x) for x in e.get("notes", [])))
                for sid, e in kp_.items())
    path.write_text("""<!doctype html><meta charset="utf-8"><title>DIAP 회귀 검수 %s</title>
<style>body{background:#111;color:#ddd;font-family:sans-serif;margin:24px}td{border-bottom:1px solid #333;padding:8px;vertical-align:top}table{border-collapse:collapse;width:100%%}small{color:#999}</style>
<h2>DIAP 회귀 검수: %s</h2><p>코드 %s · 기준 %s · %s</p><p>%s</p>
<table><tr><th>케이스</th><th>판정</th><th>내용</th><th>초/프레임</th></tr>%s</table>%s"""
                    % (rep["run"], rep["run"], rep["code"], rep["base"], rep["at"], " · ".join("%s %d" % kv for kv in n.items()), "".join(rows), keep_rows), encoding="utf-8")


# ------------------------------------------------------------------------------------------------ approve, gate
def approve(run: str, only=None):
    log = ROOT / "approvals.json"
    hist = json.loads(log.read_text(encoding="utf-8")) if log.exists() else []
    meta = json.loads((RUNS / run / "run.json").read_text(encoding="utf-8"))
    done = []
    for d in sorted((RUNS / run).iterdir()):
        if not d.is_dir() or d.name == "sheets" or (only and d.name not in only):
            continue
        m = json.loads((d / "meta.json").read_text(encoding="utf-8")) if (d / "meta.json").exists() else {}
        if not m.get("ok"):
            continue
        dst = BASE / d.name
        if dst.exists():
            old = ROOT / "baseline_old" / ("%s_%s" % (d.name, time.strftime("%Y%m%d_%H%M%S")))
            old.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(dst), str(old))
        dst.mkdir(parents=True)
        for f in ("out.mov", "meta.json"):
            shutil.copy2(d / f, dst / f)
        done.append(d.name)
    hist.append({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "run": run, "code": meta["code"], "cases": done})
    log.write_text(json.dumps(hist, ensure_ascii=False, indent=1), encoding="utf-8")
    say("approved", run, len(done), "cases")


def gate(run: str):
    """Passed: no case of RUN failed or went back (회귀), and every case is the same as the approved result or was approved from RUN itself
    (approve RUN after looking at its sheets)."""
    rep = json.loads((RUNS / run / "report.json").read_text(encoding="utf-8"))
    bad, waiting = [], []
    for r in rep["cases"]:
        if r["verdict"] in ("회귀", "실패", "입력 바뀜"):
            bad.append("%s %s" % (r["case"], r["verdict"]))
        elif r["verdict"] != "동일":
            bm = BASE / r["case"] / "meta.json"
            if not (bm.exists() and json.loads(bm.read_text(encoding="utf-8")).get("run") == run):
                waiting.append(r["case"])
    kp_ = rep.get("keep") or {}
    if "error" in kp_:
        bad.append("keep 실패")
    else:
        for sid, e in kp_.items():
            if e.get("verdict") in ("회귀", "실패"):
                bad.append("keep_%s %s" % (sid, e["verdict"]))
    ok = not bad and not waiting
    rec = {"tree": rep.get("tree", rep["code"]), "code": rep["code"], "run": run, "at": time.strftime("%Y-%m-%d %H:%M:%S"), "cases": len(rep["cases"]), "passed": ok,
           "regressed": bad, "not_approved": waiting}
    PASSED.mkdir(parents=True, exist_ok=True)
    (PASSED / ("%s.json" % rec["tree"])).write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    say("gate", "PASSED" if ok else "NOT PASSED", bad, waiting)
    return ok


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "snap":
        setup_code(sys.argv[2])
        read_only()
        snap(load_cases(CODE_DIR / sys.argv[2]))
    elif cmd == "run":
        run_all(sys.argv[2], sys.argv[3], sys.argv[4].split(",") if len(sys.argv) > 4 else None)
    elif cmd == "one":
        one(sys.argv[2], sys.argv[3], sys.argv[4])
    elif cmd == "compare":
        compare(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "baseline")
    elif cmd == "approve":
        approve(sys.argv[2], sys.argv[3:] or None)
    elif cmd == "keep_approve":
        keep_approve(sys.argv[2])
    elif cmd == "gate":
        sys.exit(0 if gate(sys.argv[2]) else 1)
