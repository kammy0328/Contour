"""App-wide settings and data locations.

Data (models, learning datasets, benchmarks, stats) lives outside the app
folder so a newer app version can be dropped in next to the old one and keep
everything that has been learned.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

APP_NAME = "DIAP"
APP_VERSION = "1.39.1"


def default_data_dir() -> Path:
    """Settings, models, presets, learned data (kept across updates).
    Windows: Documents\\DIAP_Data, where it always was (an install that has Documents\\Contour_Data from before the
    rename goes on using it): nothing is moved, so the settings and caches of an existing install are simply found.
    macOS: ~/Library/Application Support/DIAP, the system's place for an app's own data (a ~/DIAP_Data from a
    source run before 1.24 goes on being used). Elsewhere: ~/DIAP_Data."""
    if sys.platform == "win32":
        base = Path(os.environ.get("USERPROFILE", str(Path.home()))) / "Documents"
    else:
        base = Path.home()
    # 1.9 renamed the app to DIAP; data learned under the old name stays where it is
    old = base / "Contour_Data"
    new = base / "DIAP_Data"
    if old.exists() and not new.exists():
        return old
    if sys.platform == "darwin" and not new.exists():
        return Path.home() / "Library" / "Application Support" / APP_NAME
    return new


def default_cache_dir(data: Path) -> Path:
    """Proxies and other things made again from the footage whenever missing. Windows and elsewhere: <data>\\cache,
    as before. macOS: ~/Library/Caches/DIAP (the system may clear it; nothing in it is the only copy), unless the
    data folder is one from before 1.24, whose cache stays inside it."""
    if sys.platform == "darwin" and Path(data) == Path.home() / "Library" / "Application Support" / APP_NAME:
        return Path.home() / "Library" / "Caches" / APP_NAME
    return Path(data) / "cache"


@dataclass
class AppSettings:
    data_dir: str = ""
    cache_dir: str = ""                   # proxies (made again from the footage whenever missing); "" = data folder\cache
    ffmpeg_dir: str = ""                  # (unused since 1.14: ffmpeg ships with DIAP) kept so old files load
    ocio_config: str = ""                 # (unused since 1.14: always the built-in ACES Studio config)
    display: str = ""
    view: str = ""
    proxy_long_side: int = 1920
    gpu: str = "auto"                     # auto | cuda | dml | coreml | cpu (which a model gets: track/backend.py)
    low_memory: bool = False              # (12/05) always in low-memory mode (core/memguard.py): one person, one mask, one frame at a time, small caches
    part_model: str = "auto"              # (12/06) who makes a new part layer: "auto" (SAM 3.1, the shipped part student when SAM 3.1 is missing), "student" or "hybrid" (12/07)
    render_in_process: bool = False       # (12/07) True: queue renders in the app's own process as before (warp/renderworker.py: a process of its own)
    render_parallel: str = "auto"         # (1.26.3) auto: the people of a frame prepared side by side as the RAM allows (core/perf.py); off: one after the other
    rtx: str = "off"                      # (1.27) auto: the models checked on NVIDIA's TensorRT for RTX run on it where the GPU takes it (RTX 30 and later; track/backend.py);
                                          # off (the default, for the user to switch on: 설정 > TensorRT RTX 가속): CUDA only. An analysis with it is a third faster, its mattes
                                          # the same to IoU 0.9995, but what the analysis decides from them at its margins is not CUDA's (LNGSHOT 024: a face at the frame's
                                          # edge known on 26 frames, not 32; joints a couple of pixels off on a quarter of the points: j2897)
    accuracy: str = "high"                # high | balanced | fast
    keep_analysis: bool = False           # (1.28) a render saves each frame's analysis in the cut's folder (prep_cache) and a later render of the
                                          # same cut, range, values and analysis takes it from there (retouch.prepcache): 소스 교체 to a new grade
                                          # renders with the retouch alone, about twice as fast; 10~25 MB a frame of the project's disk
    render_qa: bool = True                # (1.27.1) the rendered file checked right after a cut's render (core.renderqa): frames, faces, blinks
    # Both apply only inside a project where learning was switched on by hand (learn.allowed, 1.24): on their own
    # they start nothing. Switching one off here stops it in every project.
    collect_learning_data: bool = True
    self_learning: bool = True        # learn from the analysed cuts on their own (no corrections needed)
    face_model: str = ""              # '' = the default (faceparse.DEFAULT_MODEL), 'mp' (commercial use) or 'face_parse' (non-commercial)
    cloth_model: str = ""             # '' = the default (clothing.DEFAULT_MODEL), 'sam31' (commercial use) or 'parse_clothes' (non-commercial)
    unified_model: bool = False       # DIAP's combined model in place of face_parse, parse_clothes, matte_rvm (experiment)
    last_project: str = ""
    recent_projects: list = field(default_factory=list)
    known_projects: list = field(default_factory=list)   # every project the project manager lists (no limit)
    legacy_notified: list = field(default_factory=list)  # projects told once that their 보호/분리 settings are gone
    learn_notified: list = field(default_factory=list)   # projects told once that learning is now off unless chosen
    pm_sort: str = "modified"             # project manager order: modified | name | created (last chosen)
    play_loop: bool = False               # transport: repeat the cut (off: playback goes on into the next cut)
    open_last_on_start: bool = False      # skip the project manager at start and open the last project
    output_dir: str = ""
    qc_thresholds: dict = field(default_factory=dict)
    cloth_model_ok: bool = False          # the user has read the clothing model's licence note
    proxy_mode: str = "auto"              # auto: a proxy in the background when the original is slow / always / off
    frame_cache_mb: int = 1536            # memory for frames decoded from originals (all cuts together)
    play_cache_mb: int = 1200             # memory for finished frames kept for playback (all cuts together)
    hover_pick: bool = True               # edit tool: highlight the person under the mouse
    ask_proxy: bool = True                # unused since 1.22.1 (the question is gone; kept so old settings load)
    autosave: bool = True
    autosave_minutes: int = 5
    autosave_keep: int = 10
    skip_version: str = ""                # an update the user chose to skip
    auto_update_check: bool = True
    analysis_spf: float = 0.0             # seconds per frame of a whole-cut analysis on this PC (learned; 0 = unknown)
    model_registry: str = ""              # where a signed list of model packages is read from (address or folder);
                                          # "" = nowhere (no storage provider is decided: set by hand in 모델 관리)

    # ------------------------------------------------------------------ paths
    @property
    def data_path(self) -> Path:
        p = Path(self.data_dir) if self.data_dir else default_data_dir()
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def cache_path(self) -> Path:
        """This computer's cache of proxies: a fast local disk, not the project's (often network) folder."""
        p = Path(self.cache_dir) if self.cache_dir else default_cache_dir(self.data_path)
        try:
            p.mkdir(parents=True, exist_ok=True)
        except OSError:
            p = self.data_path / "cache"
            p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def models_path(self) -> Path:
        p = self.data_path / "models"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def learning_path(self) -> Path:
        p = self.data_path / "learning"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def benchmark_path(self) -> Path:
        p = self.data_path / "benchmark"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def stats_path(self) -> Path:
        p = self.data_path / "stats"
        p.mkdir(parents=True, exist_ok=True)
        return p

    # ------------------------------------------------------------------ io
    @staticmethod
    def file() -> Path:
        d = default_data_dir()
        d.mkdir(parents=True, exist_ok=True)
        return d / "settings.json"

    @classmethod
    def load(cls) -> "AppSettings":
        f = cls.file()
        if f.exists():
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
                return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
            except Exception:
                pass
        return cls()

    def save(self) -> None:
        f = self.file()
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(f)

    def add_recent(self, path: str) -> None:
        path = str(path)
        if path in self.recent_projects:
            self.recent_projects.remove(path)
        self.recent_projects.insert(0, path)
        del self.recent_projects[10:]
        if path in self.known_projects:
            self.known_projects.remove(path)
        self.known_projects.insert(0, path)
        self.last_project = path


_settings: AppSettings | None = None


def settings() -> AppSettings:
    global _settings
    if _settings is None:
        _settings = AppSettings.load()
    return _settings


# (1.39.2) What the program writes only while it runs (the frames a render reads ahead, the frames the look for spots prepares and their
# brightness: up to several GB a 4K cut) went to the system's temporary folder, on the system drive whatever folders were set. With a cache
# folder set in the settings (설정 → 캐시 폴더) it goes to <cache folder>/_tmp: one setting keeps the system drive free. No cache folder set:
# the system's temporary folder as before.
SCRATCH_NAME = "_tmp"
SCRATCH_OLD_DAYS = 7.0          # what a run that ended halfway left in <cache folder>/_tmp is removed this many days on (None: never)
_scratch: dict = {}             # the cache folder as set -> its scratch folder (None: the system's), found once a run


def scratch_root():
    """The folder for what is written only while the program runs: None = the system's temporary folder (tempfile's dir=None), else
    <cache folder>/_tmp (made here). Never raises: a cache folder that cannot be reached (a drive that is off) gives None."""
    try:
        key = str(getattr(settings(), "cache_dir", "") or "").strip()
    except Exception:
        return None
    if key in _scratch:
        return _scratch[key]
    out = None
    if key:
        try:
            d = Path(key) / SCRATCH_NAME
            d.mkdir(parents=True, exist_ok=True)
            probe = d / (".w%d" % os.getpid())           # (a folder that is there but cannot be written to: the system's)
            probe.write_bytes(b"")
            probe.unlink()
            out = str(d)
            _scratch_sweep(d)
        except Exception:
            out = None
    _scratch[key] = out
    return out


def _scratch_sweep(d: Path) -> None:
    """Removes what has lain in the scratch folder SCRATCH_OLD_DAYS (a run that ended halfway: nothing removes it otherwise, and the folder
    is the user's own, not one the system clears). Only entries with this program's prefixes."""
    if SCRATCH_OLD_DAYS is None:
        return
    import shutil
    import time
    now = time.time()
    try:
        for f in d.iterdir():
            try:
                if not f.name.startswith(("diap_", "contour_")):
                    continue
                newest = f.stat().st_mtime
                if f.is_dir():
                    for g in f.iterdir():
                        newest = max(newest, g.stat().st_mtime)
                if now - newest > float(SCRATCH_OLD_DAYS) * 86400.0:
                    shutil.rmtree(f, ignore_errors=True) if f.is_dir() else f.unlink()
            except OSError:
                pass
    except OSError:
        pass


QC_DEFAULTS = {
    "max_warp_pct": 6.0,        # % of person height
    "fold_det": 0.25,           # Jacobian determinant floor
    "jitter_px": 0.8,           # temporal second-difference of the field (render px)
    "line_bend_px": 1.5,        # deviation of straight background lines (render px)
    "leak_px": 0.5,             # displacement on protected people (render px)
    "low_conf": 0.45,           # tracking confidence under which an applied warp is flagged
}


def qc_threshold(name: str) -> float:
    s = settings()
    return float(s.qc_thresholds.get(name, QC_DEFAULTS[name]))
