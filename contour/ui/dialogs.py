"""Dialogs: settings, copy settings between cuts, merge people, new project."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QGridLayout,
                               QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QPushButton, QScrollArea,
                               QSpinBox, QVBoxLayout, QWidget)

from . import widgets as Wd
from ..core.colour import BUILTIN_STUDIO, manager
from ..core.copyset import CopyOptions, apply_copy, suggest_mapping
from ..core.media import configure_ffmpeg
from ..core.settings import default_data_dir, settings
from .theme import C, font


def _buttons(dlg: QDialog, ok_text: str = "확인") -> QDialogButtonBox:
    bb = QDialogButtonBox()
    ok = bb.addButton(ok_text, QDialogButtonBox.AcceptRole)
    ok.setProperty("kind", "primary")
    cancel = bb.addButton("취소", QDialogButtonBox.RejectRole)
    bb.accepted.connect(dlg.accept)
    bb.rejected.connect(dlg.reject)
    return bb


def error_box(parent, title: str, err: str):
    first = err.strip().splitlines()[0] if err.strip() else title
    m = QMessageBox(parent)
    m.setIcon(QMessageBox.Warning)
    m.setWindowTitle(title)
    m.setText(first)
    if "\n" in err.strip():
        m.setDetailedText(err)
    m.exec()


class TextPrompt(QDialog):
    def __init__(self, parent, title: str, label: str, text: str = "", ok: str = "확인"):
        super().__init__(parent)
        self.setWindowTitle(title)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 16)
        lay.addWidget(QLabel(label))
        self.edit = QLineEdit(text)
        self.edit.selectAll()
        lay.addWidget(self.edit)
        lay.addWidget(_buttons(self, ok))
        self.setMinimumWidth(380)

    @staticmethod
    def ask(parent, title, label, text="", ok="확인") -> Optional[str]:
        d = TextPrompt(parent, title, label, text, ok)
        if d.exec() == QDialog.Accepted and d.edit.text().strip():
            return d.edit.text().strip()
        return None


class SettingsDialog(QDialog):
    def _check_now(self):
        self.check_update = True
        self.accept()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("설정")
        s = settings()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 18, 22, 16)
        lay.setSpacing(10)
        form = QFormLayout()
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(10)
        self.data = QLineEdit(s.data_dir)
        self.data.setPlaceholderText(str(default_data_dir()))
        db = Wd.button("찾기", "ghost")
        db.clicked.connect(lambda: self._pick_dir(self.data))
        form.addRow("데이터 폴더", self._row(self.data, db))
        # proxies: this computer's fast disk, not the (network) project folder
        self.cache = QLineEdit(getattr(s, "cache_dir", "") or "")
        self.cache.setPlaceholderText(str(s.data_path / "cache"))
        self.cache.setToolTip("프록시(원본에서 언제든 다시 만들 수 있는 미리보기용 영상)를 두는 곳입니다. 빠른 로컬 SSD를 권장합니다.\n"
                              "컷은 프록시 없이 원본으로 열리고, 프록시는 '프록시 만들기' 설정에 따라 백그라운드에서만 만듭니다. 분석 결과와 매트는 프로젝트 폴더에 그대로 있습니다.\n"
                              "캐시 폴더를 지정하면 렌더 중에만 쓰는 임시 파일(미리 읽은 프레임, 자동 잡티용 프레임)도 이 폴더의 _tmp에 둡니다. "
                              "비워 두면 Windows 임시 폴더를 씁니다.")
        cb_ = Wd.button("찾기", "ghost")
        cb_.clicked.connect(lambda: self._pick_dir(self.cache))
        form.addRow("캐시 폴더", self._row(self.cache, cb_))
        self.cache_info = Wd.label("", "Faint", 11)
        self.cache_info.setWordWrap(True)
        self.orphan_btn = QPushButton("쓰지 않는 캐시 지우기")
        self.orphan_btn.setToolTip("프로젝트 목록에 없는 프로젝트(지웠거나 목록에서 뺀 프로젝트)의 프록시를 지웁니다")
        self.orphan_btn.clicked.connect(self._clear_orphans)
        crow = QWidget()
        cl_ = QHBoxLayout(crow)
        cl_.setContentsMargins(0, 0, 0, 0)
        cl_.addWidget(self.cache_info, 1)
        cl_.addWidget(self.orphan_btn)
        form.addRow("", crow)
        self._cache_usage()
        cm = manager(BUILTIN_STUDIO)          # the built-in ACES Studio config (no choice of config file)
        self.display = QComboBox()
        self.view = QComboBox()
        for d in cm.displays():
            self.display.addItem(d)
        self.display.setCurrentText(s.display or cm.default_display())
        self.display.currentTextChanged.connect(self._fill_views)
        self._fill_views(self.display.currentText())
        self.view.setCurrentText(s.view or cm.default_view(self.display.currentText()))
        form.addRow("디스플레이", self.display)
        form.addRow("뷰 변환", self.view)
        self.proxy = QComboBox()
        for v, t in ((1280, "1280 (빠름)"), (1920, "1920 (권장)"), (2560, "2560 (정밀)")):
            self.proxy.addItem(t, v)
        self.proxy.setCurrentIndex(max(0, self.proxy.findData(s.proxy_long_side)))
        form.addRow("프록시 해상도", self.proxy)
        self.proxy_mode = QComboBox()
        for v, t in (("auto", "자동 (원본 읽기가 느리거나 탐색이 잦을 때)"), ("always", "항상 (백그라운드)"),
                     ("off", "만들지 않음 (원본에서 바로 읽기)")):
            self.proxy_mode.addItem(t, v)
        self.proxy_mode.setCurrentIndex(max(0, self.proxy_mode.findData(getattr(s, "proxy_mode", "auto"))))
        self.proxy_mode.setToolTip("컷은 원본으로 바로 열립니다. 프록시는 반복해서 읽을 때 빠르게 하려고 백그라운드에서만 만듭니다.")
        form.addRow("프록시 만들기", self.proxy_mode)
        # (1.28) the render's analysis kept for the next render (retouch/prepcache.py)
        self.keep_an = QCheckBox("렌더할 때 분석 저장 (다시 렌더할 때 빠르게)")
        self.keep_an.setChecked(bool(getattr(s, "keep_analysis", False)))
        self.keep_an.setToolTip("켜면 렌더할 때 프레임마다 분석한 결과(인물 마스크, 잡티 위치, 값)를 컷 폴더의 prep_cache에 저장합니다.\n"
                                "같은 컷을 같은 범위·같은 보정값·같은 분석으로 다시 렌더하면 저장한 분석을 쓰고 보정만 해서 2배 안팎 빠릅니다. "
                                "결과는 저장 없이 렌더한 것과 같습니다.\n"
                                "색보정본을 받아 소스 교체한 컷도 같은 샷이고 색이 크게 바뀌지 않았으면 저장한 분석을 씁니다. "
                                "화면이 다른 샷이거나 색이 많이 바뀌었으면 분석부터 다시 합니다.\n"
                                "프로젝트 폴더에 프레임당 10~25MB를 씁니다 (4K, 얼굴 4명 기준). 디스크 여유가 20GB보다 적으면 저장하지 않습니다.")
        form.addRow("", self.keep_an)
        # auto save
        self.autosave = QCheckBox("자동 저장")
        self.autosave.setChecked(bool(getattr(s, "autosave", True)))
        self.as_min = QSpinBox()
        self.as_min.setRange(1, 60)
        self.as_min.setSuffix(" 분마다")
        self.as_min.setValue(int(getattr(s, "autosave_minutes", 5)))
        self.as_keep = QSpinBox()
        self.as_keep.setRange(1, 50)
        self.as_keep.setSuffix(" 개 보관")
        self.as_keep.setValue(int(getattr(s, "autosave_keep", 10)))
        asw = QWidget()
        asl = QHBoxLayout(asw)
        asl.setContentsMargins(0, 0, 0, 0)
        asl.addWidget(self.autosave)
        asl.addWidget(self.as_min)
        asl.addWidget(self.as_keep)
        asl.addStretch(1)
        self.autosave.toggled.connect(self.as_min.setEnabled)
        self.autosave.toggled.connect(self.as_keep.setEnabled)
        self.as_min.setEnabled(self.autosave.isChecked())
        self.as_keep.setEnabled(self.autosave.isChecked())
        form.addRow("자동 저장", asw)
        self.upd = QCheckBox("시작할 때 새 버전 확인")
        self.upd.setChecked(bool(getattr(s, "auto_update_check", True)))
        self.upd.setToolTip("새 버전이 있으면 시작할 때 알려 줍니다. 설치는 '지금 업데이트'를 눌러야만 합니다.\n"
                            "끄더라도 오른쪽의 '지금 확인'으로 언제든 확인할 수 있습니다.")
        self.check_update = False
        ub = QPushButton("지금 확인")
        ub.setToolTip("설정을 저장하고 새 버전이 있는지 확인합니다")
        ub.clicked.connect(self._check_now)
        urow = QWidget()
        ul = QHBoxLayout(urow)
        ul.setContentsMargins(0, 0, 0, 0)
        ul.addWidget(self.upd)
        ul.addStretch(1)
        ul.addWidget(ub)
        form.addRow("업데이트", urow)
        self.open_last = QCheckBox("시작할 때 마지막 프로젝트 바로 열기")
        self.open_last.setChecked(bool(getattr(s, "open_last_on_start", False)))
        self.open_last.setToolTip("끄면(기본) 시작할 때 프로젝트 관리 화면이 먼저 뜹니다")
        form.addRow("시작", self.open_last)
        self.gpu = QComboBox()
        import sys as _sys
        # the devices this system has (Windows: CUDA, DirectML; a Mac: Core ML); which models go to which, what
        # they really ran on and why is decided and told in one place (track/backend.py, 진단)
        devs = {"win32": (("cuda", "CUDA (NVIDIA)"), ("dml", "DirectML")),
                "darwin": (("coreml", "Core ML (모든 모델에 시도)"),)}.get(_sys.platform, (("cuda", "CUDA (NVIDIA)"),))
        for v, t in (("auto", "자동"),) + devs + (("cpu", "CPU"),):
            self.gpu.addItem(t, v)
        self.gpu.setCurrentIndex(max(0, self.gpu.findData(s.gpu)))
        self.gpu.setToolTip("자동: 이 컴퓨터에서 확인된 장치로 모델마다 정합니다 (Windows는 CUDA → DirectML → CPU, Mac은 "
                            "확인된 모델만 Core ML, 나머지 CPU). GPU를 쓰지 못한 모델은 CPU로 실행하고 사유를 진단에 적습니다")
        diag = QPushButton("진단…")
        diag.setToolTip("런타임·GPU·드라이버와, 모델마다 요청한 장치·세션의 장치 목록·실제로 연산이 실행된 장치·CPU로 바뀐 사유")
        diag.clicked.connect(self._diagnostics)
        grow = QWidget()
        gl_ = QHBoxLayout(grow)
        gl_.setContentsMargins(0, 0, 0, 0)
        gl_.addWidget(self.gpu, 1)
        gl_.addWidget(diag)
        form.addRow("추론 장치", grow)
        # (1.27) TensorRT for RTX beside CUDA, for the models checked on it (track/backend.py RTX_OK); nothing of it on a Mac
        self.rtx = QCheckBox("TensorRT RTX 가속")
        self.rtx.setChecked(str(getattr(s, "rtx", "off") or "off") == "auto")
        self.rtx.setToolTip("켜면 RTX 30 시리즈 이상에서 SAM 인물 분할의 인코더를 TensorRT RTX로 실행합니다: 분석이 컷당 15~20% 더 빨라지고 "
                            "GPU 메모리를 덜 씁니다 (기본은 꺼짐). 추론 장치가 자동 또는 CUDA일 때만 쓰고, 쓰지 못하면 CUDA로 실행하며 사유는 진단에 적습니다.\n"
                            "매트는 CUDA와 거의 같지만(사람 영역 일치 99.95% 이상) 완전히 같지는 않아서, 화면 가장자리의 얼굴이나 가려진 관절처럼 "
                            "애매한 곳의 분석 결과가 달라질 수 있습니다. GPU나 드라이버가 바뀐 뒤 처음 한 번은 준비하느라 10~15초 더 걸립니다.")
        try:
            from ..track import backend as _BK
            rtx_txt = _BK.rtx_brief()
        except Exception:
            rtx_txt = ""
        self.rtx_info = Wd.label(rtx_txt, "Faint", 11)
        rrow = QWidget()
        rl_ = QHBoxLayout(rrow)
        rl_.setContentsMargins(0, 0, 0, 0)
        rl_.addWidget(self.rtx)
        rl_.addWidget(self.rtx_info, 1)
        self.gpu.currentIndexChanged.connect(lambda *_: self.rtx.setEnabled(self.gpu.currentData() in ("auto", "cuda")))
        self.rtx.setEnabled(self.gpu.currentData() in ("auto", "cuda"))
        if _sys.platform == "win32" or _sys.platform.startswith("linux"):
            form.addRow("", rrow)
        # (12/05) a computer that is always short of memory (8 to 16 GB, or always with other programs open): core/memguard.py
        self.lowmem = QCheckBox("저메모리 모드")
        self.lowmem.setChecked(bool(getattr(s, "low_memory", False)))
        try:
            from ..core import perf as _PF
            _ram = _PF.ram_gb()
            lm_txt = f"이 컴퓨터 RAM {_ram:.0f} GB" + (" · 켜는 것을 권장" if 0 < _ram < 20 else "")
        except Exception:
            lm_txt = ""
        self.lowmem.setToolTip("렌더할 때 한 사람·한 마스크·한 프레임씩 처리하고, 다음 프레임 미리 만들기를 끄고, 프레임·재생 캐시를 줄입니다. "
                               "결과는 같고 느려집니다.\n꺼 두어도 렌더 중 메모리가 부족해지면(다른 프로그램을 같이 켠 경우 등) 그 렌더는 "
                               "자동으로 이렇게 바뀌고, 메모리 부족으로 실패한 프레임은 기다렸다가 다시 처리합니다.")
        lmrow = QWidget()
        lml_ = QHBoxLayout(lmrow)
        lml_.setContentsMargins(0, 0, 0, 0)
        lml_.addWidget(self.lowmem)
        lml_.addWidget(Wd.label(lm_txt, "Faint", 11), 1)
        form.addRow("메모리", lmrow)
        # (12/06) who makes a cut's part layer (track.partlayer.part_model)
        self.partm = QComboBox()
        self.partm.addItem("자동 (SAM 3.1, 없으면 빠른 부위 모델)", "auto")
        self.partm.addItem("빠른 부위 모델 (시험)", "student")
        self.partm.addItem("혼합: 빠른 모델 + 애매한 얼굴만 SAM 3.1 (시험)", "hybrid")
        self.partm.setCurrentIndex(max(0, self.partm.findData(str(getattr(s, "part_model", "auto") or "auto"))))
        self.partm.setToolTip("부위 레이어(피부·입술·눈·눈썹·코·손 등 10개 부위)를 만드는 모델입니다.\n"
                              "자동: SAM 3.1(얼굴당 약 0.7초)로 만들고, SAM 3.1이 없을 때만 앱에 들어 있는 빠른 부위 모델을 씁니다.\n"
                              "빠른 부위 모델: SAM 3.1의 결과로 학습한 모델, 얼굴당 약 20ms. 피부·얼굴은 SAM과 비슷하고 눈·눈썹·역광 머리는 덜 정확합니다(시험).\n"
                              "혼합: 빠른 모델이 애매해하는 얼굴(약 4명 중 1명)만 SAM 3.1로 다시 봅니다. 얼굴당 약 0.2초. SAM 3.1이 있어야 합니다(시험).\n"
                              "모델마다 레이어를 따로 만들고, 바꿔도 다른 모델의 레이어는 지우지 않습니다.")
        form.addRow("부위 레이어", self.partm)
        mb = QPushButton("모델 관리…")
        mb.setToolTip("작업별로 필요한 모델과 이 컴퓨터에 있는 모델, 모델 패키지 가져오기(인터넷 없이 폴더·zip에서)")
        mb.clicked.connect(self._models)
        mrow = QWidget()
        ml_ = QHBoxLayout(mrow)
        ml_.setContentsMargins(0, 0, 0, 0)
        self.models_info = Wd.label("", "Faint", 11)
        ml_.addWidget(self.models_info, 1)
        ml_.addWidget(mb)
        form.addRow("모델", mrow)
        self.models_changed = False
        self._models_line()
        lg = QPushButton("로그 폴더 열기")
        lg.setToolTip("문제가 생기면 이 폴더의 errors.log, freeze.log, output.log를 보내 주세요")
        lg.clicked.connect(self._open_logs)
        lrow = QWidget()
        ll_ = QHBoxLayout(lrow)
        ll_.setContentsMargins(0, 0, 0, 0)
        ll_.addWidget(Wd.label("오류·멈춤 기록", "Faint", 11))
        ll_.addStretch(1)
        ll_.addWidget(lg)
        form.addRow("로그", lrow)
        lay.addLayout(form)
        from ..track.models import gpu_report
        rep = Wd.label(gpu_report(), "Faint", 11)
        rep.setWordWrap(True)
        lay.addWidget(rep)
        note = Wd.label("데이터 폴더에는 모델, 학습 데이터, 프리셋이 저장됩니다. 업데이트해도 그대로 유지됩니다. "
                        "자동 저장은 복구용으로 각 프로젝트 폴더의 autosave에 저장되고, 프로젝트 파일은 저장할 때만 바뀝니다.", "Faint", 11)
        note.setWordWrap(True)
        lay.addWidget(note)
        from ..core.settings import APP_NAME, APP_VERSION
        ver = Wd.label(f"{APP_NAME} 버전 {APP_VERSION}", "Muted", 12)
        lay.addWidget(ver)
        lay.addWidget(_buttons(self, "저장"))
        self.setMinimumWidth(560)

    def _cache_usage(self):
        from ..core import projects as PJ
        try:
            u = PJ.cache_usage()
        except Exception:
            self.cache_info.setText("")
            self.orphan_btn.setVisible(False)
            return
        self._orphans = u["orphans"]
        txt = f"사용 {PJ.human(u['used'])}"
        if u["free"] >= 0:
            txt += f" · 남은 공간 {PJ.human(u['free'])}"
        try:
            import ctypes
            import os as _os
            drv = _os.path.splitdrive(u["root"])[0] + "\\"
            if drv.strip("\\") and ctypes.windll.kernel32.GetDriveTypeW(drv) == 4:
                txt += " · 네트워크 드라이브라 재생과 분석이 느릴 수 있습니다"
        except Exception:
            pass
        self.cache_info.setText(txt)
        self.orphan_btn.setVisible(bool(self._orphans))

    def _clear_orphans(self):
        from ..core import projects as PJ
        dirs = list(getattr(self, "_orphans", []) or [])
        if not dirs:
            return
        if QMessageBox.question(self, "쓰지 않는 캐시 지우기",
                                f"프로젝트 목록에 없는 프로젝트 {len(dirs)}개의 프록시를 지울까요?\n"
                                "그 프로젝트는 원본으로 열리며, 필요하면 프록시를 백그라운드에서 다시 만듭니다.") != QMessageBox.Yes:
            return
        freed = PJ.clear_orphans(dirs)
        self._cache_usage()
        QMessageBox.information(self, "쓰지 않는 캐시 지우기", f"{PJ.human(freed)}를 비웠습니다.")

    def _diagnostics(self):
        from ..track import backend as BK
        d = QDialog(self)
        d.setWindowTitle("추론 장치 진단")
        d.resize(820, 520)
        v = QVBoxLayout(d)
        v.setContentsMargins(18, 16, 18, 14)
        box = QPlainTextEdit()
        box.setReadOnly(True)
        box.setLineWrapMode(QPlainTextEdit.NoWrap)
        box.setPlainText(BK.text())
        v.addWidget(box, 1)
        note = Wd.label("'실제'는 세션이 가진 장치 이름이 아니라 첫 실행에서 연산이 실행된 장치입니다. 모델은 처음 쓸 때 "
                        "열리므로, 분석이나 보정을 한 번 한 뒤에 모델별 줄이 채워집니다.", "Faint", 11)
        note.setWordWrap(True)
        v.addWidget(note)
        h = QHBoxLayout()
        cp = QPushButton("복사")
        cp.clicked.connect(lambda: __import__("PySide6.QtWidgets", fromlist=["QApplication"]).QApplication.clipboard()
                           .setText(box.toPlainText()))
        again = QPushButton("다시 읽기")
        again.clicked.connect(lambda: (BK.gpu(refresh=True), box.setPlainText(BK.text())))
        close = QPushButton("닫기")
        close.clicked.connect(d.accept)
        h.addWidget(cp)
        h.addWidget(again)
        h.addStretch(1)
        h.addWidget(close)
        v.addLayout(h)
        self._diag_dialog = d
        d.exec()

    def _models_line(self):
        try:
            from ..track import models as M
            av = M.availability()
            miss = sum(len(a["missing"]) for a in av if a["task"] == "analyze")
            self.models_info.setText("분석에 필요한 모델이 모두 있습니다" if not miss else
                                     f"분석에 필요한 모델 {miss}개가 없습니다 (처음 분석할 때 받습니다)")
        except Exception:
            self.models_info.setText("")

    def _models(self):
        from .modelsdlg import ModelsDialog
        d = ModelsDialog(self)
        d.exec()
        self.models_changed = self.models_changed or d.changed
        self._models_line()

    def _open_logs(self):
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        from ..core import logs
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(logs.folder())))

    def _row(self, a, b):
        w = QWidget()
        l = QHBoxLayout(w)
        l.setContentsMargins(0, 0, 0, 0)
        l.addWidget(a, 1)
        l.addWidget(b)
        return w

    def _fill_views(self, d):
        cm = manager()
        cur = self.view.currentText()
        self.view.clear()
        for v in cm.views(d):
            self.view.addItem(v)
        if cur:
            self.view.setCurrentText(cur)

    def _pick_dir(self, edit):
        d = QFileDialog.getExistingDirectory(self, "폴더 선택", edit.text() or str(Path.home()))
        if d:
            edit.setText(d)

    def apply(self) -> bool:
        s = settings()
        changed_view = s.display != self.display.currentText() or s.view != self.view.currentText()
        s.data_dir = self.data.text().strip()
        cd = self.cache.text().strip()
        s.cache_dir = "" if cd and Path(cd) == s.data_path / "cache" else cd
        s.display = self.display.currentText()
        s.view = self.view.currentText()
        s.proxy_long_side = int(self.proxy.currentData())
        s.proxy_mode = str(self.proxy_mode.currentData())
        s.keep_analysis = self.keep_an.isChecked()
        s.autosave = self.autosave.isChecked()
        s.autosave_minutes = int(self.as_min.value())
        s.autosave_keep = int(self.as_keep.value())
        s.auto_update_check = self.upd.isChecked()
        s.open_last_on_start = self.open_last.isChecked()
        if s.gpu != self.gpu.currentData():
            s.gpu = self.gpu.currentData()
            from ..track.models import reset_providers
            reset_providers()
        s.low_memory = self.lowmem.isChecked()
        s.part_model = str(self.partm.currentData() or "auto")
        rtx = "auto" if self.rtx.isChecked() else "off"
        if str(getattr(s, "rtx", "off") or "off") != rtx:
            s.rtx = rtx
            try:                                 # the sessions kept between uses were opened by the choice before
                from ..track import models as _M
                _M._drop_kept()
            except Exception:
                pass
        s.save()
        configure_ffmpeg()
        manager(BUILTIN_STUDIO)
        return changed_view


class CopyDialog(QDialog):
    def __init__(self, parent, project, src_cut, frame: int):
        super().__init__(parent)
        self.setWindowTitle("다른 컷에 설정 복사")
        self.project = project
        self.src = src_cut
        self.frame = frame
        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 18, 22, 16)
        lay.setSpacing(10)
        lay.addWidget(Wd.label(f"'{src_cut.name}'의 {frame}프레임 값을 복사합니다. 컷마다 구도가 달라 관절 키는 복사하지 않습니다.",
                               "Muted"))
        opts = QGridLayout()
        self.o = {}
        for i, (k, t, d) in enumerate((("amounts", "부위별 보정값", True), ("widths", "범위 배율", True),
                                       ("roles", "보정 대상·이름", True), ("tracking", "추적 설정", False),
                                       ("output", "출력 설정", False))):
            cb = QCheckBox(t)
            cb.setChecked(d)
            self.o[k] = cb
            opts.addWidget(cb, i // 2, i % 2)
        lay.addLayout(opts)
        lay.addWidget(Wd.label("대상 컷과 인물 연결 (생김새로 자동 추정)", "Section"))
        sa = QScrollArea()
        sa.setWidgetResizable(True)
        inner = QWidget()
        self.grid = QVBoxLayout(inner)
        self.grid.setContentsMargins(0, 0, 0, 0)
        sa.setWidget(inner)
        sa.setMinimumHeight(240)
        lay.addWidget(sa, 1)
        self.targets: Dict[str, tuple] = {}
        for c in project.cuts:
            if c.id == src_cut.id:
                continue
            box = QWidget()
            bl = QVBoxLayout(box)
            bl.setContentsMargins(0, 6, 0, 6)
            cb = QCheckBox(c.name)
            cb.setFont(font(12, 600))
            bl.addWidget(cb)
            maps = {}
            if c.persons and src_cut.persons:
                sug = suggest_mapping(src_cut, c)
                for p in c.persons:
                    row = QHBoxLayout()
                    row.setContentsMargins(22, 0, 0, 0)
                    row.addWidget(QLabel(p.name))
                    row.addStretch(1)
                    combo = QComboBox()
                    combo.addItem("연결 안 함", None)
                    for sp in src_cut.persons:
                        combo.addItem(f"← {sp.name}", sp.id)
                    if sug.get(p.id) is not None:
                        combo.setCurrentIndex(combo.findData(sug[p.id]))
                    row.addWidget(combo)
                    maps[p.id] = combo
                    w = QWidget()
                    w.setLayout(row)
                    bl.addWidget(w)
            else:
                bl.addWidget(Wd.label("    아직 분석 전입니다. 분석이 끝나면 인물 설정이 자동으로 연결됩니다.", "Faint", 11))
            self.grid.addWidget(box)
            self.targets[c.id] = (cb, maps)
        self.grid.addStretch(1)
        lay.addWidget(_buttons(self, "복사"))
        self.setMinimumSize(560, 520)

    def apply(self) -> int:
        opt = CopyOptions(**{k: cb.isChecked() for k, cb in self.o.items()})
        n = 0
        for cid, (cb, maps) in self.targets.items():
            if not cb.isChecked():
                continue
            dst = self.project.cut(cid)
            if maps:
                mapping = {pid: combo.currentData() for pid, combo in maps.items()}
                apply_copy(self.src, dst, mapping, self.frame, opt)
            else:
                apply_copy(self.src, dst, {}, self.frame, opt)
                dst.pending_copy = dict(src=self.src.id, frame=self.frame, opt=opt.__dict__)
            n += 1
        return n


class MergeDialog(QDialog):
    def __init__(self, parent, cut):
        super().__init__(parent)
        self.setWindowTitle("인물 합치기")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 18, 22, 16)
        lay.addWidget(Wd.label("같은 사람이 두 명으로 나뉘었을 때 합칩니다. 두 번째 인물의 구간이 첫 번째 인물로 들어갑니다.", "Muted"))
        self.a = QComboBox()
        self.b = QComboBox()
        for p in cut.persons:
            self.a.addItem(p.name, p.id)
            self.b.addItem(p.name, p.id)
        if self.b.count() > 1:
            self.b.setCurrentIndex(1)
        form = QFormLayout()
        form.addRow("남길 인물", self.a)
        form.addRow("합칠 인물", self.b)
        lay.addLayout(form)
        lay.addWidget(_buttons(self, "합치기"))
        self.setMinimumWidth(420)


class IdentityDialog(QDialog):
    """Fix a mix-up of who is who in a group dance: swap two people from here, or split off a wrong part."""

    def __init__(self, parent, cut, pid: int, frame: int, selection=None):
        super().__init__(parent)
        self.setWindowTitle("인물 번호 바로잡기")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 18, 22, 16)
        lay.setSpacing(12)
        me = cut.person(pid)
        info = Wd.label(f"'{me.name if me else pid}'의 추적이 다른 사람으로 넘어간 구간을 바로잡습니다. 관절 수정, "
                        "숨김 표시, 인물 분할이 함께 옮겨지고 보정 값은 인물 이름에 그대로 남습니다.", "Muted")
        info.setWordWrap(True)
        lay.addWidget(info)
        others = [p for p in cut.persons if p.id != pid]
        opts = ([("swap", "두 인물 맞바꾸기")] if others else []) + [("split", "새 인물로 떼어 내기")]
        self.mode = Wd.Segmented(opts)
        lay.addWidget(self.mode)
        self.hint = Wd.label("", "Faint", 11)
        self.hint.setWordWrap(True)
        lay.addWidget(self.hint)
        self.other = QComboBox()
        for p in others:
            self.other.addItem(p.name, p.id)
        self.rng = QComboBox()
        a, b = cut.work_range
        self.rng.addItem(f"이 프레임({frame})부터 끝까지", (int(frame), int(b)))
        if selection:
            s0, s1 = selection
            self.rng.addItem(f"타임라인에서 고른 구간 ({s0}–{s1})", (int(s0), int(s1) + 1))
            self.rng.setCurrentIndex(1)
        form = QFormLayout()
        self.other_lbl = QLabel("맞바꿀 인물")
        form.addRow(self.other_lbl, self.other)
        form.addRow("구간", self.rng)
        lay.addLayout(form)
        self.mode.changed.connect(self._mode)
        self._mode(self.mode.current)
        lay.addWidget(_buttons(self, "바로잡기"))
        self.setMinimumWidth(480)

    def _mode(self, m: str):
        sw = m == "swap"
        self.other.setVisible(sw)
        self.other_lbl.setVisible(sw)
        self.hint.setText("두 사람이 엇갈린 뒤 서로의 번호를 달고 가는 경우. 이 구간에서 두 인물의 추적을 통째로 맞바꿉니다."
                          if sw else "추적이 엉뚱한 사람(추적되지 않던 사람)을 따라간 경우. 이 구간을 새 인물로 떼어 내고, "
                          "같은 사람의 다른 조각이 있으면 '인물 합치기'로 이으세요.")

    def values(self):
        t0, t1 = self.rng.currentData()
        return self.mode.current, self.other.currentData(), t0, t1


class PresetDialog(QDialog):
    """Save the selected person's values as a named preset (choose which groups go in)."""

    def __init__(self, parent, pp, frame: float):
        super().__init__(parent)
        from ..core import presets as PS
        self.setWindowTitle("프리셋 저장")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 18, 22, 16)
        lay.setSpacing(10)
        lay.addWidget(Wd.label("지금 인물의 값을 이름을 붙여 저장합니다. 다른 인물·컷·프로젝트에서 불러올 수 있습니다.", "Muted"))
        self.name = QComboBox()
        self.name.setEditable(True)
        self.name.setInsertPolicy(QComboBox.NoInsert)
        for d in PS.list_presets():
            self.name.addItem(d.get("name", ""))
        self.name.setCurrentText("")
        self.name.lineEdit().setPlaceholderText("예: 아이돌_기본_슬림")
        form = QFormLayout()
        form.addRow("이름", self.name)
        lay.addLayout(form)
        lay.addWidget(Wd.label("담을 그룹 (불러올 때 이 그룹만 바뀝니다)", "", 12, 600))
        grid = QGridLayout()
        grid.setHorizontalSpacing(18)
        active = set(PS.active_groups(pp))
        self.checks = {}
        for i, (g, title) in enumerate(PS.GROUP_TITLE.items()):
            cb = QCheckBox(title)
            cb.setChecked(g in active)
            self.checks[g] = cb
            grid.addWidget(cb, i // 3, i % 3)
        lay.addLayout(grid)
        self.points = QCheckBox("얼굴·몸 점 편집도 담기")
        self.points.setChecked(False)
        self.points.setEnabled(bool(pp.sculpt or pp.body_sculpt))
        self.points.setToolTip("점 편집은 인물 고유의 모양을 고친 것이라 기본으로는 빼 둡니다")
        lay.addWidget(self.points)
        lay.addWidget(_buttons(self, "저장"))
        self.setMinimumWidth(440)

    def result_values(self):
        name = self.name.currentText().strip()
        groups = [g for g, cb in self.checks.items() if cb.isChecked()]
        return name, groups, self.points.isChecked()


class PastePickDialog(QDialog):
    """Alt+V: which of the copied cut's values to paste. Only values that were changed are listed."""

    EXTRA = [("skin_detail", "질감 유지", 45.0), ("grain_size", "그레인 크기", 1.0), ("blemish_size", "잡티 크기", 50.0),
             ("skin_scope", "보정 부위", "face,neck"), ("cloth", "옷 그대로", "include"), ("feather", "경계 부드러움", 50.0),
             ("body_detail", "몸 결 보존", 60.0), ("body_blemish_size", "몸 잡티 최대 크기", 40.0),
             ("body_scope", "몸 보정 부위", "all")]

    def __init__(self, parent, src_cut, frame: int):
        super().__init__(parent)
        from ..core.params import PARAMS, default as param_default
        self.setWindowTitle("골라서 붙여넣기")
        self.items: Dict[str, QCheckBox] = {}
        changed: Dict[str, str] = {}
        for pid, pp in src_cut.params.items():
            for d in PARAMS:
                c = pp.amounts.get(d.key)
                if c is None:
                    continue
                v = c.value(frame)
                if abs(v - param_default(d.key)) > 1e-6 or c.keys:
                    changed[d.key] = d.label
            if abs(pp.strength.value(frame) - 100.0) > 1e-6:
                changed["__strength__"] = "전체 강도"
            for k, lab, dflt in self.EXTRA:
                if getattr(pp, k, dflt) != dflt:
                    changed[k] = lab
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 16, 20, 14)
        lay.setSpacing(8)
        lay.addWidget(Wd.label(f"{src_cut.name}에서 바뀐 보정값", "", 14, 600))
        lay.addWidget(Wd.label("붙여넣을 항목을 고르세요. 인물은 같은 멤버끼리 자동으로 맞춥니다.", "Faint", 11))
        row = QHBoxLayout()
        all_b = Wd.button("전체 선택", "ghost")
        none_b = Wd.button("전체 선택 해제", "ghost")
        all_b.clicked.connect(lambda: [cb.setChecked(True) for cb in self.items.values()])
        none_b.clicked.connect(lambda: [cb.setChecked(False) for cb in self.items.values()])
        row.addWidget(all_b)
        row.addWidget(none_b)
        row.addStretch(1)
        lay.addLayout(row)
        box = QWidget()
        g = QGridLayout(box)
        g.setContentsMargins(0, 0, 0, 0)
        g.setHorizontalSpacing(18)
        g.setVerticalSpacing(6)
        for i, (k, lab) in enumerate(changed.items()):
            cb = QCheckBox(lab)
            cb.setChecked(True)
            g.addWidget(cb, i // 3, i % 3)
            self.items[k] = cb
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setFrameShape(QScrollArea.NoFrame)
        sc.setWidget(box)
        sc.setMinimumHeight(min(320, 40 + 30 * ((len(changed) + 2) // 3)))
        lay.addWidget(sc, 1)
        lay.addWidget(_buttons(self, "붙여넣기"))
        self.setMinimumWidth(460)

    def selected(self) -> List[str]:
        return [k for k, cb in self.items.items() if cb.isChecked()]


class ProxySizeDialog(QDialog):
    """Proxy resolution for new footage: the preview and every analysis work on it."""

    SIZES = [(1280, "1280", "가장 빠름 · 디스크 적게"), (1920, "1920", "권장"), (2560, "2560", "정밀 · 느림 · 디스크 많이")]

    def __init__(self, parent, current: int):
        super().__init__(parent)
        self.setWindowTitle("프록시 해상도")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 18, 22, 14)
        lay.setSpacing(10)
        lay.addWidget(Wd.label("프록시 해상도", "", 15, 600))
        lay.addWidget(Wd.label("미리보기와 분석이 이 해상도로 동작합니다. 렌더는 항상 원본 해상도입니다.", "Faint", 11))
        self.seg = Wd.Segmented([(str(v), f"{t}  {d}") for v, t, d in self.SIZES], compact=True)
        cur = current if current in [v for v, _, _ in self.SIZES] else 1920
        self.seg.set_current(str(cur))
        lay.addWidget(self.seg)
        self.na = QCheckBox("다음부터 묻지 않기 (설정에서 바꿀 수 있습니다)")
        lay.addWidget(self.na)
        lay.addWidget(_buttons(self, "만들기"))
        self.setMinimumWidth(520)

    def size(self) -> int:
        return int(self.seg.current)

    def dont_ask(self) -> bool:
        return self.na.isChecked()
