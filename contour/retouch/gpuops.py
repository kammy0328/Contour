"""GPU (torch / CUDA) versions of the image operations the retouch's mask making and apply spend their time in.

The engine, skin and detect modules call OpenCV through `cv2`; `proxy()` hands them an object that is OpenCV for everything
except the operations ported here, which run on the GPU when it pays (a big enough picture, a wide enough kernel) and fall back
to OpenCV otherwise (no CUDA, a dtype or border mode not ported, an error). The results match OpenCV's to float rounding:
the same Gaussian taps (cv2.getGaussianKernel), the same border (BORDER_REFLECT_101 = torch "reflect").

Switch: engine.GPU_MASKS (0 / 1; control.json engine_cfg can set it), or the environment IWALY_GPU_MASKS before import.
(2611 IWALY, 11/24: renders were 9 to 21 s a frame with the GPU 26 % busy; the mask making on the CPU was the time.)
"""
from __future__ import annotations

import os
import sys
import threading

import cv2 as _cv2
import numpy as np

MIN_PIX = int(os.environ.get("IWALY_GPU_MIN_PIX", "120000"))   # pictures smaller than this stay on the CPU (the copy to the GPU costs more)
MIN_K = int(os.environ.get("IWALY_GPU_MIN_K", "13"))            # Gaussian kernels narrower than this stay on the CPU
MIN_MK = int(os.environ.get("IWALY_GPU_MIN_MK", "9"))          # structuring elements smaller than this stay on the CPU
ROWMAX_TABLE = os.environ.get("IWALY_GPU_ROWMAX_TABLE", "1") == "1"   # (12/07) the morphology's row maxima from a table of powers of two (see _morph_gpu); 0: max_pool1d as before
_ENV = os.environ.get("IWALY_GPU_MASKS")

_lock = threading.Lock()
_state = {"ok": None, "torch": None, "F": None, "dev": None, "kern": {}, "calls": 0, "gpu": 0, "fail": 0}


def _flag() -> bool:
    eng = sys.modules.get("contour.retouch.engine")
    v = getattr(eng, "GPU_MASKS", None) if eng is not None else None
    if v is None:
        v = _ENV
    try:
        return bool(float(v)) if v is not None else False
    except Exception:
        return False


def _init() -> bool:
    if _state["ok"] is not None:
        return _state["ok"]
    with _lock:
        if _state["ok"] is not None:
            return _state["ok"]
        try:
            import torch
            import torch.nn.functional as F
            if not torch.cuda.is_available():
                _state["ok"] = False
                return False
            _state.update(torch=torch, F=F, dev=torch.device("cuda"))
            _state["ok"] = True
        except Exception:
            _state["ok"] = False
    return _state["ok"]


def available() -> bool:
    return _flag() and _init()


def _taps(k: int, sigma: float):
    key = (k, round(float(sigma), 6))
    t = _state["kern"].get(key)
    if t is None:
        g = _cv2.getGaussianKernel(k, float(sigma), _cv2.CV_32F).reshape(-1).astype(np.float32)
        t = _state["torch"].from_numpy(g).to(_state["dev"])
        _state["kern"][key] = t
    return t


def _ksize(sigma: float) -> int:
    # OpenCV's own choice for a float picture and ksize (0, 0): round(sigma * 4 * 2 + 1) | 1
    return int(round(float(sigma) * 8.0 + 1.0)) | 1


BLUR_CROP = float(os.environ.get("IWALY_BLUR_CROP", "0.7"))   # (12/08) the CPU blur only over the box round what is not 0 when that box is at most this share of the picture (0: off)
BLUR_CROP_MIN = 31                                             # kernels this wide or wider (below, the box costs about what it saves)


BLUR_FFT_MIN = int(os.environ.get("IWALY_BLUR_FFT_MIN", "201"))   # (12/08) float32 blurs whose kernel is this wide or wider: by FFT (0: off; one thread: OpenCV 0.056 s, FFT 0.055 s at 201)


def _gauss_ks(src, ksize, sigmaX, sigmaY):
    sx = float(sigmaX)
    sy = float(sigmaY) if sigmaY else sx
    kx, ky = (int(ksize[0]), int(ksize[1])) if ksize else (0, 0)
    per = 8.0 if src.dtype == np.float32 else 6.0            # OpenCV's own ksize for (0, 0): round(sigma * (4 or 3) * 2 + 1) | 1
    if kx <= 0:
        kx = int(round(sx * per + 1.0)) | 1
    if ky <= 0:
        ky = int(round(sy * per + 1.0)) | 1
    if sx <= 0:
        sx = 0.3 * ((kx - 1) * 0.5 - 1) + 0.8
    if sy <= 0:
        sy = 0.3 * ((ky - 1) * 0.5 - 1) + 0.8
    return kx, ky, sx, sy


FFT_WORKERS = int(os.environ.get("IWALY_FFT_WORKERS", "2"))   # threads of one FFT (the masks are made side by side already)


def _fft_axis(a, g, axis):
    """a convolved with the odd, symmetric g along axis, a already mirrored out by len(g) // 2 on both ends of it: the middle. In float32
    (complex64): its rounding is that of OpenCV's own float32 sums (1e-6 of the picture's range)."""
    k = g.size
    n = a.shape[axis]
    a = np.asarray(a, np.float32)
    g = np.asarray(g, np.float32)
    try:
        import scipy.fft as _sf
        L = _sf.next_fast_len(n + k - 1, True)
        G = _sf.rfft(g, L)
        shp = [1] * a.ndim
        shp[axis] = G.size
        c = _sf.irfft(_sf.rfft(a, L, axis=axis, workers=FFT_WORKERS) * G.reshape(shp), L, axis=axis, workers=FFT_WORKERS)
    except ImportError:
        L = n + k - 1
        G = np.fft.rfft(g, L)
        shp = [1] * a.ndim
        shp[axis] = G.size
        c = np.fft.irfft(np.fft.rfft(a, L, axis=axis) * G.reshape(shp), L, axis=axis)
    sl = [slice(None)] * a.ndim
    sl[axis] = slice(k - 1, n)
    return c[tuple(sl)]


def _gauss_fft(src, ksize, sigmaX, sigmaY, borderType):
    """(12/08, MAI_#1: _dark_guard and _fold_flat blur by sigma 200 and more, kernels 1,600 px wide: 6 to 8 s a blur) cv2.GaussianBlur of a
    float32 picture with a wide kernel, as products of FFTs: OpenCV's kernels and its mirrored border, the same numbers to float rounding
    (1e-6). Raises LookupError where the kernel is narrow (OpenCV is faster) or the picture is not float32."""
    if (BLUR_FFT_MIN <= 0 or not isinstance(src, np.ndarray) or src.dtype != np.float32 or src.ndim not in (2, 3)
            or (borderType is not None and borderType not in (_cv2.BORDER_DEFAULT, _cv2.BORDER_REFLECT_101))):
        raise LookupError
    kx, ky, sx, sy = _gauss_ks(src, ksize, sigmaX, sigmaY)
    if max(kx, ky) < BLUR_FFT_MIN:
        raise LookupError
    h, w = src.shape[:2]
    out = src
    for ax, k, sg in ((1, kx, sx), (0, ky, sy)):
        if k <= 1:
            continue
        g = _cv2.getGaussianKernel(k, sg, _cv2.CV_64F).reshape(-1)
        r = k // 2
        pad = (0, 0, r, r) if ax == 1 else (r, r, 0, 0)
        a = _cv2.copyMakeBorder(np.ascontiguousarray(out, np.float32), *pad, _cv2.BORDER_REFLECT_101)
        if a.ndim < src.ndim:
            a = a[..., None]
        out = _fft_axis(a, g, ax).astype(np.float32)
    return np.ascontiguousarray(out)


def _gauss_cpu(src, ksize, sigmaX, sigmaY, borderType):
    try:
        r_ = _gauss_fft(src, ksize, sigmaX, sigmaY, borderType)
        _state["blur_fft"] = _state.get("blur_fft", 0) + 1
        return r_
    except LookupError:
        pass
    if borderType is not None:
        return _cv2.GaussianBlur(src, ksize, sigmaX, sigmaY=sigmaY, borderType=borderType)
    return _cv2.GaussianBlur(src, ksize, sigmaX, sigmaY=sigmaY)


def _blur_crop(src, ksize, sigmaX, sigmaY, borderType):
    """(12/08, IZNA IWALY 1207 MAI_#1: a face 1,324 px wide feathers a lip, a nose wing, a fold band by kernels of 300 px and more over the whole
    1080x1920 frame: two thirds of the mask making's time) cv2.GaussianBlur of a picture that is 0 outside a box: only the box grown by the
    kernel's reach and one more pixel is blurred, the rest is 0. The same numbers: outside the grown box no kernel reaches anything that is
    not 0, and inside it the border OpenCV mirrors in at a cut edge is 0 as the picture is there. Raises LookupError where it does not pay."""
    if (not isinstance(src, np.ndarray) or src.ndim not in (2, 3) or src.dtype not in (np.float32, np.uint8)
            or (borderType is not None and borderType not in (_cv2.BORDER_DEFAULT, _cv2.BORDER_REFLECT_101))):
        raise LookupError
    h, w = src.shape[:2]
    if h * w < MIN_PIX:
        raise LookupError
    if src[0, 0].any() or src[0, -1].any() or src[-1, 0].any() or src[-1, -1].any():
        raise LookupError                                    # touches the corners: the box is the picture
    kx, ky, _sx, _sy = _gauss_ks(src, ksize, sigmaX, sigmaY)
    if max(kx, ky) < BLUR_CROP_MIN:
        raise LookupError
    nz = src != 0
    if nz.ndim == 3:
        nz = nz.any(axis=2)
    x, y, bw, bh = _cv2.boundingRect(np.ascontiguousarray(nz).view(np.uint8))
    if bw == 0 or bh == 0:
        return np.zeros_like(src)
    rx, ry = kx // 2 + 1, ky // 2 + 1
    x0, y0, x1, y1 = max(0, x - rx), max(0, y - ry), min(w, x + bw + rx), min(h, y + bh + ry)
    if (x1 - x0) * (y1 - y0) > BLUR_CROP * h * w:
        raise LookupError
    out = np.zeros_like(src)
    out[y0:y1, x0:x1] = _gauss_cpu(np.ascontiguousarray(src[y0:y1, x0:x1]), ksize, sigmaX, sigmaY, borderType)
    return out


def gaussian_blur(src, ksize, sigmaX, dst=None, sigmaY=0, borderType=None):
    """cv2.GaussianBlur on the GPU when it pays; OpenCV otherwise (same arguments, same result)."""
    _state["calls"] += 1
    try:
        if (dst is not None or (borderType is not None and borderType not in (_cv2.BORDER_DEFAULT, _cv2.BORDER_REFLECT_101))
                or not isinstance(src, np.ndarray) or src.dtype != np.float32 or src.ndim not in (2, 3)
                or src.shape[0] * src.shape[1] < MIN_PIX or not available()):
            raise LookupError
        sx = float(sigmaX)
        sy = float(sigmaY) if sigmaY else sx
        kx, ky = (int(ksize[0]), int(ksize[1])) if ksize and (ksize[0] or ksize[1]) else (0, 0)
        if kx <= 0:
            if sx <= 0:
                raise LookupError
            kx = _ksize(sx)
        if ky <= 0:
            ky = kx if (not sigmaY and ksize and ksize[0]) else _ksize(sy)
        if sx <= 0:
            sx = 0.3 * ((kx - 1) * 0.5 - 1) + 0.8
        if sy <= 0:
            sy = 0.3 * ((ky - 1) * 0.5 - 1) + 0.8
        h, w = src.shape[:2]
        if max(kx, ky) < MIN_K or kx // 2 >= w or ky // 2 >= h:
            raise LookupError
        torch, F = _state["torch"], _state["F"]
        a = np.ascontiguousarray(src)
        with torch.no_grad():
            x = torch.from_numpy(a).to(_state["dev"], non_blocking=False)
            x = x[None, None] if a.ndim == 2 else x.permute(2, 0, 1)[None]
            c = x.shape[1]
            gx = _taps(kx, sx).view(1, 1, 1, kx).expand(c, 1, 1, kx)
            gy = _taps(ky, sy).view(1, 1, ky, 1).expand(c, 1, ky, 1)
            x = F.conv2d(F.pad(x, (kx // 2, kx // 2, 0, 0), mode="reflect"), gx, groups=c)
            x = F.conv2d(F.pad(x, (0, 0, ky // 2, ky // 2), mode="reflect"), gy, groups=c)
            x = x[0, 0] if a.ndim == 2 else x[0].permute(1, 2, 0)
            out = x.contiguous().cpu().numpy()
        _state["gpu"] += 1
        return out
    except LookupError:
        pass
    except Exception:
        _state["fail"] += 1
    if dst is None and BLUR_CROP > 0:
        try:
            r_ = _blur_crop(src, ksize, sigmaX, sigmaY, borderType)
            _state["blur_crop"] = _state.get("blur_crop", 0) + 1
            return r_
        except LookupError:
            pass
        except Exception:
            _state["fail"] += 1
    if dst is not None:
        return _cv2.GaussianBlur(src, ksize, sigmaX, dst, sigmaY, borderType if borderType is not None else _cv2.BORDER_DEFAULT)
    return _gauss_cpu(src, ksize, sigmaX, sigmaY, borderType)


def _morph_gpu(src, kernel, anchor, iterations, borderType, op):
    """dilate (op = "max") / erode ("min") of a 2-D picture by a structuring element whose rows are each one run of ones (rectangles,
    ellipses, crosses): each row is a running max / min along x, the rows' results shifted along y and combined. The border is OpenCV's
    default for morphology (it never wins). Raises LookupError where this does not apply."""
    if (not isinstance(src, np.ndarray) or src.ndim != 2 or src.dtype not in (np.uint8, np.float32)
            or (anchor is not None and tuple(anchor) != (-1, -1)) or (borderType is not None and borderType != _cv2.BORDER_CONSTANT)
            or src.shape[0] * src.shape[1] < MIN_PIX or not available()):
        raise LookupError
    k = np.ones((3, 3), np.uint8) if kernel is None else np.asarray(kernel)
    if k.ndim != 2 or k.size == 0:
        raise LookupError
    kh, kw = k.shape
    if max(kh, kw) < MIN_MK:
        raise LookupError
    if src.dtype == np.float32 and not np.isfinite(src).all():
        raise LookupError                       # (12/08) a NaN: OpenCV's answer, not the running max's
    ay, ax = kh // 2, kw // 2
    runs = []
    for i in range(kh):
        nz = np.flatnonzero(k[i])
        if nz.size == 0:
            continue
        if nz[-1] - nz[0] + 1 != nz.size:
            raise LookupError
        runs.append((i - ay, int(nz[0]) - ax, int(nz.size)))
    if not runs:
        raise LookupError
    torch, F = _state["torch"], _state["F"]
    h, w = src.shape
    big = float("inf")
    with torch.no_grad():
        x = torch.from_numpy(np.ascontiguousarray(src)).to(_state["dev"]).float()
        if op == "min":
            x = -x
        for _ in range(max(1, int(iterations or 1))):
            xs = x[None]                                    # (1, H, W)
            hcache = {}
            P = max(max(abs(s0), abs(s0 + n0 - 1)) for _, s0, n0 in runs)
            xp = F.pad(xs, (P, P), value=-big)
            out = None
            Q = max(abs(dy) for dy, _, _ in runs)
            # (12/07, IZNA IWALY 1207 MAI_#1: a face 1,324 px wide, ellipses some hundred rows high: max_pool1d costs its width per pixel
            # for every one of the ellipse's row widths, 1,128 s of a 3-frame render) the running max of any width from a table of the
            # maxima of 1, 2, 4, ... pixels (two of them overlap any window): the same numbers, a few passes over the picture
            table = {1: xp}
            nmax = max(n0 for _, _, n0 in runs)
            k2 = 1
            while 2 * k2 <= nmax:
                prev = table[k2]
                table[2 * k2] = torch.maximum(prev[..., :-k2], prev[..., k2:])
                k2 *= 2

            def runmax(n0):
                if n0 <= 1:
                    return xp
                p2 = 1 << (int(n0).bit_length() - 1)
                L = xp.shape[-1] - n0 + 1
                t_ = table[p2]
                return t_[..., :L] if p2 == n0 else torch.maximum(t_[..., :L], t_[..., n0 - p2:n0 - p2 + L])
            for dy, s0, n0 in runs:
                hk = (s0, n0)
                hrow = hcache.get(hk)
                if hrow is None:
                    m = runmax(n0) if ROWMAX_TABLE else (F.max_pool1d(xp, n0, stride=1) if n0 > 1 else xp)
                    hrow = m[:, :, s0 + P: s0 + P + w]
                    hrow = F.pad(hrow, (0, 0, Q, Q), value=-big)[0]          # (H + 2Q, W)
                    hcache[hk] = hrow
                part = hrow[Q + dy: Q + dy + h]
                out = part if out is None else torch.maximum(out, part)
            x = out
        if op == "min":
            x = -x
        r = x.cpu().numpy()
    _state["gpu"] += 1
    if src.dtype == np.uint8:
        return np.clip(np.rint(r), 0, 255).astype(np.uint8)
    return r.astype(np.float32)


CPU_ROWS_MIN = int(os.environ.get("IWALY_CPU_ROWS_MIN", "31"))   # (12/07) structuring elements smaller than this stay with OpenCV (0: the row way off)
# (12/07, the PC's 18 cores, 1080 x 1920: OpenCV 1.09 s / the row way 0.30 s for a float ellipse of radius 200, 0.34 / 0.21 at 150, the same
# at 80; uint8: 0.39 / 0.35 at 200, 1.03 / 0.56 at 300) the row way from an element of this many pixels on (float32, uint8)
CPU_ROWS_AREA = (int(os.environ.get("IWALY_CPU_ROWS_AREA_F", str(261 * 261))), int(os.environ.get("IWALY_CPU_ROWS_AREA_U8", str(481 * 481))))


def _morph_rows_cpu(src, kernel, anchor, iterations, borderType, op):
    """(12/07, IZNA IWALY 1207 MAI_#1: OpenCV dilates by an ellipse at a cost of its area per pixel: 5.8 s for a 400 px ellipse on a
    1080 x 1920 mask, a frame of a face 1,324 px wide made thousands of such) dilate (op "max") / erode ("min") of a 2-D float32 / uint8
    picture by a structuring element whose rows are each one run of ones, the way _morph_gpu does it on the CPU: the running max of each
    row width from a table of maxima of 1, 2, 4, ... pixels, the rows shifted along y and combined. The same numbers as OpenCV (its
    default border never wins). Raises LookupError where this does not apply."""
    if (CPU_ROWS_MIN <= 0 or not isinstance(src, np.ndarray) or src.ndim != 2 or src.dtype not in (np.uint8, np.float32)
            or (anchor is not None and tuple(anchor) != (-1, -1)) or (borderType is not None and borderType != _cv2.BORDER_CONSTANT)):
        raise LookupError
    k = np.ones((3, 3), np.uint8) if kernel is None else np.asarray(kernel)
    if k.ndim != 2 or k.size == 0 or max(k.shape) < CPU_ROWS_MIN:
        raise LookupError
    if k.shape[0] * k.shape[1] < CPU_ROWS_AREA[1 if src.dtype == np.uint8 else 0]:
        raise LookupError                       # (OpenCV is as quick or quicker there)
    if src.dtype == np.float32 and not np.isfinite(src).all():
        raise LookupError                       # (a NaN: OpenCV leaves it where it is, a running max would spread it: LNGSHOT BEEP c023 f7, 1.1 levels)
    kh, kw = k.shape
    ay, ax = kh // 2, kw // 2
    runs = []
    for i in range(kh):
        nz = np.flatnonzero(k[i])
        if nz.size == 0:
            continue
        if nz[-1] - nz[0] + 1 != nz.size:
            raise LookupError
        runs.append((i - ay, int(nz[0]) - ax, int(nz.size)))
    if not runs:
        raise LookupError
    h, w = src.shape
    x = src.astype(np.float32)
    if op == "min":
        x = -x
    for _ in range(max(1, int(iterations or 1))):
        x = _rows_pass(x, runs)
    if op == "min":
        x = -x
    if src.dtype == np.uint8:
        return np.clip(np.rint(x), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(x, dtype=np.float32)


_ROWS_POOL = None
ROWS_STRIPS = int(os.environ.get("IWALY_CPU_ROWS_STRIPS", "0"))   # 0: one strip a core (up to 16)


def _rows_strip(x, runs, y0, y1, P, Q):
    """Rows y0..y1 of one dilation pass of x (float32, maxima; the border never wins)."""
    h, w = x.shape
    big = np.float32(np.inf)
    a0, a1 = max(0, y0 - Q), min(h, y1 + Q)
    xp = np.full((a1 - a0, w + 2 * P), -big, np.float32)
    xp[:, P:P + w] = x[a0:a1]
    table = {1: xp}
    nmax = max(n0 for _, _, n0 in runs)
    k2 = 1
    while 2 * k2 <= nmax:
        prev = table[k2]
        table[2 * k2] = np.maximum(prev[:, :-k2], prev[:, k2:])
        k2 *= 2
    out = np.full((y1 - y0, w), -big, np.float32)
    hcache = {}
    for dy, s0, n0 in runs:
        r0, r1 = y0 + dy, y1 + dy                 # the rows of x this row of the element reads for out[y0:y1]
        c0, c1 = max(r0, a0, 0), min(r1, a1, h)
        if c1 <= c0:
            continue
        hrow = hcache.get((s0, n0))
        if hrow is None:
            if n0 <= 1:
                m = xp
            else:
                p2 = 1 << (int(n0).bit_length() - 1)
                L = xp.shape[1] - n0 + 1
                t_ = table[p2]
                m = t_[:, :L] if p2 == n0 else np.maximum(t_[:, :L], t_[:, n0 - p2:n0 - p2 + L])
            hrow = m[:, s0 + P:s0 + P + w]
            hcache[(s0, n0)] = hrow
        np.maximum(out[c0 - dy - y0:c1 - dy - y0], hrow[c0 - a0:c1 - a0], out=out[c0 - dy - y0:c1 - dy - y0])
    return out


def _rows_pass(x, runs):
    global _ROWS_POOL
    h, w = x.shape
    P = max(max(abs(s0), abs(s0 + n0 - 1)) for _, s0, n0 in runs)
    Q = max(abs(dy) for dy, _, _ in runs)
    n = ROWS_STRIPS or min(16, os.cpu_count() or 1)
    n = max(1, min(n, h // max(16, Q)))
    if n <= 1:
        return _rows_strip(x, runs, 0, h, P, Q)
    if _ROWS_POOL is None:
        from concurrent.futures import ThreadPoolExecutor
        _ROWS_POOL = ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 1), thread_name_prefix="rows")
    cuts = [round(i * h / n) for i in range(n + 1)]
    parts = list(_ROWS_POOL.map(lambda i: _rows_strip(x, runs, cuts[i], cuts[i + 1], P, Q), range(n)))
    return np.vstack(parts)


CPU_BIN_MIN = int(os.environ.get("IWALY_CPU_BIN_MIN", "31"))   # (12/08) two-valued uint8 pictures and elements this tall or wider: _morph_binary_cpu (0: off)
CPU_BIN_AREA = int(os.environ.get("IWALY_CPU_BIN_AREA", str(241 * 241)))   # (12/08) and this many cells or more: on the 18-core PC OpenCV wins
# below about r 115 (1080x1920, r 80: 0.04 s against 0.08 s), the binary way wins above (r 200: 0.06 against 0.32 s, r 780: 0.07 against 14.7 s)


def _morph_binary_cpu(src, kernel, anchor, iterations, borderType, op):
    """(12/08, IZNA IWALY 1207 MAI_#1: skin_mask dilates its region by ellipses 1,391 and 1,545 px wide, neck_mask by 657 px: 2.3 s each with
    the row way) dilate / erode of a uint8 picture holding two values (0 and one other) by an element whose rows are each one run of ones
    centred on the anchor, the runs no wider further from the anchor row (an ellipse, a disk, a rectangle, a cross): a pixel is set where a
    set pixel lies within the run of some row of the element. Per row the horizontal distance to the nearest set pixel, then per column
    how far each source row reaches up and down for that distance, carried along the column with a running max / min: a few passes over
    the picture whatever the element's size. The same numbers as OpenCV (its default border: nothing outside for a dilation, all set for
    an erosion). Raises LookupError where this does not apply."""
    if (CPU_BIN_MIN <= 0 or not isinstance(src, np.ndarray) or src.ndim != 2 or src.dtype != np.uint8
            or (borderType is not None and borderType != _cv2.BORDER_CONSTANT)):
        raise LookupError
    k = np.ones((3, 3), np.uint8) if kernel is None else np.asarray(kernel)
    if k.ndim != 2 or k.size == 0 or max(k.shape) < CPU_BIN_MIN or k.shape[0] * k.shape[1] < CPU_BIN_AREA:
        raise LookupError
    kh, kw = k.shape
    ax, ay = (kw // 2, kh // 2) if anchor is None or tuple(anchor) == (-1, -1) else (int(anchor[0]), int(anchor[1]))
    if not (0 <= ax < kw and 0 <= ay < kh):
        raise LookupError
    half = np.full(kh, -1, np.int64)                     # the half width of each row's run (-1: the row is empty)
    for i in range(kh):
        nz = np.flatnonzero(k[i])
        if nz.size == 0:
            continue
        lo, hi = int(nz[0]) - ax, int(nz[-1]) - ax
        if nz[-1] - nz[0] + 1 != nz.size or lo != -hi:
            raise LookupError
        half[i] = hi
    if half[ay] < 0 or np.any(np.diff(half[:ay + 1]) < 0) or np.any(np.diff(half[ay:]) > 0):
        raise LookupError                                  # not widest at the anchor row and narrowing away from it
    mx = int(src.max())
    if mx == 0:
        b0 = np.zeros(src.shape, bool)
    else:
        b0 = src == mx
        if not np.all(b0 | (src == 0)):
            raise LookupError                              # more than two values
    h, w = src.shape
    hmax = int(half[ay])
    # for a distance d (0..hmax), the rows dy of the element whose half width is at least d: dy_lo(d) .. dy_hi(d) (dy = row - anchor row)
    dy = np.arange(kh) - ay
    dlo = np.zeros(hmax + 2, np.int64)
    dhi = np.zeros(hmax + 2, np.int64)
    for d in range(hmax + 1):
        rows = dy[half >= d]
        dlo[d], dhi[d] = int(rows.min()), int(rows.max())
    BIG = np.int32(1 << 29)
    dlo = dlo.astype(np.int32)
    dhi = dhi.astype(np.int32)

    def dil(b):
        if not b.any():
            return np.zeros_like(b)
        xs = np.arange(w, dtype=np.int32)
        left = np.where(b, xs, -BIG)
        np.maximum.accumulate(left, axis=1, out=left)
        right = np.where(b, xs, BIG)
        right = np.minimum.accumulate(right[:, ::-1], axis=1)[:, ::-1]
        dist = np.minimum(xs - left, right - xs)           # the nearest set pixel in the same row (huge where none)
        ok = dist <= hmax
        dc = np.where(ok, dist, hmax + 1)
        ys = np.arange(h, dtype=np.int32)[:, None]
        # source row y' with distance d sets the outputs y = y' - dy for dy in dlo(d)..dhi(d): from y' - dhi(d) down to y' - dlo(d)
        down = np.where(ok, ys - dlo[dc], -BIG)            # the lowest output row it reaches (below it)
        up = np.where(ok, ys - dhi[dc], BIG)               # the highest (above it)
        np.maximum.accumulate(down, axis=0, out=down)
        up = np.minimum.accumulate(up[::-1], axis=0)[::-1]
        return (down >= ys) | (up <= ys)

    b = b0
    for _ in range(max(1, int(iterations or 1))):
        b = dil(b) if op == "max" else ~dil(~b)
    v = mx if mx else 255
    out = np.zeros(src.shape, np.uint8)
    out[b] = v if mx else 0
    return out


MORPH_CROP = float(os.environ.get("IWALY_MORPH_CROP", "0.7"))   # (12/08) dilate / erode only over the box round what is not 0 when that box is at most this share of the picture (0: off)
MORPH_CROP_MIN = 15                                              # elements this tall or wide or more


def _morph_crop(op, src, kernel, anchor, iterations, borderType):
    """(12/08) dilate / erode of a picture that is 0 outside a box and nowhere below 0 (uint8, or float32 checked): only the box grown by the
    element's reach is worked on. Outside the box a dilation is 0 (all it sees is 0) and so is an erosion (the pixel itself is 0 and in the
    element); inside it the element never reaches past the grown box, so the default border at its cut edges is never looked at for the box,
    and for a dilation not for the grown box either (OpenCV's dilation border never wins and the picture is 0 there). The same numbers.
    Raises LookupError where it does not apply or pay."""
    if (MORPH_CROP <= 0 or not isinstance(src, np.ndarray) or src.ndim != 2 or src.dtype not in (np.uint8, np.float32)
            or (borderType is not None and borderType != _cv2.BORDER_CONSTANT)):
        raise LookupError
    k = np.ones((3, 3), np.uint8) if kernel is None else np.asarray(kernel)
    if k.ndim != 2 or k.size == 0 or max(k.shape) < MORPH_CROP_MIN:
        raise LookupError
    kh, kw = k.shape
    ax, ay = (kw // 2, kh // 2) if anchor is None or tuple(anchor) == (-1, -1) else (int(anchor[0]), int(anchor[1]))
    if not (0 <= ax < kw and 0 <= ay < kh) or not k[ay, ax]:
        raise LookupError
    h, w = src.shape
    if src[0, 0] or src[0, -1] or src[-1, 0] or src[-1, -1]:
        raise LookupError
    if src.dtype == np.float32 and not (src.min() >= 0):
        raise LookupError                                  # below 0 (or NaN): 0 is not the least value
    x, y, bw, bh = _cv2.boundingRect(np.ascontiguousarray(src != 0).view(np.uint8))
    if bw == 0 or bh == 0:
        return np.zeros_like(src)
    it = max(1, int(iterations or 1))
    mx_, my_ = kw * it + 1, kh * it + 1
    x0, y0, x1, y1 = max(0, x - mx_), max(0, y - my_), min(w, x + bw + mx_), min(h, y + bh + my_)
    if (x1 - x0) * (y1 - y0) > MORPH_CROP * h * w:
        raise LookupError
    r_ = _morph_paths(op, np.ascontiguousarray(src[y0:y1, x0:x1]), kernel, None, anchor, iterations, borderType, None)
    out = np.zeros_like(src)
    if op == "max":
        out[y0:y1, x0:x1] = r_
    else:
        out[y:y + bh, x:x + bw] = r_[y - y0:y - y0 + bh, x - x0:x - x0 + bw]
    return out


GREY_RING_MAX = int(os.environ.get("IWALY_GREY_RING_MAX", "40000000"))   # (12/08) pixel x element-row look-ups _morph_grey_ring may make (more: the row way)


def _morph_grey_ring(src, kernel, anchor, iterations, borderType, op):
    """(12/08, MAI_#1: neck_mask dilates its anti-aliased band by an ellipse 657 px wide: 2 to 5 s with the row way) dilate / erode of a uint8
    picture that is mostly one value and 0 with a thin rim between (an anti-aliased polygon), by the elements _morph_binary_cpu takes: where
    the picture's top value reaches, the dilation is that value (a two-valued dilation); where nothing reaches it is 0 (another); only on the
    thin ring left is the max looked up, row by row of the element, in a table of running maxima of the picture's rows. An erosion is
    255 - the dilation of 255 - the picture (OpenCV's border: 255 for an erosion, nothing for a dilation). The same numbers. Raises
    LookupError where this does not apply or the ring is not thin."""
    if (CPU_BIN_MIN <= 0 or not isinstance(src, np.ndarray) or src.ndim != 2 or src.dtype != np.uint8
            or (borderType is not None and borderType != _cv2.BORDER_CONSTANT)):
        raise LookupError
    k = np.ones((3, 3), np.uint8) if kernel is None else np.asarray(kernel)
    if k.ndim != 2 or k.size == 0 or max(k.shape) < CPU_BIN_MIN or k.shape[0] * k.shape[1] < CPU_BIN_AREA:
        raise LookupError
    kh, kw = k.shape
    ax, ay = (kw // 2, kh // 2) if anchor is None or tuple(anchor) == (-1, -1) else (int(anchor[0]), int(anchor[1]))
    if not (0 <= ax < kw and 0 <= ay < kh):
        raise LookupError
    half = np.full(kh, -1, np.int64)
    for i in range(kh):
        nz = np.flatnonzero(k[i])
        if nz.size == 0:
            continue
        lo, hi = int(nz[0]) - ax, int(nz[-1]) - ax
        if nz[-1] - nz[0] + 1 != nz.size or lo != -hi:
            raise LookupError
        half[i] = hi
    if half[ay] < 0 or np.any(np.diff(half[:ay + 1]) < 0) or np.any(np.diff(half[ay:]) > 0):
        raise LookupError
    h, w = src.shape

    def dil(g):
        mx = int(g.max())
        if mx == 0:
            return np.zeros_like(g)
        dA = _morph_binary_cpu((g == mx).view(np.uint8), k, anchor, 1, None, "max") > 0
        dP = _morph_binary_cpu((g > 0).view(np.uint8), k, anchor, 1, None, "max") > 0
        out = np.zeros_like(g)
        out[dA] = mx
        ry, rx = np.nonzero(dP & ~dA)
        n = ry.size
        if n == 0:
            return out
        rows = np.flatnonzero(half >= 0)
        if n * rows.size > GREY_RING_MAX:
            raise LookupError
        # running maxima of the rows: T[j, y, x] = max g[y, x .. x + 2^j - 1] (0 past the row's end: never asked for)
        J = 1
        while (1 << J) <= min(w, 2 * int(half.max()) + 1):
            J += 1
        T = np.zeros((J, h, w), np.uint8)
        T[0] = g
        for j in range(1, J):
            s_ = 1 << (j - 1)
            np.maximum(T[j - 1, :, :w - s_], T[j - 1, :, s_:], out=T[j, :, :w - s_])
        best = np.zeros(n, np.uint8)
        step = max(1, int(4_000_000 // max(n, 1)))
        for c0 in range(0, rows.size, step):                     # element rows a chunk at a time, all ring pixels at once
            ii = rows[c0:c0 + step]
            yy = ry[None, :] + (ii - ay)[:, None]
            ok = (yy >= 0) & (yy < h)
            hd = half[ii][:, None]
            x0 = np.maximum(rx[None, :] - hd, 0)
            x1 = np.minimum(rx[None, :] + hd, w - 1)
            jj = np.floor(np.log2(np.maximum(x1 - x0 + 1, 1))).astype(np.int64)
            yq = np.where(ok, yy, 0)
            v = np.maximum(T[jj, yq, x0], T[jj, yq, x1 - (1 << jj) + 1])
            v[~ok] = 0
            np.maximum(best, v.max(axis=0), out=best)
        out[ry, rx] = best
        return out

    b = src
    for _ in range(max(1, int(iterations or 1))):
        b = dil(b) if op == "max" else (255 - dil(255 - b)).astype(np.uint8)
    return b


def _morph(op, src, kernel, dst=None, anchor=None, iterations=1, borderType=None, borderValue=None):
    _state["calls"] += 1
    if dst is None and borderValue is None:
        try:
            r_ = _morph_crop(op, src, kernel, anchor, iterations, borderType)
            _state["morph_crop"] = _state.get("morph_crop", 0) + 1
            return r_
        except LookupError:
            pass
        except Exception:
            _state["fail"] += 1
    return _morph_paths(op, src, kernel, dst, anchor, iterations, borderType, borderValue)


def _morph_paths(op, src, kernel, dst=None, anchor=None, iterations=1, borderType=None, borderValue=None):
    if dst is None and borderValue is None:
        try:
            return _morph_gpu(src, kernel, anchor, iterations, borderType, op)
        except LookupError:
            pass
        except Exception:
            _state["fail"] += 1
        try:
            r_ = _morph_binary_cpu(src, kernel, anchor, iterations, borderType, op)
            _state["cpu_bin"] = _state.get("cpu_bin", 0) + 1
            return r_
        except LookupError:
            pass
        except Exception:
            _state["fail"] += 1
        try:
            r_ = _morph_grey_ring(src, kernel, anchor, iterations, borderType, op)
            _state["cpu_ring"] = _state.get("cpu_ring", 0) + 1
            return r_
        except LookupError:
            pass
        except Exception:
            _state["fail"] += 1
        try:
            r_ = _morph_rows_cpu(src, kernel, anchor, iterations, borderType, op)
            _state["cpu_rows"] = _state.get("cpu_rows", 0) + 1
            return r_
        except LookupError:
            pass
        except Exception:
            _state["fail"] += 1
    f = _cv2.dilate if op == "max" else _cv2.erode
    kw = {}
    if anchor is not None:
        kw["anchor"] = anchor
    if iterations is not None and iterations != 1:
        kw["iterations"] = iterations
    if borderType is not None:
        kw["borderType"] = borderType
    if borderValue is not None:
        kw["borderValue"] = borderValue
    if dst is not None:
        return f(src, kernel, dst, **kw)
    return f(src, kernel, **kw)


def dilate(src, kernel, dst=None, anchor=None, iterations=1, borderType=None, borderValue=None):
    return _morph("max", src, kernel, dst, anchor, iterations, borderType, borderValue)


def erode(src, kernel, dst=None, anchor=None, iterations=1, borderType=None, borderValue=None):
    return _morph("min", src, kernel, dst, anchor, iterations, borderType, borderValue)


def morphology_ex(src, op, kernel, dst=None, anchor=None, iterations=1, borderType=None, borderValue=None):
    """cv2.morphologyEx for OPEN / CLOSE / TOPHAT / BLACKHAT / GRADIENT out of dilate and erode (OpenCV composes them the same way)."""
    if dst is None and borderValue is None and borderType is None and (anchor is None or tuple(anchor) == (-1, -1)) and iterations in (None, 1):
        try:
            if op == _cv2.MORPH_OPEN:
                return dilate(erode(src, kernel), kernel)
            if op == _cv2.MORPH_CLOSE:
                return erode(dilate(src, kernel), kernel)
            if op in (_cv2.MORPH_TOPHAT, _cv2.MORPH_BLACKHAT, _cv2.MORPH_GRADIENT) and isinstance(src, np.ndarray) and src.dtype == np.float32:
                if op == _cv2.MORPH_TOPHAT:
                    return (src - dilate(erode(src, kernel), kernel)).astype(np.float32)
                if op == _cv2.MORPH_BLACKHAT:
                    return (erode(dilate(src, kernel), kernel) - src).astype(np.float32)
                return (dilate(src, kernel) - erode(src, kernel)).astype(np.float32)
        except Exception:
            _state["fail"] += 1
    kw = {}
    if anchor is not None:
        kw["anchor"] = anchor
    if iterations is not None and iterations != 1:
        kw["iterations"] = iterations
    if borderType is not None:
        kw["borderType"] = borderType
    if borderValue is not None:
        kw["borderValue"] = borderValue
    if dst is not None:
        return _cv2.morphologyEx(src, op, kernel, dst, **kw)
    return _cv2.morphologyEx(src, op, kernel, **kw)


class _CV2:
    """OpenCV, with the ported operations swapped in."""

    def __getattr__(self, name):
        return getattr(_cv2, name)

    GaussianBlur = staticmethod(gaussian_blur)
    dilate = staticmethod(dilate)
    erode = staticmethod(erode)
    morphologyEx = staticmethod(morphology_ex)


_PROXY = _CV2()


def proxy():
    return _PROXY


def stats() -> dict:
    return {k: _state[k] for k in ("ok", "calls", "gpu", "fail")}
