"""Part student (partnet): a small network that gives the part layer's ten parts round a face in one pass.

Teacher: SAM 3.1's finder asked for each phrase of track.partlayer.PHRASES on the crop round a face (SAM License: what its answers
teach may be used commercially). The teacher's layer costs about 0.7 s a face on the PC's GPU (ten phrases), so the app only made it
for cuts whose constants ask for it (engine.PART_MASKS). The student gives the same ten parts in some tens of ms, so every cut can
have the part layer's masks.

Samples: the part layers the teacher made (in the projects' cut caches or in a folder per cut), one per face and frame: the proxy
frame's crop over the layer's box at SIZE px (the box can run past the picture: black there, as the app's crop) and the teacher's
ten parts (uint8, KEEP px).
Network: ResNet-34 (ImageNet start) with a feature pyramid to 1/4 and two steps up with the picture itself (lips, lids and brows are
thin): ten logits at the input's size. Loss: BCE on the teacher's soft answer + soft Dice per part (small parts weigh as much as
large ones).
Training and evaluation run on the user's PC; the app only reads the exported ONNX (input 'image' (1, 3, SIZE, SIZE) ImageNet
normalised, output 'parts' (1, 10, SIZE, SIZE) in 0..1).
"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Callable, List, Optional

import cv2
import numpy as np

SIZE = 320
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
# weight of each part in the loss (PHRASES order: skin, face, hair, clothing, hand, lips, nose, ear, eye, eyebrow): the retouch's
# exclusions (lips, eyes, brows, nostrils, hands) matter most at their edges
PART_W = np.array([1.5, 1.0, 1.2, 0.8, 1.2, 1.5, 1.2, 0.8, 1.5, 1.5], np.float32)


# --------------------------------------------------------------------------- samples

def crop(rgb: np.ndarray, box, size: int = SIZE) -> np.ndarray:
    """The square box (x0, y0, side) of a picture at size px; black past the picture's edge."""
    x0, y0, s = [float(v) for v in box]
    k = size / max(s, 1.0)
    M = np.array([[k, 0, -x0 * k], [0, k, -y0 * k]], np.float32)
    return cv2.warpAffine(rgb, M, (size, size), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


def export_cut(tracker, layer_dir: Path, out_dir: Path, project: str, step: int = 1, log=print) -> int:
    """Every face of a cut's part layer (frames t % step == 0) -> out_dir/<project>/<cut id>/<t>_p<pid>.npz (img, parts, meta)."""
    px = tracker.proxy
    cut = tracker.cut
    n = 0
    fs = sorted(Path(layer_dir).glob("[0-9]" * 6 + ".npz"))
    od = Path(out_dir) / project / str(cut.id)
    for fn in fs:
        t = int(fn.stem)
        if t % step:
            continue
        try:
            with np.load(str(fn)) as z:
                row = {k: z[k] for k in z.files}
        except Exception:
            continue
        pids = [int(k[1:]) for k in row if k.startswith("m")]
        if not pids:
            continue
        rgb = None
        for pid in pids:
            m, b = row.get("m%d" % pid), row.get("b%d" % pid)
            if m is None or b is None or m.shape[0] != 10:
                continue
            dst = od / ("%06d_p%d.npz" % (t, pid))
            if dst.is_file():
                continue
            if rgb is None:
                rgb = np.ascontiguousarray(np.asarray(px.frame(t)))
            img = crop(rgb, b)
            od.mkdir(parents=True, exist_ok=True)
            meta = dict(project=project, cut=cut.name, cut_id=str(cut.id), t=t, pid=pid, box=[int(v) for v in b],
                        free=("f%d" % pid) in row, proxy=[int(px.w), int(px.h)])
            tmp = dst.with_suffix(".tmp.npz")
            np.savez_compressed(str(tmp), img=img, parts=m, meta=np.array(json.dumps(meta)))
            os.replace(str(tmp), str(dst))
            n += 1
    return n


def index(root: str) -> list:
    """[(path, project, cut_id, t, pid)] of every sample under root."""
    out = []
    for f in sorted(Path(root).rglob("*_p*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        p = f.relative_to(root).parts
        if len(p) < 3:
            continue
        t, pid = f.stem.split("_p")
        out.append((str(f), p[0], p[1], int(t), int(pid)))
    return out


# --------------------------------------------------------------------------- network

def build(pretrained: bool = True, width: int = 96, parts: int = 10):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchvision

    def cbr(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.GroupNorm(8, o), nn.ReLU(True))

    class PartNet(nn.Module):
        """image (N, 3, H, W) ImageNet normalised, H and W divisible by 32 -> logits (N, parts, H, W)."""

        def __init__(self):
            super().__init__()
            w = None
            if pretrained:
                try:
                    w = torchvision.models.ResNet34_Weights.IMAGENET1K_V1
                except Exception:
                    w = None
            try:
                r = torchvision.models.resnet34(weights=w)
            except Exception as e:
                print("ImageNet 가중치를 받지 못해 처음부터 학습합니다:", e)
                r = torchvision.models.resnet34(weights=None)
            self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)
            self.pool = r.maxpool
            self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4
            C = width
            self.lat = nn.ModuleList([nn.Conv2d(c, C, 1) for c in (64, 128, 256, 512)])
            self.smooth = nn.ModuleList([cbr(C, C) for _ in range(4)])
            self.fuse = cbr(4 * C, 128)
            self.up2 = cbr(128 + 64, 64)          # with the stem's features (1/2)
            self.img1 = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(True))
            self.up1 = cbr(64 + 16, 32)
            self.out = nn.Conv2d(32, parts, 1)

        def forward(self, image):
            s = self.stem(image)                 # 1/2, 64
            f1 = self.l1(self.pool(s))           # 1/4
            f2 = self.l2(f1)
            f3 = self.l3(f2)
            f4 = self.l4(f3)
            p = None
            outs = []
            for i, f in zip((3, 2, 1, 0), (f4, f3, f2, f1)):
                q = self.lat[i](f)
                if p is not None:
                    q = q + F.interpolate(p, size=q.shape[-2:], mode="bilinear", align_corners=False)
                p = q
                outs.append(F.interpolate(self.smooth[i](q), size=f1.shape[-2:], mode="bilinear", align_corners=False))
            z = self.fuse(torch.cat(outs, 1))
            z = F.interpolate(z, size=s.shape[-2:], mode="bilinear", align_corners=False)
            z = self.up2(torch.cat([z, s], 1))
            z = F.interpolate(z, size=image.shape[-2:], mode="bilinear", align_corners=False)
            z = self.up1(torch.cat([z, self.img1(image)], 1))
            return self.out(z)

    return PartNet()


def export(model, path: str, size: int = SIZE) -> dict:
    """ONNX: input 'image' (1, 3, size, size), output 'parts' (sigmoid). Checked against torch."""
    import torch
    import torch.nn as nn

    class Wrap(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, image):
            return torch.sigmoid(self.m(image))

    w = Wrap(model.float().eval().cpu()).eval()
    x = torch.randn(1, 3, size, size)
    kw = dict(input_names=["image"], output_names=["parts"], opset_version=17,
              dynamic_axes={"image": {0: "n"}, "parts": {0: "n"}})
    import inspect
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kw["dynamo"] = False
    torch.onnx.export(w, x, path, **kw)
    with torch.no_grad():
        ref = w(x).numpy()
    import onnxruntime as ort
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    o = s.run(None, {"image": x.numpy()})[0]
    d = float(np.abs(o - ref).max())
    return dict(ok=bool(o.shape == ref.shape and np.isfinite(o).all() and d < 2e-3), max_diff=d, shape=list(o.shape))


# --------------------------------------------------------------------------- training

def to_input(img_u8: np.ndarray) -> np.ndarray:
    """uint8 RGB (H, W, 3) -> float32 (3, H, W) ImageNet normalised."""
    x = (img_u8.astype(np.float32) * (1.0 / 255.0) - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def load(path: str) -> dict:
    with np.load(path) as z:
        m = z["parts"]
        if m.shape[-1] != SIZE:
            m = np.stack([cv2.resize(c, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR) for c in m])
        return dict(img=z["img"], parts=m)


def augment(s: dict, rng: random.Random) -> dict:
    img, m = s["img"], s["parts"]
    # geometry: a little zoom, turn and shift (the box moves with the landmarks); mirror (the phrases have no left / right)
    if rng.random() < 0.5:
        img = img[:, ::-1]
        m = m[:, :, ::-1]
    sc = 2 ** rng.uniform(-0.2, 0.2)
    ang = rng.uniform(-15, 15)
    tx, ty = rng.uniform(-0.06, 0.06) * SIZE, rng.uniform(-0.06, 0.06) * SIZE
    M = cv2.getRotationMatrix2D((SIZE / 2, SIZE / 2), ang, sc)
    M[:, 2] += (tx, ty)
    img = cv2.warpAffine(np.ascontiguousarray(img), M, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    m = np.stack([cv2.warpAffine(np.ascontiguousarray(c), M, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) for c in m])
    x = img.astype(np.float32) / 255.0
    # light: darker, brighter, coloured (stage light), lower contrast (log footage seen as it is)
    if rng.random() < 0.8:
        g = 2 ** rng.uniform(-1.2, 0.6)
        x = x * g
    if rng.random() < 0.5:
        col = np.array([2 ** rng.uniform(-0.5, 0.5) for _ in range(3)], np.float32)
        x = x * col
    if rng.random() < 0.3:
        x = 0.5 + (x - 0.5) * rng.uniform(0.5, 1.0)
    if rng.random() < 0.3:
        x = np.power(np.clip(x, 0, 1), rng.uniform(0.7, 1.4))
    # softness and noise (focus, compression, grain)
    if rng.random() < 0.3:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.5, 2.0))
    if rng.random() < 0.4:
        x = x + np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(0.005, 0.04), x.shape).astype(np.float32)
    img = np.clip(x * 255.0 + 0.5, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        ok, b = cv2.imencode(".jpg", img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, rng.randint(40, 90)])
        if ok:
            img = cv2.imdecode(b, cv2.IMREAD_COLOR)[:, :, ::-1]
    return dict(img=np.ascontiguousarray(img), parts=np.ascontiguousarray(m))


def iou_rows(pred: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Per part IoU at 0.5 (pred, ref: (10, H, W) in 0..1); NaN where neither has the part."""
    a, b = pred > 0.5, ref > 0.5
    i = (a & b).reshape(len(a), -1).sum(1).astype(np.float64)
    u = (a | b).reshape(len(a), -1).sum(1).astype(np.float64)
    out = np.full(len(a), np.nan)
    ok = u > 50
    out[ok] = i[ok] / u[ok]
    return out


def train(root: str, out_dir: str, val_projects=("sunrise",), steps: int = 12000, batch: int = 16, lr: float = 5e-4, log=print,
          workers: int = 6, seed: int = 1, resume: str = "") -> dict:
    import torch
    import torch.nn.functional as F
    from ..track.partlayer import PHRASES
    rng = random.Random(seed)
    items = index(root)
    tr = [it for it in items if it[1] not in val_projects]
    va = [it for it in items if it[1] in val_projects]
    # samples weighted so each cut counts alike (a long cut with many people would otherwise fill the batches)
    per_cut = {}
    for it in tr:
        per_cut[(it[1], it[2])] = per_cut.get((it[1], it[2]), 0) + 1
    wts = np.array([1.0 / np.sqrt(per_cut[(it[1], it[2])]) for it in tr], np.float64)
    log("samples", len(items), "train", len(tr), "cuts", len(per_cut), "val", len(va))
    os.makedirs(out_dir, exist_ok=True)

    def one(it, seed):
        s = augment(load(it[0]), random.Random(seed))
        return to_input(s["img"]), s["parts"]

    def batches():
        """Augmented batches made by threads (cv2 and numpy let go of the GIL): no worker processes, which on Windows would
        run the job's script again."""
        from concurrent.futures import ThreadPoolExecutor
        nr = np.random.default_rng(seed)
        pick = wts / wts.sum()
        with ThreadPoolExecutor(max(1, workers)) as ex:
            ahead = []
            for b in range(steps + 3):
                if b < steps:
                    idx = nr.choice(len(tr), size=batch, p=pick)
                    ahead.append([ex.submit(one, tr[i], int(nr.integers(1 << 30))) for i in idx])
                if len(ahead) > 3 or (b >= steps and ahead):
                    fs = ahead.pop(0)
                    rs = [f.result() for f in fs]
                    yield (torch.from_numpy(np.stack([r[0] for r in rs])),
                           torch.from_numpy(np.stack([r[1] for r in rs]).astype(np.float32) * (1.0 / 255.0)))
            while ahead:
                rs = [f.result() for f in ahead.pop(0)]
                yield (torch.from_numpy(np.stack([r[0] for r in rs])),
                       torch.from_numpy(np.stack([r[1] for r in rs]).astype(np.float32) * (1.0 / 255.0)))

    dl = batches()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build(True).to(dev)
    if resume and os.path.isfile(resume):
        model.load_state_dict(torch.load(resume, map_location=dev))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler(dev.type, enabled=dev.type == "cuda")
    pw = torch.from_numpy(PART_W).to(dev)[None, :, None, None]
    best, hist = -1.0, []
    t0 = time.time()
    model.train()
    for step, (x, y) in enumerate(dl):
        x, y = x.to(dev), y.to(dev)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            lo = model(x)
        lo = lo.float()
        bce = (F.binary_cross_entropy_with_logits(lo, y, reduction="none") * pw).mean()
        p = torch.sigmoid(lo)
        inter = (p * y).sum((2, 3))
        den = (p + y).sum((2, 3))
        has = (y.sum((2, 3)) > 20).float()
        dice = ((1 - (2 * inter + 1) / (den + 1)) * has * pw[:, :, 0, 0]).sum() / has.sum().clamp(min=1)
        loss = bce + 0.5 * dice
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % 200 == 0:
            log("step %d loss %.4f bce %.4f dice %.4f %.0fs" % (step, float(loss), float(bce), float(dice), time.time() - t0))
        if (step + 1) % 2000 == 0 or step + 1 == steps:
            e = evaluate(model, va, dev, n=400)
            e["step"] = step + 1
            hist.append(e)
            log("eval", json.dumps(e, ensure_ascii=False))
            sc = e["mean_iou"]
            torch.save(model.state_dict(), os.path.join(out_dir, "last.pt"))
            if sc > best:
                best = sc
                torch.save(model.state_dict(), os.path.join(out_dir, "best.pt"))
            model.train()
        if step + 1 >= steps:
            break
    json.dump(dict(hist=hist, best=best, n_train=len(tr), n_val=len(va), seconds=round(time.time() - t0)),
              open(os.path.join(out_dir, "train.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    return dict(best=best, hist=hist)


def evaluate(model, items: list, dev, n: int = 400, seed: int = 3) -> dict:
    """Per part IoU against the teacher on held-out samples (no augmentation)."""
    import torch
    from ..track.partlayer import PHRASES
    model.eval()
    its = list(items)
    random.Random(seed).shuffle(its)
    its = its[:n]
    rows = []
    with torch.no_grad():
        for i in range(0, len(its), 16):
            ss = [load(it[0]) for it in its[i:i + 16]]
            x = torch.from_numpy(np.stack([to_input(s["img"]) for s in ss])).to(dev)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                p = torch.sigmoid(model(x).float()).cpu().numpy()
            for s, q in zip(ss, p):
                rows.append(iou_rows(q, s["parts"].astype(np.float32) / 255.0))
    if not rows:
        return dict(mean_iou=0.0)
    R = np.array(rows)
    per = {PHRASES[k]: round(float(np.nanmean(R[:, k])), 4) for k in range(R.shape[1]) if np.isfinite(R[:, k]).any()}
    return dict(mean_iou=round(float(np.nanmean(list(per.values()))), 4), per=per, n=len(rows))


# --------------------------------------------------------------------------- the app's side

MODEL_FILE = "partnet_v1.onnx"


class PartStudent:
    """Same calls as track.partlayer.PartFinder (parts, parts_many, stats) with the student: uint8 (10, KEEP, KEEP) per box."""

    MODEL = "student"

    def __init__(self, path: str, providers=None):
        import onnxruntime as ort
        from ..track import models as MD
        self.path = str(path)
        try:
            self.s = MD.session(Path(path))
        except Exception:
            self.s = ort.InferenceSession(self.path, providers=providers or ["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.stats = dict(crops=0, encode_s=0.0, find_s=0.0)

    def parts_many(self, rgb: np.ndarray, boxes: list) -> list:
        from ..track.partlayer import KEEP
        if not boxes:
            return []
        t0 = time.time()
        x = np.stack([to_input(crop(rgb, b)) for b in boxes])
        out = []
        for i in range(0, len(x), 8):
            p = self.s.run(None, {"image": x[i:i + 8]})[0]
            for q in p:
                out.append(np.stack([cv2.resize(np.round(c * 255.0).astype(np.uint8), (KEEP, KEEP), interpolation=cv2.INTER_AREA) for c in q]))
        self.stats["crops"] += len(boxes)
        self.stats["find_s"] += time.time() - t0
        return out

    def parts(self, rgb: np.ndarray, box) -> np.ndarray:
        return self.parts_many(rgb, [box])[0]
