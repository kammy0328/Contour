# DIAP third-party notices

DIAP runs these programs and models. The models are downloaded on first use (설정 > 모델 관리), except the ones marked
"shipped", which come with the app. Each is under its own licence; the full texts of the ones that ask for it are in
`contour/track/data/` and in this file.

## Programs

| Component | Used for | Licence |
|---|---|---|
| FFmpeg (gyan.dev "essentials" build, shipped in `ffmpeg\bin`) | reading and writing video | GPL-3.0 (the build includes x264 / x265). Run as a separate program. Source: https://ffmpeg.org and https://github.com/GyanD/codexffmpeg; the build's own licence text: `ffmpeg\LICENSE.txt` |
| Python, NumPy, SciPy, OpenCV, OpenColorIO, ONNX Runtime, ONNX | the app itself | PSF, BSD-3-Clause, Apache-2.0, MIT (each package's own files) |
| PySide6 (Qt) | the window | LGPL-3.0 |
| PyTorch, torchvision (installed with the learning features) | GPU retouch steps, learning | BSD-3-Clause |
| NVIDIA TensorRT for RTX execution provider for ONNX Runtime (`onnxruntime-ep-nv-tensorrt-rtx-cu12`, put in by the installer only on a computer with an RTX 30 series or later GPU; not shipped with DIAP) | running SAM 3.1's image encoder faster on those GPUs | the plugin: Apache-2.0; the TensorRT for RTX runtime inside it: NVIDIA Software License Agreement for TensorRT-RTX (its text is in the package's folder; redistribution only as that licence allows, so DIAP downloads it from PyPI on the user's computer instead of carrying a copy) |

## Models used by default

| Model | Used for | Licence |
|---|---|---|
| RTMPose / RTMW / YOLOX (OpenMMLab) | people, poses, faces, hands | Apache-2.0 |
| YuNet, SFace (OpenCV Zoo) | faces, telling members apart | Apache-2.0 / MIT |
| OSNet-IBN re-identification (shipped, `assets/onnx`) | telling people apart | MIT (torchreid) |
| MediaPipe Selfie Multiclass (shipped, `contour/track/data`) | face parsing (skin, hair) | Apache-2.0 (`MEDIAPIPE_LICENSE.txt`) |
| SAM 3.1 (Meta; ONNX export by smile-forge; the GPU graph and text encodings shipped in `contour/track/data`) | people's masks, clothes, body skin | SAM License (`SAM_LICENSE.txt`): commercial use allowed; the licence goes with any copy; no use for ITAR / trade-controlled ends |
| SAM 2.1 (Meta; ONNX exports by onnx-community, square-zero-labs) | fallback masks, video tracking | Apache-2.0 |
| Robust Video Matting (PeterL1n) | soft hair edges of the person matte | GPL-3.0 (its terms apply when DIAP is handed to others; DIAP is used in house) |
| DIAP spot detector (shipped, `spotnet_v1.onnx`) | blemish finding | DIAP's own |
| DIAP part model (shipped, `partnet_v1.onnx`, learn/partnet.py) | the part layer (skin, face, hair, clothing, hand, lips, nose, ear, eye, eyebrow) where SAM 3.1 is not downloaded or the fast model is chosen | DIAP's own; taught by SAM 3.1's answers on DIAP's own projects (SAM License: what SAM 3.1's output teaches may be used commercially); ResNet-34 start from torchvision's ImageNet weights (BSD-3-Clause) |

## Not used unless switched on by hand (non-commercial)

These are off in the app and need `DIAP_NONCOMMERCIAL=1` to be used at all. Their licences allow research and education only.

| Model | Licence |
|---|---|
| SegFormer face parsing (jonathandinu/face-parsing, CelebAMask-HQ) | non-commercial (CelebAMask-HQ) |
| SegFormer-B2 clothes (mattmdjaga/segformer_b2_clothes, ATR) | NVIDIA Source Code License (non-commercial) |
