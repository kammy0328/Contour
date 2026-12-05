"""(12/05) SAM 3.1's encoder graph with its ConvTranspose written as MatMul: built from the shipped graph, chosen only on CUDA beside our own graph."""
import os, shutil
from pathlib import Path
import numpy as np
from contour.track import infer as I, models as M

DATA = Path(I.__file__).parent / "data"


def test_graph_has_no_convtranspose():
    onnx = __import__("pytest").importorskip("onnx")
    m = onnx.load(str(DATA / "sam31_encoder_gpu2.onnx"), load_external_data=False)
    ops = {n.op_type for n in m.graph.node}
    assert "ConvTranspose" not in ops and "MatMul" in ops
    base = onnx.load(str(DATA / "sam31_encoder_gpu.onnx"), load_external_data=False)
    assert sum(n.op_type == "ConvTranspose" for n in base.graph.node) == 6
    assert len(m.graph.node) == len(base.graph.node) + 6 * 5


def test_choice(tmp_path, monkeypatch):
    d = tmp_path / "seg_sam31"
    d.mkdir()
    shutil.copyfile(DATA / "sam31_encoder_gpu.onnx", d / "image-encoder-gpu.onnx")
    (d / "image-encoder.onnx.data").write_bytes(b"0" * 2048)
    enc = d / "image-encoder-gpu.onnx"
    monkeypatch.setattr(M, "providers", lambda: [("CUDAExecutionProvider", {}), "CPUExecutionProvider"])
    got = I._encoder_fast(d, enc)
    assert got.name == "image-encoder-gpu2.onnx" and got.stat().st_size == (DATA / "sam31_encoder_gpu2.onnx").stat().st_size
    monkeypatch.setenv("DIAP_SAM_ENC_FAST", "0")
    assert I._encoder_fast(d, enc) == enc
    monkeypatch.delenv("DIAP_SAM_ENC_FAST")
    monkeypatch.setattr(M, "providers", lambda: ["CPUExecutionProvider"])
    assert I._encoder_fast(d, enc) == enc
    monkeypatch.setattr(M, "providers", lambda: [("CUDAExecutionProvider", {})])
    (d / "image-encoder-gpu.onnx").write_bytes(b"x" * 4096)          # another graph there: not ours
    assert I._encoder_fast(d, enc) == enc
