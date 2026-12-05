"""(12/05) the finder's nearest upsamples written as Reshape/Expand/Reshape: the same values."""
import numpy as np
import pytest
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
from onnx import helper, numpy_helper, TensorProto
from contour.track.onnx_patch import upsample_patch


def test_upsample_patch_same(tmp_path):
    for k, shape in ((2, (1, 4, 6, 9)), (4, (1, 2, 3, 5))):
        g = helper.make_graph([helper.make_node("Relu", ["x"], ["r"]),
                               helper.make_node("Resize", ["r", "", "sc"], ["y"], mode="nearest", coordinate_transformation_mode="asymmetric",
                                                nearest_mode="floor")],
                              "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, list(shape))],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [shape[0], shape[1], shape[2] * k, shape[3] * k])],
                              [numpy_helper.from_array(np.array([1, 1, k, k], np.float32), "sc")])
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 23)])
        m.ir_version = 10
        a_, b_ = str(tmp_path / "a.onnx"), str(tmp_path / "b.onnx")
        onnx.save(m, a_)
        assert upsample_patch(a_, b_) == 1
        assert "Resize" not in {n.op_type for n in onnx.load(b_).graph.node}
        x = np.random.RandomState(k).normal(0, 1, shape).astype(np.float32)
        ya = ort.InferenceSession(a_).run(None, {"x": x})[0]
        yb = ort.InferenceSession(b_).run(None, {"x": x})[0]
        assert np.array_equal(ya, yb)


def test_upsample_patch_sizes(tmp_path):
    # the finder's form: sizes given (the 4th input), no scales
    g = helper.make_graph([helper.make_node("Relu", ["x"], ["r"]),
                           helper.make_node("Resize", ["r", "", "", "sz"], ["y"], mode="nearest", coordinate_transformation_mode="asymmetric",
                                            nearest_mode="floor")],
                          "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 6, 6])],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 12, 12])],
                          [numpy_helper.from_array(np.array([1, 3, 12, 12], np.int64), "sz")])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 23)])
    m.ir_version = 10
    a_, b_ = str(tmp_path / "a.onnx"), str(tmp_path / "b.onnx")
    onnx.save(m, a_)
    assert upsample_patch(a_, b_) == 1
    x = np.random.RandomState(5).normal(0, 1, (1, 3, 6, 6)).astype(np.float32)
    assert np.array_equal(ort.InferenceSession(a_).run(None, {"x": x})[0], ort.InferenceSession(b_).run(None, {"x": x})[0])


def test_other_resize_kept(tmp_path):
    g = helper.make_graph([helper.make_node("Resize", ["x", "", "sc"], ["y"], mode="linear")], "g",
                          [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 4, 4])],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 8, 8])],
                          [numpy_helper.from_array(np.array([1, 1, 2, 2], np.float32), "sc")])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 23)])
    m.ir_version = 10
    onnx.save(m, str(tmp_path / "a.onnx"))
    assert upsample_patch(str(tmp_path / "a.onnx"), str(tmp_path / "b.onnx")) == 0
