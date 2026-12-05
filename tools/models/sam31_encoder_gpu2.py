"""Build contour/track/data/sam31_encoder_gpu2.onnx from sam31_encoder_gpu.onnx (12/05).

The SAM 3.1 encoder's six ConvTranspose layers (2x2, stride 2, in the neck) are declared at opset 23, for which onnxruntime's CUDA provider has no
ConvTranspose kernel: they ran on the CPU in fp32 (cast from fp16 and back, with the feature maps copied off the GPU and back), about 0.25 s of
the encoder's 0.47 s. A 2x2 stride-2 transposed convolution has no overlap: each input pixel's channels times the weights give its 2x2 block of
output pixels. Written so: Transpose to pixels x channels, MatMul by the weights seen as [Cin, Cout*4] (the same bytes of the same weights
file: no new data), Reshape to the 2x2 blocks, Transpose them into place, Reshape, Add the bias. All of it runs on the GPU (0.18 s an encode).
fp16 products on the GPU instead of fp32 on the CPU: the encoder's outputs differ by fp16 rounding (largest 0.008); the part layer's masks
by at most 1/255 on 0.1 % of values (j3030i).

    python tools/models/sam31_encoder_gpu2.py
"""
import os
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "contour", "track", "data")


def build(src: str, dst: str) -> int:
    m = onnx.load(src, load_external_data=False)
    g = m.graph
    inits = {t.name: t for t in g.initializer}
    vi = {v.name: v for v in list(g.value_info) + list(g.input) + list(g.output)}

    def shape_of(n):
        return [d.dim_value for d in vi[n].type.tensor_type.shape.dim]

    def same_bytes(t, name, dims):
        """An initializer with the same data as t (its external bytes, or its own) seen with other dims."""
        n = TensorProto()
        n.name = name
        n.data_type = t.data_type
        n.dims.extend(dims)
        if t.data_location == TensorProto.EXTERNAL:
            n.data_location = TensorProto.EXTERNAL
            for e in t.external_data:
                n.external_data.add(key=e.key, value=e.value)
            return n
        return numpy_helper.from_array(np.ascontiguousarray(numpy_helper.to_array(t).reshape(dims)), name)

    nodes, added, k = [], [], 0
    for nd in g.node:
        if nd.op_type != "ConvTranspose":
            nodes.append(nd)
            continue
        at = {a.name: helper.get_attribute_value(a) for a in nd.attribute}
        assert list(at.get("kernel_shape", [])) == [2, 2] and list(at.get("strides", [])) == [2, 2], nd.name
        assert list(at.get("pads", [0, 0, 0, 0])) == [0, 0, 0, 0] and int(at.get("group", 1)) == 1, nd.name
        assert list(at.get("dilations", [1, 1])) == [1, 1] and list(at.get("output_padding", [0, 0])) == [0, 0], nd.name
        x, wn, bn = nd.input[0], nd.input[1], nd.input[2]
        y = nd.output[0]
        w, b = inits[wn], inits[bn]
        cin, cout = int(w.dims[0]), int(w.dims[1])
        _, c_, H, W = shape_of(x)
        assert c_ == cin, nd.name
        p = nd.name + "_mm"
        added += [same_bytes(w, p + "_w", [cin, cout * 4]), same_bytes(b, p + "_b", [cout, 1, 1]),
                  numpy_helper.from_array(np.array([1, H, W, cout, 2, 2], np.int64), p + "_s1"),
                  numpy_helper.from_array(np.array([1, cout, 2 * H, 2 * W], np.int64), p + "_s2")]
        nodes += [helper.make_node("Transpose", [x], [p + "_xt"], perm=[0, 2, 3, 1], name=p + "_t0"),
                  helper.make_node("MatMul", [p + "_xt", p + "_w"], [p + "_y"], name=p + "_mul"),
                  helper.make_node("Reshape", [p + "_y", p + "_s1"], [p + "_r1"], name=p + "_r1"),
                  helper.make_node("Transpose", [p + "_r1"], [p + "_t1"], perm=[0, 3, 1, 4, 2, 5], name=p + "_t1"),
                  helper.make_node("Reshape", [p + "_t1", p + "_s2"], [p + "_r2"], name=p + "_r2"),
                  helper.make_node("Add", [p + "_r2", p + "_b"], [y], name=p + "_add")]
        k += 1
    del g.node[:]
    g.node.extend(nodes)
    g.initializer.extend(added)
    used = {i for nd in g.node for i in nd.input}
    keep = [t for t in g.initializer if t.name in used]
    del g.initializer[:]
    g.initializer.extend(keep)
    onnx.save(m, dst)
    return k


if __name__ == "__main__":
    n = build(os.path.join(DATA, "sam31_encoder_gpu.onnx"), os.path.join(DATA, "sam31_encoder_gpu2.onnx"))
    print("ConvTranspose rewritten:", n)
