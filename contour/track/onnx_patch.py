"""Replace ai.onnx Attention (opset 23; onnxruntime 1.24 has no CUDA kernel for it, so it runs on the CPU) by
Mul/MatMul/Softmax/MatMul, which CUDA runs. Handles the forms the SAM 3.1 graphs use: 4-D q, k, v, optional attention
mask (boolean: True = may attend; float: added to the scores), not causal, no softcap, default scale 1/sqrt(head_dim)."""
import sys
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper


def patch(src, dst, load_external=False):
    m = onnx.load(src, load_external_data=load_external)
    try:
        inf = onnx.shape_inference.infer_shapes(m, strict_mode=False)
        vis = list(inf.graph.value_info) + list(inf.graph.input) + list(inf.graph.output)
    except Exception:
        vis = list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output)
    info = {}
    for v in vis:
        tt = v.type.tensor_type
        info[v.name] = (tt.elem_type, [d.dim_value for d in tt.shape.dim])
    for init in m.graph.initializer:
        info.setdefault(init.name, (init.data_type, list(init.dims)))
    out, k = [], 0
    for n in m.graph.node:
        if n.op_type != "Attention":
            out.append(n); continue
        at = {a.name: helper.get_attribute_value(a) for a in n.attribute}
        ins = [i for i in n.input]
        assert len(ins) in (3, 4) and not at.get("is_causal") and not at.get("softcap") \
            and not at.get("qk_matmul_output_mode") and "scale" not in at and "q_num_heads" not in at \
            and len([o for o in n.output if o]) == 1, (n.name, at, ins, list(n.output))
        q, kk, v = ins[:3]
        mask = ins[3] if len(ins) == 4 and ins[3] else None
        dt, shp = info.get(q, (0, []))
        dtk, shpk = info.get(kk, (0, []))
        hd = (shp[-1] if len(shp) == 4 and shp[-1] else 0) or (shpk[-1] if len(shpk) == 4 and shpk[-1] else 0)
        assert hd and dt in (TensorProto.FLOAT, TensorProto.FLOAT16), ("head dim / type unknown", n.name, dt, shp, shpk)
        npdt = np.float16 if dt == TensorProto.FLOAT16 else np.float32
        p = f"attn_dec{k}_"; k += 1
        m.graph.initializer.append(numpy_helper.from_array(np.array(1.0 / np.sqrt(hd), npdt), p + "scale"))
        nodes = [helper.make_node("Mul", [q, p + "scale"], [p + "qs"], name=p + "mul"),
                 helper.make_node("Transpose", [kk], [p + "kt"], perm=[0, 1, 3, 2], name=p + "tr"),
                 helper.make_node("MatMul", [p + "qs", p + "kt"], [p + "sc"], name=p + "qk")]
        sc = p + "sc"
        if mask is not None:
            mdt = info.get(mask, (0, []))[0]
            if mdt == TensorProto.BOOL:
                m.graph.initializer.append(numpy_helper.from_array(np.array(-1e4 if npdt == np.float16 else -1e9, npdt), p + "neg"))
                nodes.append(helper.make_node("Where", [mask, sc, p + "neg"], [p + "scm"], name=p + "where"))
            else:
                assert mdt in (TensorProto.FLOAT, TensorProto.FLOAT16), ("mask type", n.name, mdt)
                src_m = mask
                if mdt != dt:
                    nodes.append(helper.make_node("Cast", [mask], [p + "mc"], to=dt, name=p + "cast")); src_m = p + "mc"
                nodes.append(helper.make_node("Add", [sc, src_m], [p + "scm"], name=p + "add"))
            sc = p + "scm"
        nodes += [helper.make_node("Softmax", [sc], [p + "pr"], axis=-1, name=p + "sm"),
                  helper.make_node("MatMul", [p + "pr", v], [o for o in n.output if o], name=p + "pv")]
        out += nodes
    del m.graph.node[:]
    m.graph.node.extend(out)
    onnx.save(m, dst)
    return k


def upsample_patch(src, dst) -> int:
    """(12/05) Resize nodes that are a whole-number nearest upsample (mode nearest, asymmetric, floor, scales 1, 1, k, k, a 4-D input of known
    size) written as Reshape, Expand and Reshape: the same values (each pixel repeated k x k), and CUDA runs them; at opset 23 onnxruntime's
    CUDA provider has no Resize, and the SAM 3.1 finder's two upsamples ran on the CPU with their maps copied off the GPU and back on every
    run. Returns how many were written so."""
    m = onnx.load(src)
    try:
        inf = onnx.shape_inference.infer_shapes(m, strict_mode=False)
        vis = list(inf.graph.value_info) + list(inf.graph.input) + list(inf.graph.output)
    except Exception:
        vis = list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output)
    shp = {v.name: [d.dim_value if d.HasField("dim_value") else 0 for d in v.type.tensor_type.shape.dim] for v in vis}
    inits = {t.name: t for t in m.graph.initializer}
    out, k = [], 0
    for n in m.graph.node:
        if n.op_type != "Resize":
            out.append(n); continue
        at = {a.name: helper.get_attribute_value(a) for a in n.attribute}
        at = {a: (v.decode() if isinstance(v, bytes) else v) for a, v in at.items()}
        ins = list(n.input) + [""] * (4 - len(n.input))
        x = ins[0]
        s4 = shp.get(x, [])
        f = None
        if len(s4) == 4 and all(d > 0 for d in s4):
            if ins[2] in inits and not ins[3]:
                f = [float(v) for v in numpy_helper.to_array(inits[ins[2]]).ravel()]          # scales
            elif ins[3] in inits and not ins[2]:
                z = [int(v) for v in numpy_helper.to_array(inits[ins[3]]).ravel()]            # sizes: whole multiples of the input's
                if len(z) == 4 and all(z[i] % s4[i] == 0 for i in range(4)):
                    f = [float(z[i] // s4[i]) for i in range(4)]
        ok = (at.get("mode") == "nearest" and at.get("coordinate_transformation_mode") == "asymmetric" and at.get("nearest_mode") == "floor"
              and not at.get("antialias", 0) and at.get("keep_aspect_ratio_policy", "stretch") == "stretch" and not ins[1]
              and "axes" not in at and f is not None and len(f) == 4)
        if ok:
            ok = f[0] == 1.0 and f[1] == 1.0 and f[2] == f[3] and f[2] == int(f[2]) and int(f[2]) >= 2
        if not ok:
            out.append(n); continue
        r = int(f[2])
        N, C, H, W = s4
        p = f"ups{k}_"; k += 1
        m.graph.initializer.extend([numpy_helper.from_array(np.array([N, C, H, 1, W, 1], np.int64), p + "s1"),
                                    numpy_helper.from_array(np.array([N, C, H, r, W, r], np.int64), p + "ex"),
                                    numpy_helper.from_array(np.array([N, C, H * r, W * r], np.int64), p + "sh")])
        out += [helper.make_node("Reshape", [x, p + "s1"], [p + "u"], name=p + "r1"),
                helper.make_node("Expand", [p + "u", p + "ex"], [p + "e"], name=p + "expand"),
                helper.make_node("Reshape", [p + "e", p + "sh"], [n.output[0]], name=p + "reshape")]
    del m.graph.node[:]
    m.graph.node.extend(out)
    onnx.save(m, dst)
    return k


if __name__ == "__main__":
    print(patch(sys.argv[1], sys.argv[2], len(sys.argv) > 3), "attention nodes replaced")
