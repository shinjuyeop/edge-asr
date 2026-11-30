"""B0 배포 INT8 Encoder에서 각 후보 경계의 정확한 CPU B0 대조 ONNX를 추출한다."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h

enc_path = next(
    Path("models/asr-comparison-20261127-01/zipformer-174m-320ms").glob("encoder*.onnx")
)
m = onnx.load(enc_path)
g = m.graph
out_dir = Path("models/zipformer-b6a-20261130-01/b0-subgraphs")
out_dir.mkdir(parents=True, exist_ok=True)

# Load shapes from calib/eval-tensors.npz
ev = np.load("models/zipformer-b6a-20261130-01/calib/eval-tensors.npz")


def dtype_of(name):
    return T.BOOL if name == "/Slice_2_output_0" else T.FLOAT


def shape_of(name):
    mapping = {
        "/Slice_2_output_0": [1, 128],
        "/Slice_3_output_0": [16, 1, 192],
        "/bypass/Add_output_0": [16, 1, 192],
        "/bypass_1/Add_output_0": [16, 1, 192],
        "/downsample/ReduceSum_output_0": [8, 1, 256],
        "/bypass_3/Add_output_0": [8, 1, 256],
        "/downsample_1/ReduceSum_output_0": [4, 1, 512],
        "/bypass_4/Add_output_0": [4, 1, 512],
        "/downsample_2/ReduceSum_output_0": [2, 1, 768],
        "/bypass_8/Add_output_0": [2, 1, 768],
        "x": [1, 45, 80],
        "embed_states": [1, 128, 3, 19],
        "new_embed_states": [1, 128, 3, 19],
    }
    if name in mapping:
        return mapping[name]
    for vi in list(g.input) + list(g.output):
        if vi.name == name:
            return list(ev[name.replace("new_", "")].shape[1:])
    raise KeyError(name)


def layer_caches(lidxs):
    ins = [
        f"cached_{k}_{l}"
        for l in lidxs
        for k in ["key", "nonlin_attn", "val1", "val2", "conv1", "conv2"]
    ]
    outs = [
        f"new_cached_{k}_{l}"
        for l in lidxs
        for k in ["key", "nonlin_attn", "val1", "val2", "conv1", "conv2"]
    ]
    return ins, outs


specs = {
    "s1_l0": (
        ["/Slice_2_output_0", "/Slice_3_output_0", "x"] + layer_caches([0])[0],
        ["/bypass/Add_output_0"] + layer_caches([0])[1],
    ),
    "s1_full": (
        ["/Slice_2_output_0", "/Slice_3_output_0", "x"] + layer_caches([0, 1])[0],
        ["/bypass_1/Add_output_0"] + layer_caches([0, 1])[1],
    ),
    "s2_full": (
        ["/Slice_2_output_0", "/downsample/ReduceSum_output_0", "x"] + layer_caches([2, 3])[0],
        ["/bypass_3/Add_output_0"] + layer_caches([2, 3])[1],
    ),
    "s3_l0": (
        ["/Slice_2_output_0", "/downsample_1/ReduceSum_output_0", "x"] + layer_caches([4])[0],
        ["/bypass_4/Add_output_0"] + layer_caches([4])[1],
    ),
    "s4_l0": (
        ["/Slice_2_output_0", "/downsample_2/ReduceSum_output_0", "x"] + layer_caches([8])[0],
        ["/bypass_8/Add_output_0"] + layer_caches([8])[1],
    ),
    "h4_a3n_s1": (
        ["/Slice_2_output_0", "x", "embed_states"] + layer_caches([0, 1])[0],
        ["/bypass_1/Add_output_0", "new_embed_states"] + layer_caches([0, 1])[1],
    ),
}

for name, (ins, outs) in specs.items():
    stops = set(ins)
    req = set(outs)
    nodes = []
    for node in reversed(g.node):
        if req.intersection(node.output) - stops:
            nodes.append(node)
            req.update(node.input)
    used_ins = [i for i in ins if i in req]
    inits = [w for w in g.initializer if w.name in req]
    sub_g = h.make_graph(
        list(reversed(nodes)),
        f"{name}_b0",
        [h.make_tensor_value_info(i, dtype_of(i), shape_of(i)) for i in used_ins],
        [h.make_tensor_value_info(o, dtype_of(o), shape_of(o)) for o in outs],
        inits,
    )
    sub_m = h.make_model(sub_g, ir_version=m.ir_version, opset_imports=m.opset_import)
    onnx.checker.check_model(sub_m, full_check=True)
    onnx.save(sub_m, out_dir / f"{name}-b0.onnx")
    print(f"Extracted {name}-b0.onnx: nodes={len(nodes)} ins={len(used_ins)} outs={len(outs)}")
