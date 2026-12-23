"""Embed real test patches in an INT8 QDQ model, so a board farm that feeds only random inputs classifies them.

ST Edge AI Model Bench does not accept validation inputs. Here the network input becomes a short float vector of
K random numbers in [0, 1]; the position of its maximum selects one of K stored patches:

    h = Relu(1 + G * (x - max(x)))            one-hot, except when the two largest values are closer than 1/G
    patch = h @ P                             P: the K patches, already quantized with the network's own input scale
    logits = network(patch)                   the released INT8 graph, unchanged from its first DequantizeLinear on

P holds exactly the INT8 values the released graph computes from the image, so nothing is re-quantized. The second
output is chosen with --second:
    relu, equal  `pred`, the predicted class as a one-hot vector (from ReduceMax and Relu, or from ArgMax and Equal).
                 With N random inputs the board-against-host rmse on it counts the patches classified differently:
                 N * 9 * rmse^2 / 2, unless two logits tie. (ArgMax and Gather does not compile in Core 4.1.0.)
    index        `pred`, the predicted class number.
    hit          1 when the arg-max equals the stored label. Its 1e5 gain does not survive on the board: do not use.
    none         logits only.

python scripts/make_boardfarm_accuracy_model.py --onnx models/onnx/student_nokd_int8.onnx \
    --data CRC-VAL-HE-7K --k 64 --part 0 --out deploy/farm/student_nokd_p0.onnx
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper as oh, numpy_helper as nh

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
GAIN = 1e5


def embed(model, patches, labels, second="relu"):
    """patches: float32 (K, 3, H, W), normalised as for the network. Returns the self-contained model."""
    g = model.graph
    k, shape = len(patches), list(patches.shape[1:])
    n = int(np.prod(shape))
    init = {i.name: i for i in g.initializer}
    inp = g.input[0].name
    users = [x for x in g.node if inp in x.input]
    if len(users) != 1 or users[0].op_type != "QuantizeLinear":
        raise ValueError("expected one QuantizeLinear on the network input")
    qnode = users[0]
    s, zp = (nh.to_array(init[x]) for x in qnode.input[1:3])
    if zp.dtype != np.int8:
        raise ValueError(f"expected an int8 input zero point, got {zp.dtype}")
    q = np.clip(np.rint(patches / s) + int(zp), -128, 127).astype(np.int8)       # what QuantizeLinear computes

    def const(name, a):
        g.initializer.append(nh.from_array(np.asarray(a), "farm_" + name))
        return "farm_" + name

    node = oh.make_node
    sh, zh = const("h_s", np.float32(1 / 255)), const("h_z", np.int8(-128))
    # bias = -zero_point * scale, exact in int32 because its scale is s / 255
    bias = np.full(n, -int(zp) * 255, np.int32)
    pre = [
        node("ReduceMax", ["select"], ["farm_max"], axes=[1], keepdims=1),
        node("Sub", ["select", "farm_max"], ["farm_d"]),
        node("Mul", ["farm_d", const("gain", np.float32(GAIN))], ["farm_g"]),
        node("Add", ["farm_g", const("one", np.float32(1))], ["farm_a"]),
        node("Relu", ["farm_a"], ["farm_h"]),
        node("QuantizeLinear", ["farm_h", sh, zh], ["farm_hq"]),
        node("DequantizeLinear", ["farm_hq", sh, zh], ["farm_hd"]),
        node("DequantizeLinear", [const("P", q.reshape(k, n).T.copy()), const("P_s", s), const("P_z", np.int8(0))],
             ["farm_Pd"]),
        node("DequantizeLinear", [const("b", bias), const("b_s", np.float32(s / 255)), const("b_z", np.int32(0))],
             ["farm_bd"]),
        node("Gemm", ["farm_hd", "farm_Pd", "farm_bd"], ["farm_flat"], transB=1),
        node("QuantizeLinear", ["farm_flat", qnode.input[1], qnode.input[2]], ["farm_flatq"]),
        node("DequantizeLinear", ["farm_flatq", qnode.input[1], qnode.input[2]], ["farm_flatd"]),
        node("Reshape", ["farm_flatd", const("shape", np.array([1] + shape, np.int64))], ["farm_patch"]),
    ]
    qnode.input[0] = "farm_patch"
    post = []
    out = g.output[0].name
    if second != "none" and second != "hit":
        cls = node("ArgMax", [out], ["farm_cls"], axis=1, keepdims=1)
        width = 9
        if second == "relu":        # one INT8 step of the logits is enough to drop a class to 0
            last = next(x for x in g.node if out in x.output)
            step = float(nh.to_array(init[last.input[1]]))
            post = [
                node("ReduceMax", [out], ["farm_lm"], axes=[1], keepdims=1),
                node("Sub", [out, "farm_lm"], ["farm_ld"]),
                node("Mul", ["farm_ld", const("pg", np.float32(1.05 / step))], ["farm_lg"]),
                node("Add", ["farm_lg", "farm_one"], ["farm_la"]),
                node("Relu", ["farm_la"], ["pred"]),
            ]
        elif second == "equal":
            post = [
                cls, node("Cast", ["farm_cls"], ["farm_clsi"], to=TensorProto.INT32),
                node("Equal", ["farm_clsi", const("ids", np.arange(9, dtype=np.int32)[None])], ["farm_eq"]),
                node("Cast", ["farm_eq"], ["pred"], to=TensorProto.FLOAT),
            ]
        else:
            width, post = 1, [cls, node("Cast", ["farm_cls"], ["pred"], to=TensorProto.FLOAT)]
        g.output.append(oh.make_tensor_value_info("pred", TensorProto.FLOAT, [1, width]))
    elif second == "hit":
        lab = np.eye(9, dtype=np.float32)[labels]
        post = [
            node("ReduceMax", [out], ["farm_lm"], axes=[1], keepdims=1),
            node("Sub", [out, "farm_lm"], ["farm_ld"]),
            node("Mul", ["farm_ld", "farm_gain"], ["farm_lg"]),
            node("Add", ["farm_lg", "farm_one"], ["farm_la"]),
            node("Relu", ["farm_la"], ["farm_pred"]),
            node("MatMul", ["farm_h", const("L", lab)], ["farm_label"]),
            node("Mul", ["farm_pred", "farm_label"], ["farm_m"]),
            node("ReduceSum", ["farm_m", const("ax", np.array([1], np.int64))], ["hit"], keepdims=1),
        ]
        g.output.append(oh.make_tensor_value_info("hit", TensorProto.FLOAT, [1, 1]))
    nodes = pre + list(g.node) + post
    del g.node[:]
    g.node.extend(nodes)
    del g.input[:]
    g.input.append(oh.make_tensor_value_info("select", TensorProto.FLOAT, [1, k]))
    onnx.checker.check_model(model)
    return model


def session(model):
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(model if isinstance(model, str) else model.SerializeToString(), o,
                                providers=["CPUExecutionProvider"])


def verify(src, model, patches, labels, seed=0):
    """Every stored patch must give the logits of the released graph, and the second output must match. Returns host hits."""
    a, b = session(src), session(model)
    names = [o.name for o in b.get_outputs()]
    rng, hits = np.random.default_rng(seed), 0
    for i in range(len(patches)):
        x = rng.random((1, len(patches)), np.float32) * 0.99
        x[0, i] = 1.0
        ref = a.run(None, {"input": patches[i:i + 1]})[0]
        got = b.run(None, {"select": x})
        ok = int(ref.argmax() == labels[i])
        hits += ok
        want = {9: np.eye(9)[ref.argmax()], 1: ok if "hit" in names else ref.argmax()}
        tie = (ref == ref.max()).sum() > 1
        same = len(got) < 2 or tie or np.allclose(got[1].ravel(), want[got[1].size], atol=0.01)
        if not np.array_equal(ref, got[0]) or not same:
            raise AssertionError(f"patch {i}: embedded model differs from {src}: {np.abs(ref - got[0]).max()}")
    return hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=64, help="patches per model (about 0.15 MB of flash each)")
    ap.add_argument("--part", type=int, default=0, help="which block of k patches of the shuffled test set")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--second", choices=["relu", "equal", "index", "hit", "none"], default="relu")
    a = ap.parse_args()
    from common import PatchDataset, eval_tf, list_folder
    df = list_folder(a.data).sample(frac=1, random_state=a.seed).iloc[a.part * a.k:(a.part + 1) * a.k]
    ds = PatchDataset(df, eval_tf())
    x = np.stack([ds[i][0].numpy() for i in range(len(ds))])
    y = df.label.to_numpy()
    m = embed(onnx.load(a.onnx), x, y, a.second)
    hits = verify(a.onnx, m, x, y)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, a.out)
    df.assign(slot=range(len(df)))[["slot", "path", "label"]].to_csv(Path(a.out).with_suffix(".csv"), index=False)
    print(f"{a.out}: {len(df)} patches, host {hits}/{len(df)} correct, {Path(a.out).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
