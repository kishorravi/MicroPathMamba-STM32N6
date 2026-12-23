"""Static INT8 post-training quantization (QDQ, per-channel) for ST Edge AI / STM32N6.

python scripts/quantize_onnx.py --fp32 deploy/student_fp32.onnx --out deploy/student_int8.onnx \
    --folds folds.csv --fold 0 --n-calib 512 [--keep-decay-float]

--keep-decay-float leaves the SSM decay sub-graph (Sub/Abs/Exp on the 49x49 matrix) in float.
Run both variants and report the accuracy/latency trade-off in the paper (ablation).
The quantized model's accuracy is then measured with:
python evaluate.py --onnx deploy/student_int8.onnx --data CRC-VAL-HE-7K --out results/student_int8
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import PatchDataset, environment_info, eval_tf, load_folds, save_json  # noqa: E402


class Reader(CalibrationDataReader):
    def __init__(self, df, img, n):
        ds = PatchDataset(df.sample(n=min(n, len(df)), random_state=0), eval_tf(img))
        self.items = iter([{"input": ds[i][0].unsqueeze(0).numpy()} for i in range(len(ds))])

    def get_next(self):
        return next(self.items, None)


ap = argparse.ArgumentParser()
ap.add_argument("--fp32", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--folds", default="folds.csv")
ap.add_argument("--data", help="NCT-CRC-HE-100K root, if the paths in --folds are from another machine")
ap.add_argument("--fold", type=int, default=0, help="calibrate on the TRAINING part of this fold")
ap.add_argument("--n-calib", type=int, default=512)
ap.add_argument("--img", type=int, default=224)
ap.add_argument("--keep-decay-float", action="store_true")
ap.add_argument("--calib", choices=["minmax", "percentile", "entropy"], default="minmax",
                help="activation calibration; MinMax is the paper's default for every model")
ap.add_argument("--npu-decay", action="store_true",
                help="also put QDQ around the decay ops (Sub/Abs/Neg/Exp/Clip), which onnxruntime leaves in float by "
                     "default, so ST Edge AI can map them to the NPU. Use with export_onnx.py --decay-mode linear.")
a = ap.parse_args()

pre = a.fp32.replace(".onnx", "_pre.onnx")
quant_pre_process(a.fp32, pre)
exclude = []
if a.keep_decay_float:
    g = onnx.load(pre).graph
    exclude = [n.name for n in g.node if "mixer" in n.name and n.op_type in {"Sub", "Abs", "Exp", "Neg"}]
    print(f"keeping {len(exclude)} decay nodes in float")

op_types, extra = None, {}
if a.npu_decay:
    from onnxruntime.quantization.registry import QDQRegistry
    op_types = sorted(set(QDQRegistry) | {"Sub", "Abs", "Neg", "Exp", "Clip", "Min"})
    g = onnx.load(pre).graph
    # Abs maps to the NPU only with a zero offset: quantise its input symmetrically
    ov = {n.input[0]: [{"symmetric": True}] for n in g.node if "mixer" in n.name and n.op_type == "Abs"}
    # decay-mode "linear": the exponent D = clip(delta @ W, 0, x_max) only matters on [0, x_max]
    # (exp(-x_max) already rounds to 0 in INT8). Calibrated MinMax would span the unclipped range
    # (~0-200, step ~0.8) because onnxruntime does not fold Clip into MatMul; pin it to [0, x_max].
    consts = {i.name: onnx.numpy_helper.to_array(i) for i in g.initializer}
    consts.update({n.output[0]: onnx.numpy_helper.to_array(n.attribute[0].t) for n in g.node
                   if n.op_type == "Constant" and n.attribute and n.attribute[0].name == "value"})
    for n in g.node:
        if "mixer" in n.name and n.op_type == "Clip" and len(n.input) > 2 and n.input[2] in consts:
            hi = float(consts[n.input[2]])
            for t in (n.input[0], n.output[0]):
                ov[t] = [{"rmin": np.float32(0.0), "rmax": np.float32(hi)}]
            print(f"pinning decay exponent range of {n.name} to [0, {hi:.2f}]")
    extra["TensorQuantOverrides"] = ov

folds = load_folds(a.folds, a.data)
quantize_static(pre, a.out, Reader(folds[folds.fold != a.fold], a.img, a.n_calib),
                quant_format=QuantFormat.QDQ, per_channel=True,
                activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                calibrate_method={"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile,
                                  "entropy": CalibrationMethod.Entropy}[a.calib], nodes_to_exclude=exclude,
                op_types_to_quantize=op_types, extra_options=extra)
print("wrote", a.out, f"({Path(a.out).stat().st_size / 1e6:.2f} MB)")
save_json({**environment_info(), "args": vars(a)}, Path(a.out).with_suffix(".env.json"))   # code and library versions
