"""Tier B: try to export a Mamba teacher to ONNX for the ST Edge AI deployability analysis.

MambaVision calls mamba-ssm's CUDA `selective_scan_fn`, which ONNX cannot export.
We swap it for mamba-ssm's pure-PyTorch `selective_scan_ref` (same maths, Python loop
over tokens). The tracer then unrolls the loop, giving a very large but valid graph.
That graph, its size, and what ST Edge AI does with it ARE the Tier-B result.

VMamba (SS2D) dispatches its selective scan and cross-scan to CUDA/Triton kernels. We rebind every
SS2D block's forward_core to the repo's pure-PyTorch path (selective_scan_backend="torch",
scan_force_torch=True), and replace the cross-scan/merge helpers (which open a torch.cuda.device
context) with direct calls to their pure-PyTorch autograd Functions, so the export also runs on CPU.

python scripts/export_teacher_onnx.py --model mambavision_t --ckpt runs/mambavision_t/f0_s1/best.pt \
    --out deploy/teachers/mambavision_t_fp32.onnx
python scripts/export_teacher_onnx.py --model vmamba_t --ckpt runs/vmamba_t/f0_s1/best.pt \
    --out deploy/teachers/vmamba_t_fp32.onnx          # needs VMAMBA_REPO / VMAMBA_CFG set as for training
Then:  stedgeai analyze --model deploy/teachers/mambavision_t_fp32.onnx --target stm32n6 --st-neural-art
(see stm32/README.md).
"""
import argparse
import functools
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import build_model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="mambavision_t")
ap.add_argument("--ckpt", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--opset", type=int, default=17)
a = ap.parse_args()

if a.model.startswith("mambavision"):
    from mamba_ssm.ops.selective_scan_interface import selective_scan_ref
    import mambavision.models.mamba_vision as mv
    mv.selective_scan_fn = selective_scan_ref          # pure-PyTorch scan, exportable

m = build_model(a.model, 9, pretrained=False)
m.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
m.eval()
if a.model.startswith("vmamba"):
    ss2d = next((mod for mod in m.modules() if type(mod).__name__ == "SS2D"), None)
    if ss2d is None:
        sys.exit("no SS2D block found: check VMAMBA_REPO / VMAMBA_CFG")
    vm = sys.modules[type(ss2d).__module__]
    csm = vm.cross_scan_fn.__globals__              # csm_triton namespace: CrossScanF / CrossMergeF (pure PyTorch)

    def _cross_scan(x, in_channel_first=True, out_channel_first=True, one_by_one=False, scans=0, force_torch=False):
        return csm["CrossScanF"].apply(x, in_channel_first, out_channel_first, one_by_one, scans)

    def _cross_merge(y, in_channel_first=True, out_channel_first=True, one_by_one=False, scans=0, force_torch=False):
        return csm["CrossMergeF"].apply(y, in_channel_first, out_channel_first, one_by_one, scans)

    vm.cross_scan_fn, vm.cross_merge_fn = _cross_scan, _cross_merge
    n_swapped = 0
    for mod in m.modules():
        fc = getattr(mod, "forward_core", None)
        if isinstance(fc, functools.partial) and getattr(fc.func, "__name__", "") in ("forward_corev2", "forward_corem0"):
            mod.forward_core = functools.partial(fc.func, *fc.args, **{**fc.keywords, "selective_scan_backend": "torch",
                                                                      "scan_force_torch": True})
            n_swapped += 1
    print(f"VMamba: {n_swapped} SS2D blocks switched to the pure-PyTorch scan")
    if n_swapped == 0:
        sys.exit("no SS2D forward_core found: check VMAMBA_CFG (forward_type v05_noz expected) / repo version")
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
torch.onnx.export(m, torch.randn(1, 3, 224, 224), a.out, input_names=["input"], output_names=["logits"],
                  opset_version=a.opset, do_constant_folding=True, dynamo=False)

import onnx  # noqa: E402
g = onnx.load(a.out, load_external_data=False).graph
ops = Counter(n.op_type for n in g.node)
print(f"nodes: {len(g.node)}  | file: {Path(a.out).stat().st_size / 1e6:.1f} MB")
print("top operators:", ops.most_common(15))
