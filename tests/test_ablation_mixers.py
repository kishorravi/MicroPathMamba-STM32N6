"""
Checks for the SSD-mixer ablation variants (models/registry.py ABLATIONS). Needs torch (+ onnx for E2).

  E1  direction="causal" equals a sequential forward selective scan
      h_i = exp(dt_i A) h_{i-1} + dt_i B_i x_i,   y_i = C_i . h_i + D x_i
  E2  every variant builds, runs, and exports to ONNX without Loop / Scan / CumSum / If / NonZero

Run: python tests/test_ablation_mixers.py
"""
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import build_model  # noqa: E402
from models.micropathmamba import SSDMixer  # noqa: E402
from models.registry import ABLATIONS  # noqa: E402

torch.manual_seed(0)

# ---------------------------------------------------------------- E1: causal mask == forward scan
m = SSDMixer(32, tokens=49, d_state=8, heads=4, direction="causal").double().eval()
with torch.no_grad():
    for p in m.parameters():
        p.add_(0.1 * torch.randn_like(p))
    x = torch.randn(2, 32, 7, 7, dtype=torch.float64)
    u = m.in_proj(x)
    xs, zs = F.silu(m.dw_ssm(u[:, : m.half])), F.silu(m.dw_sym(u[:, m.half:]))
    p = m.bcdt(xs).flatten(2)
    Bm, Cm = p[:, : m.d_state], p[:, m.d_state: 2 * m.d_state]              # (b, N, L)
    dt = m.dt_max * torch.sigmoid(p[:, 2 * m.d_state:])                      # (b, H, L)
    A = -torch.exp(m.A_log)                                                  # (H,)
    xv = xs.flatten(2).view(2, m.heads, m.head_dim, 49)                      # (b, H, P, L)
    h = torch.zeros(2, m.heads, m.head_dim, m.d_state, dtype=torch.float64)
    ys = []
    for t in range(49):
        a = torch.exp(dt[:, :, t] * A)[..., None, None]
        h = a * h + (dt[:, :, t, None, None] * xv[..., t, None]) * Bm[:, None, None, :, t]
        ys.append((h * Cm[:, None, None, :, t]).sum(-1) + m.D.view(1, -1, 1) * xv[..., t])
    y = torch.stack(ys, -1).reshape(2, m.half, 7, 7)
    ref = m.out_bn(m.out_proj(torch.cat([y, zs], 1)))
    got = m(x)
err = ((got - ref).abs().max() / ref.abs().max()).item()
assert err < 1e-10, err
print(f"E1  causal SSD mask equals a sequential forward scan (rel. error {err:.1e})")

# ---------------------------------------------------------------- E2: build / forward / ONNX ops
try:
    import onnx
except ImportError:
    onnx = None
bad_ops = {"Loop", "Scan", "CumSum", "If", "NonZero"}
x = torch.randn(1, 3, 224, 224)
for name in ["micropathmamba", *ABLATIONS]:
    net = build_model(name, 9, pretrained=False).eval()
    with torch.no_grad():
        out = net(x)
    assert out.shape == (1, 9) and torch.isfinite(out).all(), name
    n = sum(p.numel() for p in net.parameters()) / 1e6
    msg = f"{name:26s} {n:.3f} M params"
    if onnx is not None:
        with tempfile.TemporaryDirectory() as d:
            f = f"{d}/m.onnx"
            torch.onnx.export(net, x, f, opset_version=17, do_constant_folding=True, dynamo=False)
            ops = {nd.op_type for nd in onnx.load(f).graph.node}
        assert not (ops & bad_ops), (name, ops & bad_ops)
        msg += f" | ONNX ok, ops: {' '.join(sorted(ops - {'Conv', 'Relu', 'Clip', 'Add', 'Constant'}))}"
    print("E2 ", msg)
print("all ablation checks passed")
