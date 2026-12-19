"""Model factory: student, Mamba teachers and size-matched baselines.

Teachers / baselines and where they come from
  mambavision_t / _t2 / _s / _b : `pip install mambavision`  (NVIDIA, CVPR 2025)
  vmamba_t                       : official repo github.com/MzeroMiko/VMamba (set VMAMBA_REPO)
  convnextv2_t, swin_t, efficientvit_b1, mobilenetv4_m, mobilenetv4_s, mobilenetv3_s, resnet50,
  mobileone_s0, efficientnet_lite0, repvit_m0_9, fastvit_t8, efficientformerv2_s0 : timm
"""
from __future__ import annotations

import os
import sys

import torch.nn as nn

from .micropathmamba import micropathmamba

TIMM = {
    "convnextv2_t": "convnextv2_tiny.fcmae_ft_in1k",
    "swin_t": "swin_tiny_patch4_window7_224.ms_in1k",
    "efficientvit_b1": "efficientvit_b1.r224_in1k",
    "mobilenetv4_m": "mobilenetv4_conv_medium.e500_r224_in1k",
    "mobilenetv3_s": "mobilenetv3_small_100.lamb_in1k",           # MCU baseline (dropped by mistake in #3)
    "resnet50": "resnet50.a1_in1k",
    "mobilenetv4_s": "mobilenetv4_conv_small.e2400_r224_in1k",   # on-device baseline (Tier C table)
    # Five lightweight on-device baselines (Tier B/C). All are convolution-only at inference after
    # re-parameterisation (no attention Transpose/MatMul/Softmax), so they stay on the safe STM32N6 path.
    "mobileone_s0": "mobileone_s0.apple_in1k",                   # CVPR 2023, re-parameterised CNN
    "efficientnet_lite0": "efficientnet_lite0.ra_in1k",          # EfficientNet without SE/swish, built for INT8 edge
    "repvit_m0_9": "repvit_m0_9.dist_450e_in1k",                 # CVPR 2024, MobileNet redesigned with ViT macro-design
    "fastvit_t8": "fastvit_t8.apple_in1k",                       # ICCV 2023, hybrid ViT with RepMixer token mixing
    # optional, NOT in the default runs: real self-attention, which ST says the N6 NPU does not fully support
    "efficientformerv2_s0": "efficientformerv2_s0.snap_dist_in1k",
}
MAMBAVISION = {
    "mambavision_t": "mamba_vision_T",
    "mambavision_t2": "mamba_vision_T2",
    "mambavision_s": "mamba_vision_S",
    "mambavision_b": "mamba_vision_B",
}
STUDENTS = {
    "micropathmamba": dict(backbone="mnv2"),                    # ImageNet-pretrained MobileNetV2 + 2 SSD-Mamba blocks
    "micropathmamba_cnn": dict(backbone="mnv2", depth_ssm=0),   # ablation: same student without SSM blocks
    "micropathmamba_tiny": dict(backbone="custom"),             # ablation: 0.95 M from-scratch backbone
    # larger student (fallback if the 2.35 M student under-fits): 1.5x the SSM stage and head width
    "micropathmamba_w15": dict(backbone="mnv2", dim=240, width=1.5),
}
# SSD-mixer ablations: change one axis of the deployed student (2 blocks, N=16, 4 heads, bidirectional SSD).
# Trained together with "micropathmamba" by train_pack.py so every comparison sees the same batches.
ABLATIONS = {
    "micropathmamba_b1": dict(depth_ssm=1),            # one SSD block instead of two
    "micropathmamba_n4": dict(d_state=4),              # state size N
    "micropathmamba_n8": dict(d_state=8),
    "micropathmamba_n32": dict(d_state=32),
    "micropathmamba_h2": dict(heads=2),                # number of heads (head dim 80 / 40 / 20)
    "micropathmamba_h8": dict(heads=8),
    "micropathmamba_causal": dict(direction="causal"), # one forward scan instead of bidirectional
    "micropathmamba_nodecay": dict(mixer="nodecay"),   # SSD without the state-space decay (linear attention)
    "micropathmamba_attn": dict(mixer="attn"),         # softmax self-attention in the mixer slot
}
STUDENTS.update({k: dict(backbone="mnv2", **v) for k, v in ABLATIONS.items()})


def _replace_head(m: nn.Module, num_classes: int) -> nn.Module:
    if hasattr(m, "reset_classifier"):
        m.reset_classifier(num_classes)
        return m
    for attr in ("head", "fc", "classifier"):
        h = getattr(m, attr, None)
        if isinstance(h, nn.Linear):
            setattr(m, attr, nn.Linear(h.in_features, num_classes))
            return m
        # VMamba: classifier = Sequential(norm, permute, avgpool, flatten, head=Linear)
        if isinstance(h, nn.Sequential) and isinstance(getattr(h, "head", None), nn.Linear):
            h.head = nn.Linear(h.head.in_features, num_classes)
            return m
    raise RuntimeError("could not find classifier head to replace")


def build_model(name: str, num_classes: int = 9, pretrained: bool = True) -> nn.Module:
    if name in STUDENTS:
        return micropathmamba(num_classes=num_classes, pretrained=pretrained, **STUDENTS[name])
    if name in TIMM:
        import timm
        return timm.create_model(TIMM[name], pretrained=pretrained, num_classes=num_classes)
    if name in MAMBAVISION:
        from mambavision import create_model     # pip install mambavision (needs mamba-ssm, Linux + CUDA)
        # The official NVIDIA checkpoints pickle an argparse.Namespace, which torch>=2.6 refuses with
        # its weights_only=True default. Load them the way torch<2.6 did, only for this trusted call.
        import torch
        _load = torch.load
        torch.load = lambda *a, **k: _load(*a, **{**k, "weights_only": False})
        try:
            m = create_model(MAMBAVISION[name], pretrained=pretrained, model_path=f"/tmp/{name}.pth.tar")
        finally:
            torch.load = _load
        return _replace_head(m, num_classes)
    if name == "vmamba_t":
        # VMamba has no pip package. Clone the repo, build its selective-scan kernel, download
        # the VMamba-T checkpoint, then point VMAMBA_REPO / VMAMBA_CFG / VMAMBA_CKPT at them.
        repo = os.environ["VMAMBA_REPO"]
        sys.path.insert(0, repo)
        from classification.config import get_config   # noqa: E402  (repo module)
        from classification.models import build_model as vm_build   # noqa: E402
        import argparse
        import torch
        cfg = get_config(argparse.Namespace(cfg=os.environ["VMAMBA_CFG"], opts=None))
        m = vm_build(cfg)
        if pretrained and os.environ.get("VMAMBA_CKPT"):
            sd = torch.load(os.environ["VMAMBA_CKPT"], map_location="cpu")
            m.load_state_dict(sd.get("model", sd), strict=False)
        return _replace_head(m, num_classes)
    raise KeyError(f"unknown model {name}. Options: {list(STUDENTS) + list(TIMM) + list(MAMBAVISION) + ['vmamba_t']}")
