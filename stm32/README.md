# STM32N6 deployment and on-board measurement (Tier B and Tier C)

Hardware: **STM32N6570-DK** (Cortex-M55 @ 800 MHz, Neural-ART NPU, 4.2 MB internal RAM,
external octo-SPI flash and hexa-SPI PSRAM). Software: **ST Edge AI Core** (CLI `stedgeai`),
STM32CubeIDE, optionally the **STM32 AI Model Zoo services** (image-classification deployment
for STM32N6570-DK). Command flags change between ST Edge AI Core releases, so confirm each
one with `stedgeai --help` and the release notes of the version you install. Record that
version number in the paper.

## 1. Tier B: can each model be deployed?

Run the analysis on every exported model: the student and each teacher/baseline, in FP32 and INT8.

```bash
stedgeai analyze --model deploy/student_int8.onnx  --target stm32n6 --st-neural-art
stedgeai analyze --model deploy/teachers/mambavision_t_int8.onnx --target stm32n6 --st-neural-art
stedgeai analyze --model deploy/teachers/vmamba_t_int8.onnx --target stm32n6 --st-neural-art
stedgeai analyze --model deploy/baselines/mobilenetv3_s_int8.onnx --target stm32n6 --st-neural-art
stedgeai analyze --model deploy/baselines/mobilenetv4_m_int8.onnx --target stm32n6 --st-neural-art
# same for each deploy/baselines/<model>_int8.onnx (MobileNetV4-Conv-S, MobileOne-S0, EfficientNet-Lite0, RepViT-M0.9, FastViT-T8)
```

The ONNX files come from the "Export + INT8" and "Tier B" sections of `run_all.sh`. If a teacher's
export or INT8 quantization fails, that failure is the Tier-B result: record it in the table.
(For reference, the FP32 VMamba-T graph with the pure-PyTorch scan has about 80 k nodes and is about 184 MB.)

From each report, copy these values into **Table: Deployability** in the paper:

| column | where in the report |
|---|---|
| Analysis status | OK / error message (e.g. unsupported operator, out of memory) |
| Weights (flash) | "weights (ro)" |
| Activations (RAM) | "activations (rw)" |
| Fits internal RAM? | activations + any internal weights <= 4.2 MB |
| % epochs on NPU (HW) vs CPU (SW) | Neural-ART epoch list: count HW vs SW epochs |
| Unsupported / fallback operators | the operator names the report flags |
| Estimated cycles / latency | if reported |

You should expect the following outcome, but report what the tool actually says:

- **MobileNetV3-S and MicroPathMamba** should fit and run mostly on the NPU.
- **MambaVision-T and VMamba-T** need about 30 MB of INT8 weights. They will need external memory or fail. Their unrolled scan gives thousands of nodes, much of it CPU fallback.

## 2. Tier C: build, flash and validate the student on the board

> No board was available for the current manuscript: it reports compiler-level results only and lists
> on-board measurement as future work. Sections 2.2 and 3 are the procedure for when a board is available.

Compilation (`analyze`) is not evidence that the model runs. Tier C needs four measured numbers from
the board: latency, energy, memory and INT8 accuracy. Commands below were checked against the
ST Edge AI Core 4.0 documentation installed with the tool (`C:\ST\STEdgeAI\4.0\Documentation`).

### 2.0 What the Tier-B analysis already says about the student (v4.0.1, random-weight graph)

`stedgeai analyze` on `micropathmamba_int8.onnx` gives 128 epochs: 96 HW, 4 hybrid, 28 SW (75 % HW).
The SW epochs are the SSD core of both Mamba blocks: `Sub/Abs/Mul/Exp` in **float** on the Cortex-M55,
and the data-dependent MatMuls (`C B^T`, mask x values), which the Neural-ART maps only when the second
input is constant. So the paper must not say the mixer runs on the NPU. Two fixes are in this repo:

* `onnxruntime` leaves `Sub/Abs/Neg/Exp` unquantised because they are not in its QDQ registry. ST's
  operator table maps all of them to HW once they are INT8. `scripts/quantize_onnx.py --npu-decay`
  adds the QDQ pairs.
* `scripts/export_onnx.py --decay-mode linear` rewrites the decay exponent as one MatMul with a
  **constant** 0/1 matrix followed by a Clip at ln(510) = 6.24 (no Sub/Abs; same values in FP32, max
  change 0.002, which INT8 rounds to 0 anyway). The Clip range is pinned during calibration, so the
  INT8 step on the exponent is 0.025 instead of ~0.7.

Re-run analyze on the three variants and report all three in the Tier-B table:

```bash
python scripts/export_onnx.py --ckpt runs/micropathmamba/f0_s1/best.pt --out deploy/student_fp32.onnx
python scripts/export_onnx.py --ckpt runs/micropathmamba/f0_s1/best.pt --out deploy/student_lin_fp32.onnx --decay-mode linear
python scripts/quantize_onnx.py --fp32 deploy/student_fp32.onnx     --out deploy/student_int8.onnx
python scripts/quantize_onnx.py --fp32 deploy/student_fp32.onnx     --out deploy/student_int8_decayfp.onnx --keep-decay-float
python scripts/quantize_onnx.py --fp32 deploy/student_lin_fp32.onnx --out deploy/student_int8_npu.onnx --npu-decay
for v in student_int8 student_int8_decayfp student_int8_npu; do
  stedgeai analyze --model deploy/$v.onnx --target stm32n6 --st-neural-art --output st_out/$v
done
```

### 2.1 Host INT8 accuracy on all 7 180 external patches

```bash
python evaluate.py --onnx deploy/student_int8.onnx --data CRC-VAL-HE-7K --out results/student_int8
```

### 2.2 Flash the validation firmware and measure on the board

1. Board in **development boot mode** (BOOT1 switch, see the DK user manual), ST-Link USB connected.
2. Generate and load (the loader builds the `NPU_Validation` project, flashes weights to xSPI2 and starts
   the firmware in RAM; power-cycling erases it):

```bash
stedgeai generate --model deploy/student_int8.onnx --target stm32n6 --st-neural-art --output st_ai_output
python %STEDGEAI_CORE_DIR%/scripts/N6_scripts/n6_loader.py      # check config.json paths first
```

3. Real-data validation. Random inputs (the default) say nothing about accuracy:

```bash
python scripts/make_stm32_valset.py --ext CRC-VAL-HE-7K --n 1000 --out deploy/stm32_val_1000.npz
stedgeai validate --model deploy/student_int8.onnx --target stm32n6 --mode target -d serial:921600 \
    -vi deploy/stm32_val_1000.npz --output st_ai_output 2>&1 | tee results/validate_student_int8.log
python scripts/parse_stm32_validate.py --log results/validate_student_int8.log \
    --valio st_ai_output/network_val_io.npz --valset deploy/stm32_val_1000.npz \
    --name micropathmamba_int8 --merge results/stm32_measurements.json
```

   This gives the measured latency (mean, min/max, SD over all samples), CPU cycles, board accuracy /
   macro-F1 / MCC against the labels, and board-versus-host top-1 agreement. 1 000 float32 patches take
   about 2 h over UART at 921 600 baud; the firmware's USB-CDC link is >20 Mbit/s (see
   `stm32_how_to_use_usb_cdc_for_validation.html`). If board accuracy is near 11 %, rebuild the npz with
   `--layout nhwc`.

4. Per-epoch timing (which epochs are slow, HW vs SW) for the latency breakdown figure: add `-v 2`.

### 2.3 Memory

Copy weights (flash), activations (RAM) and the memory-pool map from the `generate` report
(`st_ai_output/network_generate_report.txt`). Note that weights sit in external octo-flash (xSPI2)
and activations in internal npuRAM3-5 + cpuRAM2: state this placement in every hardware table.

## 3. Energy per inference

1. Replace the validation loop with `stm32/energy_loop.c` (idle 1 s, 100 inferences with a GPIO marker,
   idle 1 s; also prints a DWT cycle-count latency as a cross-check of `validate`).
2. Power the board through **STLINK-V3PWR** or **X-NUCLEO-LPM01A**, log current at >= 50 kHz with
   STM32CubeMonitor-Power, export CSV.
3. `python scripts/energy_from_trace.py --csv trace.csv --voltage <rail V> --n 100` reports gross and
   idle-subtracted (net) energy per inference, idle and active power, and ms per inference.
4. Fix and report the clocks (CPU 800 MHz, NPU frequency from the clock tree), the measured rail, and
   the weight placement.

## 4. Fair comparison rules (state them in the paper)

- Use the same input size (224×224×3) and the same INT8 QDQ per-channel scheme for every deployed model.
- Calibrate on 512 training patches from the same fold.
- Use the same compiler version and options.
- Report the baselines (MobileNetV3-S, MobileNetV4-Conv-S, MobileOne-S0, EfficientNet-Lite0, RepViT-M0.9, FastViT-T8 and the `micropathmamba_cnn` ablation without SSM blocks) on the same board.
