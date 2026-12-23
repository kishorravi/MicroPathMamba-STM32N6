# Model complexity

`model_complexity.csv` is the source of the parameter, GMAC and ONNX-node columns of the supplementary complexity table and
of Table `tab:tierA` (the MambaVision rows there are the original authors' values). `onnx_operator_counts.csv` is the source
of the operator figure.

Regenerated on 2026-12-23 on a CPU with

    python scripts/model_figures.py --out <dir> --tables <dir>/tables

using Python 3.13, PyTorch 2.11.0, timm 1.0.32, fvcore 0.1.5.post20221221, ONNX 1.24.0 and ONNX Runtime 1.29.0. The new table
file is byte-identical to `paper/tables/supp_model_complexity.tex`. Against the CSV used for the figures
(`paper/figures/model_complexity.csv`), every parameter, GMAC and node count is equal; only `onnx_int8_MB` of the two students
differs, in the fifth decimal, because that INT8 export is calibrated on random input.

GMACs are counted by fvcore, one fused multiply-add as one operation. Table `tab:interim` uses PyTorch's FlopCounter instead,
which leaves out batch normalisation (13.4 M) and average pooling, so the student has 306.2 MMACs there and 319.7 here.
`scripts/check_numbers.py` compares both tables with this CSV.
