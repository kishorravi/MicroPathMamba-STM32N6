# Recomputation check

Written by `scripts/check_numbers.py`. A cell matches when the recomputed value rounds to the printed one.

| Table | Cells checked | Mismatches |
|---|---|---|
| tierA | 77 | 0 |
| perclass | 180 | 0 |
| external_per_class | 209 | 0 |
| calibration | 126 | 0 |
| supp_calibration | 66 | 0 |
| supp_full_metrics | 99 | 0 |
| selective | 30 | 0 |
| supp_stats_vs_student | 40 | 0 |
| supp_student_per_class | 36 | 0 |
| tierC | 27 | 3 |
| supp_int8 | 21 | 2 |
| tierC_fairq | 28 | 2 |
| stain_robustness | 110 | 0 |
| tierC_board | 20 | 0 |
| interim_seeds | 42 | 0 |

| Table | Model | Column | Printed | Recomputed |
|---|---|---|---|---|
| tierC | fastvit_t8 | FP32 acc | 94.96 | 93.1337 |
| tierC | fastvit_t8 | INT8 acc | 93.36 | 89.3036 |
| tierC | fastvit_t8 | delta | -1.60 | -3.83008 |
| supp_int8 | fastvit_t8 | INT8 acc | 93.36 | 89.3036 |
| supp_int8 | fastvit_t8 | delta | -1.60 | -5.6546 |
| tierC_fairq | fastvit_t8 | FP32 acc | 94.96 | 93.1337 |
| tierC_fairq | fastvit_t8 | uniform INT8 acc | 93.36 | 89.3036 |
