# int8_f0_s3.json is not valid

These INT8 accuracies were measured on a Kaggle CPU with ONNX Runtime's default graph optimisations. On that AVX2-only CPU, the optimised integer kernels give wrong results: the released student_nokd_int8.onnx also drops there, to 77.66%, and gives 96.09% with optimisations disabled. Do not use these values. The corrected INT8 results of the ablations are on PR 18 (tab:interim).
