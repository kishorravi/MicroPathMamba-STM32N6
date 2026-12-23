# Fold assignment

`folds.csv.gz` is the fold file that the fold-0, seed-1 Kaggle runs used: one row per NCT-CRC-HE-100K patch, columns
`path,label,fold` (three stratified folds, seed 123). Unpacked it is the original file, byte for byte:

    SHA-256  ea8024a6f91453462dcd04483a2761ef91a101dc226a4d83ae680ac50b016202   (100,000 rows)

The same file was found in the saved outputs of all six Kaggle training sessions. On 2026-12-23
`python scripts/make_folds.py --data NCT-CRC-HE-100K --out folds.csv --seed 123` reproduced it byte for byte when the data
was at the same path. The Colab sessions (Swin-T, ResNet-50 and the packed runs) ran the same command, but their files were
not kept; the validation labels saved with Swin-T and ResNet-50 match fold 0 of this file row by row.

The paths are those of the training machine. Pass your own dataset root and they are re-rooted:

    python train.py --folds provenance/folds/folds.csv.gz --data <NCT-CRC-HE-100K> ...
    python scripts/quantize_onnx.py --folds provenance/folds/folds.csv.gz --data <NCT-CRC-HE-100K> ...
