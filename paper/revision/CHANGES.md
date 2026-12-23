# What the revision draft changes

The submitted version (`paper/eaai/`) is unchanged. `manuscript_revision.tex` starts from it and differs as follows.

| Part | Change |
|---|---|
| Abstract | Second-centre result, real patches on the board, no benefit of the SSM stage there |
| Contributions | New item: second-centre test. Board item now includes 120 real patches |
| Methods | New: second-centre data, label mapping, scale, pre-specified tests H1 and H2, embedding real patches in the model |
| Results, board | New table: board and host give the same class in all 600 inferences on real patches |
| Results, second centre | New section with two tables: released models, and repeated runs with H1 and H2 |
| Methods, settings table | New: how the training, Stanford and TCGA images were made; what the sources do not state is marked |
| Results, reasons | New: why the accuracy is lower, with the tested cause (magnification) kept apart from the untested ones |
| Methods, datasets | CRC-VAL-HE-7K: the data record says 50 patients, the article 25; the submitted text gives only 50 |
| Methods and results, equalisation | New: scale, colour and sharpness corrected before inference, alone and combined, with a reverse test. Only rescaling helps every network |
| TCGA pixel size | New: stated as not published, estimated at about 0.25 um per pixel from lymphocyte nuclei, and tiles scored before and after rescaling |
| All trained models at the second centre | New: all 18 trained models (three MambaVision models, ConvNeXt V2-T, Swin-T, ResNet-50, EfficientViT-B1, MobileNetV4-Conv-M and the ten lightweight ones) at the original scale (primary) and the training scale (sensitivity; TCGA in its own table because the pixel size is estimated), INT8 for nine, and an appendix with precision, recall and confusion matrices per class. Text says plainly that larger networks do best and that MambaVision-T is among the worst at the original scale |
| Discussion | New section on what the second centre shows; magnification is the largest single cause found |
| Limitations, conclusion | Rewritten where they said that no second centre and no on-board class check exist |
| Ethics, data availability | STARC-9 validation tiles added |

Still open: energy (needs a physical board and a power meter), the ninth pair of runs, repeated runs of the larger models,
and the few-label test H3.

The equalisation tables come from `generated_equalise.tex` (`scripts/equalise_tables.py`); the ranges quoted in that section are typed by hand from them.

The tables and most numbers of the test of all models come from `generated_all.tex` (`scripts/second_centre_all.py`, then `scripts/all_models_tables.py`).

Numbers come from `generated.tex`, written by `scripts/revision_tables.py` from `provenance/second_centre/` and the prediction
files. A few numbers in the text are typed by hand: the confusion counts, the further INT8 losses of the baselines, the SD range,
the per-class shares and colour values of the reasons section (`scripts/domain_shift_tables.py`) and the board table (`provenance/board/real_patches_2026-12-23.txt`).
