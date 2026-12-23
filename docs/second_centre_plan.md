# Analysis plan: second-centre test and the value of the SSM mixer

Written and committed **before** any image or prediction from the second centre was seen. Later changes go in the
"Deviations" list at the end, with the reason. Every result is reported, null and negative ones included.

## What is already known

- On CRC-VAL-HE-7K, over 3 folds x 3 seeds, the student (with SSM) minus its CNN ablation is +0.12 points
  (SD of the paired differences 0.55, 95% CI -0.30 to +0.55). There is no accuracy benefit to defend.
- In the simulated stain test (one checkpoint each) the student lost *more* than the CNN ablation under blur
  (-15.5 against -7.5 points). The expectation is therefore not that the SSM is more robust.
- The matrix form costs O(L^2), so linear cost is not an argument for it, and at L = 49 it could not matter.

## Part 1. Second-centre test of the released models

**Data.** STARC-9 authors' held-out set STANFORD-CRC-HE-VAL-SMALL (Stanford, USA; 18 000 tiles, 2 000 per class,
20 slides, as published). NCT-CRC-HE-100K and CRC-VAL-HE-7K come from Heidelberg/Mannheim. If it cannot be obtained
or its licence does not allow this use, HunCRC (Semmelweis, Hungary) is the fallback, with its own mapping
committed before use. No tuning, calibration, threshold or model choice uses this data.

**Label mapping.**

| STARC-9 | Our class | Set |
|---|---|---|
| ADI adipose | ADI | strict |
| LYM lymphoid | LYM | strict |
| MUC mucin | MUC | strict |
| MUS muscle | MUS | strict |
| NOR normal mucosa | NORM | strict |
| TUM tumour | TUM | strict |
| NCS necrosis | DEB (debris; includes necrosis) | extended |
| FCT fibroconnective tissue | STR (cancer-associated stroma) | extended |
| BLD blood | none | excluded, its predictions are tabulated |

BACK has no counterpart. Predictions are the arg-max over all nine of our classes: predicting BACK, or any class
outside the mapped set, counts as an error. The class set is not restricted at test time.

**Primary endpoint:** macro-F1 on the strict six classes, tiles as published (no stain normalisation).
**Secondary:** the extended eight classes; balanced accuracy; tiles Macenko-normalised, as the training data were;
ECE; per-class F1; the INT8 minus FP32 difference on the same tiles.

**Scale.** Training patches are 224 px at 0.5 um/px. Tiles are brought to 0.5 um/px using the published resolution. If
a tile then covers less than 224 px, it is resized to 224 px and the magnification mismatch is stated as a limitation.

**Models.** All fold-0, seed-1 checkpoints that can be run, FP32; the released INT8 graphs (graph optimisations
disabled, see the paper). Confidence intervals: bootstrap over slides if slide identifiers are published,
otherwise over tiles, stated as too narrow.

## Part 2. Does the SSM mixer have a real advantage?

Compared models: the student, its CNN ablation (no SSM) and, where runs exist, softmax attention in the same slot.

**H1 (primary, no training).** Under the change of centre, the student's strict macro-F1 differs from the CNN
ablation's. Unit of analysis: the 9 paired runs (3 folds x 3 seeds, same split and seed). Two-sided paired t-test,
alpha 0.05, with the 95% CI. If fewer than 9 pairs of checkpoints can be recovered, the number is given and the
result is labelled exploratory; fewer than 5 pairs gives no test. Smallest difference of interest: 1.0 point. If the 90% CI lies inside +/-1.0 point,
we conclude that the two are equivalent. With the SD seen on CRC-VAL-HE-7K, 9 pairs detect 0.6 points at 80% power;
the SD under a centre shift may be larger.

**H2 (secondary, no training).** Occlusion: 25% and 50% of the 32 px cells of each CRC-VAL-HE-7K patch are replaced by
the training mean, with the same cells for every model. A global mixer could fill gaps from other tokens. Same
paired test on the macro-F1 drop.

**H3 (secondary, needs GPU training).** Few labels: both models trained on 1% and 5% of the training folds
(stratified, same subset for both, 3 folds x 3 seeds, unchanged recipe with the number of steps fixed), tested on
CRC-VAL-HE-7K. 36 short runs. Not started without agreement on the compute.

H2 and H3 are four comparisons, Holm-corrected together. H1 is tested alone.

**Decision rule, fixed now.** The paper claims an SSM benefit only where the corrected test is significant, the
difference favours the student and it is at least 1.0 point. Any other outcome is reported as "no benefit found", or as harm if
it is significant the other way, and the contribution stays what it is: a deployable mixer, not a better one.

## Deviations

Made on 2026-12-23 after downloading the tiles and checking file counts and sizes, before any prediction:

1. The tiles are published at 0.25 um/px, 256 px (64 um), so none can fill 224 px at 0.5 um/px. As planned, the primary
   analysis resizes the tile to 224 px, a 1.75x magnification mismatch with training (compare the zoom condition of
   the simulated stain test). Added as a sensitivity analysis: the tile at the training scale (128 px, mirrored to 224 px).
2. The authors distribute only stain-normalised tiles. "As published" is therefore already normalised, and the
   separate Macenko analysis is dropped.
3. Added as a second test set, secondary: the same authors' CURATED-TCGA-CRC-HE-VAL-20K (20 000 tiles from TCGA, several
   US centres), with the same mapping and endpoints.
4. No slide identifiers are published, so confidence intervals are over tiles and too narrow, as foreseen.

Made while the tests ran (2026-12-23), after the first Stanford scores had been seen:

5. Eight of the nine pairs could be tested. The checkpoints of fold 1, seed 3 were not on the Drive; they are in a private
   Kaggle dataset of another account. By the rule above, H1 is therefore exploratory. H2 uses the same eight pairs.
6. Added as exploratory, not planned: H1 with the tiles at the training scale (eight pairs), and the
   repeated runs of the three lightweight baselines on the Stanford tiles.
7. H3 (few labels) was not run: it needs GPU training that has not been agreed. The Holm correction therefore covers the
   two H2 tests only. With four comparisons the conclusion would be the same.
8. Added after the results, descriptive only: per-class errors at both scales, and the colour and sharpness of a sample
   of tiles (`scripts/domain_shift_tables.py`). Deviation 1 gives the resolution for all tiles; the authors state it
   for Stanford only, so for the TCGA tiles 0.25 um/px is an assumption.

## Results

`provenance/second_centre/`: `tests.csv` (H1, H2), `packed_runs.csv` (macro-F1 of every run), `table_second_centre.csv`
(released models). No test is significant. H1 leans towards the network without the SSM; H2 leans towards the student.

## Addendum: does colour or sharpness cause the loss? (exploratory)

Asked for after all results above were known, and written on 2026-12-23 before any of these conditions was scored.

**Models.** The released student (no distillation), its CNN ablation and EfficientNet-Lite0, FP32, fold 0, seed 1.
**Endpoint.** Strict six-class macro-F1, as before; the change against the unmodified tiles with a paired bootstrap over tiles
(2 000 resamples, too narrow because slides are unknown). No hypothesis test and no model choice.

**Reference.** 300 random NCT-CRC-HE-100K training patches of each of the six classes. 1 800 random
tiles of the six classes, drawn without looking at the label, describe each external set. No setting is tuned on external labels or scores.

**Forward test: make the external tiles look like the training patches.** Stanford at the scale of the primary
analysis and at the training scale. TCGA only at the primary scale: its resolution is not published, so its tiles cannot be brought to
the training scale and no scale correction is claimed for it.

1. Colour, set level: one shift and gain per CIELAB channel for the whole set, matching mean and SD to the reference.
2. Colour, tile level: Macenko normalisation of each tile to the reference stain vectors and concentrations.
3. Sharpness: one unsharp mask (sigma 1 px) or Gaussian blur for the whole set, its strength set so that the mean SD of the
   Laplacian equals the reference.
4. 1 and 3 together.
5. 2 and 3 together. For Stanford at the training scale this is the full equalisation: scale, stain and sharpness.

**Reverse test: make CRC-VAL-HE-7K look like the external tiles.** The six classes, with the colour (method 1), the sharpness
(method 3) and both, of the Stanford and of the TCGA tiles at the primary scale. This shows what the difference costs when tissue, labels and
magnification stay the same.

**Reading.** A difference counts as a contributor if removing it raises macro-F1 by at least 1 point with an interval above zero.
Every condition is reported. The magnification result stays the reference point (+10.7 points for the student at Stanford).

**Not testable here.** Tile selection and tissue preparation: no source gives the same tissue selected or prepared in two ways, and an
image algorithm cannot undo either. They stay limitations.

**TCGA scale (added later, before scoring).** The scanner and pixel size of the TCGA tiles are in none of the sources: not in the
article, the dataset page, its metadata file, the tile files or their names, which carry no slide identifier. The size
of lymphocyte nuclei gives an indirect estimate (`scripts/estimate_tile_scale.py`, 300 lymphoid tiles per set). The measure agrees where the
pixel size is known: median 4.13 um on CRC-VAL-HE-7K and 4.37 um on Stanford. With the Stanford value the TCGA tiles are at 0.245 um/px, with the
CRC-VAL-HE-7K value at 0.23. They are therefore also scored as if at 0.25 um/px: same tiles, resized to 128 px and mirrored to 224 px, for the three
models, before and after, and with the stain and sharpness steps. This is an estimate for the set, not a scale per tile, and is reported as such.

## Results of the addendum

`provenance/second_centre/equalisation.csv` (all conditions), `equalisation_recall.csv` (recall per class), `equalisation_settings_*.json`.

- Scale: +10.7 points for the student at Stanford, +10.1 on TCGA with the estimated pixel size. All three networks gain on both sets.
- Colour: no correction raises macro-F1 at the training scale. At the wrong scale Macenko adds 6.0 points on TCGA (student) and 0.5 at Stanford.
- Sharpness: at most 0.7 points at the training scale; sharpening enlarged tiles costs 7 to 16 points.
- Scale, stain and sharpness together give less than scale alone for all three networks on both sets.
- By the rule above only scale counts as a contributor that a correction removes in every case; Macenko on TCGA counts only at the wrong scale.

## Second addendum: all trained models (written on 2026-12-23 before scoring them)

Models with a fold-0, seed-1 checkpoint that were not tested yet: MambaVision-T, -T2 and -S, ConvNeXt V2-T, EfficientViT-B1, MobileNetV4-Conv-M,
and Swin-T and ResNet-50 if their checkpoints can be obtained. VMamba-T was never trained and has no accuracy to test. No retraining; no
setting is chosen on external tiles; the same decoding, resizing and normalisation for every model.

- **Primary:** strict six-class macro-F1 at the original scale (whole tile resized to 224 px), Stanford and TCGA.
- **Sensitivity:** the same at the training scale. TCGA is reported separately because 0.25 um/px is an estimate.
- **Also reported:** change through scale matching, precision and recall per class, confusion matrices, INT8 where a graph exists.
- **Questions, all descriptive with one run per model:** do all models lose accuracy; do all gain from scale matching; does the student recover more
  or less than the CNNs; does MambaVision hold up better than the smaller networks; does INT8 make the loss worse. Paired bootstrap intervals
  over tiles are given; they do not include the variation between training runs.
- **Several seeds:** only where checkpoints exist (student, CNN ablation, EfficientNet-Lite0, MobileNetV4-Conv-S, RepViT-M0.9). The larger models have one run.
- **Numerics:** the larger models run in bfloat16 on the CPU. Before use, predictions on CRC-VAL-HE-7K are compared with the saved FP32 predictions.

## Results of the second addendum

`provenance/second_centre/all_models.json` (confusion matrices, precision, recall), `all_models_summary.csv`, `all_models_per_class.csv`. Strict macro-F1, one run per model.

1. **Do all models lose accuracy?** Yes. All 18 lose 12.8 to 32.2 points at Stanford and 12.1 to 33.2 on TCGA at the original scale.
2. **Does scale matching help every architecture?** Yes, by 6.2 to 21.2 points at Stanford and, with the estimated pixel size, 5.8 to 22.9 on TCGA. None returns to its CRC-VAL-HE-7K value.
3. **Does the student recover more than the CNNs?** No clear difference: it wins back 59% (Stanford) and 50% (TCGA) of its loss, its CNN ablation 55% and 53%, ResNet-50 71% and 77%.
4. **Does MambaVision hold up better than the smaller networks?** Not at the original scale: MambaVision-T has 67.2% and 64.3%, below the student (78.9%, 76.8%) and all six lightweight baselines.
   At the training scale MambaVision-T2 and -S are among the best (91.1 and 91.8% at Stanford), together with EfficientViT-B1, ConvNeXt V2-T and ResNet-50.
5. **Does INT8 make the loss worse?** Not for the students, the CNN ablation and EfficientNet-Lite0 (within 2 points). Yes for FastViT-T8 and MobileNetV3-Small (6 to 15 points); RepViT-M0.9 and MobileOne-S0 mainly at the original scale.

Deviations: the larger models were scored on the strict tiles only and in bfloat16 on a CPU. On every fourth CRC-VAL-HE-7K patch 99.5 to 100% of their classes equal the saved FP32 predictions.
MobileNetV4-Conv-M had one patch with a clearly different probability and was therefore scored again in FP32, which changed its macro-F1 by at most 0.13 points.
The repeated runs were not extended to TCGA at the training scale: the Colab session ended before the last two runs of the student and CNN pairs were scored. The other repeated runs were not scored at the missing scales either.
