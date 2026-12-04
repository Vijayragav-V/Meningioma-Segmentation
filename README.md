# Meningioma tumor-core segmentation on T1c MRI

[![Read the technical report (PDF)](https://img.shields.io/badge/Technical%20report-PDF-254C66)](docs/technical_report.pdf)

## Abstract

A 2D U-Net segments the meningioma tumor core from contrast-enhanced T1-weighted MRI. Axial predictions are stacked into 3D masks and scored per patient. The native-resolution V4 model achieved a mean Dice of **0.7044** on 99 calibration patients and **0.6916** (median **0.8631**) on 201 patients held out from V4/V5 development. Performance depended strongly on core size. Of 33 evaluation patients with at most 1,000 reference core voxels, 25 had zero overlap.

## Dataset and model

The study used the labeled training collection of [BraTS 2023 Meningioma](https://doi.org/10.1038/s41597-024-03350-9), accessed via the [MedOtter distribution](https://huggingface.co/datasets/MedOtter/brats2023-men-dataset). The report lists 953 eligible examinations after excluding 47 cases with supplied corrections. The model uses T1c alone. The binary target combines nonenhancing core (label 1) and enhancing tumor (label 3). Surrounding edema is assigned to background.

- **Preprocessing.** Check image and mask shapes and affines. Clip and scale using the 1st and 99th percentiles of finite, nonzero scan intensities, preserving zero background. V4 and V5 use native 240 × 240 axial slices, cached as 8-bit images and rescaled to [0, 1] on load.
- **Architecture.** A 2D U-Net with 1,943,761 trainable parameters, encoder widths of 16, 32, 64, and 128, and a 256-channel bottleneck. The decoder uses transposed convolutions and encoder skip connections. Convolution blocks use batch normalization and ReLU.
- **Training.** Adam at 3 × 10⁻⁴, 20 epochs, batch size 16, seed 42, and mixed precision on an NVIDIA T4. The loss is binary cross-entropy plus one minus the mean per-slice soft Dice (smoothing constant 1). Training samples up to 24 positive and 30 background slices per patient without replacement, with random horizontal flips (probability 0.5). V4 used 3,569 training slices and V5 used 10,182.

## Experimental design

| Stage | Cohort | Role |
| --- | --- | --- |
| Pilot | 70 train, 15 validation, 15 test | Initial patient-level split. The pilot test is separate from the final internal evaluation below. |
| Checkpoint validation | 15 pilot validation patients, 612 sampled slices for V4/V5 | Select the epoch using Dice at threshold 0.5, pooled over sampled-slice voxels. |
| Calibration | 99 patients from the earlier 767-patient V2 analysis | Compare V2, V4, and V5 by mean patient-level full-volume Dice and select inference settings for the native models. |
| Additional training | 467 eligible patients from that V2 cohort | V5 adds 130 of these to the original 70 training patients. V4 uses the original 70. |
| Held-out internal evaluation | Remaining 201 patients from the V2 cohort | Evaluate locked V4 settings. This cohort was excluded from V4/V5 training, checkpoint validation, and calibration, and had been analyzed previously with V2. |

The 767 patients were assigned to calibration, internal evaluation, and the additional-training pool by reference tumor-core size. The native-model calibration grid combined probability thresholds from 0.4 to 0.8 in steps of 0.1 with minimum 3D connected-component sizes of 0, 50, 100, 250, and 500 voxels.

## Results

### Calibration · 99 patients

Default inference uses threshold 0.5 with no component filtering. Each patient contributes one full-volume Dice score to the mean. The V2 postprocessing settings came from the earlier baseline workflow.

| Model | Default mean Dice | Calibrated mean Dice | Change |
| --- | ---: | ---: | ---: |
| V2 · 160 × 160 baseline | 0.6081 | 0.6427 | +0.0346 |
| V4 · 240 × 240, 70 training patients | 0.6761 | **0.7044** | +0.0283 |
| V5 · 240 × 240, 200 training patients | 0.6756 | 0.6783 | +0.0027 |

V4 advanced to evaluation with threshold **0.6** and a **500-voxel** minimum component size. V5 peaked at 0.8 and 250 voxels, and scored higher than V4 on 41 of 99 patients. See Table 1 of the technical report.

![Grouped bars showing default and calibrated mean full-volume Dice for V2, V4, and V5 on the 99 calibration patients.](assets/calibration-comparison.svg)

### Held-out internal evaluation · 201 patients

| Patient-level metric | Mean | Median | SD |
| --- | ---: | ---: | ---: |
| Dice | 0.6916 | 0.8631 | 0.3327 |
| IoU | 0.6106 | 0.7591 | 0.3290 |
| Precision | 0.6506 | 0.7951 | 0.3361 |
| Recall | 0.7896 | 0.9486 | 0.3351 |

| Reference core size (voxels) | Patients | Mean Dice | Median Dice |
| --- | ---: | ---: | ---: |
| ≤1,000 | 33 | 0.0899 | 0.0000 |
| 1,001–5,000 | 45 | 0.6265 | 0.6247 |
| 5,001–20,000 | 55 | 0.8615 | 0.8985 |
| >20,000 | 68 | 0.8892 | 0.9371 |

Forty-five patients (22.4%) scored below 0.5 Dice. All 25 zero-Dice cases were in the smallest size group. See Tables 2 and 3 of the technical report.

![Four representative axial slices with reference masks, V4 predictions, and color-coded error overlays.](assets/segmentation-examples.png)

*Figure 1 from the report. Each row displays the axial slice with the largest reference core area. The label gives whole-volume Dice. Red marks missed voxels, blue marks extra predictions, and yellow marks overlap. The MRI slices come from the BraTS 2023 Meningioma dataset (LaBella et al.), via the MedOtter distribution.*

## Limitations

The held-out cohort is an internal split of the same dataset and was previously analyzed with V2. External generalization remains untested. V4 and V5 were compared with one training run per configuration, so the effect of additional data across seeds is unknown. The model uses a single MRI sequence and independent 2D slices. The 500-voxel filter can remove small candidate regions, but the reported results do not isolate its contribution to small-core misses. Voxel overlap does not measure lesion-level detection.

## Reproducibility

The [original Colab notebook](Meningioma_Segmentation%20.ipynb) records the workflow. Enable a GPU runtime, install the [direct Python dependencies](requirements.txt), and mount your own Google Drive. Keep data, patient-level outputs, and checkpoints in private storage.

```python
%pip install -r requirements.txt
```

1. Upload `requirements.txt` to the Colab working directory before running the command. Colab supplies `google.colab` and the notebook kernel. Use a CUDA-enabled PyTorch build for GPU execution. The requirements are a dependency list, and the exact original environment was not recorded.
2. Use the BraTS dataset revision saved in the original V2 checkpoint metadata or pilot split CSV for a historical rerun. The pilot discovery cell resolves the current dataset revision at runtime. Check that the file paths match its discovery pattern. The later cohort code also accepts prefixed paths.
3. Restore the private experiment artifacts under the Drive paths expected by the notebook or update the path variables locally. The later cells read the original pilot `outputs/patient_splits.csv`, V2 `checkpoints/{best_unet,last_checkpoint}.pt` and `large_scale_evaluation/results.csv`, and V4 `development_splits.csv`, `checkpoints/{best_unet,last_checkpoint}.pt`, and `outputs/{calibration_results,calibration_summary}.csv`. The V4 checkpoint is checked before the V5 run.
4. Follow the notebook stages in order with those artifacts available. The native training block is currently configured for V5. The V4 evaluation block selects V4 from the calibration outputs, checks cohort disjointness, and records the checkpoint SHA-256, dataset revision, locked settings, and cohort in its evaluation manifest. It then produces the patient-level evaluation and size summaries.
5. Run the native history plotting cell with the original training history available to regenerate `training_curves.png`. The checked-in notebook has no saved outputs, and the report contains no training curves. Exact reproduction of the reported aggregates requires the original private artifacts.

## Technical report

Vijay Varadarajan, *Meningioma Tumor-Core Segmentation on Contrast-Enhanced T1 MRI*, November 2026. [Download the original PDF](docs/technical_report.pdf).
