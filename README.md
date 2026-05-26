Cervical Spine CT Preprocessing

A reproducible 3D preprocessing pipeline for the [RSNA 2022 Cervical Spine Fracture Detection](https://www.kaggle.com/competitions/rsna-2022-cervical-spine-fracture-detection) dataset. Converts raw DICOM series into fixed-size, isotropic, HU-normalised volumes ready for 3D CNN training.

Produced as part of my MSc thesis on **prevalence effects in deep learning models for cervical spine fracture detection** (University of Hull, 2026).

What it does

For each study, the pipeline:

1. Loads the DICOM series and sorts slices by axial z-position
2. Converts to Hounsfield Units using each slice's `RescaleSlope` and `RescaleIntercept`
3. Resamples to 1 mm isotropic spacing via trilinear interpolation
4. Locates the cervical region (C1–C7) using segmentation labels when available, falling back to a positional heuristic when not
5. Crops to a fixed 128 × 160 × 160 voxel volume around the cervical centroid, padding with air-equivalent HU if the crop extends beyond the scan
6. Clips intensities to [−200, 1000] HU and rescales to [0, 1]
7. Saves as a NumPy array ready for direct loading into a PyTorch/TensorFlow dataloader

Failed studies are written to `preprocessing_errors.csv` rather than halting the run, so a single bad scan won't block the rest of the dataset.

Usage

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the RSNA dataset from [Kaggle](https://www.kaggle.com/competitions/rsna-2022-cervical-spine-fracture-detection), then update the path in the configuration cell at the top of the notebook:

```python
DATA_ROOT = '/path/to/rsna-2022-cervical-spine-fracture-detection'
```

The notebook expects:

- `DATA_ROOT/train_images/<StudyInstanceUID>/*.dcm` — DICOM series
- `DATA_ROOT/segmentations/<StudyInstanceUID>.nii` — optional segmentation masks
- `train_clean.csv` — study list with a `StudyInstanceUID` column (output of an earlier cohort-cleaning step)

Preprocessed volumes are written to `DATA_ROOT/preprocessed/<StudyInstanceUID>.npy`.

Research context

This preprocessing step feeds into a study of how training and deployment fracture prevalence jointly affect deep learning model performance and calibration. Models trained on the RSNA benchmark (50% prevalence) are evaluated at simulated emergency-department prevalences of 5–10%, with post-hoc calibration (temperature scaling, isotonic regression) and prior-probability adjustment evaluated as recovery strategies for clinically usable predictive values.

The full thesis (under consideration for publication) shows that models reporting state-of-the-art ROC-AUC on incident-enriched benchmarks can deliver substantially lower PPV and poorer calibration when deployed at realistic clinical prevalence and quantifies how much of that gap lightweight post-hoc fixes can close.

Repository structure

```
.
├── README.md
├── requirements.txt
├── .gitignore
└── notebooks/
    └── 02_preprocessing_pipeline.ipynb
```

Model training and evaluation notebooks are kept private pending publication.

Author

Aastha Kakaria — MSc Artificial Intelligence and Data Science, University of Hull.

If this is useful to you or you'd like to discuss the wider thesis, feel free to get in touch.  
