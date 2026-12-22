# AI-Assisted Pedicle Screw Depth Prediction

Research prototype for CT-based vertebral segmentation (T10–L5), with screw-depth estimation and boundary checks planned. **Not for clinical use.**

## Project status

| Part | Scope | Status |
| --- | --- | --- |
| Module 1: data | VerSe2020 inspection, validation, official splits | Implemented |
| Module 1: preprocessing | 2 mm resampling, HU clipping, data loading | Implemented |
| Module 1: model and training | 3D U-Net, Dice + cross-entropy, baseline run | Implemented |
| Module 1: inference and evaluation | Sliding window, NIfTI export, per-level metrics | Implemented; validation evaluated, no test results in the repository |
| Module 2 | Anatomy and HU analysis | Planned (placeholders) |
| Module 3 | Screw-depth estimation | Planned (placeholders) |
| Module 4 | Boundary checks | Planned (placeholders) |
| Module 5 | Visualization | Planned (placeholders) |

`src/pipeline.py` and `scripts/run_pipeline.py` are placeholders. There is no end-to-end pipeline yet.

## Baseline results (validation, 69 cases)

Run `baseline_96`, best checkpoint at epoch 54, scored on the original CT grid.

| Metric | Value |
| --- | ---: |
| Mean Dice over levels | 0.629 |
| Mean IoU over levels | 0.527 |
| Median case Dice | 0.671 |
| Spine Dice (all target vertebrae as one class) | 0.856 |
| Identification rate (20 mm) | 0.821 |

The Dice logged during training (0.646) used the 2 mm grid. The higher spine Dice indicates that bone is often found but vertebral levels are misnamed. Full report: `outputs/evaluation/baseline_96/validation/report.md`.

## Setup

Python 3.10+ is recommended. From the repository root:

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt -r requirements-member3.txt -r requirements-evaluation.txt
```

## Quick check without medical data

```bash
python scripts/evaluate_segmentation.py --synthetic
```

This scores five manufactured cases. It tests the code only and says nothing about model accuracy.

## Data

Obtain VerSe2020 separately, under its terms, and place it as follows:

```text
data/raw/VerSe2020/
├── dataset-01training/
├── dataset-02validation/
└── dataset-03test/
```

Keep the `rawdata/` and `derivatives/` subfolders. **Never commit CT volumes, masks or checkpoints.**

| Split | Cases | Eligible | Excluded |
| --- | ---: | ---: | ---: |
| Training | 61 | 50 | 11 |
| Validation | 80 | 69 | 11 |
| Test | 73 | 60 | 13 |
| **Total** | **214** | **179** | **35** |

Official splits are preserved, with no patient overlap. Excluded scans have no T10–L5 vertebra.

## Workflow

Split manifests are already in `outputs/m1_splits/`.

```bash
# 1. Preprocess (training and validation by default)
python scripts/prepare_data.py

# 2. Train
python scripts/train_segmentation.py --run-name baseline_96 --device cuda

# 3. Predict
python scripts/predict_split.py --split validation --checkpoint PATH/TO/best.pt --device cuda

# 4. Evaluate
python scripts/evaluate_segmentation.py --split validation \
  --pred-dir outputs/predictions/<run>/validation --checkpoint PATH/TO/best.pt
```

Training settings are in `configs/segmentation.yaml`, preprocessing settings in `configs/preprocessing.json`. The checkpoint `best.pt` is not stored in the repository.

The test split is reserved for the final evaluation of the frozen model (`--final-test`).

## Documentation

See `docs/` for architecture, module interfaces, preprocessing, model integration and evaluation.

## Limitations

- Results are from a baseline on public data. They do not establish clinical accuracy or safety.
- No screw depth is estimated by the current code.
