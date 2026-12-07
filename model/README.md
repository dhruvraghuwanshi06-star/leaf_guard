# LeafGuard Model Files

This directory stores the trained model and class mappings.

## Expected Files

- `leafguard_model.keras` — The trained MobileNetV2 model (~25 MB)
- `class_indices.json` — Mapping of class index to class name

## How to Get These Files

### Option 1: Train Locally
```bash
cd training
python train.py --epochs 10 --fine_tune_epochs 6
```

### Option 2: Train on Google Colab (Recommended)
1. Open `training/LeafGuard_Training.ipynb` in Google Colab
2. Enable GPU runtime (Runtime → Change runtime type → GPU)
3. Follow the notebook cells
4. Download the generated model files to this directory

### Option 3: Demo Mode
If no model is present, the app runs in DEMO MODE with mock predictions.
This lets you test the full UI without training a model first.

