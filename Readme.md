# Depth Estimation Project

This project implements multiple deep learning architectures for monocular depth estimation on the NYU Depth V2 dataset.

## Project Structure

```
.
├── main.py                      # Main orchestration script
├── config.py                    # Configuration and hyperparameters
├── dataset.py                   # Dataset loading and preprocessing
├── losses.py                    # Loss functions (SSIM, Edge, Combined)
├── trainer.py                   # Training and evaluation logic
├── utils.py                     # Visualization and plotting utilities
├── models/                      # Model architectures
│   ├── __init__.py
│   ├── depthformer.py          # DepthFormer with transformer blocks
│   ├── depthformer_swin.py     # DepthFormer with Swin Transformer
│   ├── cnn_depth_estimator.py  # Pure CNN-based model
│   └── dpt_depth_estimator.py  # Dense Prediction Transformer
├── models/                      # Saved model checkpoints (created at runtime)
├── plots/                       # Training plots (created at runtime)
└── requirements.txt             # Python dependencies
```

## Models Implemented

1. **trans_swin** (DepthFormerSwin): Fusion of ResNet18 CNN encoder and Swin Transformer
2. **CNN** (CNNDepthEstimator): Pure CNN architecture with ResNet50 backbone and dense blocks
3. **DPT** (DPTDepthEstimator): Dense Prediction Transformer with Vision Transformer
4. **trans_mha** (DepthFormer): ResNet backbone with multi-head attention transformer blocks

## Installation

```bash
pip install uv
uv sync
```

## Data Structure

Place your NYU Depth V2 dataset in the following structure:
```
data/
└── nyu_data/
    └── data/
        ├── nyu2_train.csv
        └── nyu2_train/
            ├── ... (image files)
```

## Usage

### Train a single model:
```bash
python main.py --models trans_swin --epochs 20
```

### Train multiple models:
```bash
python main.py --models trans_swin CNN DPT --epochs 20
```

### Custom training parameters:
```bash
python main.py --models trans_swin \
               --epochs 30 \
               --batch-size 16 \
               --lr 0.0001 \
               --data-path path/to/data
```

### Available arguments:
- `--models`: Models to train (choices: trans_swin, CNN, DPT, trans_mha)
- `--epochs`: Number of training epochs (default: 20)
- `--batch-size`: Batch size (default: 8)
- `--lr`: Learning rate (default: 0.001)
- `--data-path`: Path to data directory (default: data/nyu_data/)

## Configuration

Edit `config.py` to modify:
- Data paths
- Image size
- Batch size
- Learning rate
- Loss weights (alpha, beta)
- Device settings

## Loss Functions

The model uses a combined loss function:
- **SSIM Loss**: Structural similarity for perceptual quality
- **L1 Loss**: Mean absolute error for pixel-wise accuracy
- **Edge Loss**: Gradient-based loss for sharp depth transitions

Total Loss = SSIM + α×L1 + β×Edge

## Output

The training pipeline produces:
1. **Model checkpoints** in `models/` directory:
   - Best model during training: `{model_name}.pth`
   - Final model: `{model_name}_final_model_{timestamp}.pth`

2. **Training plots** in `plots/` directory:
   - Custom loss curves
   - MAE curves
   - Delta accuracy curves

## Evaluation Metrics

- **Loss**: Combined custom loss
- **RMSE**: Root Mean Squared Error
- **MAE**: Mean Absolute Error
- **Delta < 1.25**: Percentage of pixels with relative error < 1.25

## Example Output

```
Dataset splits - Train: 40000, Val: 5000, Test: 5000

Training trans_swin model
Epoch: 1 | Train Loss: 0.45231 | Train MAE: 0.123
Epoch: 1 | Val Loss: 0.42134 | Val MAE: 0.115
Saved new best model with validation loss 0.42134

Evaluation Results:
Average Loss: 0.41523
RMSE: 0.34212
MAE: 0.11234
Delta < 1.25: 0.87654
```

## Module Descriptions

### config.py
Contains all configuration parameters and hyperparameters.

### dataset.py
- `NYU_Dataset`: Custom PyTorch Dataset class
- `load_data()`: Loads and splits data into train/val/test sets

### losses.py
- `GlobalSSIMLoss`: Structural similarity loss
- `GradientEdgeLoss`: Edge-preserving gradient loss
- `AllLoss`: Combined loss function

### trainer.py
- `DepthEstimationTrainer`: Main training class
  - `train()`: Training loop with validation
  - `evaluate()`: Test set evaluation
  - `load_checkpoint()`: Load saved models

### utils.py
- `colored_depthmap()`: Visualize depth maps
- `plot_error()`: Plot training curves
- `plot_delta()`: Plot delta accuracy
- `visualize_predictions()`: Visualize model outputs

### models/
Each model file contains a complete architecture:

## Requirements

- Python 3.8+
- PyTorch 2.0+
- torchvision
- transformers
- timm
- opencv-python
- scikit-image
- scikit-learn
- pandas
- numpy
- matplotlib
- einops
- tqdm

## Notes

- GPU is needed for training
- Training time varies by model (DPT and trans_swin are slower)
- Adjust batch size based on available GPU memory
- Models use pretrained weights by default (ImageNet, etc.)

## References

- SSIM Loss: https://arxiv.org/html/2404.07686v1
- Swin Transformer: microsoft/swin-small-patch4-window7-224
- Vision Transformer: vit_small_patch16_224.augreg_in21k