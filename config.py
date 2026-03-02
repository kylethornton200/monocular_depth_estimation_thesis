"""
Configuration file for depth estimation project
"""
from pathlib import Path
import torch

# Paths
TRAIN_CSV = Path('data/nyu_data/data/nyu2_train.csv')
BASE_PATH = Path("data/nyu_data/")
MODELS_DIR = Path("models")
PLOTS_DIR = Path("plots")

# Data parameters
IMG_SIZE = (224, 224)
BATCH_SIZE = 8
TEST_SIZE = 0.2
VAL_SPLIT = 0.5

# Training parameters
LEARNING_RATE = 0.001
EPOCHS = 20

# Loss parameters
ALPHA = 0.5  # L1 loss weight
BETA = 0.1   # Edge loss weight

# Device
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Model options
AVAILABLE_MODELS = ["trans_swin", "CNN", "DPT", "trans_mha"]