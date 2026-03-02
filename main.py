"""
Main orchestration script for depth estimation training
Run this script to train and evaluate depth estimation models
"""
import time
import torch
import argparse
from pathlib import Path

# Import project modules
from config import ALPHA, AVAILABLE_MODELS, BASE_PATH, BATCH_SIZE, BETA, DEVICE, EPOCHS, IMG_SIZE, LEARNING_RATE, MODELS_DIR, PLOTS_DIR, TEST_SIZE, TRAIN_CSV, VAL_SPLIT
from dataset import load_data
from trainer import DepthEstimationTrainer
from utils import plot_error, plot_delta, visualize_predictions


def train_model(model_name, train_dl, val_dl, test_dl, epochs=EPOCHS, lr=LEARNING_RATE):
    """
    Train a single model
    
    Args:
        model_name: Name of model to train
        train_dl: Training dataloader
        val_dl: Validation dataloader
        test_dl: Test dataloader
        epochs: Number of epochs
        lr: Learning rate
    """
    print(f"\n{'='*80}")
    print(f"Training {model_name} model")
    print(f"{'='*80}\n")
    
    # Initialize trainer
    trainer = DepthEstimationTrainer(
        model_name=model_name,
        lr=lr,
        alpha=ALPHA,
        beta=BETA,
        device=DEVICE
    )
    
    # Train the model
    train_losses, train_mae, valid_losses, valid_mae, valid_delta = trainer.train(
        train_dl, val_dl, epochs=epochs, save_dir=str(MODELS_DIR)
    )
    
    # Evaluate on test set
    print(f"\nEvaluating {model_name} on test set...")
    avg_loss, mse_overall, absolute_overall, avg_delta = trainer.evaluate(test_dl)
    
    # Plot results
    print(f"\nGenerating plots for {model_name}...")
    plot_error(
        train_losses, "Train Custom Loss",
        valid_losses, "Validation Custom Loss",
        model_name, "custom_loss", save_dir=str(PLOTS_DIR)
    )
    plot_error(
        train_mae, "Train MAE loss",
        valid_mae, "Validation MAE loss",
        model_name, "MAE", save_dir=str(PLOTS_DIR)
    )
    plot_delta(
        valid_delta, "Validation delta",
        model_name, "delta", save_dir=str(PLOTS_DIR)
    )
    
    # Save final model
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    final_model_file = MODELS_DIR / f"{model_name}_final_model_{timestamp}.pth"
    torch.save(trainer.model.state_dict(), final_model_file)
    print(f"Saved final model to {final_model_file}")
    
    return trainer, {
        'avg_loss': avg_loss,
        'mse_overall': mse_overall,
        'absolute_overall': absolute_overall,
        'avg_delta': avg_delta
    }


def main():
    """Main function to orchestrate the training pipeline"""
    parser = argparse.ArgumentParser(description='Train depth estimation models')
    parser.add_argument('--models', nargs='+', default=['trans_swin'],
                        choices=AVAILABLE_MODELS,
                        help='Models to train (default: trans_swin)')
    parser.add_argument('--epochs', type=int, default=EPOCHS,
                        help=f'Number of epochs (default: {EPOCHS})')
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE,
                        help=f'Batch size (default: {BATCH_SIZE})')
    parser.add_argument('--lr', type=float, default=LEARNING_RATE,
                        help=f'Learning rate (default: {LEARNING_RATE})')
    parser.add_argument('--data-path', type=str, default=str(BASE_PATH),
                        help=f'Path to dataset (default: {BASE_PATH})')
    parser.add_argument('--show_output', default = True, type = bool,
                        help='Do you want output to be shown (default: True)')
    args = parser.parse_args()
    
    print("="*80)
    print("DEPTH ESTIMATION TRAINING PIPELINE")
    print("="*80)
    print("\nConfiguration:")
    print(f"  Device: {DEVICE}")
    print(f"  Batch Size: {args.batch_size}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Learning Rate: {args.lr}")
    print(f"  Models: {args.models}")
    print(f"  Data Path: {args.data_path}")
    
    # Create necessary directories
    MODELS_DIR.mkdir(exist_ok=True)
    PLOTS_DIR.mkdir(exist_ok=True)
    
    # Load data
    print(f"\n{'='*80}")
    print("Loading and preparing data...")
    print(f"{'='*80}\n")
    
    train_dl, val_dl, test_dl, df = load_data(
        train_csv=TRAIN_CSV,
        base_path=Path(args.data_path),
        img_size=IMG_SIZE,
        batch_size=args.batch_size,
        test_size=TEST_SIZE,
        val_split=VAL_SPLIT
    )
    
    # Train all specified models
    results = {}
    trainers = {}
    for model_name in args.models:
        try:
            trainer, model_results = train_model(
                model_name=model_name,
                train_dl=train_dl,
                val_dl=val_dl,
                test_dl=test_dl,
                epochs=args.epochs,
                lr=args.lr
            )
            results[model_name] = model_results
            trainers[model_name] = trainer
        except Exception as e:
            print(f"\nError training {model_name}: {str(e)}")
            print("Continuing with next model...")
            continue
    
    # Print summary
    print(f"\n{'='*80}")
    print("TRAINING SUMMARY")
    print(f"{'='*80}\n")
    
    for model_name, metrics in results.items():
        print(f"{model_name}:")
        print(f"  Average Loss: {metrics['avg_loss'].mean():.5f}")
        print(f"  RMSE: {metrics['mse_overall'].mean():.5f}")
        print(f"  MAE: {metrics['absolute_overall'].mean():.5f}")
        print(f"  Delta < 1.25: {metrics['avg_delta'].mean():.5f}")
        print()
    
    print(f"Training complete! Models saved to {MODELS_DIR}")
    print(f"Plots saved to {PLOTS_DIR}")
    if args.show_output:
        for model_name in args.models:
            if model_name in trainers:
                visualize_predictions(trainers[model_name].model, dataloader=test_dl, model_name=model_name, save_dir=PLOTS_DIR, num_samples=4, device=DEVICE)
                print(f"Outputted examples for {model_name} in {PLOTS_DIR}")

if __name__ == "__main__":
    main()