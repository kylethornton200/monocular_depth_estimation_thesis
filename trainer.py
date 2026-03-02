"""
Trainer class for depth estimation models
"""
import os
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from losses import AllLoss
from models.Depthformer import DepthFormer 
from models.DepthformerSwin import DepthFormerSwin
from models.CNNDepthEstimator import CNNDepthEstimator
from models.DPTDepthEstimator import DPTDepthEstimator


class DepthEstimationTrainer:
    """
    Trainer class for depth estimation models
    Handles training, validation, and evaluation
    """
    
    def __init__(self, model_name, lr=0.001, alpha=0.5, beta=0.1, device='cuda'):
        """
        Initialize trainer with specified model
        
        Args:
            model_name: Name of model ('trans_swin', 'CNN', 'DPT', 'trans_mha')
            lr: Learning rate
            alpha: L1 loss weight
            beta: Edge loss weight
            device: Device to train on
        """
        self.model_name = model_name
        self.device = device
        
        # Initialize model based on name
        if model_name == "trans_swin":
            self.model = DepthFormerSwin(True).to(device=device)
        elif model_name == "CNN":
            self.model = CNNDepthEstimator(True).to(device=device)
        elif model_name == "DPT":
            self.model = DPTDepthEstimator().to(device=device)
        else:  # trans_mha or default
            self.model = DepthFormer(True).to(device=device)
            
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr)
        self.loss = AllLoss(alpha=alpha, beta=beta)
        
    def train(self, train_dataloader, valid_dataloader, epochs=20, save_dir="models"):
        """
        Train the model
        
        Args:
            train_dataloader: Training data loader
            valid_dataloader: Validation data loader
            epochs: Number of epochs to train
            save_dir: Directory to save model checkpoints
            
        Returns:
            Training and validation metrics
        """
        os.makedirs(save_dir, exist_ok=True)
        
        mse = nn.MSELoss()
        mae = nn.L1Loss()
        
        train_total_losses = []
        train_total_mae = []
        valid_total_losses = []
        valid_total_mae = []
        valid_delta = []
        best_loss = float('inf')
        
        for epoch in range(epochs):
            # Training phase
            epoch_loss = 0
            rmse = 0
            epoch_mae = 0
            self.model.train()
            
            for batch, (img, labels) in enumerate(tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{epochs} - Training")):
                b, c, h, w = img.shape
                img = img.to(self.device)
                labels = labels.to(self.device)
                
                self.optimizer.zero_grad()
                output = self.model(img)
                losses = self.loss(output, labels)
                losses.backward()
                self.optimizer.step()
                
                epoch_loss += losses.item()
                epoch_mae += mae(output, labels).item()
                batch_rmse = torch.sqrt(mse(output, labels))
                rmse += batch_rmse.item()

            train_total_mae.append(epoch_mae / len(train_dataloader))
            train_total_losses.append(epoch_loss / len(train_dataloader))
            # rmse_total = rmse / len(train_dataloader)

            print(f"Epoch: {epoch+1} | Train Loss: {epoch_loss/len(train_dataloader):.5f} | "
                  f"Train MAE: {epoch_mae/len(train_dataloader):.3f}")

            # Validation phase
            d1 = 0
            valid_mae = 0
            valid_loss = 0
            eps = 1e-6
            self.model.eval()
            
            with torch.no_grad():
                for batch, (img, labels) in enumerate(tqdm(valid_dataloader, desc=f"Epoch {epoch+1}/{epochs} - Validation")):
                    b, c, h, w = img.shape
                    img = img.to(self.device)
                    labels = labels.to(self.device)
                    outputs = self.model(img)
                    losses = self.loss(outputs, labels)
                    
                    thresh = torch.max((outputs / (labels + eps)), (labels / (outputs + eps)))
                    d1 += ((thresh < 1.25).float().sum()) / (b * h * w)
                    valid_loss += losses.item()
                    valid_mae += mae(outputs, labels).item()

                valid_total_mae.append(valid_mae / len(valid_dataloader))
                valid_total_losses.append(valid_loss / len(valid_dataloader))
                valid_delta.append(d1.item() / len(valid_dataloader))

            # Save best model
            if best_loss > valid_loss / len(valid_dataloader):
                best_loss = valid_loss / len(valid_dataloader)
                save_path = os.path.join(save_dir, f"{self.model_name}.pth")
                torch.save(self.model.state_dict(), save_path)
                print(f"Saved new best model with validation loss {best_loss:.5f}")
                
            print(f"Epoch: {epoch+1} | Val Loss: {valid_loss/len(valid_dataloader):.5f} | "
                  f"Val MAE: {valid_mae/len(valid_dataloader):.3f}")
            print("-" * 80)
            
        return train_total_losses, train_total_mae, valid_total_losses, valid_total_mae, valid_delta

    def evaluate(self, dataloader):
        """
        Evaluate the model on a dataset
        
        Args:
            dataloader: Test data loader
            
        Returns:
            Evaluation metrics (losses, RMSE, MAE, delta)
        """
        self.model.eval()
        mae = nn.L1Loss()
        mse = nn.MSELoss()
        
        batch_loss = []
        rmse_acc = []
        absolute = []
        deltas = []
        d1 = 0
        eps = 1e-6
        
        with torch.no_grad():
            for batch, (img, labels) in enumerate(tqdm(dataloader, desc="Evaluating")):
                b, c, h, w = img.shape
                img = img.to(self.device)
                labels = labels.to(self.device)
                outputs = self.model(img)
                losses = self.loss(outputs, labels)
                
                thresh = torch.max((outputs / (labels + eps)), (labels / (outputs + eps)))
                d1 += ((thresh < 1.25).float().sum()) / (b * h * w)
                deltas.append(((thresh < 1.25).float().sum()).item() / (b * h * w))
                batch_loss.append(losses.item())
                rmse_acc.append(torch.sqrt(mse(outputs, labels)).item())
                absolute.append(mae(outputs, labels).item())

        avg_loss = np.mean(np.array(batch_loss))
        mse_overall = np.mean(np.array(rmse_acc))
        absolute_overall = np.mean(np.array(absolute))
        avg_delta = d1.item() / len(dataloader)
        
        print("\nEvaluation Results:")
        print(f"Average Loss: {avg_loss:.5f}")
        print(f"RMSE: {mse_overall:.5f}")
        print(f"MAE: {absolute_overall:.5f}")
        print(f"Delta < 1.25: {avg_delta:.5f}")
        
        return np.array(batch_loss), np.array(rmse_acc), np.array(absolute), np.array(deltas)
    
    def load_checkpoint(self, checkpoint_path):
        """Load model from checkpoint"""
        self.model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
        print(f"Loaded checkpoint from {checkpoint_path}")