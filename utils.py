"""
Utility functions for visualization and plotting
"""
import os
import time
import numpy as np
import matplotlib.pyplot as plt
from config import DEVICE

def colored_depthmap(depth, d_min=None, d_max=None, cmap=plt.cm.inferno):
    """
    Convert depth map to colored visualization
    
    Args:
        depth: Depth map array
        d_min: Minimum depth value
        d_max: Maximum depth value
        cmap: Colormap to use
        
    Returns:
        Colored depth map (H, W, C)
    """
    if d_min is None:
        d_min = np.min(depth)
    if d_max is None:
        d_max = np.max(depth)
    depth_relative = (depth - d_min) / (d_max - d_min)
    return 255 * cmap(depth_relative)[:, :, :3]


def merge_into_row(input_img, depth_target):
    """
    Merge input image and depth target into single visualization
    
    Args:
        input_img: Input RGB image
        depth_target: Target depth map
        
    Returns:
        Merged image
    """
    input_img = np.array(input_img)
    depth_target = np.squeeze(np.array(depth_target))

    d_min = np.min(depth_target)
    d_max = np.max(depth_target)
    depth_target_col = colored_depthmap(depth_target, d_min, d_max)
    img_merge = np.hstack([input_img, depth_target_col])
    
    return img_merge


def plot_error(train_losses, train_label, valid_losses, valid_label, 
               model_name, plot_type, save_dir="plots"):
    """
    Plot training and validation curves
    
    Args:
        train_losses: Training loss values
        train_label: Label for training curve
        valid_losses: Validation loss values
        valid_label: Label for validation curve
        model_name: Name of the model
        plot_type: Type of plot (e.g., 'custom_loss', 'MAE')
        save_dir: Directory to save plots
    """
    os.makedirs(save_dir, exist_ok=True)

    timestamp = time.strftime("%Y%m%d-%H%M%S")
    filename = os.path.join(save_dir, f'{plot_type}_curve_{model_name}_{timestamp}.png')

    COLS = ['coral', 'deepskyblue', 'darkorchid', 'peru', 'seagreen', 'darkgoldenrod']
    _, ax = plt.subplots(1, figsize=(6, 4), dpi=72)
    ax.plot(train_losses, label=train_label, c=COLS[0])
    ax.plot(valid_losses, label=valid_label, c=COLS[1])
    ax.set(xlabel='Epochs', ylabel='Loss')
    plt.grid(axis='y')
    plt.legend()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"Saved plot: {filename}")
    plt.close()


def plot_delta(deltas, label, model_name, plot_type, save_dir="plots"):
    """
    Plot delta metric over epochs
    
    Args:
        deltas: Delta values
        label: Label for the curve
        model_name: Name of the model
        plot_type: Type of plot
        save_dir: Directory to save plots
    """
    os.makedirs(save_dir, exist_ok=True)

    timestamp = time.strftime("%Y%m%d-%H%M%S")
    filename = os.path.join(save_dir, f'{plot_type}_curve_{model_name}_{timestamp}.png')
    
    COLS = ['coral', 'deepskyblue', 'darkorchid', 'peru', 'seagreen', 'darkgoldenrod']
    _, ax = plt.subplots(1, figsize=(6, 4), dpi=72)
    ax.plot(deltas, label=label, c=COLS[0])
    ax.set(xlabel='Epochs', ylabel='Delta')
    plt.grid(axis='y')
    plt.legend()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"Saved plot: {filename}")
    plt.close()


def visualize_predictions(model, dataloader, model_name, save_dir= 'plots', num_samples=4, device= DEVICE):
    """
    Visualize model predictions
    
    Args:
        model: Trained model
        dataloader: Data loader
        num_samples: Number of samples to visualize
        device: Device to run model on
    """
    import torch
    
    os.makedirs(save_dir, exist_ok=True)

    timestamp = time.strftime("%Y%m%d-%H%M%S")
    filename = os.path.join(save_dir, f'{model_name}_output_{timestamp}.png')
    model.eval()
    fig = plt.figure(figsize=(15, 6))
    
    # Get random samples
    indices = np.random.randint(0, len(dataloader.dataset), num_samples)
    
    with torch.no_grad():
        for i, idx in enumerate(indices):
            img, mask = dataloader.dataset[idx]
            img_tensor = img.unsqueeze(0).to(device)
            output = model(img_tensor)
            
            # Convert tensors to numpy
            img_np = img.permute(1, 2, 0).cpu().numpy()
            mask_np = mask.squeeze().cpu().numpy()
            output_np = output.squeeze().cpu().numpy()
            
            # Create visualization
            ax = plt.subplot(2, 2, i + 1)
            d_min = np.min(mask_np)
            d_max = np.max(mask_np)
            
            depth_target_col = colored_depthmap(mask_np, d_min, d_max)
            depth_pred_col = colored_depthmap(output_np, d_min, d_max)
            img_merge = np.hstack([img_np * 255, depth_target_col, depth_pred_col])
            
            im = ax.imshow(img_merge.astype("uint8"))
            plt.axis("off")
    
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Depth", rotation=270, labelpad=15)
    cbar.ax.text(1.5, -0.05, 'Close', va='center', ha='left', fontsize=10, transform=cbar.ax.transAxes)
    cbar.ax.text(1.5, 1.05, 'Far', va='center', ha='left', fontsize=10, transform=cbar.ax.transAxes)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"Saved plot: {filename}")
    plt.close()