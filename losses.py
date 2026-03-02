"""
Loss functions for depth estimation
"""
import torch
import torch.nn as nn


class GlobalSSIMLoss(nn.Module):
    """
    Global Structural Similarity Index Loss
    Reference: https://arxiv.org/html/2404.07686v1
    """
    
    def __init__(self):
        super(GlobalSSIMLoss, self).__init__()
        
    def forward(self, x, y):
        # Constants from paper
        C1 = (0.01 * 224)**2
        C2 = (0.03 * 224)**2
        
        # Mean calculation
        mu_x = x.mean()
        mu_y = y.mean()
        
        # Standard deviation calculation
        sigma_x = (x - mu_x).pow(2).mean()
        sigma_y = (y - mu_y).pow(2).mean()
        sigma_xy = ((x - mu_x) * (y - mu_y)).mean()
        
        numerator1 = 2 * mu_x * mu_y + C1
        numerator2 = 2 * sigma_xy + C2
        denominator1 = mu_x.pow(2) + mu_y.pow(2) + C1
        denominator2 = sigma_x + sigma_y + C2

        ssim = (numerator1 * numerator2) / (denominator1 * denominator2)
        
        # Return 1-SSIM for minimization
        return 1 - ssim


class GradientEdgeLoss(nn.Module):
    """
    Gradient-based edge loss for depth estimation
    Reference: https://arxiv.org/html/2404.07686v1
    """
    
    def __init__(self):
        super(GradientEdgeLoss, self).__init__()
        
    def compute_gradients(self, x):
        """Compute image gradients in x and y directions"""
        grad_x = x[:, :, :, 1:] - x[:, :, :, :-1]
        grad_y = x[:, :, 1:, :] - x[:, :, :-1, :]
        return grad_x, grad_y
        
    def forward(self, pred_depth, target_depth):
        pred_grad_x, pred_grad_y = self.compute_gradients(pred_depth)
        target_grad_x, target_grad_y = self.compute_gradients(target_depth)
        
        diff_x = torch.abs(pred_grad_x - target_grad_x)
        diff_y = torch.abs(pred_grad_y - target_grad_y)
        
        losses_x = diff_x.mean(dim=[1, 2, 3])
        losses_y = diff_y.mean(dim=[1, 2, 3]) 
        
        return (losses_x + losses_y).mean()


class AllLoss(nn.Module):
    """
    Combined loss function for depth estimation
    Combines SSIM loss, L1 loss, and edge loss
    """
    
    def __init__(self, alpha=0.5, beta=0.1):
        super(AllLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.ssim = GlobalSSIMLoss()
        self.l1 = nn.L1Loss()
        self.edge_loss = GradientEdgeLoss()
        
    def forward(self, pred_depth, target_depth):
        ssim_loss = self.ssim(pred_depth, target_depth)
        l1_loss = self.l1(pred_depth, target_depth)
        depth_loss = ssim_loss + (self.alpha) * l1_loss

        edge_loss = self.edge_loss(pred_depth, target_depth)

        total_loss = depth_loss + self.beta * edge_loss
        
        return total_loss