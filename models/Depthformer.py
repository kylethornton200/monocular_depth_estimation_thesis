"""
DepthFormer: Depth estimation model with ResNet backbone and transformer blocks
"""
import torch
import torch.nn as nn
import torchvision.models as models
from einops import rearrange


class ResNetBackbone(nn.Module):
    """ResNet18 backbone for feature extraction"""
    
    def __init__(self, pretrained=True):
        super().__init__()
        if pretrained:
            weights = "ResNet18_Weights.IMAGENET1K_V1"
        else:
            weights = None
        self.backbone = models.resnet18(weights=weights)
       
    def forward(self, x):
        features = []
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        x = self.backbone.layer1(x)
        features.append(x)
        x = self.backbone.layer2(x)
        features.append(x)
        x = self.backbone.layer3(x)
        features.append(x)
        x = self.backbone.layer4(x)
        features.append(x)
        return features


class TransformerBlock(nn.Module):
    """Basic transformer block with multi-head attention"""
    
    def __init__(self, dim, num_heads=8, mlp_ratio=4., dropout=0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, dim),
            nn.Dropout(dropout)
        )
       
    def forward(self, x):
        x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x))[0]
        x = x + self.mlp(self.norm2(x))
        return x


class LocalGlobalInteraction(nn.Module):
    """Module combining local convolutions with global transformer attention"""
    
    def __init__(self, dim, num_heads=8, mlp_ratio=4., dropout=0.):
        super().__init__()
        self.transformer = TransformerBlock(dim, num_heads, mlp_ratio, dropout)
        self.local_conv = nn.Conv2d(dim, dim, kernel_size=3, padding=1)
       
    def forward(self, x):
        B, C, H, W = x.shape
        x_global = rearrange(x, 'b c h w -> b (h w) c')
        x_global = self.transformer(x_global)
        x_global = rearrange(x_global, 'b (h w) c -> b c h w', h=H, w=W)
        x_local = self.local_conv(x)
        return x_local + x_global


class DepthFormer(nn.Module):
    """
    DepthFormer model for monocular depth estimation
    Combines ResNet backbone with transformer-based local-global interactions
    """
    
    def __init__(self, pretrained=True, num_heads=8, mlp_ratio=4., dropout=0.1):
        super().__init__()
 
        self.backbone = ResNetBackbone(pretrained=pretrained)
       
        self.transformer_dims = [64, 128, 256, 512]
 
        self.interaction_blocks = nn.ModuleList([
            LocalGlobalInteraction(dim, num_heads, mlp_ratio, dropout)
            for dim in self.transformer_dims
        ])
        
        self.fusion = nn.Sequential(
            nn.Conv2d(32*4, 32, kernel_size=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
        self.depth_head = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 1, kernel_size=3, padding=1)
        )
        
        # Upsampling layers for each feature level
        self.upsample_layers = nn.ModuleList()
        for idx, dim in enumerate(self.transformer_dims):
            layers = []
            current_dim = dim
            upsampling_steps = idx + 2
            for step in range(upsampling_steps):
                out_dim = max(current_dim // 2, 32) if step < upsampling_steps - 1 else 32
                layers.extend([
                    nn.Conv2d(current_dim, out_dim, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_dim),
                    nn.ReLU(inplace=True),
                    nn.ConvTranspose2d(out_dim, out_dim, kernel_size=4, stride=2, padding=1)
                ])
                current_dim = out_dim
           
            self.upsample_layers.append(nn.Sequential(*layers))
    
    def forward(self, x):
        features = self.backbone(x)
       
        processed_features = []
        for feat, block in zip(features, self.interaction_blocks):
            feat = block(feat)
            processed_features.append(feat)
 
        upsampled_features = []
        for feat, layer in zip(processed_features, self.upsample_layers):
            upsampled = layer(feat)
            upsampled_features.append(upsampled)
       
        fused_features = torch.cat(upsampled_features, dim=1)
        fused_features = self.fusion(fused_features)
 
        depth = self.depth_head(fused_features)
       
        return depth