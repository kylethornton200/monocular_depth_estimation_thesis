"""
DPTDepthEstimator: Dense Prediction Transformer for depth estimation
"""
import torch.nn as nn
from timm import create_model


class DPTEncoder(nn.Module):
    """Vision Transformer encoder using TIMM"""
    
    def __init__(self, model_name="vit_small_patch16_224.augreg_in21k"):
        super().__init__()
        self.transformer = create_model(
            model_name=model_name, 
            pretrained=True, 
            features_only=True
        )
        
    def forward(self, x):
        features = self.transformer(x)
        return features


class DPTDecoder(nn.Module):
    """DPT decoder for upsampling features to depth map"""
    
    def __init__(self, in_channels=[384, 384, 384]):
        super().__init__()
        self.proj3 = nn.Conv2d(in_channels[2], 256, 1)
        self.proj2 = nn.Conv2d(in_channels[1], 256, 1)
        self.proj1 = nn.Conv2d(in_channels[0], 256, 1)

        self.fuse3 = nn.Conv2d(256, 256, 3, padding=1)
        self.fuse2 = nn.Conv2d(256, 256, 3, padding=1)
        self.fuse1 = nn.Conv2d(256, 256, 3, padding=1)
        
        self.upsample_outside3 = nn.ConvTranspose2d(256, 256, 2, 2)
        self.upsample_inside3 = nn.ConvTranspose2d(256, 256, 2, 2)
        self.upsample_outside2 = nn.ConvTranspose2d(256, 256, 2, 2)
        self.upsample_inside2 = nn.ConvTranspose2d(256, 256, 4, 4)
        self.upsample_outside1 = nn.ConvTranspose2d(256, 256, 2, 2)
        self.upsample_inside1 = nn.ConvTranspose2d(256, 256, 2, 2)

        self.output = nn.Conv2d(256, 1, 1)
        
    def forward(self, feats):
        f3 = self.upsample_outside3(self.proj3(feats[2]))
        f2 = self.upsample_outside2(self.fuse3(self.upsample_inside3(self.proj2(feats[1])) + f3))
        f1 = self.upsample_outside1(self.fuse2(self.upsample_inside2(self.proj1(feats[0])) + f2))
        output = self.output(self.upsample_inside1(self.fuse1(f1)))
        return output


class DPTDepthEstimator(nn.Module):
    """
    Dense Prediction Transformer for monocular depth estimation
    Based on Vision Transformer architecture
    """
    
    def __init__(self):
        super().__init__()
        self.encoder = DPTEncoder()
        self.decoder = DPTDecoder([384, 384, 384])
        
    def forward(self, x):
        feats = self.encoder(x)
        out = self.decoder(feats)
        return out