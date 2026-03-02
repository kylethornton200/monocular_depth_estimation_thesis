"""
DepthFormerSwin: Depth estimation with CNN and Swin Transformer fusion
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from transformers import SwinModel, SwinConfig
import numpy as np


class CNNEncoder(nn.Module):
    """ResNet18 encoder for CNN features"""
    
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


class TransformerEncoder(nn.Module):
    """Swin Transformer encoder"""
    
    def __init__(self, pretrained=True):
        super().__init__()
        if pretrained:
            self.model = SwinModel.from_pretrained("microsoft/swin-small-patch4-window7-224")
        else:
            self.model = SwinModel(SwinConfig(image_size=224))

    def forward(self, x):
        b, c, h, w = x.shape
        feats = self.model(x, output_hidden_states=True)
        feats = feats.hidden_states
        feats = feats[1:]
        feats = [feat.transpose(1, 2).reshape(b, -1, int(np.sqrt(feat.shape[1])), int(np.sqrt(feat.shape[1]))) 
                 for feat in feats]
        return feats


class Fusion(nn.Module):
    """Fusion module for combining CNN and Transformer features"""
    
    def __init__(self, resnet_channels=[64, 128, 256, 512], 
                 swin_channels=[192, 384, 768, 768], 
                 fused_channels=[256, 512, 1024, 1024]):
        super().__init__()
        self.resnet_channels = resnet_channels
        self.swin_channels = swin_channels
        self.fusion_channels = fused_channels
        assert len(self.resnet_channels) == len(self.swin_channels) == len(self.fusion_channels), \
            "Please Make the Channels all the same length"

        self.upscale_res_cnn = nn.ModuleList([
            nn.Conv2d(curr_dim, fuse_dim, 1) 
            for curr_dim, fuse_dim in zip(resnet_channels, fused_channels)
        ])
        self.upscale_res_trans = nn.ModuleList([
            nn.Conv2d(curr_dim, fuse_dim, 1) 
            for curr_dim, fuse_dim in zip(swin_channels, fused_channels)
        ])
        self.fusion = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(dim*2, dim, 1), 
                nn.BatchNorm2d(dim), 
                nn.ReLU(inplace=True)
            ) 
            for dim in fused_channels
        ])

    def forward(self, cnn_feats, trans_feats):
        fused = []
        cnn_feats = [conv(feat) for feat, conv in zip(cnn_feats, self.upscale_res_cnn)]
        trans_feats = [conv(feat) for feat, conv in zip(trans_feats, self.upscale_res_trans)]
        for cnn, trans, fusion in zip(cnn_feats, trans_feats, self.fusion):
            if cnn.shape[2:] != trans.shape[2:]:
                trans = F.interpolate(trans, size=cnn.shape[2:], mode="bilinear", align_corners=False)
            x = torch.cat([cnn, trans], dim=1)
            fused.append(fusion(x))
        return fused


class Decoder(nn.Module):
    """Decoder for upsampling fused features to depth map"""
    
    def __init__(self, channels=[256, 512, 1024, 1024]):
        super().__init__()
        assert len(channels) == 4, "Channels must be equal to backbone and SWIN transformer"
        
        self.layer1 = nn.ConvTranspose2d(channels[3], channels[2], kernel_size=2, stride=2)
        self.layer2 = nn.ConvTranspose2d(channels[2], channels[1], kernel_size=2, stride=2)
        self.layer3 = nn.ConvTranspose2d(channels[1], channels[0], kernel_size=2, stride=2)
        self.layer4 = nn.ConvTranspose2d(channels[0], channels[0]//2, kernel_size=2, stride=2)
        self.final = nn.Sequential(
            nn.ConvTranspose2d(channels[0]//2, channels[0]//4, kernel_size=2, stride=2),
            nn.BatchNorm2d(channels[0]//4),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels[0]//4, 1, kernel_size=1)
        )
        
    def forward(self, feats):
        assert len(feats) == 4, "Feats must be equal to backbone and SWIN transformer"
        x = self.layer1(feats[3]) + feats[2]
        x = self.layer2(x) + feats[1]
        x = self.layer3(x) + feats[0]
        x = self.layer4(x)
        x = self.final(x)
        return x


class DepthFormerSwin(nn.Module):
    """
    DepthFormerSwin: Depth estimation model combining CNN and Swin Transformer
    """
    
    def __init__(self, pretrained=True):
        super().__init__()
        self.cnn = CNNEncoder(pretrained=pretrained)
        self.trans = TransformerEncoder(pretrained=pretrained)
        self.fusion = Fusion()
        self.decoder = Decoder()
        
    def forward(self, im):
        cnn_feats = self.cnn(im)
        trans_feats = self.trans(im)
        fused_feats = self.fusion(cnn_feats, trans_feats)
        output = self.decoder(fused_feats)
        return output