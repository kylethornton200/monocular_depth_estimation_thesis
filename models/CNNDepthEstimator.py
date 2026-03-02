"""
CNNDepthEstimator: Pure CNN-based depth estimation with DenseNet blocks
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class SpatialReduction(nn.Module):
    """Spatial attention reduction module"""
    
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels//8, 1),
            nn.BatchNorm2d(channels//8),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels//8, 1, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        reduction = self.conv(x)
        return x * reduction


class UpsampleBlock(nn.Module):
    """Upsampling block with optional spatial reduction"""
    
    def __init__(self, in_channels, out_channels, use_reduction=True):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.reduction = None
        if use_reduction:
            self.reduction = SpatialReduction(out_channels)
            
    def forward(self, x, skip=None):
        if skip is not None:
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=True)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        x = self.conv2(x)
        if self.reduction:
            x = self.reduction(x)
        return x


class DenseBlock(nn.Module):
    """Dense block for feature extraction"""
    
    def __init__(self, in_channels, growth_rate, num_layers):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            self.layers.append(nn.Sequential(
                nn.BatchNorm2d(in_channels + i * growth_rate),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels + i * growth_rate, growth_rate, 3, padding=1)
            ))
            
    def forward(self, x):
        features = [x]
        for layer in self.layers:
            x = layer(torch.cat(features, dim=1))
            features.append(x)
        return torch.cat(features, dim=1)


class CNNDepthEstimator(nn.Module):
    """
    Pure CNN-based depth estimation using ResNet50 backbone with dense blocks
    """
    
    def __init__(self, pretrained=True):
        super().__init__()
        resnet = models.resnet50(weights='ResNet50_Weights.IMAGENET1K_V1' if pretrained else None)
        
        self.encoder1 = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool
        )
        self.encoder2 = resnet.layer1
        self.encoder3 = resnet.layer2
        self.encoder4 = resnet.layer3
        self.encoder5 = resnet.layer4
        
        self.dense1 = DenseBlock(2048, growth_rate=256, num_layers=4)
        self.dense2 = DenseBlock(3072, growth_rate=128, num_layers=4)
        
        self.decoder4 = UpsampleBlock(3584 + 1024, 512)
        self.decoder3 = UpsampleBlock(1024, 256)
        self.decoder2 = UpsampleBlock(512, 128)
        self.decoder1 = UpsampleBlock(192, 64)

        self.depth_pred4 = nn.Sequential(
            nn.Conv2d(512, 32, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 1, 16, stride=16)
        )
        self.depth_pred3 = nn.Sequential(
            nn.Conv2d(256, 32, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 1, 8, stride=8)
        )
        self.depth_pred2 = nn.Sequential(
            nn.Conv2d(128, 32, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 1, 4, stride=4)
        )
        self.depth_pred1 = nn.Sequential(
            nn.Conv2d(64, 32, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 1, 4, stride=4)
        )

        self.refinement = nn.Sequential(
            nn.Conv2d(4, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1)
        )
        
    def forward(self, x):
        e1 = self.encoder1(x)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        e4 = self.encoder4(e3)
        e5 = self.encoder5(e4)
        
        d1 = self.dense1(e5)
        d2 = self.dense2(d1)

        x = self.decoder4(d2, e4)
        depth4 = self.depth_pred4(x)
        x = self.decoder3(x, e3)
        depth3 = self.depth_pred3(x)
        x = self.decoder2(x, e2)
        depth2 = self.depth_pred2(x)
        x = self.decoder1(x, e1)
        depth1 = self.depth_pred1(x)

        depth_concat = torch.cat([depth1, depth2, depth3, depth4], dim=1)
        final_depth = self.refinement(depth_concat)
        
        return final_depth