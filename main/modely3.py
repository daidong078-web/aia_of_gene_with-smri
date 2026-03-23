import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from numpy.ma.core import identity




class Bottleneck3D(nn.Module):
    def __init__(self, in_channels, growth_rate, bn_size):
        super(Bottleneck3D, self).__init__()
        #print(f"Creating BatchNorm3d with in_channels: {in_channels}")
        self.bn1 = nn.BatchNorm3d(in_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv3d(in_channels, bn_size * growth_rate, kernel_size=1, stride=1, bias=False)
        self.bn2 = nn.BatchNorm3d(bn_size * growth_rate)
        self.conv2 = nn.Conv3d(bn_size * growth_rate, growth_rate, kernel_size=3, stride=1, padding=1, bias=False)
        self.dropout = nn.Dropout3d(p=0.0)  
    def forward(self, x):
        #print(f"Input tensor shape: {x.shape}")
        out = self.conv1(self.relu(self.bn1(x)))
        out = self.dropout(out)
        out = self.conv2(self.relu(self.bn2(out)))


        out = torch.cat([x, out], 1)
        return out

class Transition3D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(Transition3D, self).__init__()
        self.bn = nn.BatchNorm3d(in_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=1, bias=False)
        self.pool = nn.AvgPool3d(kernel_size=2, stride=2)

    def forward(self, x):
        out = self.conv(self.relu(self.bn(x)))
        out = self.pool(out)
        return out


class DenseBlock3D(nn.Module):
    def __init__(self, num_layers, in_channels, bn_size, growth_rate):
        super(DenseBlock3D, self).__init__()
        layers = []
        for i in range(num_layers):
            layers.append(Bottleneck3D(in_channels + i * growth_rate, growth_rate, bn_size))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class DenseNet3D(nn.Module):
    def __init__(self, growth_rate=32, block_config=(6, 6, 6, 6),
                 num_init_features=64, bn_size=4, compression=0.5, num_classes=1000):
        super(DenseNet3D, self).__init__()
        self.mask_weight = nn.Parameter(torch.ones(1))  
        self.mask_bias = nn.Parameter(torch.zeros(1))  
        # Initial convolution and pooling
        self.features = nn.Sequential(
            nn.Conv3d(1, num_init_features, kernel_size=3, stride=2, padding=0, bias=False),
            # Adjust input channels as needed
            nn.BatchNorm3d(num_init_features),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=3, stride=2, padding=0)
        )

        # Each DenseBlock
        num_features = num_init_features
        for i, num_layers in enumerate(block_config):
            block = DenseBlock3D(num_layers, num_features, bn_size, growth_rate)
            self.features.add_module('denseblock%d' % (i + 1), block)
            num_features = num_features + num_layers * growth_rate
            if i != len(block_config) - 1:
                trans = Transition3D(num_features, int(num_features * compression))
                self.features.add_module('transition%d' % (i + 1), trans)
                num_features = int(num_features * compression)

        # Final batch norm
        self.features.add_module('norm_final', nn.BatchNorm3d(num_features))

        # Linear layer
        self.classifier = nn.Sequential(
                nn.Dropout(p=0.5),
                nn.Linear(num_features, num_classes))

        # Initialize weights
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
         features = self.features(x)
        out = F.relu(features, inplace=True)
        out = F.adaptive_avg_pool3d(out, (1, 1, 1)).view(features.size(0), -1)
        #out = self.classifier(out)
        return out

def  densenet121_3d(num_classes=2, use_se=True):
    return DenseNet3D(num_classes=num_classes)


