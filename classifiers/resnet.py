'''ResNet in PyTorch.
For Pre-activation ResNet, see 'preact_resnet.py'.
Reference:
[1] Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun
    Deep Residual Learning for Image Recognition. arXiv:1512.03385
'''
import torch
import torch.nn as nn
import torch.nn.functional as F
from classifiers.seeded_layers import SeededLinear, SeededConv2d

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, model_rng, in_planes, planes, stride=1, **kwargs):
        super(BasicBlock, self).__init__()
        self.conv1 = SeededConv2d(model_rng, in_planes, planes,
                                  kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = SeededConv2d(model_rng, planes, planes, kernel_size=3,
                                  stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                SeededConv2d(model_rng, in_planes, self.expansion*planes,
                             kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class Bottleneck(nn.Module):
    # Bottleneck in torchvision places the stride for downsampling at 3x3 convolution(self.conv2)
    # while original implementation places the stride at the first 1x1 convolution(self.conv1)
    # according to "Deep residual learning for image recognition"https://arxiv.org/abs/1512.03385.
    # This variant is also known as ResNet V1.5 and improves accuracy according to
    # https://ngc.nvidia.com/catalog/model-scripts/nvidia:resnet_50_v1_5_for_pytorch.

    expansion = 4

    def __init__(self, model_rng, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None):
        super(Bottleneck, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        width = int(planes * (base_width / 64.)) * groups
        # Both self.conv2 and self.downsample layers downsample the input when stride != 1
        self.conv1 = SeededConv2d(model_rng, inplanes, width, kernel_size=1, stride=1, bias=False)  # conv1x1
        self.bn1 = norm_layer(width)
        self.conv2 = SeededConv2d(model_rng, width, width, kernel_size=3, stride=stride, padding=dilation, groups=groups, bias=False, dilation=dilation)  # conv3x3
        self.bn2 = norm_layer(width)
        self.conv3 = SeededConv2d(model_rng, width, planes * self.expansion, kernel_size=1, stride=1, bias=False)  # conv1x1
        self.bn3 = norm_layer(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class ResNet(nn.Module):
    def __init__(self, block, num_blocks, model_rng, num_classes=10, in_channels=3, dropout=None, add_head=True):
        super(ResNet, self).__init__()
        self.in_planes = 64
        self.dropout = dropout
        self.backbone = nn.Sequential(
            SeededConv2d(model_rng, in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            self._make_layer(model_rng, block, 64, num_blocks[0], stride=1),
            nn.Dropout2d(dropout) if dropout is not None else nn.Identity(),
            self._make_layer(model_rng, block, 128, num_blocks[1], stride=2),
            nn.Dropout2d(dropout) if dropout is not None else nn.Identity(),
            self._make_layer(model_rng, block, 256, num_blocks[2], stride=2),
            nn.Dropout2d(dropout) if dropout is not None else nn.Identity(),
            self._make_layer(model_rng, block, 512, num_blocks[3], stride=2),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Dropout2d(dropout) if dropout is not None else nn.Identity(),
        )

        if add_head:
            self.linear = SeededLinear(model_rng, 512*block.expansion, num_classes)


    @property
    def device(self):
        return next(self.parameters()).device


    def _make_layer(self, model_rng, block, planes, num_blocks, stride):
        # strides = [stride] + [1]*(num_blocks-1)
        strides = [1]*(num_blocks-1)  # the first layer is added outside of the loop
        layers = []
        downsample = None
        if stride != 1 or self.in_planes != planes * block.expansion:
            downsample = nn.Sequential(
                SeededConv2d(model_rng, self.in_planes, planes * block.expansion,
                             kernel_size=1, stride=stride, bias=False),  # conv1x1
                nn.BatchNorm2d(planes * block.expansion),)
        layers.append(block(model_rng, self.in_planes, planes, stride, downsample=downsample))
        self.in_planes = planes * block.expansion
        for stride in strides:
            layers.append(block(model_rng, self.in_planes, planes, stride))
        return nn.Sequential(*layers)


    def _encode(self, x):
        out = self.backbone(x)
        out = out.view(out.size(0), -1)
        return out


    def forward(self, x):
        out = self._encode(x)
        if hasattr(self, "linear"):
            out = self.linear(out)
        return out


    def load_backbone(self, state_dict_path):
        state_dict = torch.load(state_dict_path, map_location=torch.device('cpu'), weights_only=True)
        # self.load_state_dict(state_dict)
        self.backbone.load_state_dict(state_dict)



def ResNet18(**kwargs):
    return ResNet(BasicBlock, [2, 2, 2, 2], **kwargs)

def ResNet34(**kwargs):
    return ResNet(BasicBlock, [3, 4, 6, 3], **kwargs)

def ResNet50(**kwargs):
    return ResNet(Bottleneck, [3, 4, 6, 3], **kwargs)


if __name__ == '__main__':
    ResNet18()
