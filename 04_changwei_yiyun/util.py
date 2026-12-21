import os, sys
try:
    import sitecustomize  # noqa: F401  (patches tempfile for sandbox)
except ImportError:
    pass
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

D = '/Users/zhangminli/Library/CloudStorage/坚果云-youyangstrong@foxmail.com/博士学习/博一第一学期/大数据与人工智能/图像分类作业/'
P = D + 'student_package/'
W = D + 'work/'
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

# ---------- ResNet (torchvision-compatible state dict) ----------
class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride
    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)

class Bottleneck(nn.Module):
    expansion = 4
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * 4, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * 4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride
    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)

class ResNet(nn.Module):
    def __init__(self, block, layers, num_classes=1000):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], 2)
        self.layer3 = self._make_layer(block, 256, layers[2], 2)
        self.layer4 = self._make_layer(block, 512, layers[3], 2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)
    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion, 1, stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion))
        layers = [block(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)
    def forward(self, x, return_feat=False):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x); x = self.layer2(x); x = self.layer3(x); x = self.layer4(x)
        f = self.avgpool(x).flatten(1)
        out = self.fc(f)
        return (out, f) if return_feat else out

def build_net(arch, path, num_classes=10):
    if arch == 'r18':
        net = ResNet(BasicBlock, [2, 2, 2, 2], num_classes)
        sd = torch.load(path, map_location='cpu', weights_only=True)
    elif arch == 'r50':
        net = ResNet(Bottleneck, [3, 4, 6, 3], num_classes)
        sd = torch.load(path, map_location='cpu', weights_only=True)
    else:
        raise ValueError(arch)
    sd.pop('fc.weight', None); sd.pop('fc.bias', None)
    net.load_state_dict(sd, strict=False)
    return net

# ---------- data ----------
def load_images(subdir, ids):
    arr = np.stack([np.asarray(Image.open(P + subdir + '/' + i + '.png').convert('RGB'), dtype=np.uint8) for i in ids])
    return torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.

def norm(x):
    return (x - MEAN) / STD

def to224(x, size=224):
    return F.interpolate(x, size=(size, size), mode='bicubic', align_corners=False).clamp(0, 1)

def get_data():
    import pandas as pd
    tr = pd.read_csv(P + 'train.csv'); te = pd.read_csv(P + 'sample_submission.csv')
    xtr = load_images('train', tr.image_id.tolist())
    xte = load_images('test', te.image_id.tolist())
    return tr, te, xtr, xte

def set_threads(n=6):
    torch.set_num_threads(n)
    torch.set_num_interop_threads(1)
