"""ResNet-mini, DenseNet-mini, Inception-mini (about 0.69 M parameters each) and their ablations."""

from collections import OrderedDict

import torch
import torch.nn as nn

NUM_CLASSES = 10
RESNET_STEM_WIDTH = 32
RESNET_STAGE_WIDTHS = (32, 64, 128)
RESNET_BLOCKS_PER_STAGE = 2
DENSE_STEM_WIDTH = 48
DENSE_GROWTH_RATE = 24
DENSE_LAYERS_PER_BLOCK = (6, 6, 6)
DENSE_BN_SIZE = 4
DENSE_COMPRESSION = 0.5
NOCONCAT_WIDTH = 32
INCEPTION_STEM = (32, 32)
INCEPTION_MODULES = [  # (1x1, 3x3 reduce, 3x3, 5x5 reduce, 5x5, pool projection)
    (32, 48, 64, 12, 24, 24),
    (64, 64, 128, 16, 32, 32),
    (128, 144, 288, 32, 64, 64),
]


class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, use_shortcut=True):
        super().__init__()
        self.use_shortcut = use_shortcut
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()

        if use_shortcut and (stride != 1 or in_channels != out_channels):
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.use_shortcut:
            out = out + self.shortcut(x)
        return self.relu(out)


class ResNetMini(nn.Module):
    def __init__(
        self,
        num_classes=NUM_CLASSES,
        stem_width=RESNET_STEM_WIDTH,
        stage_widths=RESNET_STAGE_WIDTHS,
        blocks_per_stage=RESNET_BLOCKS_PER_STAGE,
        use_shortcut=True,
    ):
        super().__init__()
        self.use_shortcut = use_shortcut

        stages = OrderedDict()
        stages["stem"] = nn.Sequential(
            nn.Conv2d(3, stem_width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stem_width),
            nn.ReLU(),
        )
        in_channels = stem_width
        for stage_index, width in enumerate(stage_widths):
            first_stride = 1 if stage_index == 0 else 2
            blocks = []
            for block_index in range(blocks_per_stage):
                blocks.append(
                    BasicBlock(
                        in_channels, width, stride=first_stride if block_index == 0 else 1, use_shortcut=use_shortcut
                    )
                )
                in_channels = width
            stages[f"stage{stage_index + 1}"] = nn.Sequential(*blocks)

        stages["gap"] = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
        stages["fc"] = nn.Linear(in_channels, num_classes)
        self.stages = nn.ModuleDict(stages)

    @property
    def first_conv(self):
        return self.stages["stem"][0]

    def forward(self, x):
        for stage in self.stages.values():
            x = stage(x)
        return x


def build_resnet_mini():
    return ResNetMini(use_shortcut=True)


def build_plain_mini():
    return ResNetMini(use_shortcut=False)


class DenseLayer(nn.Module):
    def __init__(self, in_channels, growth_rate, bn_size=4, concat=True):
        super().__init__()
        self.concat = concat
        bottleneck = bn_size * growth_rate
        self.norm1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, bottleneck, kernel_size=1, bias=False)
        self.norm2 = nn.BatchNorm2d(bottleneck)
        self.conv2 = nn.Conv2d(bottleneck, growth_rate, kernel_size=3, padding=1, bias=False)
        self.relu = nn.ReLU()

    def forward(self, x):
        new = self.conv1(self.relu(self.norm1(x)))
        new = self.conv2(self.relu(self.norm2(new)))
        if self.concat:
            return torch.cat([x, new], dim=1)
        return new


class DenseBlock(nn.Module):
    def __init__(self, num_layers, in_channels, growth_rate, bn_size=4, concat=True):
        super().__init__()
        layers, channels = [], in_channels
        for _ in range(num_layers):
            layers.append(DenseLayer(channels, growth_rate, bn_size, concat))
            channels = channels + growth_rate if concat else growth_rate
        self.layers = nn.Sequential(*layers)
        self.out_channels = channels

    def forward(self, x):
        return self.layers(x)


class Transition(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.norm = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        return self.pool(self.conv(self.relu(self.norm(x))))


class DenseNetMini(nn.Module):
    def __init__(
        self,
        num_classes=NUM_CLASSES,
        stem_width=DENSE_STEM_WIDTH,
        growth_rate=DENSE_GROWTH_RATE,
        layers_per_block=DENSE_LAYERS_PER_BLOCK,
        bn_size=DENSE_BN_SIZE,
        compression=DENSE_COMPRESSION,
        use_concat=True,
    ):
        super().__init__()
        self.use_concat = use_concat

        stages = OrderedDict()
        stages["stem"] = nn.Sequential(nn.Conv2d(3, stem_width, kernel_size=3, padding=1, bias=False))

        channels = stem_width
        for block_index, num_layers in enumerate(layers_per_block, start=1):
            block = DenseBlock(num_layers, channels, growth_rate, bn_size, concat=use_concat)
            stages[f"block{block_index}"] = block
            channels = block.out_channels
            if block_index < len(layers_per_block):
                out_channels = int(channels * compression)
                stages[f"trans{block_index}"] = Transition(channels, out_channels)
                channels = out_channels

        stages["gap"] = nn.Sequential(nn.BatchNorm2d(channels), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        stages["fc"] = nn.Linear(channels, num_classes)
        self.stages = nn.ModuleDict(stages)

    @property
    def first_conv(self):
        return self.stages["stem"][0]

    def forward(self, x):
        for stage in self.stages.values():
            x = stage(x)
        return x


def build_densenet_mini():
    return DenseNetMini(use_concat=True)


def build_noconcat_mini():
    return DenseNetMini(
        stem_width=NOCONCAT_WIDTH,
        growth_rate=NOCONCAT_WIDTH,
        layers_per_block=DENSE_LAYERS_PER_BLOCK,
        bn_size=DENSE_BN_SIZE,
        compression=1.0,
        use_concat=False,
    )


class ConvBNReLU(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding=0):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class InceptionModule(nn.Module):
    def __init__(self, in_channels, c1, c3_reduce, c3, c5_reduce, c5, pool_proj, use_reduce=True):
        super().__init__()
        self.use_reduce = use_reduce
        self.branch1 = ConvBNReLU(in_channels, c1, 1)
        if use_reduce:
            self.branch3 = nn.Sequential(ConvBNReLU(in_channels, c3_reduce, 1), ConvBNReLU(c3_reduce, c3, 3, padding=1))
            self.branch5 = nn.Sequential(ConvBNReLU(in_channels, c5_reduce, 1), ConvBNReLU(c5_reduce, c5, 5, padding=2))
        else:
            self.branch3 = ConvBNReLU(in_channels, c3, 3, padding=1)
            self.branch5 = ConvBNReLU(in_channels, c5, 5, padding=2)
        self.branch_pool = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1), ConvBNReLU(in_channels, pool_proj, 1)
        )
        self.branch_channels = (c1, c3, c5, pool_proj)
        self.out_channels = c1 + c3 + c5 + pool_proj

    def forward(self, x):
        return torch.cat([self.branch1(x), self.branch3(x), self.branch5(x), self.branch_pool(x)], dim=1)


class InceptionMini(nn.Module):
    def __init__(self, modules_cfg=INCEPTION_MODULES, stem=INCEPTION_STEM, use_reduce=True, num_classes=NUM_CLASSES):
        super().__init__()
        self.use_reduce = use_reduce

        stages = OrderedDict()
        stages["stem"] = nn.Sequential(ConvBNReLU(3, stem[0], 3, padding=1), ConvBNReLU(stem[0], stem[1], 3, padding=1))
        channels = stem[1]
        for index, cfg in enumerate(modules_cfg, start=1):
            module = InceptionModule(channels, *cfg, use_reduce=use_reduce)
            stages[f"inception{index}"] = module
            channels = module.out_channels
            if index < len(modules_cfg):
                stages[f"pool{index}"] = nn.MaxPool2d(kernel_size=2, stride=2)
        stages["gap"] = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
        stages["fc"] = nn.Linear(channels, num_classes)
        self.stages = nn.ModuleDict(stages)

    @property
    def first_conv(self):
        return self.stages["stem"][0].conv

    def forward(self, x):
        for stage in self.stages.values():
            x = stage(x)
        return x


def scale_modules(modules_cfg, factor):
    return [tuple(max(4, int(round(c * factor / 4)) * 4) for c in cfg) for cfg in modules_cfg]


def build_inception_mini():
    return InceptionMini(INCEPTION_MODULES, INCEPTION_STEM, use_reduce=True)


def build_noreduce_mini():
    return InceptionMini(INCEPTION_MODULES, INCEPTION_STEM, use_reduce=False)
