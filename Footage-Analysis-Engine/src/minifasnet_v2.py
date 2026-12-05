# Copyright 2020 Minivision
# Adapted from MiniFASNet.py in Silent-Face-Anti-Spoofing.
# Modified for this attendance system. Licensed under Apache-2.0; see
# MINIFASNET-LICENSE.txt.

from __future__ import annotations

import torch
from torch import nn


KEEP: list[int] = [
    32, 32, 103, 103, 64, 13, 13, 64, 13, 13, 64, 13, 13, 64,
    13, 13, 64, 231, 231, 128, 231, 231, 128, 52, 52, 128, 26,
    26, 128, 77, 77, 128, 26, 26, 128, 26, 26, 128, 308, 308,
    128, 26, 26, 128, 26, 26, 128, 512, 512,
]


class ConvBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel: tuple[int, int] = (1, 1),
        stride: tuple[int, int] = (1, 1),
        padding: tuple[int, int] = (0, 0),
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.prelu = nn.PReLU(out_channels)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.prelu(self.bn(self.conv(value)))


class LinearBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel: tuple[int, int] = (1, 1),
        stride: tuple[int, int] = (1, 1),
        padding: tuple[int, int] = (0, 0),
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.bn(self.conv(value))


class DepthWise(nn.Module):
    def __init__(
        self,
        first: tuple[int, int],
        depthwise: tuple[int, int],
        project: tuple[int, int],
        residual: bool = False,
        kernel: tuple[int, int] = (3, 3),
        stride: tuple[int, int] = (2, 2),
        padding: tuple[int, int] = (1, 1),
    ) -> None:
        super().__init__()
        first_in, first_out = first
        depth_in, depth_out = depthwise
        project_in, project_out = project
        self.conv = ConvBlock(first_in, first_out)
        self.conv_dw = ConvBlock(
            depth_in,
            depth_out,
            kernel=kernel,
            stride=stride,
            padding=padding,
            groups=depth_in,
        )
        self.project = LinearBlock(project_in, project_out)
        self.residual = residual

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        shortcut = value
        projected = self.project(self.conv_dw(self.conv(value)))
        return shortcut + projected if self.residual else projected


class Residual(nn.Module):
    def __init__(
        self,
        first: list[tuple[int, int]],
        depthwise: list[tuple[int, int]],
        project: list[tuple[int, int]],
        num_blocks: int,
        kernel: tuple[int, int] = (3, 3),
        stride: tuple[int, int] = (1, 1),
        padding: tuple[int, int] = (1, 1),
    ) -> None:
        super().__init__()
        if not (len(first) == len(depthwise) == len(project) == num_blocks):
            raise ValueError(
                "Residual block channel specs must all match num_blocks length"
            )
        self.model = nn.Sequential(
            *[
                DepthWise(
                    first[i],
                    depthwise[i],
                    project[i],
                    residual=True,
                    kernel=kernel,
                    stride=stride,
                    padding=padding,
                )
                for i in range(num_blocks)
            ]
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.model(value)


class Flatten(nn.Module):
    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value.reshape(value.size(0), -1)


class MiniFASNet(nn.Module):
    def __init__(
        self,
        keep: list[int],
        embedding_size: int = 128,
        conv6_kernel: tuple[int, int] = (5, 5),
        drop_p: float = 0.2,
        num_classes: int = 3,
        img_channel: int = 3,
    ) -> None:
        super().__init__()
        if len(keep) < 49:
            raise ValueError(f"KEEP must have at least 49 channel widths, got {len(keep)}")
        if embedding_size <= 0 or num_classes <= 0 or img_channel <= 0:
            raise ValueError("embedding_size, num_classes, and img_channel must be > 0")
        if not (0.0 <= drop_p < 1.0):
            raise ValueError("drop_p must be in [0.0, 1.0)")

        self.embedding_size = embedding_size
        self.conv1 = ConvBlock(
            img_channel, keep[0], kernel=(3, 3), stride=(2, 2), padding=(1, 1)
        )
        self.conv2_dw = ConvBlock(
            keep[0], keep[1], kernel=(3, 3), padding=(1, 1), groups=keep[1]
        )

        self.conv_23 = DepthWise((keep[1], keep[2]), (keep[2], keep[3]), (keep[3], keep[4]))
        self.conv_3 = Residual(
            [
                (keep[4], keep[5]),
                (keep[7], keep[8]),
                (keep[10], keep[11]),
                (keep[13], keep[14]),
            ],
            [
                (keep[5], keep[6]),
                (keep[8], keep[9]),
                (keep[11], keep[12]),
                (keep[14], keep[15]),
            ],
            [
                (keep[6], keep[7]),
                (keep[9], keep[10]),
                (keep[12], keep[13]),
                (keep[15], keep[16]),
            ],
            num_blocks=4,
            stride=(1, 1),
        )
        self.conv_34 = DepthWise(
            (keep[16], keep[17]), (keep[17], keep[18]), (keep[18], keep[19])
        )
        self.conv_4 = Residual(
            [
                (keep[19], keep[20]),
                (keep[22], keep[23]),
                (keep[25], keep[26]),
                (keep[28], keep[29]),
                (keep[31], keep[32]),
                (keep[34], keep[35]),
            ],
            [
                (keep[20], keep[21]),
                (keep[23], keep[24]),
                (keep[26], keep[27]),
                (keep[29], keep[30]),
                (keep[32], keep[33]),
                (keep[35], keep[36]),
            ],
            [
                (keep[21], keep[22]),
                (keep[24], keep[25]),
                (keep[27], keep[28]),
                (keep[30], keep[31]),
                (keep[33], keep[34]),
                (keep[36], keep[37]),
            ],
            num_blocks=6,
            stride=(1, 1),
        )
        self.conv_45 = DepthWise(
            (keep[37], keep[38]), (keep[38], keep[39]), (keep[39], keep[40])
        )
        self.conv_5 = Residual(
            [(keep[40], keep[41]), (keep[43], keep[44])],
            [(keep[41], keep[42]), (keep[44], keep[45])],
            [(keep[42], keep[43]), (keep[45], keep[46])],
            num_blocks=2,
            stride=(1, 1),
        )
        self.conv_6_sep = ConvBlock(keep[46], keep[47])
        self.conv_6_dw = LinearBlock(
            keep[47], keep[48], kernel=conv6_kernel, groups=keep[48]
        )
        self.conv_6_flatten = Flatten()
        self.linear = nn.Linear(keep[48], embedding_size, bias=False)
        self.bn = nn.BatchNorm1d(embedding_size)
        self.drop = nn.Dropout(p=drop_p)
        self.prob = nn.Linear(embedding_size, num_classes, bias=False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = self.conv1(value)
        value = self.conv2_dw(value)
        value = self.conv_23(value)
        value = self.conv_3(value)
        value = self.conv_34(value)
        value = self.conv_4(value)
        value = self.conv_45(value)
        value = self.conv_5(value)
        value = self.conv_6_sep(value)
        value = self.conv_6_dw(value)
        value = self.conv_6_flatten(value)
        if self.embedding_size != value.size(1):
            value = self.linear(value)
        value = self.drop(self.bn(value))
        return self.prob(value)


def MiniFASNetV2(
    embedding_size: int = 128,
    conv6_kernel: tuple[int, int] = (5, 5),
    drop_p: float = 0.2,
    num_classes: int = 3,
    img_channel: int = 3,
) -> MiniFASNet:
    return MiniFASNet(
        KEEP,
        embedding_size=embedding_size,
        conv6_kernel=conv6_kernel,
        drop_p=drop_p,
        num_classes=num_classes,
        img_channel=img_channel,
    )