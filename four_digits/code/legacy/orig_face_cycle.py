# Extracted from the user-provided repository, commit f68a443cfe0d892586a4f71d36ad15a535b020d9.
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.autograd import Function

class ResidualBlock(nn.Module):
    """Residual Block with instance normalization."""
    def __init__(self, dim_in, dim_out):
        super(ResidualBlock, self).__init__()
        self.main = nn.Sequential(
            nn.Conv2d(dim_in, dim_out, kernel_size=3, stride=1, padding=1, bias=False),
            nn.InstanceNorm2d(dim_out, affine=True, track_running_stats=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim_out, dim_out, kernel_size=3, stride=1, padding=1, bias=False),
            nn.InstanceNorm2d(dim_out, affine=True, track_running_stats=True))

    def forward(self, x):
        return x + self.main(x)


class Generator(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, conv_dim=64):
        super(Generator, self).__init__()

        self.down_conv = nn.Sequential(
            nn.Conv2d(in_channels, conv_dim, kernel_size=7, stride=1, padding=3, bias=False),
            nn.InstanceNorm2d(conv_dim, affine=True, track_running_stats=True),
            nn.ReLU(inplace=True),

            nn.Conv2d(conv_dim, conv_dim * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(conv_dim * 2, affine=True, track_running_stats=True),
            nn.ReLU(inplace=True),

            nn.Conv2d(conv_dim * 2, conv_dim * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(conv_dim * 4, affine=True, track_running_stats=True),
            nn.ReLU(inplace=True),
        )

        self.bottle_neck = nn.Sequential(
            ResidualBlock(conv_dim * 4, conv_dim * 4),
            ResidualBlock(conv_dim * 4, conv_dim * 4),
            ResidualBlock(conv_dim * 4, conv_dim * 4),
            ResidualBlock(conv_dim * 4, conv_dim * 4),
            ResidualBlock(conv_dim * 4, conv_dim * 4),
        )

        self.up_conv = nn.Sequential(
            nn.ConvTranspose2d(conv_dim * 4, conv_dim * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(conv_dim * 2, affine=True, track_running_stats=True),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(conv_dim * 2, conv_dim, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(conv_dim, affine=True, track_running_stats=True),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(conv_dim, out_channels, kernel_size=7, stride=1, padding=3, bias=False),
            nn.Tanh(),
        )

    def forward(self, x):
        x = self.down_conv(x)
        x = self.bottle_neck(x)
        x = self.up_conv(x)

        return x


class Discriminator(nn.Module):
    def __init__(self,  in_channels=3, image_size=128, conv_dim=64):
        super(Discriminator, self).__init__()

        self.main_conv = nn.Sequential(
            nn.Conv2d(in_channels, conv_dim, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.01),

            nn.Conv2d(conv_dim, conv_dim * 2, kernel_size=4, stride=2, padding=1, bias=False), #1
            nn.LeakyReLU(0.01),

            nn.Conv2d(conv_dim * 2, conv_dim * 4, kernel_size=4, stride=2, padding=1, bias=False), #2
            nn.LeakyReLU(0.01),

            nn.Conv2d(conv_dim * 4, conv_dim * 8, kernel_size=4, stride=1, padding=1, bias=False), #3
            nn.LeakyReLU(0.01),

            nn.Conv2d(conv_dim * 8, conv_dim * 16, kernel_size=4, stride=1, padding=1, bias=False), #4
            nn.LeakyReLU(0.01),

            nn.Conv2d(conv_dim * 16, conv_dim * 32, kernel_size=4, stride=1, padding=1, bias=False), #5
            nn.LeakyReLU(0.01),

            nn.Conv2d(conv_dim * 32, conv_dim * 64, kernel_size=4, stride=1, padding=1, bias=False), #6
            nn.LeakyReLU(0.01),
        )

        kernel_size = int(image_size / np.power(2, 6))
        self.out = nn.Conv2d(conv_dim * 64, 1, kernel_size=kernel_size, stride=1, padding=0, bias=False)

    def forward(self, x):
        x = self.main_conv(x)
        x = self.out(x)

        return x

