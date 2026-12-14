# Extracted from the user-provided repository, commit f68a443cfe0d892586a4f71d36ad15a535b020d9.
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.autograd import Function

from madeepsc import channel as Channel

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

class Discriminator(nn.Module):
    """Discriminator network with PatchGAN."""
    def __init__(self, image_size=128, conv_dim=64, c_dim=5, repeat_num=6):
        super(Discriminator, self).__init__()
        layers = []
        layers.append(nn.Conv2d(3, conv_dim, kernel_size=4, stride=2, padding=1))
        layers.append(nn.LeakyReLU(0.01))

        curr_dim = conv_dim
        for i in range(1, repeat_num):
            layers.append(nn.Conv2d(curr_dim, curr_dim*2, kernel_size=4, stride=2, padding=1))
            layers.append(nn.LeakyReLU(0.01))
            curr_dim = curr_dim * 2

        kernel_size = int(image_size / np.power(2, repeat_num))
        self.main = nn.Sequential(*layers)
        self.conv1 = nn.Conv2d(curr_dim, 1, kernel_size=3, stride=1, padding=1, bias=False)
        self.conv2 = nn.Conv2d(curr_dim, c_dim, kernel_size=kernel_size, bias=False)

    def forward(self, x):
        h = self.main(x)
        out_src = self.conv1(h)
        out_cls = self.conv2(h)
        return out_src, out_cls.view(out_cls.size(0), out_cls.size(1))

class AF_block(nn.Module):
    def __init__(self, Nin, Nh, No):
        super(AF_block, self).__init__()
        self.fc1 = nn.Linear(Nin+1, Nh)
        self.fc2 = nn.Linear(Nh, No)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
    def forward(self, x, snr):
        # out = F.adaptive_avg_pool2d(x, (1,1))
        # out = torch.squeeze(out)
        # out = torch.cat((out, snr), 1)
        snr = snr.reshape(x.shape[0], 1).to(x.dtype)
        mu = torch.mean(x, (2, 3))
        out = torch.cat((mu, snr), 1)
        out = self.fc1(out)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.sigmoid(out)
        out = out.unsqueeze(2)
        out = out.unsqueeze(3)
        out = out*x
        return out

class Encoder(nn.Module):
    """Encoder network that now accepts SNR for the AF_block."""
    def __init__(self, conv_dim=64, c_dim=5, repeat_num=3, CR=1):
        super(Encoder, self).__init__()
        self.layers = nn.ModuleList()
        conv_dim2 = int(48 * CR)
        self.layers.append(nn.Conv2d(3+c_dim, conv_dim, kernel_size=7, stride=1, padding=3, bias=False))
        self.layers.append(nn.InstanceNorm2d(conv_dim, affine=True, track_running_stats=True))
        self.layers.append(nn.ReLU(inplace=True))

        curr_dim = conv_dim
        for i in range(2):
            self.layers.append(nn.Conv2d(curr_dim, curr_dim*2, kernel_size=4, stride=2, padding=1, bias=False))
            self.layers.append(nn.InstanceNorm2d(curr_dim*2, affine=True, track_running_stats=True))
            self.layers.append(nn.ReLU(inplace=True))
            curr_dim = curr_dim * 2

        for i in range(repeat_num):
            self.layers.append(ResidualBlock(dim_in=curr_dim, dim_out=curr_dim))
            self.layers.append(AF_block(curr_dim, curr_dim //2, curr_dim))

        self.layers.append(nn.Conv2d(curr_dim, conv_dim2, kernel_size=3, stride=1, padding=1, bias=False))
        self.layers.append(nn.InstanceNorm2d(conv_dim2, affine=True, track_running_stats=True))
        self.layers.append(nn.ReLU(inplace=True))

    def forward(self, x, snr):
        for layer in self.layers:
            if isinstance(layer, AF_block):
                x = layer(x, snr)
            else:
                x = layer(x)
        return x

class Decoder(nn.Module):
    """Decoder network that also processes SNR for the AF_block."""
    def __init__(self, conv_dim2=48, curr_dim=256, repeat_num=3):
        super(Decoder, self).__init__()
        self.layers = nn.ModuleList()
        self.layers.append(nn.Conv2d(conv_dim2, curr_dim, kernel_size=3, stride=1, padding=1, bias=False))
        self.layers.append(nn.InstanceNorm2d(curr_dim, affine=True, track_running_stats=True))
        self.layers.append(nn.ReLU(inplace=True))

        for i in range(repeat_num):
            self.layers.append(AF_block(curr_dim, curr_dim //2, curr_dim))
            self.layers.append(ResidualBlock(dim_in=curr_dim, dim_out=curr_dim))

        for i in range(2):
            self.layers.append(nn.ConvTranspose2d(curr_dim, curr_dim//2, kernel_size=4, stride=2, padding=1, bias=False))
            self.layers.append(nn.InstanceNorm2d(curr_dim//2, affine=True, track_running_stats=True))
            self.layers.append(nn.ReLU(inplace=True))
            curr_dim = curr_dim // 2

        self.layers.append(nn.Conv2d(curr_dim, 3, kernel_size=7, stride=1, padding=3, bias=False))
        self.layers.append(nn.Tanh())

    def forward(self, x, snr):
        for layer in self.layers:
            if isinstance(layer, AF_block):
                x = layer(x, snr)
            else:
                x = layer(x)
        return x


class Generator(nn.Module):
    """Generator network with separate encoder and decoder modules that handle SNR."""
    def __init__(self, conv_dim=64, c_dim=5, repeat_num=6, CR=1):
        super(Generator, self).__init__()
        self.CR = CR
        self.encoder = Encoder(conv_dim, c_dim, repeat_num//2, CR)
        self.decoder = Decoder(int(48 * CR), conv_dim*4, repeat_num//2)
        self.flatten = nn.Flatten()

    def forward(self, x, channel_type, snr, c):
        # Replicate spatially and concatenate domain information.
        c = c.view(c.size(0), c.size(1), 1, 1)
        c = c.repeat(1, 1, x.size(2), x.size(3))
        x = torch.cat([x, c], dim=1)

        # Pass through the encoder with SNR.
        x = self.encoder(x, snr)

        # Flatten for channel simulation.
        x = self.flatten(x)
        x = Channel(x, snr, channel_type)  # Assume this is a function that simulates a communication channel.

        # Reshape and pass through the decoder.
        out_size = int(48 * self.CR)
        x = x.view(-1, out_size, 32, 32)  # Ensure dimensions match those expected by the decoder.
        x = self.decoder(x, snr)

        return x


