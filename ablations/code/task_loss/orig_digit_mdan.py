# Extracted from the user-provided repository, commit f68a443cfe0d892586a4f71d36ad15a535b020d9.
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.autograd import Function

def starGAN_conv_block(c_in, c_out, k_size=4, stride=2, pad=1, use_bn=True, transpose=False):
    module = []
    if transpose:
        module.append(nn.ConvTranspose2d(c_in, c_out, k_size, stride, pad, bias=not use_bn))
    else:
        module.append(nn.Conv2d(c_in, c_out, k_size, stride, pad, bias=not use_bn))
    if use_bn:
        module.append(nn.BatchNorm2d(c_out))
    return nn.Sequential(*module)

class starGAN_ResBlock(nn.Module):
    def __init__(self, channels):
        super(starGAN_ResBlock, self).__init__()
        self.conv1 = starGAN_conv_block(channels, channels, k_size=3, stride=1, pad=1, use_bn=True)
        self.conv2 = starGAN_conv_block(channels, channels, k_size=3, stride=1, pad=1, use_bn=True)

    def __call__(self, x):
        x = F.relu(self.conv1(x))
        return x + self.conv2(x)

# Modified starGAN_Discriminator
class starGAN_Discriminator(nn.Module):
    def __init__(self, channels=3, num_domains=5, num_classes=10, image_size=32, conv_dim=64):
        super(starGAN_Discriminator, self).__init__()
        self.conv1 = starGAN_conv_block(channels, conv_dim, use_bn=False)
        self.conv2 = starGAN_conv_block(conv_dim, conv_dim * 2, use_bn=False)
        self.conv3 = starGAN_conv_block(conv_dim * 2, conv_dim * 4, use_bn=False)
        self.conv4 = starGAN_conv_block(conv_dim * 4, conv_dim * 8, use_bn=False)

        self.gan = starGAN_conv_block(conv_dim * 8, 1, k_size=3, stride=1, pad=1, use_bn=False)
        self.cls = starGAN_conv_block(conv_dim * 8, num_domains, k_size=image_size//16, stride=1, pad=0, use_bn=False)
        self.label_cls = starGAN_conv_block(conv_dim * 8, num_classes, k_size=image_size//16, stride=1, pad=0, use_bn=False)

        # Initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                nn.init.normal_(m.weight, 0.0, 0.02)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight.data, 1.0, 0.02)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        alpha = 0.01
        x = F.leaky_relu(self.conv1(x), alpha)
        x = F.leaky_relu(self.conv2(x), alpha)
        x = F.leaky_relu(self.conv3(x), alpha)
        x = F.leaky_relu(self.conv4(x), alpha)
        gan_out = self.gan(x)
        cls_out = self.cls(x)
        label_cls_out = self.label_cls(x)

        return gan_out, cls_out.squeeze(), label_cls_out.squeeze()

class starGAN_Generator(nn.Module): # 원본_64
    def __init__(self, in_channels=3, num_domains=5, image_size=32, out_channels=3, conv_dim=64):
        super(starGAN_Generator, self).__init__()
        self.image_size = image_size
        self.embed_layer = nn.Embedding(num_domains, image_size**2)

        self.conv1 = starGAN_conv_block(in_channels+1, conv_dim, k_size=5, stride=1, pad=2, use_bn=True) # 64
        self.conv2 = starGAN_conv_block(conv_dim, conv_dim * 2, k_size=4, stride=2, pad=1, use_bn=True) #  64 * 2
        self.conv3 = starGAN_conv_block(conv_dim * 2, conv_dim * 4, k_size=4, stride=2, pad=1, use_bn=True) # 64 *4 = 256
        self.res4 = starGAN_ResBlock(conv_dim * 4)
        self.res5 = starGAN_ResBlock(conv_dim * 4)
        self.res6 = starGAN_ResBlock(conv_dim * 4)
        self.tconv7 = starGAN_conv_block(conv_dim * 4, conv_dim * 2, k_size=4, stride=2, pad=1, use_bn=True, transpose=True)
        self.tconv8 = starGAN_conv_block(conv_dim * 2, conv_dim, k_size=4, stride=2, pad=1, use_bn=True, transpose=True)
        self.conv9 = starGAN_conv_block(conv_dim, out_channels, k_size=5, stride=1, pad=2, use_bn=False)

        # Initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                nn.init.normal_(m.weight, 0.0, 0.02)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight.data, 1.0, 0.02)
                nn.init.constant_(m.bias, 0)

    def forward(self, x, target_dm=None):
        if target_dm is None:
            target_dm = torch.ones(x.shape[0])
        target_dm = target_dm.long()
        embed = self.embed_layer(target_dm).reshape([-1, 1, self.image_size, self.image_size])
        x = torch.cat((x, embed), dim=1)
        #[3, 32, 32] + [1, 32, 32] = [4, 32, 32]
        x = F.relu(self.conv1(x)) # [64,32,32]
        x = F.relu(self.conv2(x))  # [128,16,16]
        x = F.relu(self.conv3(x))# [256, 8, 8]
        x = F.relu(self.res4(x))  # [256, 8, 8]
        x = F.relu(self.res5(x))  # [256, 8, 8]
        x = F.relu(self.res6(x))  # [256, 8, 8]
        x = F.relu(self.tconv7(x)) # [128,16,16]
        x = F.relu(self.tconv8(x))  # [64,32,32]
        x = torch.tanh(self.conv9(x))  # [3,32,32]
        return x

