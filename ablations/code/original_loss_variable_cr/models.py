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
        conv_dim2 = int(48 * CR)  # internal width multiplier, not actual paper CR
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



class VariableMASCN(nn.Module):
    """Original CelebA encoder/decoder, enlarged only at the bottleneck.
    The decoder knows the allocated symbol budget; no untransmitted values or noise.
    SNR is Es/N0 with average complex transmit energy 2 (real-coordinate power 1).
    """
    image_size=128
    n=3*128*128
    capacity=96
    def __init__(self, width=64, repeats=3):
        super().__init__()
        self.encoder=Encoder(width,5,repeats,CR=2)
        self.decoder=Decoder(96,width*4,repeats)
    def forward(self,x,snr,c,k,return_info=False,noise_generator=None):
        k=int(k)
        if not 1<=k<=self.n:raise ValueError('k outside physical symbol capacity')
        if tuple(x.shape[1:])!=(3,128,128):raise ValueError('Expected RGB 128x128')
        snr=snr.reshape(-1,1).expand(len(x),1)
        z=self.encoder(torch.cat((x,c[:,:,None,None].expand(-1,-1,128,128)),1),snr)
        if z.shape[1:]!=(96,32,32):raise RuntimeError('Unexpected bottleneck')
        active=z.flatten(1)[:,:2*k].float()
        power=active.square().mean(1,keepdim=True)
        tx=active/power.clamp_min(1e-12).sqrt()
        # Pair adjacent real coordinates into one complex channel use. Each real
        # noise coordinate has variance 1/gamma, so Es/N0=gamma for Es=2.
        noise=torch.randn(tx.shape,device=tx.device,dtype=tx.dtype,generator=noise_generator)*torch.pow(10.,-snr.float()/20)
        rx=tx+noise
        decoded=self.decoder(F.pad(rx,(0,2*self.n-2*k)).reshape_as(z).to(z.dtype),snr)
        if return_info:
            return decoded,{'k':k,'actual_cr':k/self.n,'tx_es':tx.square().sum(1)/k,'noise_power_complex':noise.square().sum(1)/k,'zero_energy':(power[:,0]<=1e-12)}
        return decoded

class PragmaticD(Discriminator):
    # Notebook's MASCN loop expects a third output; the published D only has two.
    # Independent attribute head, as in the earlier clean-room implementation.
    def __init__(self,width=64):
        super().__init__(128,width,5,6)
        self.prg=nn.Conv2d(self.conv2.in_channels,5,kernel_size=2,bias=False)
    def forward(self,x):
        h=self.main(x)
        return self.conv1(h),self.conv2(h).flatten(1),self.prg(h).flatten(1)

class Evaluator(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import resnet18
        self.net=resnet18(weights=None,num_classes=5)
    def forward(self,x):return self.net(x)

ATTRS=('Black_Hair','Blond_Hair','Brown_Hair','Male','Young')
TARGETS=('Identity','Black_Hair','Blond_Hair','Gender','Age')
def target_labels(y,t):
    z=y.clone()
    if t==0:return z,None
    col=(0,1,3,4)[t-1]
    if t in (1,2):z[:,:3]=0;z[:,col]=1
    else:z[:,col]=1-z[:,col]
    return z,col

def bce_domain(z,y):return F.binary_cross_entropy_with_logits(z,y,reduction='sum')/len(y)
def gp(real,fake,d):
    a=torch.rand(len(real),1,1,1,device=real.device)
    h=(a*real+(1-a)*fake.detach()).requires_grad_(True)
    out=d(h)[0]
    grad=torch.autograd.grad(out,h,torch.ones_like(out),create_graph=True,only_inputs=True)[0]
    return (grad.flatten(1).norm(2,dim=1)-1).square().mean()

def gan_step(g,d,go,do,x,y,snr,k,step,n_critic=5):
    # Eq. (14)-(15): pragmatic D on real labels, G on requested target.
    # Unlike the notebook's ambiguous loop, do not penalize target logits for
    # simultaneously matching original and target attributes.
    target=y[torch.randperm(len(y),device=y.device)]
    with torch.no_grad():fake=g(x,snr,target,k)
    r=d(x);f=d(fake)
    dl_adv=-r[0].mean()+f[0].mean();dl_cls=bce_domain(r[1],y)
    dl_prg=F.binary_cross_entropy_with_logits(r[2],y);dl_gp=gp(x,fake,d)
    dl=dl_adv+dl_cls+dl_prg+10*dl_gp
    if not torch.isfinite(dl):raise FloatingPointError('Nonfinite discriminator loss')
    do.zero_grad(set_to_none=True);dl.backward();do.step()
    row={n:float(v.detach()) for n,v in [('d',dl),('d_adv',dl_adv),('d_cls',dl_cls),('d_prg',dl_prg),('d_gp',dl_gp)]}
    if step%n_critic==0:
        d.requires_grad_(False)
        fake=g(x,snr,target,k);f=d(fake);cycle=g(fake,snr,y,k)
        ga=-f[0].mean();gc=bce_domain(f[1],target);gr=F.l1_loss(cycle,x);gt=F.binary_cross_entropy_with_logits(f[2],target)
        gl=ga+gc+10*gr+gt
        if not torch.isfinite(gl):raise FloatingPointError('Nonfinite generator loss')
        go.zero_grad(set_to_none=True);gl.backward();go.step();d.requires_grad_(True)
        row.update({n:float(v.detach()) for n,v in [('g',gl),('g_adv',ga),('g_cls',gc),('g_rec',gr),('g_prg',gt)]})
    return row
