"""Variable-rate reconstruction-first model, derived from public MASCN/MDAN layers.
Not checkpoint-compatible with previous variable-rate run. Physical CBR = u/384.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
import orig_face_mascn as fm
import orig_face_mdan as fd
import full_repro as r

UNITS=(1,2,4,8,16,24,36,48,64,96,132,172)
SNRS=(-6,-3,0,3,10,18)
GROUPS=r.GROUPS
TARGETS=r.FACE_TARGETS

def cbr(u): return u/384.

def per_image_norm(net):
    # Match train/eval semantics and never update running buffers during evaluation.
    for m in net.modules():
        if isinstance(m,nn.InstanceNorm2d):
            m.track_running_stats=False; m.running_mean=None; m.running_var=None
    return net

class AF2(nn.Module):
    def __init__(self,dim):
        super().__init__(); self.fc=nn.Sequential(nn.Linear(dim+2,dim//2),nn.ReLU(),nn.Linear(dim//2,dim),nn.Sigmoid())
    def forward(self,x,cond):
        a=self.fc(torch.cat([x.mean((2,3)),cond.to(x.dtype)],1)); return x*a[:,:,None,None]

class VariableCodec(nn.Module):
    def __init__(self,width=64):
        super().__init__()
        # 5 target attributes, 1 explicit edit flag, 2 rate/SNR condition planes.
        self.encoder=fm.Encoder(width,8,3,1)
        self.decoder=fm.Decoder(48,width*4,3)
        for net in (self.encoder,self.decoder):
            for i,l in enumerate(net.layers):
                if isinstance(l,fm.AF_block): net.layers[i]=AF2(l.fc2.out_features)
        # Linear transmitted bottleneck preserves signed features. No decoder entry
        # instance normalization, which could erase absolute latent scale cues.
        self.encoder.layers[-2]=nn.Identity(); self.encoder.layers[-1]=nn.Identity()
        self.decoder.layers[1]=nn.Identity()
        per_image_norm(self)
        self.register_buffer('coordinates',torch.arange(192).view(1,192,1,1),persistent=False)
    def channel(self,z,units,snr,noise=True):
        # 48 x 32 x 32 -> 192 x 16 x 16. Each plane = 256 real / 128 complex uses.
        # Only active planes are transmitted. Unit real power -> complex power 2;
        # per-real AWGN variance 10^(-SNR/10) -> complex SNR as specified.
        p=F.pixel_unshuffle(z.float(),2)
        u=units.reshape(-1,1,1,1).long()
        mask=self.coordinates<u
        active=p*mask
        count=u.float()*p.shape[-1]*p.shape[-2]
        scale=(count/active.square().sum((1,2,3),keepdim=True).clamp_min(1e-12)).sqrt()
        active=active*scale
        if noise:
            active=active+torch.randn_like(active)*mask*10**(-snr.float().reshape(-1,1,1,1)/20)
        return F.pixel_shuffle(active,2).to(z.dtype)
    def forward(self,x,units,snr,target=None,noise=True):
        b=len(x); snr=snr.float().reshape(b,1); units=units.reshape(b,1)
        cond=torch.cat((units.float().log()/math.log(max(UNITS)),(snr+6)/33),1)
        # Identity transmission receives NO ground-truth attribute side information.
        if target is None: attr=x.new_zeros(b,6)
        else: attr=torch.cat((target.to(x.dtype),x.new_ones(b,1)),1)
        extra=torch.cat((attr,cond.to(x.dtype)),1)[:,:,None,None].expand(-1,-1,x.shape[2],x.shape[3])
        z=torch.cat((x,extra),1)
        for l in self.encoder.layers: z=l(z,cond) if isinstance(l,AF2) else l(z)
        z=self.channel(z,units,snr,noise)
        for l in self.decoder.layers: z=l(z,cond) if isinstance(l,AF2) else l(z)
        return z

class Critic(fd.Discriminator):
    def __init__(self,width=64):
        super().__init__(128,width,5,6)
        self.prg=nn.Conv2d(self.conv2.in_channels,5,kernel_size=2,bias=False)
    def forward(self,x):
        h=self.main(x); return self.conv1(h),self.conv2(h).flatten(1),self.prg(h).flatten(1)

def mdan(width=64): return per_image_norm(fd.Generator(width,5,6))

def sample_conditions(batch,device):
    # 60% low-rate stratum (first 6 units), 40% remaining; independent SNR.
    # 50% low SNR (-6..3), 50% higher (4..27). Uniform within each stratum.
    a=torch.tensor(UNITS,device=device)
    low=torch.rand(batch,device=device)<.6
    k=torch.where(low,torch.randint(0,6,(batch,),device=device),torch.randint(6,len(UNITS),(batch,),device=device))
    low_snr=torch.rand(batch,device=device)<.5
    snr=torch.where(low_snr,torch.randint(-6,4,(batch,),device=device),torch.randint(4,28,(batch,),device=device)).float()
    return a[k],snr

def task_weight(units,snr,cap):
    # Strongest only where both channel uses and channel quality are low.
    # At >=18 dB or maximum rate the extra task objective is zero.
    h_r=(1-units.float().log()/math.log(max(UNITS))).clamp(0,1)
    h_s=((18-snr.float())/24).clamp(0,1)
    return cap*h_r*h_s

def bce_per(logits,y): return F.binary_cross_entropy_with_logits(logits,y,reduction='none').mean(1)

def mse_per(a,b): return ((a.float()-b.float())/2).square().flatten(1).mean(1)
def l1_per(a,b): return ((a.float()-b.float())/2).abs().flatten(1).mean(1)

def loss_rec(pred,x,u,snr,perceptual,lpips_n,lpips_weight=2.,mult=1.):
    # Direct reconstruction is always the main objective. Extra pixel emphasis
    # at large rates and perceptual emphasis at small rates/low SNR.
    high=(u.float().log()/math.log(max(UNITS))).clamp(0,1)
    mse=mse_per(pred,x); l1=l1_per(pred,x)
    n=min(lpips_n,len(x)); lp=perceptual(pred[:n].float(),x[:n].float()).reshape(n,-1).mean(1)
    hard=1-high[:n]*((snr[:n]+6)/33).clamp(0,1)
    weighted_lp=(lp*(1+hard)).mean()
    total=mult*((40+40*high)*mse+10*l1).mean()+mult*lpips_weight*weighted_lp
    return total,{'direct_mse':float(mse.detach().mean()),'direct_l1':float(l1.detach().mean()),'direct_lpips':float(lp.detach().mean()),'direct_weighted':float(total.detach())}
