"""Sionna 2.2 PHY bridge for the exact RF-v1 checkpoint architecture.
Data REs only; perfect receiver CSI for fading; no pilot/CP/guard overhead.
The dense padded tensor is a computational representation of a variable-length prefix.
"""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F


def setup_sionna(device):
    from importlib.metadata import version, PackageNotFoundError
    import sionna
    from sionna.phy import config
    v=getattr(sionna,'__version__',None)
    if v is None:
        for pkg in ('sionna-no-rt','sionna'):
            try:v=version(pkg);break
            except PackageNotFoundError:pass
    if not str(v).startswith('2.2.'):
        raise RuntimeError(f'Expected Sionna 2.2.x PyTorch API, got {v}; install sionna-no-rt==2.2.0 in isolated environment.')
    config.device=str(device); config.precision='single';config.seed=2026
    return str(v)


def seed_phy(seed):
    from sionna.phy import config
    config.seed=int(seed)%(2**32)


def pack(z,units):
    p=F.pixel_unshuffle(z.float(),2);b,planes,h,w=p.shape
    if planes!=192 or h!=16 or w!=16:raise ValueError(f'Unexpected latent shape {tuple(p.shape)}; only RF-v1 128x128 is supported')
    u=units.reshape(b,1,1,1).long();mask=torch.arange(192,device=z.device).view(1,-1,1,1)<u
    a=p*mask
    a=a*(u.float()*h*w/a.square().sum((1,2,3),keepdim=True).clamp_min(1e-12)).sqrt()
    symbols=torch.view_as_complex(a.reshape(b,192,128,2).contiguous())
    return symbols,mask.reshape(b,192,1)


def unpack(symbols,mask,dtype):
    real=torch.view_as_real((symbols*mask).resolve_conj()).reshape(len(symbols),192,16,16)
    return F.pixel_shuffle(real,2).to(dtype)


class SymbolAdapter(nn.Module):
    """Receiver-only residual on each IQ pair; initially exactly zero.
    Inputs are equalized IQ, log(1+effective SNR), log rate, nominal SNR.
    CSI is receiver side information, not transmitted by the semantic encoder.
    """
    def __init__(self,width=24):
        super().__init__(); self.net=nn.Sequential(nn.Linear(5,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,2));nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,x,reliability,u,s):
        b=len(x); r=u.float().reshape(b,1,1).log()/math.log(172); sn=(s.float().reshape(b,1,1)+6)/33
        a=torch.stack((x.real,x.imag,reliability.expand_as(x.real),r.expand_as(x.real),sn.expand_as(x.real)),dim=-1)
        d=self.net(a).contiguous();return x+torch.view_as_complex(d)


class PHY(nn.Module):
    def __init__(self,mode,device,adapter=True):
        super().__init__();self.mode=mode; self.adapter=SymbolAdapter().to(device) if adapter else None
        from sionna.phy.channel import AWGN, GenerateFlatFadingChannel, ApplyFlatFadingChannel, ApplyOFDMChannel, subcarrier_frequencies, cir_to_ofdm_channel
        from sionna.phy.channel.tr38901 import TDL
        self.awgn=AWGN(device=str(device))
        if mode=='flat':
            self.flat_gen=GenerateFlatFadingChannel(1,1,device=str(device));self.flat_apply=ApplyFlatFadingChannel(device=str(device))
        if mode=='tdl':
            self.tdl=TDL(model='A',delay_spread=300e-9,carrier_frequency=3.5e9,min_speed=0.,max_speed=0.,num_rx_ant=1,num_tx_ant=1,device=str(device))
            self.ofdm=ApplyOFDMChannel(device=str(device)); self.freq=subcarrier_frequencies(128,60e3,device=str(device));self.cir_to_freq=cir_to_ofdm_channel
    def forward(self,z,u,s,noise=True,enable_adapter=True,force_mode=None):
        x,mask=pack(z,u);b=len(x);mode=force_mode or self.mode
        # Native model Es=2; real variance=10^(-SNR/10), so complex variance=2*that.
        no=2*10**(-s.float().reshape(b,1,1)/10)
        if not noise:return unpack(x,mask,z.dtype)
        if mode=='awgn':
            y=self.awgn(x,no);h=torch.ones((b,1,1),device=x.device,dtype=x.dtype)
        elif mode=='flat':
            h=self.flat_gen(b).reshape(b,1,1)
            # One SISO Rayleigh coefficient per image (block fading).
            y=self.flat_apply(x.reshape(b,-1,1),h.reshape(b,1,1,1),no).reshape_as(x)
        elif mode=='tdl':
            # Static 3GPP TDL-A, 128 subcarriers, 60 kHz SCS; one channel
            # realization per image, repeated over OFDM symbols. Perfect CSI.
            a,tau=self.tdl(batch_size=b,num_time_steps=1,sampling_frequency=60e3)
            hf=self.cir_to_freq(self.freq,a,tau,normalize=False)
            h=hf[:,0,0,0,0,:,:]  # [B,1,128]
            y=self.ofdm(x[:,None,None,:,:],hf,no.reshape(b,1,1,1,1))[:,0,0,:,:]
        else:raise ValueError(mode)
        # SISO linear MMSE with Es=2. AWGN remains exactly native (no shrinkage).
        if mode!='awgn':y=h.conj()*y/(h.abs().square()+no/2).clamp_min(1e-12)
        y=y*mask
        if self.adapter is not None and enable_adapter and mode!='awgn':
            rel=torch.log1p(2*h.abs().square()/no.clamp_min(1e-12))/8
            y=self.adapter(y,rel,u,s)*mask
        return unpack(y,mask,z.dtype)


class Adapted(nn.Module):
    """Reuses every encoder/decoder weight. Reimplements only exact RF-v1 forward wiring."""
    def __init__(self,base,mode,device):
        super().__init__();self.base=base;self.phy=PHY(mode,device)
        self.base.requires_grad_(False)
    def encode(self,x,u,s,target):
        from rf_models import AF2
        b=len(x);cond=torch.cat((u.reshape(b,1).float().log()/math.log(172),(s.reshape(b,1).float()+6)/33),1)
        attr=x.new_zeros(b,6) if target is None else torch.cat((target.to(x.dtype),x.new_ones(b,1)),1)
        extra=torch.cat((attr,cond.to(x.dtype)),1)[:,:,None,None].expand(-1,-1,x.shape[2],x.shape[3]);z=torch.cat((x,extra),1)
        for l in self.base.encoder.layers:z=l(z,cond) if isinstance(l,AF2) else l(z)
        return z,cond
    def decode(self,z,cond):
        from rf_models import AF2
        for l in self.base.decoder.layers:z=l(z,cond) if isinstance(l,AF2) else l(z)
        return z
    def forward(self,x,u,s,target=None,noise=True,adapter=True,force_mode=None):
        z,cond=self.encode(x,u,s,target)
        z=self.phy(z,u,s,noise,adapter,force_mode)
        return self.decode(z,cond)
    def select_trainable(self,stage):
        from rf_models import AF2
        self.requires_grad_(False); self.phy.adapter.requires_grad_(True)
        # RX AFs only; TX stays frozen at every stage.
        if stage>=2:
            for l in self.base.decoder.layers:
                if isinstance(l,AF2):l.requires_grad_(True)
        if stage>=3:
            for l in list(self.base.decoder.layers)[-4:]:l.requires_grad_(True)
        self.eval() # no normalization/dropout state changes; gradients still enabled.
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    def transferable(self):
        # Save only receiver changes plus adapter (encoder never changes).
        return {'decoder':self.base.decoder.state_dict(),'adapter':self.phy.adapter.state_dict()}
    def restore(self,state):
        self.base.decoder.load_state_dict(state['decoder'],strict=True);self.phy.adapter.load_state_dict(state['adapter'],strict=True)
