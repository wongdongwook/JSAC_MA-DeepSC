"""Frozen bit-level Sionna PHY without any channel coding. Receiver-only adaptation."""
import math
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from integration_common import *

# Imported after exact previous code has been validated and added to sys.path.
class UncodedLink(nn.Module):
    """Same mapper/demapper and checkpoint keys as original digital.LearnedLink.
    No FEC object is constructed, imported or invoked by this link.
    """
    def __init__(self,m,dev):
        super().__init__()
        from sionna.phy.mapping import Constellation,Mapper,Demapper
        from sionna.phy.channel import AWGN
        self.m=m;self.dev=dev;self.qam=Constellation('qam',m,device=str(dev));p=self.qam.points.detach()
        self.points_r=nn.Parameter(p.real.clone());self.points_i=nn.Parameter(p.imag.clone())
        self.constellation=Constellation('custom',m,points=p,normalize=True,center=True,device=str(dev))
        self.mapper=Mapper(constellation=self.constellation,device=str(dev));self.qmap=Mapper(constellation=self.qam,device=str(dev));self.qdemap=Demapper('app',constellation=self.qam,device=str(dev));self.awgn=AWGN(device=str(dev))
        self.nn_rx=nn.Sequential(nn.Linear(3,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,m)).to(dev)
    def points(self):
        self.constellation.points=torch.complex(self.points_r,self.points_i);return self.constellation.points
    def restore(self,weights):
        with torch.no_grad():self.points_r.copy_(weights['r']);self.points_i.copy_(weights['i'])
        self.nn_rx.load_state_dict(weights['rx'],strict=True);self.points()
    def llr(self,b,s,learned=True,noise=True):
        assert b.ndim==2 and b.shape[1]%self.m==0 and len(b)==len(s)
        no=10**(-s.float().reshape(-1,1)/10)
        if learned:
            self.points();x=self.mapper(b);y=self.awgn(x,no) if noise else x
            z=torch.stack((y.real,y.imag,no.log10().expand_as(y.real)),dim=-1)
            return self.nn_rx(z).reshape_as(b)
        x=self.qmap(b);y=self.awgn(x,no) if noise else x
        return self.qdemap(y,no).reshape_as(b)

def setup_links(c,pc,dev,ver):
    m=2
    ck=torch.load(Path(c['phy_run'])/'digital_phy'/f'm{m}'/'final.pt',map_location='cpu',weights_only=True)
    # K,N are checkpoint provenance only, not used for any coding.
    assert ck['signature']=={'config':pc,'modulation_bits':m,'sionna':ver,'n':N,'k':K},'Incompatible prior PHY checkpoint'
    link=UncodedLink(m,dev);link.restore(ck['model']);link.eval().requires_grad_(False)
    return {m:link}

# Exact scalar quantizer from previous experiment, no dependency on digital_image.
CLIP=3.5
def to_bits(v):
    code=(v.div(CLIP/7).round().clamp(-7,7).long()+8)
    shifts=torch.arange(3,-1,-1,device=v.device)
    return ((code[...,None]>>shifts)&1).float().flatten(1)
def from_bits(bits):
    shifts=torch.arange(3,-1,-1,device=bits.device)
    code=(bits.reshape(len(bits),-1,4).long()*(2**shifts)).sum(-1)
    return (code-8).clamp(-7,7).float()*(CLIP/7)

def soft_dequantize(llr):
    # Sionna logits are log(P(bit=1)/P(bit=0)). Match the exact old quantizer:
    # unsigned 4-bit code, reconstruction clip(code-8,-7,7)*0.5.
    # Independent marginal approximation, NOT joint nibble posterior.
    p=llr.float().reshape(len(llr),-1,4).sigmoid()
    weights=p.new_tensor([8.,4.,2.,1.]);mean=(p*weights).sum(-1)-8+(1-p).prod(-1)
    value=mean*.5
    confidence=(2*p-1).abs().reshape(len(p),-1,2,4).mean((-1,-2))
    return value,confidence

class Bridge(nn.Module):
    def __init__(self,base,links,policy,symbol_chunk=1024,soft=False):
        super().__init__()
        from phy_channels import Adapted
        self.net=Adapted(base,'awgn',next(base.parameters()).device).eval()
        self.links=links;self.policy=policy;self.symbol_chunk=int(symbol_chunk);assert self.symbol_chunk>0;self.soft=soft
    @torch.no_grad()
    def transport(self,x,u,s,target,scheme):
        from phy_channels import pack
        z,cond=self.net.encode(x,u,s,target);sym,mask=pack(z,u)
        rx=torch.zeros_like(sym);rel=torch.zeros_like(sym.real);stats=defaultdict(int)
        for ui in u.unique().tolist():
            assert self.policy=='fixed2'
            idx=torch.where(u==ui)[0];n=len(idx);raw=torch.view_as_real(sym[idx,:ui]).reshape(n,-1);b=to_bits(raw);cost=rate_cost(ui,2)
            assert b.shape==(n,cost['payload_bits'])
            stats['n_images']+=n;stats['payload_bits']+=b.numel();stats['clipped_values']+=int((raw.abs()>CLIP).sum());stats['n_values']+=raw.numel()
            if scheme=='quant_only':
                val=from_bits(b);conf=torch.ones((n,ui*128),device=x.device)
            else:
                if scheme not in ('learned','qam'):raise ValueError(scheme)
                # QPSK consumes exactly 2 bits/symbol. No parity, no coding blocks.
                assert cost['pad_bits']==0
                # Fixed-size mapper chunks bound peak memory, no padding or PHY framing.
                # Every image has the same SNR across all its chunks.
                chunk=2*self.symbol_chunk;parts=[];link=self.links[2]
                for start in range(0,b.shape[1],chunk):
                    ll=link.llr(b[:,start:start+chunk],s[idx],scheme=='learned')
                    assert ll.shape==b[:,start:start+chunk].shape and torch.isfinite(ll).all()
                    parts.append(ll)
                logits=torch.cat(parts,dim=1);hard=(logits>0).float();e=hard!=b
                stats['bit_errors']+=int(e.sum());stats['image_errors']+=int(e.any(1).sum());stats['symbol_errors']+=int(e.reshape(n,-1,2).any(-1).sum());stats['transmitted_symbols']+=n*cost['transmitted_symbols'];stats['bce_sum']+=float(F.binary_cross_entropy_with_logits(logits,b,reduction='sum'))
                if self.soft:
                    val,conf=soft_dequantize(logits)
                    stats['soft_abs_llr_sum']+=float(logits.abs().sum());stats['soft_conf_sum']+=float(conf.sum());stats['n_conf_symbols']+=conf.numel()
                else:val=from_bits(hard);conf=torch.ones((n,ui*128),device=x.device)
            rx[idx,:ui]=torch.view_as_complex(val.reshape(n,ui,128,2).contiguous());rel[idx,:ui]=conf.reshape(n,ui,128)
        assert stats['n_images']==len(x)
        return rx,mask,z.dtype,cond,dict(stats),rel
    def forward(self,x,u,s,target,scheme,adapter=False,return_stats=False):
        from phy_channels import unpack
        rx,mask,dtype,cond,stats,rel=self.transport(x,u,s,target,scheme)
        if adapter:
            # Only receiver-side decoded bit reliability; no oracle bit errors.
            reliability=rel if self.soft else torch.log1p(10**(s.float().reshape(-1,1,1)/10))/8
            rx=self.net.phy.adapter(rx,reliability,u,s)*mask
        im=self.net.decode(unpack(rx,mask,dtype),cond)
        return (im,stats) if return_stats else im
    def select_trainable(self,stage):return self.net.select_trainable(stage)
    def transferable(self):return self.net.transferable()
    def restore(self,state):self.net.restore(state)

def seed_every(seed):
    from phy_channels import seed_phy
    torch.manual_seed(int(seed)%(2**32));seed_phy(int(seed+17)%(2**32))

def attr(kind,y,tg,t):return tg if kind=='original' or t!=4 else None

def brief(df):
    q=df[df.target=='Identity'];e=df[df.target!='Identity']
    return {**{k:float(q[k].mean()) for k in ('psnr_db','ssim','lpips')},'edit_accuracy':float(e.accuracy_pct.mean()),'changed_only':float(e.changed_only_pct.mean())}

def select_score(zero,cur):
    # Validation quality-first, with guard on every anchor and macro edit metrics.
    key=['units','snr_db','target'];a=zero.merge(cur,on=key,suffixes=('_z','_c'),validate='one_to_one')
    assert len(a)==len(zero)==len(cur)
    q=a[a.target=='Identity'];e=a[a.target!='Identity'];delta={k:float((q[k+'_c']-q[k+'_z']).mean()) for k in ('psnr_db','ssim','lpips')}
    edits=float((e.accuracy_pct_c-e.accuracy_pct_z).mean());changed=float((e.changed_only_pct_c-e.changed_only_pct_z).mean());delta.update(edit_accuracy=edits,changed_only=changed)
    # Per-SNR low-rate guard plus per-anchor restoration guard; no AWGN target promise.
    ok=bool(((q.psnr_db_c-q.psnr_db_z)>=-.30).all() and ((q.ssim_c-q.ssim_z)>=-.025).all() and ((q.lpips_c-q.lpips_z)<=.025).all() and edits>=-3 and changed>=-3)
    score=delta['psnr_db']+25*delta['ssim']-25*delta['lpips']
    return ok,score,delta
