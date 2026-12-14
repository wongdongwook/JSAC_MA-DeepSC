"""PADC-style finite-alphabet JSCC: no scalar bits-to-QPSK expansion, no FEC.
Core formulas adapted from user's PADC-Sionna-main/src/padc_final_neural.py.
Uses existing server RF codec and pack/unpack methods (no source edits).
"""
import copy,math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from joint_common import UNITS,CAL_SNRS,JOBS,load,read

def points_norm(cb):
    p=cb.float()-cb.float().mean(0,keepdim=True)
    return p/p.square().sum(-1).mean().clamp_min(1e-12).sqrt()
def split_points(p,M):
    p=points_norm(p.detach().clone());g=0
    while len(p)<M:
        d=torch.cdist(p,p);d.fill_diagonal_(float('inf'));r=d.min(1).values.clamp_min(1e-4)*.22
        a=torch.arange(len(p),device=p.device)*2.39996323+g*.7
        offset=torch.stack([r*a.cos(),r*a.sin()],-1);p=points_norm(torch.stack((p-offset,p+offset),1).reshape(-1,2));g+=1
    if len(p)!=M:raise ValueError('Invalid nested expansion')
    return p

def bit_labels(M,device):
    m=M.bit_length()-1;assert 2**m==M
    return ((torch.arange(M,device=device)[:,None]>>torch.arange(m-1,-1,-1,device=device))&1).float()
def demapper(m):return nn.Sequential(nn.Linear(3,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,m))
def initial_phy(c,M,dev):
    m=4 if M==16 else 6;root=Path(c['phy_run']);ck=load(root/'digital_phy'/f'm{m}'/'final.pt');pc=read(root/'config.json')
    assert ck['signature']=={'config':pc,'modulation_bits':m,'sionna':'2.2.0','n':1536,'k':768},'Original PHY signature mismatch'
    w=ck['model'];p=points_norm(torch.stack((w['r'],w['i']),-1).to(dev));src=demapper(m).to(dev);src.load_state_dict(w['rx'],strict=True)
    if M==len(p):return p,src
    p=split_points(p,M);dst=demapper(M.bit_length()-1).to(dev)
    with torch.no_grad():
        dst[0].load_state_dict(src[0].state_dict());dst[2].load_state_dict(src[2].state_dict());dst[4].weight.zero_();dst[4].bias.zero_();dst[4].weight[:m].copy_(src[4].weight);dst[4].bias[:m].copy_(src[4].bias)
    return p,dst

def distances(z,p):
    # Real I/Q euclidean distance; clamp roundoff only.
    return (z.square().sum(-1,keepdim=True)+p.square().sum(-1)-2*(z@p.T)).clamp_min(0.)
def quantize(z,p,tau,st):
    d=distances(z,p);idx=d.detach().argmin(-1);hard=p[idx]
    if st:
        soft=(-d/tau).softmax(-1)@p
        return hard-soft.detach()+soft,idx
    return hard,idx

def posterior_mean(logits,p,labels):
    # log product Bernoulli = logits @ labels.T - sum softplus(logits).
    # The second term is common to all constellation labels and cancels.
    return (logits@labels.T).softmax(-1)@p

def app_mean(y,no,p):return (-distances(y,p)/no).softmax(-1)@p

def as_complex(x):return torch.view_as_complex(x.float().contiguous())

class Direct(nn.Module):
    def __init__(self,base,M,receiver,points,rx,chunk,dev):
        super().__init__()
        from phy_channels import Adapted
        from sionna.phy.channel import AWGN
        self.link=Adapted(base,'awgn',dev);self.link.requires_grad_(False);self.link.base.requires_grad_(True)
        self.M=M;self.receiver=receiver;self.chunk=int(chunk);self.awgn=AWGN(device=str(dev));self.dev=dev
        if M:
            self.codebook=nn.Parameter(points.detach().clone());self.register_buffer('labels',bit_labels(M,dev),persistent=False)
        if receiver=='neural':self.rx=rx
    def points(self):return points_norm(self.codebook)
    def _apply_chunk(self,fn,*xs):
        return checkpoint(fn,*xs,use_reentrant=False) if torch.is_grad_enabled() else fn(*xs)
    def encode(self,x,u,s,target):
        from phy_channels import pack
        z,cond=self.link.encode(x,u,s,target);sym,mask=pack(z,u)
        assert sym.ndim==3 and sym.shape[-1]==128, (sym.shape,mask.shape)
        assert torch.all(u==u[0]);n=int(u[0]);assert n<=sym.shape[1]
        # Original native link uses E|z|^2=2; normalized link uses unit energy.
        a=torch.view_as_real(sym[:,:n]).float().reshape(-1,2)/math.sqrt(2.)
        return a,sym,mask,z.dtype,cond,n
    def tx(self,a,tau=.09,st=False):
        if not self.M:return a,None
        p=self.points();q=[];ix=[]
        for lo in range(0,len(a),self.chunk):
            v,i=self._apply_chunk(lambda z,pts:quantize(z,pts,tau,st),a[lo:lo+self.chunk],p);q.append(v);ix.append(i)
        return torch.cat(q),torch.cat(ix)
    def _rx_chunk(self,y,no,pts,idx,receiver):
        if receiver=='app':return app_mean(y,no,pts),y.new_zeros(()),y.new_zeros(())
        inp=torch.cat((y,no.log10()),-1);llr=self.rx(inp);true=self.labels[idx].detach();v=posterior_mean(llr,pts,self.labels)
        bce=F.binary_cross_entropy_with_logits(llr,true,reduction='sum');err=((llr>0)!=true.bool()).sum().detach().float()
        return v,bce,err
    def forward(self,x,u,s,target,scale=1.,tau=.09,st=False,noise=True,receiver_override=None,ideal=False):
        from phy_channels import unpack
        a,sym,mask,dtype,cond,n=self.encode(x,u,s,target);B=len(x);q,idx=self.tx(a,tau,st);scale=float(scale)
        assert scale>0 and math.isfinite(scale)
        tx=as_complex(q).reshape(B,n*128)*scale;no=10**(-s.float().reshape(B,1)/10);energy=tx.abs().square().mean()
        y=self.awgn(tx,no) if noise else tx
        rec_mode=receiver_override or self.receiver
        bce=q.new_zeros(());err=q.new_zeros(());nbits=0
        if not self.M or ideal:
            rx=q if ideal else torch.view_as_real(y/scale).reshape(-1,2)
        else:
            yy=torch.view_as_real(y/scale).reshape(-1,2).float();nn0=(no/(scale*scale)).expand(B,n*128).reshape(-1,1);p=self.points();v=[]
            for lo in range(0,len(yy),self.chunk):
                r,bc,e=self._apply_chunk(lambda a,b,c,d:self._rx_chunk(a,b,c,d,rec_mode),yy[lo:lo+self.chunk],nn0[lo:lo+self.chunk],p,idx[lo:lo+self.chunk]);v.append(r);bce=bce+bc;err=err+e
            rx=torch.cat(v)
            if rec_mode=='neural':nbits=len(idx)*(self.M.bit_length()-1);bce=bce/nbits
        # Restore exact prior native scale and layout. Padding is not transmitted.
        active=as_complex(rx*math.sqrt(2.)).reshape(B,n,128);full=F.pad(active,(0,0,0,sym.shape[1]-n));out=self.link.decode(unpack(full*mask,mask,dtype),cond)
        return out,{'power':energy,'bce':bce,'bit_errors':err,'n_bits':nbits,'n_symbols':B*n*128}
    def trainable_groups(self,c):
        enc=[];other=[]
        for name,p in self.link.base.named_parameters():
            (enc if name.startswith('encoder') else other).append(p)
        assert enc and other,'Unexpected native backbone parameter layout'
        g=[{'name':'encoder','params':enc,'lr':c['encoder_lr']},{'name':'decoder_and_conditioning','params':other,'lr':c['decoder_lr']}]
        if self.M:g.append({'name':'codebook','params':[self.codebook],'lr':c['codebook_lr']})
        if self.receiver=='neural':g.append({'name':'neural','params':list(self.rx.parameters()),'lr':c['neural_lr']})
        return g
    def export(self):
        d={'base':self.link.base.state_dict()}
        if self.M:d['codebook']=self.codebook.detach()
        if self.receiver=='neural':d['rx']=self.rx.state_dict()
        return d
    def restore(self,d):
        self.link.base.load_state_dict(d['base'],strict=True)
        if self.M:
            with torch.no_grad():self.codebook.copy_(d['codebook'])
        if self.receiver=='neural':self.rx.load_state_dict(d['rx'],strict=True)
