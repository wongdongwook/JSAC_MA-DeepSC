"""PADC-inspired finite-alphabet link over real Sionna AWGN.
FourDigits native MASCN weights, prefix length k, complex symbol accounting.
No scalar bit quantization or FEC. Paper-v2 uses physical SNR throughout.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from settings import KS,ANCHORS
OFFSET=0.0  # paper-v2: attention receives physical Es/N0, no legacy 3dB offset

def seed_phy(seed):
 from sionna.phy import config
 config.torch_rng('cuda:0' if torch.cuda.is_available() else 'cpu').manual_seed(int(seed)%(2**31-1))

def labels(M,dev):
 b=M.bit_length()-1;assert 2**b==M
 return ((torch.arange(M,device=dev)[:,None]>>torch.arange(b-1,-1,-1,device=dev))&1).float()

def init_points(M):
 b=M.bit_length()-1;w=2**((b+1)//2);h=2**(b//2)
 return torch.tensor([(2*i-w+1,2*j-h+1) for j in range(h) for i in range(w)],dtype=torch.float32)

def norm_points(p):
 p=p-p.mean(0);return p/p.square().sum(-1).mean().clamp_min(1e-12).sqrt()

def quantize(z,p,tau,st):
 D=(z[:,None,:]-p[None,:,:]).square().sum(-1)
 idx=D.detach().argmin(-1);hard=p[idx]
 if not st:return hard,idx
 soft=(-D/tau).softmax(-1)@p
 return hard-soft.detach()+soft,idx

def app_mean(y,no,p):
 D=(y[:,None,:]-p[None,:,:]).square().sum(-1)
 return (-D/no).softmax(-1)@p

def posterior_mean(logits,p,bits):return (logits@bits.T).softmax(-1)@p

class Direct(nn.Module):
 def __init__(self,g,M=0,rx='analog',chunk=4096):
  super().__init__();self.g=g;self.M=M;self.rx=rx;self.chunk=chunk
  from sionna.phy.channel import AWGN
  self.awgn=AWGN(device=str(next(g.parameters()).device))
  if M:self.codebook=nn.Parameter(norm_points(init_points(M)));self.register_buffer('bits',labels(M,'cpu'))
  if rx=='neural':self.demapper=nn.Sequential(nn.Linear(3,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,M.bit_length()-1))
  self.register_buffer('scale_grid',torch.ones(len(KS),len(ANCHORS)))
 def points(self):return norm_points(self.codebook)
 def encode(self,x,snr,t):
  g=self.g;s=snr.reshape(-1,1)+OFFSET;emb=g.embed_layer(t.long()).reshape(-1,1,32,32)
  x=F.relu(g.conv1(torch.cat((x,emb),1)));x=F.relu(g.conv2(x));x=F.relu(g.conv3(x));x=F.relu(g.res4(x));x=F.relu(g.AF4(x,s));x=F.relu(g.res5(x));x=F.relu(g.AF5(x,s));return F.relu(g.conv5(x)).flatten(1).float()
 def decode(self,z,snr):
  g=self.g;s=snr.reshape(-1,1)+OFFSET;x=z.reshape(-1,g.bottleneck,8,8);x=F.relu(g.conv6(x));x=F.relu(g.AF6(x,s));x=F.relu(g.res6(x));x=F.relu(g.AF7(x,s));x=F.relu(g.res7(x));x=F.relu(g.tconv7(x));x=F.relu(g.tconv8(x));return torch.tanh(g.conv9(x))
 def active(self,z,k):
  assert 0<2*k<=z.shape[-1];a=z[:,:2*k];return (a/a.square().mean(1,keepdim=True).clamp_min(1e-12).sqrt()/math.sqrt(2)).reshape(-1,k,2)
 def map(self,z,k,tau=.09,st=False):
  a=self.active(z,k)
  if not self.M:return a,None
  p=self.points();qs=[];ix=[]
  for v in a.reshape(-1,2).split(self.chunk):
   if st and torch.is_grad_enabled():q,i=checkpoint(lambda v,p:quantize(v,p,tau,True),v,p,use_reentrant=False)
   else:q,i=quantize(v,p,tau,False)
   qs.append(q);ix.append(i)
  return torch.cat(qs).reshape_as(a),torch.cat(ix).reshape(a.shape[:-1])
 def scale(self,k,s):
  if not self.M:return 1.
  ss=float(s);i=max(0,min(len(ANCHORS)-2,next((j for j in range(len(ANCHORS)-1) if ss<=ANCHORS[j+1]),len(ANCHORS)-2)))
  w=max(0,min(1,(ss-ANCHORS[i])/(ANCHORS[i+1]-ANCHORS[i])));v=self.scale_grid[KS.index(k)];return v[i]*(1-w)+v[i+1]*w
 def forward(self,x,k,s,t,st=False,tau=.09,noise=True,rx_override=None):
  snr=torch.full((len(x),1),float(s),device=x.device);z=self.encode(x,snr,t);tx,idx=self.map(z,k,tau,st);scale=self.scale(k,s);txa=tx*scale
  no=torch.as_tensor(10**(-float(s)/10),device=x.device,dtype=torch.float32);sym=torch.view_as_complex(txa.contiguous());y=self.awgn(sym,no) if noise else sym
  v=torch.view_as_real(y).reshape(-1,2)/scale;nv=no/(scale*scale);bce=z.new_zeros(());err=None
  if not self.M:recv=v
  else:
   p=self.points();rx=rx_override or self.rx;rec=[];bs=[];es=[]
   for lo in range(0,len(v),self.chunk):
    yy=v[lo:lo+self.chunk];ii=idx.reshape(-1)[lo:lo+len(yy)]
    if rx=='app':
     f=lambda q,p:app_mean(q,nv,p)
     q=checkpoint(f,yy,p,use_reentrant=False) if st and torch.is_grad_enabled() else f(yy,p)
    elif rx=='neural':
     f=lambda q,p: self.neural(q,nv,p)
     q,llr=checkpoint(f,yy,p,use_reentrant=False) if st and torch.is_grad_enabled() else f(yy,p)
     target=self.bits[ii];bs.append(F.binary_cross_entropy_with_logits(llr,target,reduction='sum'));es.append(((llr.detach()>0)!=target.bool()).sum())
    else:raise ValueError(rx)
    rec.append(q)
   recv=torch.cat(rec)
   if bs:bce=sum(bs)/(idx.numel()*self.bits.shape[-1]);err=sum(es).detach()
  back=recv.reshape(len(x),2*k)*math.sqrt(2);padded=F.pad(back,(0,z.shape[-1]-2*k));out=self.decode(padded,snr)
  return out,{'idx':idx,'tx_energy':txa.square().sum(-1).mean(1),'power_raw':tx.square().sum(-1).mean(),'zero_prefix':(z[:,:2*k].square().sum(1)<=1e-12).detach(),'bce':bce,'bit_errors':err,'n_bits':idx.numel()*self.bits.shape[-1] if self.M and err is not None else 0,'n_symbols':len(x)*k}
 def neural(self,y,no,p):
  llr=self.demapper(torch.cat((y,torch.log10(no.clamp_min(1e-12)).expand(len(y),1)),1));return posterior_mean(llr,p,self.bits),llr
 def clean_teacher(self,x,s,t):
  snr=torch.full((len(x),1),float(s),device=x.device);z=self.encode(x,snr,t);k=z.shape[-1]//2;a=self.active(z,k).reshape(len(x),-1)*math.sqrt(2);return self.decode(a,snr)
 def groups(self):
  enc=['embed_layer','conv1','conv2','conv3','res4','AF4','res5','AF5','conv5'];p1=[];p2=[]
  for n,p in self.g.named_parameters():(p1 if n.split('.')[0] in enc else p2).append(p)
  q=[{'name':'encoder','params':p1,'lr':7e-6},{'name':'decoder','params':p2,'lr':1.5e-5}]
  if self.M:q.append({'name':'constellation','params':[self.codebook],'lr':3e-5})
  if self.rx=='neural':q.append({'name':'demapper','params':list(self.demapper.parameters()),'lr':1e-5})
  return q
 def train_fixed_bn(self):
  self.train()
  for m in self.g.modules():
   if isinstance(m,nn.modules.batchnorm._BatchNorm):m.eval()
