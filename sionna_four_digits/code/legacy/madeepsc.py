"""Source-faithful four-digit MASCN reproduction of JSAC MA-DeepSC.
Original: wongdongwook/JSAC_MA-DeepSC, f68a443cfe0d892586a4f71d36ad15a535b020d9.
New: data validation, resumable train, rate accounting, reference-based evaluation.
"""
from __future__ import annotations
import csv, hashlib, json, math, os, random, shutil, time, warnings
from dataclasses import dataclass, asdict
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from tqdm.auto import tqdm

DOMAINS = ('MNIST','MNISTM','SYN','USPS')
CRS = (0.2,0.7,0.1,0.3,0.4,0.5,0.6,0.8,0.9)
SNRS = (3,10,18)
SOURCE_COMMIT = 'f68a443cfe0d892586a4f71d36ad15a535b020d9'
VERSION = '1.0.0'

@dataclass
class Config:
    data_dir: str = '/content/drive/MyDrive/datasets/4-digit dataset'
    output_dir: str = '/content/drive/MyDrive/JSAC_MA_DeepSC_repro'
    run_name: str = 'mascn_repo_full_seed2026'
    crs: tuple = CRS
    snrs: tuple = SNRS
    epochs: int = 100
    recipe: str = 'repo100'  # paper20 selects paper schedule and cycle weight
    batch_size: int = 128
    eval_batch_size: int = 128
    conv_dim: int = 64
    seed: int = 2026
    lr: float = 1e-4
    n_critic: int = 5
    gp_weight: float = 10.
    label_weight: float = 1.
    identity_weight: float = 0.
    rate_mode: str = 'repo'
    amp: str = 'off'  # off = closest to original, bf16 = optional GPU acceleration
    workers: int = 2
    train_limit_per_domain: int | None = None
    test_limit_per_domain: int | None = None
    max_steps_per_epoch: int | None = None
    checkpoint_steps: int = 2000
    log_steps: int = 100
    snapshot_epochs: int = 0  # default only latest + final; 10 for extra historical weights
    cache_local: bool = True
    cache_dir: str = '/content/madeepsc_data_cache'
    trusted_pt: bool = False  # enable only for known original dataset if safe load fails
    eval_repeats: int = 1
    eval_seed: int = 7301
    grid_crs: tuple = (0.2,0.7)
    grid_examples_per_domain: int = 3
    eval_partial: bool = False
    @property
    def root(self): return Path(self.output_dir)/self.run_name
    def validate(self):
        assert self.rate_mode in ('repo','paper_cbr')
        assert self.amp in ('off','bf16')
        assert self.epochs>0 and self.batch_size>=2 and self.eval_batch_size>=1 and self.n_critic>=1
        assert len(self.crs)>0 and len({f'{c:.3f}' for c in self.crs})==len(self.crs) and all(0<c<=1 for c in self.crs)
        assert self.eval_repeats>=1 and self.log_steps>=1 and self.checkpoint_steps>=1
        assert self.label_weight>=0 and self.identity_weight>=0
        for k in (self.train_limit_per_domain,self.test_limit_per_domain,self.max_steps_per_epoch):
            assert k is None or k>0
        for c in self.crs: assert bottleneck_channels(c,self.conv_dim,self.rate_mode)>0


def seed_all(seed):
    random.seed(seed); np.random.seed(seed%(2**32)); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def get_device():
    d=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if d.type=='cuda':
        print(torch.cuda.get_device_name(0), '| VRAM GiB:', round(torch.cuda.get_device_properties(0).total_memory/2**30,2))
    else: print('CPU (smoke tests only recommended)')
    return d


def atomic_json(obj,p):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp'); t.write_text(json.dumps(obj,indent=2,default=str)); os.replace(t,p)


def atomic_save(obj,p):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp'); torch.save(obj,t); os.replace(t,p)


def append_csv(p,row):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(row));
        if f.tell()==0: w.writeheader()
        w.writerow(row)


def find_data_dir(path):
    p=Path(path)
    def valid(x): return all((x/f'{d}_{s}.pt').is_file() for d in DOMAINS for s in ('train','test'))
    for candidate in (p,Path(str(p).replace('/MyDrive/','/My Drive/'))):
        if valid(candidate): return candidate
    missing=[f'{d}_{s}.pt' for d in DOMAINS for s in ('train','test') if not (p/f'{d}_{s}.pt').is_file()]
    raise FileNotFoundError(f'Dataset path: {p}\nMissing: {missing}\nIf the shared-folder shortcut does not resolve in Colab, open the source folder in Drive and add a shortcut under MyDrive/datasets, or copy the files and set data_dir.')


def local_copy(p,cfg):
    if not cfg.cache_local: return p
    p=Path(p); key=hashlib.sha256(str(p.resolve()).encode()).hexdigest()[:12]
    target=Path(cfg.cache_dir)/key/p.name; target.parent.mkdir(parents=True,exist_ok=True)
    st=p.stat(); meta=target.with_suffix('.json'); ident={'size':st.st_size,'mtime_ns':st.st_mtime_ns}
    if target.exists() and meta.exists() and json.loads(meta.read_text())==ident and target.stat().st_size==st.st_size: return target
    if shutil.disk_usage(target.parent).free<st.st_size+512*2**20:
        warnings.warn(f'Not enough local disk for {p.name}; using Drive file directly.'); return p
    print('Caching',p.name,'locally')
    tmp=target.with_suffix('.tmp'); shutil.copyfile(p,tmp); os.replace(tmp,target); atomic_json(ident,meta); return target


def load_pt(path,trusted=False):
    # mmap avoids loading a whole storage into RAM when the archive is compatible.
    errors=[]
    for mmap in (True,False):
        try: return torch.load(path,map_location='cpu',weights_only=True,mmap=mmap)
        except Exception as e: errors.append(str(e))
    if trusted:
        warnings.warn(f'Using pickle-enabled torch.load for trusted original dataset {path.name}.')
        return torch.load(path,map_location='cpu',weights_only=False)
    raise RuntimeError(f'Cannot safely load {path}: {errors[-1]}\nOnly if you trust this original .pt, set trusted_pt=True.')


class DomainData(Dataset):
    def __init__(self,path,domain,cfg,split):
        obj=load_pt(local_copy(path,cfg),cfg.trusted_pt)
        if isinstance(obj,(list,tuple)) and len(obj)>=2: imgs,labels=obj[:2]
        elif isinstance(obj,dict):
            ik=next((k for k in ('images','img','data','x') if k in obj),None)
            lk=next((k for k in ('labels','label','targets','y') if k in obj),None)
            if ik is None or lk is None: raise ValueError(f'Unknown dict layout: {obj.keys()}')
            imgs,labels=obj[ik],obj[lk]
        else: raise ValueError(f'Expected [images, labels] in {path}')
        self.img=torch.as_tensor(imgs)
        if self.img.ndim==3: self.img=self.img.unsqueeze(1)
        elif self.img.ndim==4 and self.img.shape[1] not in (1,3) and self.img.shape[-1] in (1,3): self.img=self.img.permute(0,3,1,2)
        if self.img.ndim!=4 or self.img.shape[1] not in (1,3): raise ValueError(f'Unsupported shape {self.img.shape} in {path}')
        lab=torch.as_tensor(labels)
        if lab.ndim==2 and lab.shape[1]==10: lab=lab.argmax(1)
        lab=lab.reshape(-1)
        if len(lab)!=len(self.img) or len(lab)==0 or not torch.isfinite(lab.float()).all() or not torch.equal(lab.float(),lab.long().float()): raise ValueError(f'Invalid labels in {path}')
        self.labels=lab.long(); self.domain=domain
        if self.labels.min()<0 or self.labels.max()>9: raise ValueError(f'Labels must be in [0,9] in {path}; inspect dataset rather than silently remapping.')
        # Scan entire raw tensor in chunks to identify scaling without a full float copy.
        lo,hi=float('inf'),float('-inf')
        for start in range(0,len(self.img),2048):
            a=self.img[start:start+2048]; al,ah=torch.aminmax(a)
            if not torch.isfinite(al.float()) or not torch.isfinite(ah.float()): raise ValueError(f'Nonfinite pixels in {path}')
            lo=min(lo,float(al)); hi=max(hi,float(ah))
        if lo>=0 and hi<=1.00001: self.scale='01'
        elif lo>=-1.00001 and lo<0 and hi<=1.00001: self.scale='m11'
        elif lo>=0 and hi<=255.00001: self.scale='255'
        else: raise ValueError(f'Unsupported pixel range [{lo},{hi}] in {path}')
        limit=cfg.train_limit_per_domain if split=='train' else cfg.test_limit_per_domain
        if limit is not None and limit<len(self.img):
            self.indices=torch.randperm(len(self.img),generator=torch.Generator().manual_seed(cfg.seed+domain+ (10000 if split=='test' else 0)))[:limit]
        else: self.indices=None
        self.info=dict(name=DOMAINS[domain],split=split,path=str(path),shape=list(self.img.shape),dtype=str(self.img.dtype),minimum=lo,maximum=hi,scale=self.scale,used=len(self),file_size=Path(path).stat().st_size,mtime_ns=Path(path).stat().st_mtime_ns)
        print(self.info)
    def __len__(self): return len(self.img) if self.indices is None else len(self.indices)
    def __getitem__(self,i):
        i=int(i if self.indices is None else self.indices[i]); return self.img[i],int(self.labels[i]),self.domain,self.scale
    def local_labels(self): return self.labels if self.indices is None else self.labels[self.indices]


def collate(batch):
    # Vectorized per-domain resizing, preserving input order. Original uses 32x32, [-1,1], RGB.
    out=torch.empty((len(batch),3,32,32),dtype=torch.float32)
    groups=defaultdict(list)
    for i,(x,y,d,scale) in enumerate(batch): groups[(d,scale,tuple(x.shape))].append(i)
    for (_,scale,_),inds in groups.items():
        a=torch.stack([batch[i][0] for i in inds]).float()
        if scale=='255': a=a/255.
        if scale!='m11': a=a*2-1
        if a.shape[-2:]!=(32,32): a=F.interpolate(a,size=(32,32),mode='bilinear',align_corners=False,antialias=True)
        if a.shape[1]==1: a=a.repeat(1,3,1,1)
        out[inds]=a
    return out,torch.tensor([b[1] for b in batch]),torch.tensor([b[2] for b in batch])


def load_domains(cfg,split):
    p=find_data_dir(cfg.data_dir)
    ds=[DomainData(p/f'{d}_{split}.pt',i,cfg,split) for i,d in enumerate(DOMAINS)]
    return ds


def make_loader(ds,cfg,device,*,batch_size=None,sampler=None,drop_last=False):
    return DataLoader(ds,batch_size=batch_size or cfg.batch_size,sampler=sampler,shuffle=False,
                      drop_last=drop_last,num_workers=cfg.workers,pin_memory=device.type=='cuda',
                      collate_fn=collate,generator=torch.Generator().manual_seed(cfg.seed),
                      **({'prefetch_factor':2} if cfg.workers else {}))


def bottleneck_channels(cr,conv_dim=64,rate_mode='repo'):
    # Original Generator: int(conv_dim*4*CR). Paper describes complex k/n.
    if rate_mode=='repo': return int(conv_dim*4*cr)
    if rate_mode=='paper_cbr': return int(2*3*32*32*cr/64)
    raise ValueError(rate_mode)


def rate_info(cr,conv_dim=64,rate_mode='repo'):
    c=bottleneck_channels(cr,conv_dim,rate_mode); real=c*8*8; n=3*32*32
    return dict(cr=float(cr),rate_mode=rate_mode,bottleneck_channels=c,real_channel_values=real,
                source_rgb_values=n,real_values_per_source_value=real/n,complex_uses_per_source_value=real/(2*n),
                nominal_feature_fraction=c/(4*conv_dim))


# Model definition taken from MASCN_4digits.ipynb cells 9, 11, 15.
# Changes: device-safe channel, robust batch=1 shape, detached GP, no architecture redesign.
def conv_block(c_in,c_out,k_size=4,stride=2,pad=1,use_bn=True,transpose=False):
    cls=nn.ConvTranspose2d if transpose else nn.Conv2d
    return nn.Sequential(cls(c_in,c_out,k_size,stride,pad,bias=not use_bn),*([nn.BatchNorm2d(c_out)] if use_bn else []))

class ResBlock(nn.Module):
    def __init__(self,channels):
        super().__init__(); self.conv1=conv_block(channels,channels,3,1,1); self.conv2=conv_block(channels,channels,3,1,1)
    def forward(self,x):
        x=F.relu(self.conv1(x)); return x+self.conv2(x)  # Preserve upstream nonstandard skip.

class AF_block(nn.Module):
    def __init__(self,Nin,Nh,No):
        super().__init__(); self.fc1=nn.Linear(Nin+1,Nh); self.fc2=nn.Linear(Nh,No); self.relu=nn.ReLU(); self.sigmoid=nn.Sigmoid()
    def forward(self,x,snr):
        snr=snr.reshape(x.shape[0],1).to(dtype=x.dtype)
        mu=x.mean((2,3)); out=self.sigmoid(self.fc2(self.relu(self.fc1(torch.cat((mu,snr),1)))))
        return x*out[:,:,None,None]


def init_original(model):
    for m in model.modules():
        if isinstance(m,(nn.Conv2d,nn.ConvTranspose2d)): nn.init.normal_(m.weight,0.,0.02)
        elif isinstance(m,nn.BatchNorm2d): nn.init.normal_(m.weight,1.,0.02); nn.init.zeros_(m.bias)


def channel(z,snr,channel_type='AWGN'):
    if channel_type!='AWGN': raise ValueError('This reproduction intentionally covers the original digit AWGN experiments.')
    # Original Power_norm: mean real-coordinate power 1; original AWGN P=2.
    # Preserve that convention rather than silently shift nominal SNR by 3 dB.
    f=z.float(); f=f/f.square().mean(1,keepdim=True).clamp_min(1e-12).sqrt()
    sigma=(2./torch.pow(10.,snr.float().reshape(-1,1)/10.)).sqrt()
    return (f+sigma*torch.randn_like(f)).to(z.dtype)

class Generator(nn.Module):
    def __init__(self,in_channels=3,num_domains=4,image_size=32,out_channels=3,conv_dim=64,CR=0.2,rate_mode='repo'):
        super().__init__(); self.image_size=image_size; self.CR=CR; self.conv_dim=conv_dim; self.rate_mode=rate_mode
        self.embed_layer=nn.Embedding(num_domains,image_size**2)
        c=conv_dim; b=bottleneck_channels(CR,c,rate_mode); self.bottleneck=b
        self.conv1=conv_block(in_channels+1,c,5,1,2); self.conv2=conv_block(c,c*2); self.conv3=conv_block(c*2,c*4)
        self.res4=ResBlock(c*4); self.AF4=AF_block(c*4,c*2,c*4)
        self.res5=ResBlock(c*4); self.AF5=AF_block(c*4,c*2,c*4); self.conv5=conv_block(c*4,b,3,1,1)
        self.conv6=conv_block(b,c*4,3,1,1); self.AF6=AF_block(c*4,c*2,c*4); self.res6=ResBlock(c*4)
        self.AF7=AF_block(c*4,c*2,c*4); self.res7=ResBlock(c*4)
        self.tconv7=conv_block(c*4,c*2,transpose=True); self.tconv8=conv_block(c*2,c,transpose=True)
        self.conv9=conv_block(c,out_channels,5,1,2,use_bn=False); self.flatten=nn.Flatten(); init_original(self)
    def forward(self,x,channel_type,snr,target_dm=None,k=None):
        if target_dm is None: target_dm=torch.ones(x.shape[0],device=x.device,dtype=torch.long)
        embed=self.embed_layer(target_dm.long()).reshape(-1,1,self.image_size,self.image_size)
        x=F.relu(self.conv1(torch.cat((x,embed),1))); x=F.relu(self.conv2(x)); x=F.relu(self.conv3(x))
        x=F.relu(self.res4(x)); x=F.relu(self.AF4(x,snr)); x=F.relu(self.res5(x)); x=F.relu(self.AF5(x,snr))
        x=F.relu(self.conv5(x)); z=self.flatten(x)
        if self.rate_mode=='paper_cbr':
            # One fixed-capacity network, actual complex-symbol prefix k, receiver zero padding.
            # Real-coordinate unit power, sigma^2=10^(-SNR/10) -> Es/N0 with complex power 2.
            assert channel_type=='AWGN' and k is not None and 0<2*k<=z.shape[1]
            a=z[:,:2*k].float(); a=a/a.square().mean(1,keepdim=True).clamp_min(1e-12).sqrt()
            a=a+torch.randn_like(a)*torch.pow(10.,-snr.float().reshape(-1,1)/20.)
            z=F.pad(a,(0,z.shape[1]-2*k)).to(z.dtype)
        else:z=channel(z,snr,channel_type)
        x=z.reshape(-1,self.bottleneck,8,8)
        x=F.relu(self.conv6(x)); x=F.relu(self.AF6(x,snr)); x=F.relu(self.res6(x)); x=F.relu(self.AF7(x,snr))
        x=F.relu(self.res7(x)); x=F.relu(self.tconv7(x)); x=F.relu(self.tconv8(x)); return torch.tanh(self.conv9(x))

class Discriminator(nn.Module):
    def __init__(self,channels=3,num_domains=4,num_classes=10,image_size=32,conv_dim=64):
        super().__init__(); c=conv_dim
        self.conv1=conv_block(channels,c,use_bn=False); self.conv2=conv_block(c,c*2,use_bn=False)
        self.conv3=conv_block(c*2,c*4,use_bn=False); self.conv4=conv_block(c*4,c*8,use_bn=False)
        self.gan=conv_block(c*8,1,3,1,1,use_bn=False)
        self.cls=conv_block(c*8,num_domains,image_size//16,1,0,use_bn=False)
        self.label_cls=conv_block(c*8,num_classes,image_size//16,1,0,use_bn=False); init_original(self)
    def forward(self,x):
        for block in (self.conv1,self.conv2,self.conv3,self.conv4): x=F.leaky_relu(block(x),0.01)
        return self.gan(x),self.cls(x).flatten(1),self.label_cls(x).flatten(1)


def gradient_penalty(real,fake,critic):
    # Compute GP in FP32; detach fake so D update never backpropagates into G.
    with torch.autocast(device_type=real.device.type,enabled=False):
        epsilon=torch.rand(real.shape[0],1,1,1,device=real.device)
        x=(epsilon*real.float()+(1-epsilon)*fake.detach().float()).requires_grad_(True)
        out=critic(x)[0]
        grads=torch.autograd.grad(out,x,torch.ones_like(out),create_graph=True,retain_graph=True)[0]
        return (grads.flatten(1).norm(2,dim=1)-1).square().mean()


def model_dir(cfg,cr): return cfg.root/'checkpoints'/('variable_cr' if cfg.rate_mode=='paper_cbr' else f'cr_{cr:.3f}')

def training_signature(cfg,cr,data_info):
    # Exclude epochs and CR list to permit extending or splitting jobs. Batch/seed/model/dataset cannot change in place.
    keys=('conv_dim','batch_size','seed','lr','n_critic','gp_weight','label_weight','identity_weight','rate_mode','amp','train_limit_per_domain','max_steps_per_epoch')
    sig=dict(version=VERSION,source_commit=SOURCE_COMMIT,cr=cr,**{k:getattr(cfg,k) for k in keys},datasets=data_info)
    if cfg.recipe!='repo100':sig['recipe']=cfg.recipe
    if cfg.rate_mode=='paper_cbr':sig.update(cr_policy='U(0.1,1.0) continuous per iteration; round to nearest complex symbol',snr_policy='U(0,27) continuous per iteration',capacity_complex=3072,rate_definition='complex channel uses / 3072',physical_snr=True)
    return sig


def rng_state():
    return dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng(r):
    torch.set_rng_state(r['torch']);
    if torch.cuda.is_available() and r['cuda'] is not None: torch.cuda.set_rng_state_all(r['cuda'])


def amp_ctx(cfg,device):
    return torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=cfg.amp=='bf16' and device.type=='cuda')


def train_step(g,d,go,do,batch,step,cfg,device):
    real,label,dm=[x.to(device,non_blocking=True) for x in batch]
    if cfg.rate_mode=='paper_cbr':
        snr=torch.rand((),device=device)*27.; snr=snr.expand(len(real),1)
        requested_cr=float(.1+.9*torch.rand((),device=device)); k=round(3072*requested_cr)
    else:
        snr=torch.randint(0,28,(len(real),1),device=device).float(); requested_cr=g.CR; k=None
    target=dm[torch.randperm(len(dm),device=device)]
    do.zero_grad(set_to_none=True)
    with torch.no_grad(),amp_ctx(cfg,device): fake=g(real,'AWGN',snr,target,k=k)
    with amp_ctx(cfg,device):
        rgan,rcls,rlab=d(real); fgan,_,_=d(fake.detach())
        d_adv=fgan.float().mean()-rgan.float().mean(); d_cls=F.cross_entropy(rcls,dm); d_lab=F.cross_entropy(rlab,label)
    gp=gradient_penalty(real,fake,d); d_loss=d_adv+cfg.gp_weight*gp+d_cls+cfg.label_weight*d_lab
    if not torch.isfinite(d_loss): raise FloatingPointError('Nonfinite D loss. Inspect prior checkpoint; try amp=off in a separate run.')
    d_loss.backward(); do.step()
    log=dict(requested_cr=requested_cr,actual_cbr=k/3072 if k is not None else rate_info(g.CR,cfg.conv_dim,cfg.rate_mode)['complex_uses_per_source_value'],snr_db=float(snr.mean()),symbols=k,d_loss=float(d_loss.detach()),d_adv=float(d_adv.detach()),d_gp=float(gp.detach()),d_domain=float(d_cls.detach()),d_label=float(d_lab.detach()),g_loss='',g_adv='',g_domain='',g_label='',g_cycle='',g_identity='')
    if step%cfg.n_critic==0:
        d.requires_grad_(False); go.zero_grad(set_to_none=True)
        try:
            with amp_ctx(cfg,device):
                fake=g(real,'AWGN',snr,target,k=k); fgan,fcls,flab=d(fake)
                adv=-fgan.float().mean(); cls=F.cross_entropy(fcls,target); lab=F.cross_entropy(flab,label)
                cycle=(real-g(fake,'AWGN',snr,dm,k=k).float()).abs().mean()
                identity=(real-g(real,'AWGN',snr,dm,k=k).float()).abs().mean() if cfg.identity_weight else real.new_zeros(())
                loss=adv+cls+cfg.label_weight*lab+(10. if cfg.recipe=='paper20' else 1.)*cycle+cfg.identity_weight*identity
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite G loss')
            loss.backward(); go.step()
        finally: d.requires_grad_(True)
        log.update(g_loss=float(loss.detach()),g_adv=float(adv.detach()),g_domain=float(cls.detach()),g_label=float(lab.detach()),g_cycle=float(cycle.detach()),g_identity=float(identity.detach()))
    return log


def train_one(cfg,cr,domains,device):
    folder=model_dir(cfg,cr); folder.mkdir(parents=True,exist_ok=True)
    ds=ConcatDataset(domains); info=[x.info for x in domains]; sig=training_signature(cfg,cr,info)
    seed_all(cfg.seed); g=Generator(conv_dim=cfg.conv_dim,CR=cr,rate_mode=cfg.rate_mode).to(device)
    d=Discriminator(conv_dim=cfg.conv_dim).to(device)
    go=torch.optim.Adam(g.parameters(),lr=cfg.lr,betas=(.5,.999)); do=torch.optim.Adam(d.parameters(),lr=cfg.lr,betas=(.5,.999))
    state=folder/'latest.pt'; epoch=offset=step=0
    if state.exists():
        ck=torch.load(state,map_location='cpu',weights_only=True)
        if ck['signature']!=sig: raise ValueError(f'Run config/data changed: {state}. Use another run_name, not an incompatible checkpoint.')
        g.load_state_dict(ck['g']); d.load_state_dict(ck['d']); go.load_state_dict(ck['go']); do.load_state_dict(ck['do'])
        epoch,offset,step=ck['epoch'],ck['offset'],ck['step']; restore_rng(ck['rng']); del ck
        print(f'Resume CR={cr}: epoch {epoch+1}, batch {offset}, step {step}')
    elif (folder/'final_gen.pt').exists(): raise RuntimeError('Final weights exist without resume checkpoint. Use a new run_name.')
    if epoch==cfg.epochs and offset==0 and (folder/'final_gen.pt').exists():
        final=torch.load(folder/'final_gen.pt',map_location='cpu',weights_only=True)
        if final['signature']==sig and final['epoch']==epoch and final['step']==step:
            print(f'Already complete CR={cr}, step={step}; keeping final weights and evaluation cache.')
            return
        del final
    log_path=folder/'train_log.csv'
    if log_path.exists():
        previous=[r for r in read_csv(log_path) if int(r['step'])<=step]
        if previous: write_csv(previous,log_path)
        else: log_path.unlink()
    sampling_path=folder/'rate_sampling.csv'
    if sampling_path.exists():
        previous=[r for r in read_csv(sampling_path) if int(r['step'])<=step]
        if previous:write_csv(previous,sampling_path)
        else:sampling_path.unlink()
    atomic_json({'signature':sig,'rate':rate_info(cr,cfg.conv_dim,cfg.rate_mode)},folder/'config.json')
    full_batches=len(ds)//cfg.batch_size
    batches=min(full_batches,cfg.max_steps_per_epoch or full_batches)
    if batches<1: raise ValueError('Dataset smaller than one batch; reduce batch_size.')
    def save(ep,off):
        atomic_save(dict(signature=sig,g=g.state_dict(),d=d.state_dict(),go=go.state_dict(),do=do.state_dict(),epoch=ep,offset=off,step=step,rng=rng_state()),state)
    if epoch>cfg.epochs: raise ValueError('Checkpoint is trained for more epochs than requested. Set epochs >= completed epochs or new run.')
    for ep in range(epoch,cfg.epochs):
        g.train(); d.train()
        if cfg.recipe=='paper20':
            stable=max(1,cfg.epochs//2); factor=1. if ep<stable else (cfg.epochs-ep)/(cfg.epochs-stable)
            for opt in (go,do):
                for pg in opt.param_groups:pg['lr']=cfg.lr*factor
        # Exact deterministic shuffled order for each epoch; resume from completed batch offset.
        order=torch.randperm(len(ds),generator=torch.Generator().manual_seed(cfg.seed+ep+1)).tolist()
        start=offset if ep==epoch else 0
        if start>batches: raise ValueError('Invalid checkpoint offset')
        loader=make_loader(ds,cfg,device,sampler=order[start*cfg.batch_size:batches*cfg.batch_size],drop_last=True)
        bar=tqdm(enumerate(loader,start),total=batches,initial=start,desc=f'Variable CR epoch {ep+1}/{cfg.epochs}' if cfg.rate_mode=='paper_cbr' else f'CR {cr:.1f} epoch {ep+1}/{cfg.epochs}')
        for i,b in bar:
            step+=1; logs=train_step(g,d,go,do,b,step,cfg,device)
            if cfg.rate_mode=='paper_cbr':append_csv(sampling_path,dict(step=step,requested_cr=logs['requested_cr'],actual_cbr=logs['actual_cbr'],symbols=logs['symbols'],snr_db=logs['snr_db']))
            if step%cfg.log_steps==0 or i==batches-1:
                append_csv(folder/'train_log.csv',dict(epoch=ep+1,batch=i+1,step=step,**logs)); bar.set_postfix(d=f"{logs['d_loss']:.3f}",g=logs['g_loss'])
            if step%cfg.log_steps==0 or i==batches-1:atomic_json({'step':step,'total':cfg.epochs*batches,'epoch':ep+1,'g_updates':step//cfg.n_critic},folder/'progress.json')
            if step%cfg.checkpoint_steps==0 and i+1<batches: save(ep,i+1)
        save(ep+1,0); offset=0
        if cfg.snapshot_epochs and (ep+1)%cfg.snapshot_epochs==0:
            atomic_save(dict(g=g.state_dict(),signature=sig,epoch=ep+1,step=step),folder/f'gen_epoch_{ep+1:03d}.pt')
    atomic_save(dict(g=g.state_dict(),signature=sig,epoch=cfg.epochs,step=step),folder/'final_gen.pt')
    print(f'Completed CR={cr}, step={step} -> {folder}')
    del g,d,go,do
    if device.type=='cuda': torch.cuda.empty_cache()


def train_all(cfg,device=None):
    cfg.validate(); device=device or get_device()
    if cfg.amp=='bf16' and (device.type!='cuda' or not torch.cuda.is_bf16_supported()): raise RuntimeError('BF16 unsupported: set amp=off.')
    if device.type=='cuda': torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    cfg.root.mkdir(parents=True,exist_ok=True)
    atomic_json(dict(config=asdict(cfg),torch=str(torch.__version__),cuda=torch.version.cuda,device=str(device),source_commit=SOURCE_COMMIT,version=VERSION),cfg.root/'last_requested_config.json')
    domains=load_domains(cfg,'train'); atomic_json([x.info for x in domains],cfg.root/'train_data_manifest.json')
    for cr in cfg.crs: train_one(cfg,cr,domains,device)


def load_generator(cfg,cr,device):
    folder=model_dir(cfg,cr); p=folder/'final_gen.pt'
    if cfg.eval_partial and (folder/'latest.pt').exists(): p=folder/'latest.pt'
    if not p.exists(): raise FileNotFoundError(f'{p}: finish training this CR first (or explicitly set eval_partial=True).')
    ck=torch.load(p,map_location='cpu',weights_only=True); sig=ck['signature']
    for k,v in {'cr':cr,'conv_dim':cfg.conv_dim,'rate_mode':cfg.rate_mode,'label_weight':cfg.label_weight,'identity_weight':cfg.identity_weight,'seed':cfg.seed,'train_limit_per_domain':cfg.train_limit_per_domain,'max_steps_per_epoch':cfg.max_steps_per_epoch}.items():
        if sig[k]!=v: raise ValueError(f'Checkpoint signature mismatch {k}: {sig[k]} != {v}')
    if not cfg.eval_partial and ck['epoch']!=cfg.epochs: raise ValueError(f'{p} trained epochs={ck["epoch"]}, requested={cfg.epochs}.')
    g=Generator(conv_dim=cfg.conv_dim,CR=cr,rate_mode=cfg.rate_mode).to(device); g.load_state_dict(ck['g']); g.eval()
    return g,dict(cr=cr,epoch=ck['epoch'],step=ck['step'],path=str(p),mtime_ns=p.stat().st_mtime_ns,size=p.stat().st_size)


def ssim_per_image(x,y):
    # Standard Gaussian SSIM (11x11, sigma=1.5, valid, population covariance, data_range=1).
    z=torch.arange(11,device=x.device,dtype=torch.float32)-5
    w=torch.exp(-z.square()/(2*1.5**2)); w=w/w.sum(); win=(w[:,None]*w[None,:]).expand(x.shape[1],1,11,11).contiguous()
    def filt(a): return F.conv2d(a,win,groups=x.shape[1])
    mx,my=filt(x),filt(y); vx=(filt(x*x)-mx*mx).clamp_min(0); vy=(filt(y*y)-my*my).clamp_min(0); cov=filt(x*y)-mx*my
    return (((2*mx*my+0.01**2)*(2*cov+0.03**2))/((mx*mx+my*my+0.01**2)*(vx+vy+0.03**2))).flatten(1).mean(1)


def metrics_batch(x,y,lpips_model):
    # Input [-1,1]; exact image pairs only. LPIPS standard RGB normalization [-1,1].
    x=x.float().clamp(-1,1); y=y.float().clamp(-1,1); a=(x+1)/2; b=(y+1)/2
    mse=(a-b).square().flatten(1).mean(1)
    psnr=-10*torch.log10(mse.clamp_min(1e-12)) # 120 dB ceiling for exact matches, explicit in metadata
    ssim=ssim_per_image(a,b); lp=lpips_model(x,y).reshape(len(x),-1).mean(1)
    return torch.stack((psnr,ssim,lp,mse),1)


def make_lpips(device):
    import lpips
    # Official AlexNet LPIPS v0.1 pretrained, not a random/untrained perceptual proxy.
    return lpips.LPIPS(net='alex',version='0.1',verbose=False).to(device).eval().requires_grad_(False)


def write_csv(rows,path):
    if not rows: return
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    os.replace(tmp,p)


def read_csv(p):
    with Path(p).open(newline='') as f: return list(csv.DictReader(f))


def eval_id(cfg,checkpoint_meta,data_info):
    payload=dict(checkpoints=checkpoint_meta,data=data_info,snrs=list(cfg.snrs),eval_seed=cfg.eval_seed,repeats=cfg.eval_repeats,grid_crs=list(cfg.grid_crs),grid_examples_per_domain=cfg.grid_examples_per_domain,eval_batch_size=cfg.eval_batch_size,version=VERSION)
    h=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()[:12]
    return cfg.root/'evaluation'/h,payload


def metric_rows_summary(rows):
    groups=defaultdict(list)
    for r in rows: groups[(float(r['cr']),float(r['snr_db']),r['domain'])].append(r)
    metrics=('psnr_db','ssim','lpips','mse')
    result=[]
    for (cr,snr,d),rs in sorted(groups.items()):
        n=sum(int(r['n']) for r in rs)
        vals={m:sum(float(r[m])*int(r['n']) for r in rs)/n for m in metrics}
        ri={k:rs[0][k] for k in ('rate_mode','bottleneck_channels','real_channel_values','source_rgb_values','real_values_per_source_value','complex_uses_per_source_value','nominal_feature_fraction')}
        result.append(dict(cr=cr,snr_db=snr,domain=d,n=n,repeats=len(rs),**ri,**vals))
    agg=[]; by=defaultdict(list)
    for r in result: by[(r['cr'],r['snr_db'])].append(r)
    for (cr,snr),rs in sorted(by.items()):
        # Only report aggregate once all four domains have results.
        if len(rs)!=len(DOMAINS): continue
        for kind in ('macro','micro'):
            w=[1 if kind=='macro' else r['n'] for r in rs]
            vals={m:sum(float(r[m])*a for r,a in zip(rs,w))/sum(w) for m in metrics}
            ri={k:rs[0][k] for k in ('rate_mode','bottleneck_channels','real_channel_values','source_rgb_values','real_values_per_source_value','complex_uses_per_source_value','nominal_feature_fraction')}
            agg.append(dict(cr=cr,snr_db=snr,domain=kind,n=sum(r['n'] for r in rs),repeats=rs[0]['repeats'],**ri,**vals))
    return result,agg


def plot_curves(rows,agg,out,cfg):
    import matplotlib.pyplot as plt
    allrows=rows+agg
    for key,title in [('psnr_db','PSNR (dB)'),('ssim','SSIM'),('lpips','LPIPS (AlexNet)')]:
        fig,axes=plt.subplots(1,1,figsize=(6.2,4.2))
        for snr in cfg.snrs:
            rr=sorted([r for r in allrows if r['domain']=='macro' and r['snr_db']==snr],key=lambda r:r['cr'])
            if rr: axes.plot([r['cr'] for r in rr],[r[key] for r in rr],marker='o',label=f'SNR {snr} dB')
        axes.set(xlabel='CR (repository setting)' if cfg.rate_mode=='repo' else 'Requested complex CBR',ylabel=title,title='Same-domain reconstruction: macro mean'); axes.grid(alpha=.25); axes.legend(); fig.tight_layout()
        fig.savefig(out/f'CR_{key}_macro.png',dpi=180); fig.savefig(out/f'CR_{key}_macro.pdf'); plt.close(fig)
        fig,axs=plt.subplots(2,2,figsize=(10,7),sharex=True)
        for d,ax in zip(DOMAINS,axs.flat):
            for snr in cfg.snrs:
                rr=sorted([r for r in rows if r['domain']==d and r['snr_db']==snr],key=lambda r:r['cr'])
                if rr: ax.plot([r['cr'] for r in rr],[r[key] for r in rr],marker='o',label=f'{snr} dB')
            ax.set(title=d,xlabel='CR',ylabel=title); ax.grid(alpha=.25); ax.legend()
        fig.tight_layout(); fig.savefig(out/f'CR_{key}_domains.png',dpi=180); fig.savefig(out/f'CR_{key}_domains.pdf'); plt.close(fig)
        # Also plot the dimension-derived complex-use rate to make the repository/paper discrepancy visible.
        fig,ax=plt.subplots(figsize=(6.2,4.2))
        for snr in cfg.snrs:
            rr=sorted([r for r in agg if r['domain']=='macro' and r['snr_db']==snr],key=lambda r:r['cr'])
            if rr: ax.plot([float(r['complex_uses_per_source_value']) for r in rr],[r[key] for r in rr],marker='o',label=f'{snr} dB')
        ax.set(xlabel='Complex-use equivalent / RGB scalar',ylabel=title,title='Same-domain reconstruction: macro mean'); ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(out/f'CBR_{key}_macro.png',dpi=180); plt.close(fig)


def select_grid_examples(domains,cfg):
    # Same fixed test images across all CR/SNR, no cherry-picking. Prefer digit IDs 0,1,2,...
    examples=[]; ids=[]
    for dom,ds in enumerate(domains):
        labels=ds.local_labels(); chosen=[]
        for k in range(10):
            ix=(labels==k).nonzero(as_tuple=True)[0]
            if len(ix): chosen.append(int(ix[0]))
            if len(chosen)>=cfg.grid_examples_per_domain: break
        if len(chosen)<cfg.grid_examples_per_domain:
            chosen.extend(i for i in range(len(ds)) if i not in chosen and len(chosen)<cfg.grid_examples_per_domain)
        for i in chosen:
            examples.append(ds[i]); ids.append(dict(domain=DOMAINS[dom],index=int(i if ds.indices is None else ds.indices[i]),label=int(ds[i][1])))
    return collate(examples),ids


def show_img(ax,x):
    ax.imshow(((x.detach().cpu().float().clamp(-1,1)+1)/2).permute(1,2,0).numpy(),interpolation='nearest'); ax.set_xticks([]); ax.set_yticks([])


@torch.inference_mode()
def evaluate_all(cfg,device=None,lpips_model=None,make_grids=True):
    cfg.validate(); device=device or get_device()
    if device.type=='cuda': torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    domains=load_domains(cfg,'test')
    # Check all checkpoints before starting. No silent evaluation of incomplete sweep.
    metas=[]
    for cr in cfg.crs:
        g,m=load_generator(cfg,cr,device); metas.append(m); del g
    out,payload=eval_id(cfg,metas,[d.info for d in domains]); out.mkdir(parents=True,exist_ok=True)
    atomic_json(dict(**payload,rate_info=[rate_info(cr,cfg.conv_dim,cfg.rate_mode) for cr in cfg.crs],
                     metrics='Same-domain only: mean per-image PSNR (120 dB exact-match cap), Gaussian RGB SSIM, pretrained LPIPS AlexNet v0.1 native 32x32; macro=equal domains, micro=equal images.',
                     channel='Repository AWGN: real-coordinate power 1, noise variance 2/10^(SNR/10). Complex-use equivalent is a dimension count, not measured digital bitrate.',
                     cross_domain='No paired ground truth. Qualitative images only; no PSNR/SSIM/LPIPS to unrelated target images.'),out/'evaluation_manifest.json')
    lpips_model=lpips_model if lpips_model is not None else make_lpips(device)
    raw_path=out/'metrics_raw.csv'; rows=read_csv(raw_path) if raw_path.exists() else []
    done={(float(r['cr']),float(r['snr_db']),r['domain'],int(r['repeat'])) for r in rows}
    batch,ids=select_grid_examples(domains,cfg); xgrid,lgrid,dgrid=[a.to(device) for a in batch]; atomic_json(ids,out/'grid_sample_ids.json')
    np.savez_compressed(out/'grid_inputs.npz',images=xgrid.cpu().numpy(),labels=lgrid.cpu().numpy(),domains=dgrid.cpu().numpy())
    grid_dir=out/'grids'; grid_dir.mkdir(exist_ok=True)
    for cr in cfg.crs:
        g,_=load_generator(cfg,cr,device); ri=rate_info(cr,cfg.conv_dim,cfg.rate_mode)
        for snr in cfg.snrs:
            for di,ds in enumerate(domains):
                for rep in range(cfg.eval_repeats):
                    key=(float(cr),float(snr),DOMAINS[di],rep)
                    if key in done: continue
                    seed_all(cfg.eval_seed+di*1009+int(snr)*101+rep*100003)
                    total=torch.zeros(4,dtype=torch.float64,device=device); n=0
                    loader=make_loader(ds,cfg,device,batch_size=cfg.eval_batch_size)
                    for x,y,dm in tqdm(loader,desc=f'Eval CR={cr} SNR={snr} {DOMAINS[di]} repeat={rep}',leave=False):
                        x=x.to(device,non_blocking=True); dm=dm.to(device,non_blocking=True); s=torch.full((len(x),1),float(snr),device=device)
                        pred=g(x,'AWGN',s,dm); v=metrics_batch(x,pred,lpips_model)
                        if not torch.isfinite(v).all(): raise FloatingPointError('Nonfinite evaluation metric')
                        total+=v.double().sum(0); n+=len(x)
                    vals=(total/n).cpu().tolist(); row=dict(**ri,snr_db=float(snr),domain=DOMAINS[di],repeat=rep,n=n,psnr_db=vals[0],ssim=vals[1],lpips=vals[2],mse=vals[3]); rows.append(row); done.add(key); write_csv(rows,raw_path)
            if make_grids:
                p=grid_dir/f'cr_{cr:.3f}_snr_{snr}.npz'
                if not p.exists():
                    seed_all(cfg.eval_seed+int(snr)*101+55555); s=torch.full((len(xgrid),1),float(snr),device=device)
                    rec=g(xgrid,'AWGN',s,dgrid).cpu().numpy()
                    cross=np.stack([g(xgrid,'AWGN',s,torch.full_like(dgrid,di)).cpu().numpy() for di in range(4)]) if any(abs(cr-a)<1e-9 for a in cfg.grid_crs) else np.empty((0,))
                    tmp=p.with_suffix('.tmp.npz'); np.savez_compressed(tmp,recon=rec,cross=cross); os.replace(tmp,p)
        del g
        if device.type=='cuda': torch.cuda.empty_cache()
    by,agg=metric_rows_summary(rows); write_csv(by,out/'metrics_by_domain.csv'); write_csv(agg,out/'metrics_aggregate.csv'); plot_curves(by,agg,out,cfg)
    if make_grids: plot_grids(cfg,out,xgrid.cpu(),ids)
    print('Evaluation saved:',out); return out


def plot_grids(cfg,out,inputs,ids):
    import matplotlib.pyplot as plt
    gd=out/'grids'; crs=sorted(cfg.crs); n=len(inputs)
    for snr in cfg.snrs:
        fig,axs=plt.subplots(n,len(crs)+1,figsize=(1.35*(len(crs)+1),1.2*n),squeeze=False)
        for i,info in enumerate(ids):
            show_img(axs[i,0],inputs[i]); axs[i,0].set_ylabel(f"{info['domain']} {info['label']}",fontsize=8)
        axs[0,0].set_title('Input')
        for j,cr in enumerate(crs,1):
            with np.load(gd/f'cr_{cr:.3f}_snr_{snr}.npz') as a: rec=torch.from_numpy(a['recon'])
            for i in range(n): show_img(axs[i,j],rec[i])
            axs[0,j].set_title(f'CR {cr:g}',fontsize=9)
        fig.suptitle(f'Same-domain reconstruction | SNR {snr} dB'); fig.tight_layout(); fig.savefig(gd/f'reconstruction_all_CR_SNR_{snr}.png',dpi=170); plt.close(fig)
        for cr in crs:
            if not any(abs(cr-a)<1e-9 for a in cfg.grid_crs): continue
            with np.load(gd/f'cr_{cr:.3f}_snr_{snr}.npz') as a: cross=torch.from_numpy(a['cross'])
            fig,axs=plt.subplots(n,5,figsize=(8,1.25*n),squeeze=False)
            for i,info in enumerate(ids):
                show_img(axs[i,0],inputs[i]); axs[i,0].set_ylabel(f"{info['domain']} {info['label']}",fontsize=8)
                for j in range(4): show_img(axs[i,j+1],cross[j,i])
            for j,t in enumerate(('Input',*DOMAINS)): axs[0,j].set_title(t)
            fig.suptitle(f'Target-domain generation | CR {cr:g} | SNR {snr} dB'); fig.tight_layout(); fig.savefig(gd/f'domain_translation_CR_{cr:g}_SNR_{snr}.png',dpi=170); plt.close(fig)


def smoke_test(device=None):
    """No real data required: small G/D, D/G step, GP, batch=1, state-dict and metric sanity."""
    device=device or get_device(); seed_all(12)
    cfg=Config(conv_dim=8,batch_size=2,n_critic=1,workers=0,amp='off')
    g=Generator(conv_dim=8,CR=.2).to(device); d=Discriminator(conv_dim=8).to(device)
    go=torch.optim.Adam(g.parameters(),lr=1e-4); do=torch.optim.Adam(d.parameters(),lr=1e-4)
    x=torch.rand(2,3,32,32)*2-1; lab=torch.tensor([1,3]); dom=torch.tensor([0,1]); log=train_step(g,d,go,do,(x,lab,dom),1,cfg,device)
    g.eval(); d.eval()
    with torch.no_grad():
        z=g(x[:1].to(device),'AWGN',torch.ones(1,1,device=device)*10,dom[:1].to(device)); assert z.shape==(1,3,32,32)
        assert d(z)[1].shape==(1,4) and d(z)[2].shape==(1,10)
        a=torch.rand(2,3,32,32,device=device); assert torch.allclose(ssim_per_image(a,a),torch.ones(2,device=device),atol=1e-5)
    print('Synthetic smoke test PASSED:',log)
    return log
