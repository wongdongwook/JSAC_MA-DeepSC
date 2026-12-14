"""Runnable Colab reconstruction of JSAC MA-DeepSC experiments, Fig. 4--7.
Public source architecture extracts are in orig_*.py; missing training/evaluation is explicitly reconstructed.
No original external classifier/DeepJSCC-V weights are bundled. See README.md.
"""
from __future__ import annotations
import itertools, hashlib, json, os, random, shutil, zipfile, gc, time
from dataclasses import dataclass, asdict, replace
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader, Subset, ConcatDataset
from tqdm.auto import tqdm
from PIL import Image
import madeepsc as m
import accuracy_eval as ae
import orig_face_mascn as fm
import orig_face_mdan as fd
import orig_face_cycle as fc
import orig_digit_mdan as dm
import orig_digit_cycle as dc
import orig_jsccv as jv

VERSION='2.0.0'
CRS=(.2,.7,.1,.3,.4,.5,.6,.8,.9); SNRS=(3,10,18)
ATTRS=('Black_Hair','Blond_Hair','Brown_Hair','Male','Young')
GROUPS=('Black_Hair','Blond_Hair','Brown_Hair','Male','Female','Young','Old')
FACE_TARGETS=('Black_Hair','Blond_Hair','Gender','Age')
METHODS=('MASCN','MDAN','CycleGAN (DA)','DeepJSCC-V (no DA)','DeepJSCC-V (Retrained)')
COLORS={'MASCN':'tab:blue','MDAN':'tab:green','CycleGAN (DA)':'tab:orange','DeepJSCC-V (no DA)':'tab:red','DeepJSCC-V (Retrained)':'tab:purple'}
DROOT='/content/drive/MyDrive/JSAC_MA_DeepSC_repro/mascn_repo_full_seed2026_id0_label1_off_bs128'

@dataclass
class Config:
    dataset: str='celeba'
    data_dir: str='/content/drive/MyDrive/datasets/CelebA'
    output_dir: str='/content/drive/MyDrive/JSAC_MA_DeepSC_full_repro'
    digit_run_root: str=DROOT
    profile: str='full'
    train_crs: tuple=CRS
    eval_crs: tuple=tuple(sorted(CRS))
    snrs: tuple=SNRS
    train_methods: tuple=METHODS
    train_classifier: bool=True
    train_jscc: bool=True
    eval_methods: tuple=METHODS
    epochs: int=20
    cycle_epochs: int=20
    classifier_epochs: int=15
    digit_classifier_epochs: int=25
    batch_size: int=16
    eval_batch_size: int=16
    classifier_batch: int=64
    workers: int=2
    seed: int=2026
    split_seed: int=1234
    sample_seed: int=20261126
    noise_seed: int=7310
    repeats: int=3
    samples_per_group: int|None=None
    face_test_size: int=2000
    lr: float=1e-4
    n_critic: int=5
    lambda_rec: float=10.
    lambda_cls: float=1.
    lambda_prg: float=1.
    lambda_gp: float=10.
    # Repository-faithful real-coordinate noise power convention (P=2); independent noise across samples.
    noise_mode: str='repo_iid'
    face_conv: int=64
    digit_mdan_conv: int=64
    cycle_conv: int=16
    jscc_width: int=256
    checkpoint_steps: int=1000
    max_steps: int|None=None
    train_limit: int|None=None
    eval_partial: bool=False
    face_cache: str='/content/celeba_local_cache'
    trusted_pt: bool=False
    lpips: bool=True
    grid_samples: int=3
    def validate(self):
        assert self.dataset in ('celeba','digits') and self.profile in ('full','pilot')
        assert self.noise_mode in ('repo_iid','repo_shared','paper_iid')
        assert self.batch_size>=2 and self.eval_batch_size>=1 and self.repeats>=1 and self.epochs>=1 and self.cycle_epochs>=1
        assert self.classifier_epochs>=1 and self.digit_classifier_epochs>=1 and self.checkpoint_steps>=1
        assert all(0<c<=1 for c in self.train_crs+self.eval_crs)
        assert set(self.train_methods+self.eval_methods)<=set(METHODS)
        if self.profile=='full': assert self.max_steps is None and self.train_limit is None, 'Limited training must use pilot profile.'
        if self.dataset=='digits': assert self.noise_mode in ('repo_iid','repo_shared','paper_iid')
    def identity(self):
        q=asdict(self)
        for k in ('train_crs','eval_crs','snrs','train_methods','eval_methods','train_classifier','train_jscc','eval_batch_size','workers','repeats','samples_per_group','eval_partial','lpips','grid_samples','noise_seed','sample_seed','checkpoint_steps','data_dir','output_dir','face_cache','digit_run_root','trusted_pt'):
            q.pop(k)
        return {'version':VERSION,'source_commit':m.SOURCE_COMMIT,**q}
    @property
    def root(self): return Path(self.output_dir)/self.dataset/self.profile/digest(self.identity())

def digest(x): return hashlib.sha256(json.dumps(x,sort_keys=True,default=str).encode()).hexdigest()[:16]
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()
def atomic_csv(df,p):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_suffix('.csv.tmp'); df.to_csv(tmp,index=False); os.replace(tmp,p)
def load(p): return torch.load(p,map_location='cpu',weights_only=True)
def cleanup():
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
def device_get():
    d=m.get_device()
    if d.type=='cuda': torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cudnn.allow_tf32=True
    return d

# ----------------------------- Data ----------------------------------
def find_celeba(data_dir,cache):
    p=Path(data_dir); cache=Path(cache)
    if not p.is_dir(): raise FileNotFoundError(f'Prepare CelebA in {p}: list_attr_celeba.txt + img_align_celeba.zip OR extracted image folder.')
    attr=next((x for x in (p/'list_attr_celeba.txt',p/'Anno'/'list_attr_celeba.txt',p/'celeba'/'list_attr_celeba.txt') if x.is_file()),None)
    if attr is None:
        found=list(p.rglob('list_attr_celeba.txt')); attr=found[0] if len(found)==1 else None
    if attr is None: raise FileNotFoundError(f'list_attr_celeba.txt not found uniquely under {p}')
    candidates=[p/'img_align_celeba',p/'images',p/'Img'/'img_align_celeba',p/'celeba'/'images',p]
    for q in candidates:
        if (q/'000001.jpg').is_file(): return q,attr
    archives=list(p.rglob('img_align_celeba.zip'))
    if len(archives)!=1: raise FileNotFoundError('Need exactly one img_align_celeba.zip or extracted folder containing 000001.jpg')
    z=archives[0]; key=digest({'path':str(z),'bytes':z.stat().st_size,'mtime':z.stat().st_mtime_ns}); dest=cache/key; marker=dest/'COMPLETE.json'
    if not marker.is_file():
        dest.mkdir(parents=True,exist_ok=True)
        local=dest/'source.zip'
        if not local.exists() or local.stat().st_size!=z.stat().st_size:
            tmp=dest/'source.zip.part'; shutil.copyfile(z,tmp); os.replace(tmp,local)
        print('Extracting CelebA to local disk (the Drive copy is unchanged).')
        with zipfile.ZipFile(local) as f:
            infos=[i for i in f.infolist() if i.filename.lower().endswith('.jpg')]
            if not infos: raise ValueError('No JPEG images in archive')
            out=dest/'images'; out.mkdir(exist_ok=True)
            names=set()
            for i in tqdm(infos,desc='Extract images'):
                name=Path(i.filename).name
                if name in names: raise ValueError(f'Duplicate image name {name}')
                names.add(name)
                target=out/name
                if not target.is_file() or target.stat().st_size!=i.file_size:
                    with f.open(i) as src, open(target,'wb') as dst: shutil.copyfileobj(src,dst)
            m.atomic_json({'archive':str(z),'n':len(names)},marker)
        local.unlink(missing_ok=True)
    return dest/'images',attr

class FaceData(Dataset):
    def __init__(self,images,records,train=False,seed=2026):
        self.images=Path(images); self.records=records; self.labels=torch.tensor([x[1] for x in records],dtype=torch.float32); self.train=train; self.seed=seed; self.epoch=0
        self.info={'n':len(records),'ids_sha':digest([x[0] for x in records]),'labels_sha':hashlib.sha256(self.labels.numpy().tobytes()).hexdigest()}
    def __len__(self): return len(self.records)
    def __getitem__(self,i):
        name,_=self.records[i]
        with Image.open(self.images/name) as im:
            im=im.convert('RGB'); w,h=im.size
            if min(w,h)<178: raise ValueError(f'Image smaller than 178: {name}')
            l=(w-178)//2; t=(h-178)//2; im=im.crop((l,t,l+178,t+178)).resize((128,128),Image.Resampling.BILINEAR)
            if self.train and random.Random(self.seed+self.epoch*1000003+int(i)).random()<.5: im=im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            x=torch.from_numpy(np.array(im,copy=True)).permute(2,0,1).float()/127.5-1
        return x,self.labels[i],int(i)

def face_data(c):
    images,attr=find_celeba(c.data_dir,c.face_cache)
    lines=attr.read_text().strip().splitlines(); header=lines[1].split(); idx=[header.index(a) for a in ATTRS]
    records=[]
    for line in lines[2:]:
        a=line.split(); assert len(a)==len(header)+1
        assert all(a[1+i] in ('-1','1') for i in idx)
        records.append((a[0],[int(a[1+i]=='1') for i in idx]))
    if len(records)!=int(lines[0]): raise ValueError('Attribute count mismatch')
    if len({r[0] for r in records})!=len(records): raise ValueError('Duplicate filenames')
    if c.profile=='full' and len(records)!=202599: raise ValueError(f'Expected full CelebA 202599 images, got {len(records)}')
    random.Random(c.split_seed).shuffle(records)
    test=records[:c.face_test_size]; train=records[c.face_test_size:]
    if c.train_limit: train=train[:c.train_limit]
    if not train or not test: raise ValueError('Empty split')
    # Directory scan once, rather than 200k individual Drive stat calls.
    files={x.name for x in images.iterdir() if x.suffix.lower()=='.jpg'}
    missing=[x[0] for x in train+test if x[0] not in files]
    if missing: raise FileNotFoundError(f'{len(missing)} missing CelebA images; e.g. {missing[:5]}')
    tr=FaceData(images,train,True,c.seed); te=FaceData(images,test,False,c.seed)
    manifest={'attributes':list(ATTRS),'attr_sha256':sha(attr),'split_seed':c.split_seed,'test_size':len(te),'train_size':len(tr),'train':tr.info,'test':te.info,'image_dir':str(images),'split_note':'exactly 2000 test as paper, repository off-by-one 1999 fixed; train/val for classifier from train only'}
    print('CelebA:',len(tr),'train;',len(te),'test; images:',images)
    return tr,te,manifest

def group_indices(labels,k):
    col,bit=((0,1),(1,1),(2,1),(3,1),(3,0),(4,1),(4,0))[k]
    return torch.where(labels[:,col]==bit)[0].numpy()
def face_balanced(te,c):
    pools=[group_indices(te.labels,k) for k in range(7)]; rng=np.random.default_rng(c.sample_seed)
    # Seven overlapping attribute populations; assign each selected image once, rare groups first.
    pools=[rng.permutation(p) for p in pools]; order=sorted(range(7),key=lambda k:len(pools[k])); n=min(min(map(len,pools)),len(te)//7)
    if c.samples_per_group is not None: n=min(n,c.samples_per_group)
    while n>=1:
        used=set(); groups={}; ok=True
        for k in order:
            ix=[int(i) for i in pools[k] if int(i) not in used][:n]
            if len(ix)<n: ok=False; break
            groups[k]=ix; used.update(ix)
        if ok: return groups
        n-=1
    raise ValueError('No nonoverlapping balanced test sample across seven attribute groups')

def digits_data(c):
    cfg=ae.make_cfg(c.data_dir,c.digit_run_root,c.workers,c.trusted_pt)
    # For limited training, original MASCN and independent classifiers stay unmodified.
    tr=m.load_domains(cfg,'train'); te=m.load_domains(cfg,'test')
    return cfg,tr,te,{'train':[x.info for x in tr],'test':[x.info for x in te]}

def epoch_set(ds,e):
    if isinstance(ds,Subset): epoch_set(ds.dataset,e)
    elif isinstance(ds,ConcatDataset):
        for d in ds.datasets: epoch_set(d,e)
    elif hasattr(ds,'epoch'): ds.epoch=e

def loader(ds,c,device,batch=None,indices=None):
    kwargs=dict(batch_size=batch or c.batch_size,shuffle=False,num_workers=c.workers,pin_memory=device.type=='cuda',drop_last=False)
    if indices is not None: kwargs['sampler']=list(map(int,indices))
    if c.dataset=='digits': kwargs['collate_fn']=m.collate
    return DataLoader(ds,**kwargs)

def take(ds,inds): return Subset(ds,list(map(int,inds)))
def limit(ds,c,tag):
    if c.train_limit and len(ds)>c.train_limit: return take(ds,np.random.default_rng(c.seed+tag).permutation(len(ds))[:c.train_limit])
    return ds

# ------------------------ Source models -------------------------------
class FacePragmaticD(fm.Discriminator):
    """The public second loop expects 3 outputs but defines 2. Add independent 5-logit head."""
    def __init__(self,conv_dim=64):
        super().__init__(128,conv_dim,5,6)
        self.prg=nn.Conv2d(self.conv2.in_channels,5,kernel_size=2,bias=False)
    def forward(self,x):
        h=self.main(x); return self.conv1(h),self.conv2(h).flatten(1),self.prg(h).flatten(1)

class FaceMASCN(fm.Generator):
    def __init__(self,cr,conv_dim=64,noise_mode='repo_iid'):
        super().__init__(conv_dim,5,6,CR=cr); self.noise_mode=noise_mode
    def forward(self,x,snr,c):
        c=c[:,:,None,None].expand(-1,-1,x.shape[-2],x.shape[-1]); z=self.encoder(torch.cat((x,c),1),snr); shape=z.shape
        f=z.flatten(1).float(); f=f/f.square().mean(1,keepdim=True).clamp_min(1e-12).sqrt()
        p=1. if self.noise_mode=='paper_iid' else 2.
        noise=torch.randn_like(f); f=f+noise*(p*10**(-snr.float().reshape(-1,1)/10)).sqrt()
        return self.decoder(f.to(z.dtype).reshape(shape),snr)

class JSCCV(nn.Module):
    """Public ADJSCC-V encoder/decoder; missing weights retrained on target native data.
    Vectorized prefix mask. repo_iid fixes shared batch noise; repo_shared reproduces it.
    """
    def __init__(self,image_size=32,width=256,noise_mode='repo_iid'):
        super().__init__(); self.s=image_size//4; self.noise_mode=noise_mode; self.capacity=96 if noise_mode=='paper_iid' else 48
        self.encoder=jv.Encoder([self.capacity,self.s,self.s],5,width); self.decoder=jv.Decoder([self.capacity,self.s,self.s],5,width)
    def forward(self,x,snr,cr):
        z=self.encoder((x+1)/2,snr).float(); b,n=z.shape
        r=cr.float().reshape(-1,1)
        if self.noise_mode=='paper_iid': count=2*torch.round((n//2)*r).clamp(1,n//2).long()
        else:count=torch.round(48*r).clamp(1,48).long()*self.s**2
        mask=torch.arange(n,device=z.device)[None,:]<count
        z=z*mask; energy=z.square().sum(1,keepdim=True).clamp_min(1e-12)
        # repo normalization used ceil(n*r), not actual selected length. paper_iid uses actual count.
        power_count=count.float() if self.noise_mode=='paper_iid' else torch.ceil(n*r)
        z=z*(power_count/energy).sqrt()
        p=1. if self.noise_mode=='paper_iid' else 2.
        noise=torch.randn((1 if self.noise_mode=='repo_shared' else b,n),device=z.device,dtype=z.dtype)
        z=z+mask*noise*(p*10**(-snr.float().reshape(-1,1)/10)).sqrt()
        return self.decoder(z,snr)*2-1

def build(c,kind,cr=None):
    if kind=='mascn': return nn.ModuleDict({'g':FaceMASCN(cr,c.face_conv,c.noise_mode),'d':FacePragmaticD(c.face_conv)})
    if kind=='mdan':
        if c.dataset=='celeba': return nn.ModuleDict({'g':fd.Generator(c.face_conv,5,6),'d':fd.Discriminator(128,c.face_conv,5,6)})
        return nn.ModuleDict({'g':dm.starGAN_Generator(num_domains=4,conv_dim=c.digit_mdan_conv),'d':dm.starGAN_Discriminator(num_domains=4,conv_dim=c.digit_mdan_conv)})
    if kind=='cycle':
        mod=fc if c.dataset=='celeba' else dc
        return nn.ModuleDict({'ab':mod.Generator(conv_dim=c.cycle_conv),'ba':mod.Generator(conv_dim=c.cycle_conv),'da':mod.Discriminator(conv_dim=c.cycle_conv),'db':mod.Discriminator(conv_dim=c.cycle_conv)})
    if kind=='jscc': return nn.ModuleDict({'g':JSCCV(128 if c.dataset=='celeba' else 32,c.jscc_width,c.noise_mode)})
    if kind=='classifier': return nn.ModuleDict({'g':FaceClassifier()})
    raise ValueError(kind)

class FaceClassifier(nn.Module):
    # A train-only independent attribute classifier (not the unpublished paper classifier).
    def __init__(self):
        super().__init__()
        from torchvision.models import resnet18
        self.net=resnet18(weights=None,num_classes=5)
    def forward(self,x):
        return self.net(x)

def opts_for(models,kind,c):
    adam=lambda pars:torch.optim.Adam(pars,lr=c.lr,betas=(.5,.999))
    if kind=='cycle': return [adam(itertools.chain(models['ab'].parameters(),models['ba'].parameters())),adam(itertools.chain(models['da'].parameters(),models['db'].parameters()))]
    if kind in ('mascn','mdan'): return [adam(models['g'].parameters()),adam(models['d'].parameters())]
    if kind=='classifier': return [torch.optim.AdamW(models['g'].parameters(),lr=.001,weight_decay=1e-4)]
    return [adam(models['g'].parameters())]

def update(opt,loss):
    if not torch.isfinite(loss): raise FloatingPointError(f'Nonfinite loss {loss.item()}')
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
def bce_sum(z,y): return F.binary_cross_entropy_with_logits(z,y,reduction='sum')/len(y)
def gen_call(g,x,snr,t,kind,c): return g(x,snr,t) if kind=='mascn' else g(x,t)

def step_batch(models,opts,kind,batches,c,step,device,cr):
    x,y,d=[t.to(device,non_blocking=True) for t in batches[0]]; gopt=opts[0]
    if kind=='jscc':
        if c.noise_mode=='paper_iid':
            snr=(27*torch.rand((),device=device)).expand(len(x),1);rate=(.1+.9*torch.rand((),device=device)).expand(len(x),1)
        else:snr=torch.randint(0,28,(len(x),1),device=device).float(); rate=.1+.9*torch.rand(len(x),1,device=device)
        recon=models['g'](x,snr,rate); loss=F.mse_loss((recon+1)/2,(x+1)/2); update(gopt,loss); return {'mse':float(loss.detach())}
    if kind=='classifier':
        z=models['g'](x); loss=F.binary_cross_entropy_with_logits(z,y); update(gopt,loss); return {'bce':float(loss.detach())}
    dopt=opts[1]
    if kind=='cycle':
        a=x; b=batches[1][0].to(device,non_blocking=True); ab,ba,da,db=[models[k] for k in ('ab','ba','da','db')]
        af=ba(b); bf=ab(a)
        dl=((da(a)-1).square().mean()+da(af.detach()).square().mean()+(db(b)-1).square().mean()+db(bf.detach()).square().mean())/2
        update(dopt,dl); da.requires_grad_(False); db.requires_grad_(False)
        adv=(da(af)-1).square().mean()+(db(bf)-1).square().mean(); rec=F.l1_loss(ba(bf),a)+F.l1_loss(ab(af),b); gl=adv+10*rec
        update(gopt,gl); da.requires_grad_(True); db.requires_grad_(True); return {'d':float(dl.detach()),'g':float(gl.detach()),'rec':float(rec.detach())}
    g,D=models['g'],models['d']; face=c.dataset=='celeba'; orig=y if face else d; target=orig[torch.randperm(len(x),device=device)]
    snr=torch.randint(0,28,(len(x),1),device=device).float(); cls=bce_sum if face else F.cross_entropy
    with torch.no_grad(): fake=gen_call(g,x,snr,target,kind,c)
    r=D(x); f=D(fake); rlog=r[1].reshape(len(x),-1)
    dl=-r[0].mean()+f[0].mean()+c.lambda_cls*cls(rlog,orig)+c.lambda_gp*m.gradient_penalty(x,fake,D)
    # Paper Eq. (12): pragmatic loss on real labels. MDAN has no pragmatic loss in Eq. (21).
    if kind=='mascn': dl=dl+c.lambda_prg*F.binary_cross_entropy_with_logits(r[2],y)
    update(dopt,dl); out={'d':float(dl.detach())}
    if (step+1)%c.n_critic==0:
        D.requires_grad_(False); fake=gen_call(g,x,snr,target,kind,c); f=D(fake)
        rec=gen_call(g,fake,snr,orig,kind,c); rec_loss=F.l1_loss(rec,x)
        gl=-f[0].mean()+c.lambda_cls*cls(f[1].reshape(len(x),-1),target)+c.lambda_rec*rec_loss
        # Paper Eq. (13), requested target attribute vector. Do not reuse wrong fake logits for cycle target.
        if kind=='mascn': gl=gl+c.lambda_prg*F.binary_cross_entropy_with_logits(f[2],target)
        update(gopt,gl); D.requires_grad_(True); out.update(g=float(gl.detach()),rec=float(rec_loss.detach()))
    return out

# ------------------- Checkpointed training ----------------------------
def task_dir(c,name): return c.root/'checkpoints'/name

def signature(c,name,kind,cr,epochs,ds_sig,lengths): return {'config':c.identity(),'task':name,'kind':kind,'cr':cr,'epochs':epochs,'datasets':ds_sig,'lengths':lengths}

def train_task(c,name,kind,sets,ds_sig,device,cr=None,validation=None):
    p=task_dir(c,name); p.mkdir(parents=True,exist_ok=True); end=p/'final.pt'; last=p/'latest.pt'
    epochs=c.cycle_epochs if kind=='cycle' else c.classifier_epochs if kind=='classifier' else c.epochs
    bs=c.classifier_batch if kind=='classifier' else c.batch_size; nsteps=min(len(s)//bs for s in sets)
    if c.max_steps is not None: nsteps=min(nsteps,c.max_steps)
    if nsteps<1: raise ValueError(f'Empty training batches for {name}: {[len(s) for s in sets]}, batch {bs}')
    sig=signature(c,name,kind,cr,epochs,ds_sig,[len(s) for s in sets]); m.atomic_json(sig,p/'manifest.json')
    if end.exists():
        ck=load(end)
        if ck['signature']!=sig or ck['epoch']!=epochs: raise ValueError(f'Final checkpoint configuration mismatch: {end}')
        print('Completed; skip',name); return
    seed=c.seed+int(hashlib.sha256(name.encode()).hexdigest()[:6],16); m.seed_all(seed)
    models=build(c,kind,cr).to(device); opts=opts_for(models,kind,c); start=offset=step=0; best=-1.; hist=[]
    if last.exists():
        ck=load(last)
        if ck['signature']!=sig: raise ValueError(f'Checkpoint configuration mismatch: {last}')
        models.load_state_dict(ck['models']); [o.load_state_dict(q) for o,q in zip(opts,ck['opts'])]; start=ck['epoch']; offset=ck['offset']; step=ck['step']; best=ck['best']; hist=ck['history']; del ck
        print('Resume',name,'epoch',start,'batch',offset,'step',step)
    def save(epoch,off):
        m.atomic_save(dict(signature=sig,models=models.state_dict(),opts=[o.state_dict() for o in opts],epoch=epoch,offset=off,step=step,best=best,history=hist),last)
    for epoch in range(start,epochs):
        models.train(); [epoch_set(s,epoch) for s in sets]
        # Paper: ten epochs at initial LR, then linear decay. For other epoch counts, use half/half.
        stable=max(1,epochs//2)
        factor=1. if epoch<stable else max(1e-6,(epochs-epoch)/(epochs-stable))
        for o in opts:
            for pg in o.param_groups: pg['lr']=(.001 if kind=='classifier' else c.lr)*factor
        off=offset if epoch==start else 0; loaders=[]
        for k,s in enumerate(sets):
            ix=np.random.default_rng(seed+epoch*1009+k).permutation(len(s))[:nsteps*bs][off*bs:]
            loaders.append(loader(s,c,device,bs,ix))
        recent={}; log_steps=0
        for b,batches in enumerate(tqdm(zip(*loaders),total=nsteps-off,desc=f'{name} {epoch+1}/{epochs}',leave=False),start=off):
            # Identical per-step seeds on resume, including AWGN and target shuffle.
            m.seed_all(seed+step*17); metrics=step_batch(models,opts,kind,batches,c,step,device,cr); step+=1
            recent=metrics; log_steps+=1
            if step%c.checkpoint_steps==0: save(epoch,b+1)
            if step%250==0:
                m.atomic_json({'step':step,'total':epochs*nsteps,'epoch':epoch+1},p/'progress.json');print(name,'step',step,metrics)
        record={'epoch':epoch+1,'step':step,**recent}
        if validation is not None:
            models.eval(); correct=n=0; per=torch.zeros(5,dtype=torch.long)
            with torch.inference_mode():
                for x,y,_ in loader(validation,c,device,c.classifier_batch):
                    z=models['g'](x.to(device))>0; ok=z==y.to(device).bool(); per+=ok.sum(0).cpu(); n+=len(x); correct+=int(ok.sum())
            val=correct/(5*n); record['val_mean_attr_accuracy']=val; record.update({f'val_{a}':float(per[k]/n) for k,a in enumerate(ATTRS)})
            if val>best:
                best=val; m.atomic_save({'signature':sig,'models':models.state_dict(),'epoch':epoch+1,'val':val},p/'best.pt')
        hist.append(record); save(epoch+1,0); atomic_csv(pd.DataFrame(hist),p/'train_log.csv'); print(name,record)
    m.atomic_save(dict(signature=sig,models=models.state_dict(),epoch=epochs,step=step),end)
    m.atomic_json({'step':step,'total':epochs*nsteps,'epoch':epochs},p/'progress.json')
    del models,opts; cleanup()

def load_task(c,name,kind,device,cr=None,best=False):
    p=task_dir(c,name); ck=load(p/'final.pt'); sig=ck['signature']
    if sig['config']!=c.identity() or sig['kind']!=kind or sig['cr']!=cr or ck['epoch']!=sig['epochs']: raise ValueError(f'Checkpoint mismatch {p}')
    if best:
        ck=load(p/'best.pt'); assert ck['signature']==sig
    net=build(c,kind,cr); net.load_state_dict(ck['models']); return net.to(device).eval().requires_grad_(False)

def train_faces(c,tr,manifest,device):
    sig=manifest['train']; allset=tr
    if 'MASCN' in c.train_methods:
        for cr in c.train_crs: train_task(c,f'mascn_cr_{cr:.3f}','mascn',[allset],sig,device,cr)
    if 'MDAN' in c.train_methods: train_task(c,'mdan','mdan',[allset],sig,device)
    if 'CycleGAN (DA)' in c.train_methods:
        for a,col in [('black',0),('blond',1),('gender',3),('age',4)]:
            neg=torch.where(tr.labels[:,col]==0)[0]; pos=torch.where(tr.labels[:,col]==1)[0]
            train_task(c,'cycle_'+a,'cycle',[take(tr,neg),take(tr,pos)],{'train':sig,'pair':a},device)
    if c.train_jscc and set(c.train_methods)&set(METHODS[1:]):
        for k in range(7): train_task(c,'jscc_'+GROUPS[k],'jscc',[take(tr,group_indices(tr.labels,k))],{'train':sig,'group':GROUPS[k]},device)
    # Independent evaluator trained only on real train images, never on test/translated images.
    if c.train_classifier:
        ix=np.random.default_rng(c.seed+8127).permutation(len(tr)); nv=max(1,int(.1*len(ix))); val=FaceData(tr.images,[tr.records[i] for i in ix[:nv]],False,c.seed)
        train_task(c,'classifier','classifier',[take(tr,ix[nv:])],{'train':sig,'validation_ids':val.info},device,validation=val)

def train_digits(c,cfg,tr,manifest,device):
    sig=manifest['train']; subsets=[limit(x,c,k) for k,x in enumerate(tr)]
    if 'MDAN' in c.train_methods: train_task(c,'mdan','mdan',[ConcatDataset(subsets)],sig,device)
    if 'CycleGAN (DA)' in c.train_methods:
        for a,b in itertools.combinations(range(4),2): train_task(c,f'cycle_{a}_{b}','cycle',[subsets[a],subsets[b]],{'train':sig,'pair':[a,b]},device)
    if c.train_jscc and set(c.train_methods)&set(METHODS[1:]):
        for k in range(4): train_task(c,'jscc_'+m.DOMAINS[k],'jscc',[subsets[k]],{'train':sig,'group':k},device)

def verify_data_manifest(c,man,write=False):
    p=c.root/'data_manifest.json'
    # Local JPEG cache path can differ across Colab sessions. IDs and attribute hash must not.
    norm=lambda x:{k:v for k,v in x.items() if k!='image_dir'}
    if p.is_file() and norm(json.loads(p.read_text()))!=norm(man): raise ValueError('Dataset manifest changed. Do not mix checkpoints from different datasets.')
    if write: m.atomic_json(man,p)

def run_train(c,device):
    c.validate(); c.root.mkdir(parents=True,exist_ok=True); m.atomic_json(c.identity(),c.root/'train_config.json')
    if c.dataset=='celeba': tr,te,man=face_data(c); verify_data_manifest(c,man,True); train_faces(c,tr,man,device)
    else: cfg,tr,te,man=digits_data(c); verify_data_manifest(c,man,True); train_digits(c,cfg,tr,man,device)
    print('Training tasks done:',c.root)

# ----------------------------- Evaluation -----------------------------
def face_target(y,t):
    z=y.clone(); col=(0,1,3,4)[t]
    if t<2: z[:,:3]=0; z[:,t]=1
    else: z[:,col]=1-y[:,col]
    return z,col

def face_codec_groups(target,t):
    if t<2: return torch.full((len(target),),t,device=target.device,dtype=torch.long)
    if t==2: return torch.where(target[:,3]>0,3,4)
    return torch.where(target[:,4]>0,5,6)

def jscc_tx(bank,x,snr,cr,groups):
    out=torch.empty_like(x)
    for k in groups.unique().tolist():
        ix=groups==k; out[ix]=bank[k]['g'](x[ix],snr[ix],torch.full((int(ix.sum()),1),cr,device=x.device))
    return out

def face_cycle(cycles,x,y,target,t):
    col=(0,1,3,4)[t]; out=x.clone(); diff=y[:,col]!=target[:,col]
    for b,key in ((1,'ab'),(0,'ba')):
        ix=diff&(target[:,col]==b)
        if ix.any(): out[ix]=cycles[t][key](x[ix])
    return out

def digit_cycle(cycles,x,s,t):
    if s==t: return x
    a,b=sorted((s,t)); return cycles[(a,b)]['ab' if s==a else 'ba'](x)

def rates(c,cr,method,digit_cfg=None):
    if method=='MASCN' and c.dataset=='digits': return m.rate_info(cr,digit_cfg.conv_dim,digit_cfg.rate_mode)['complex_uses_per_source_value']
    ch=int(48*cr) if method=='MASCN' else round(48*cr)
    return ch/96. # z: ch*(H/4)*(W/4) real; /2/(3*H*W)

def need(c,name):
    p=task_dir(c,name)/'final.pt'
    if not p.is_file(): raise FileNotFoundError(f'Incomplete requested training task: {p}. Run training cell first; do not create fake curves.')
    return p

def eval_setup(c,device):
    face=c.dataset=='celeba'; meta={}; cfg=None
    if face:
        tr,te,man=face_data(c); groups=face_balanced(te,c); meta['sample_ids']={GROUPS[k]:[te.records[i][0] for i in ix] for k,ix in groups.items()}
        p=need(c,'classifier'); classifier=load_task(c,'classifier','classifier',device,best=True)['g']; nets=[classifier]; meta['classifier']=str(p)
        tests=[te]*7; indices=[groups[k] for k in range(7)]; names=list(GROUPS)
    else:
        cfg,tr,tests,man=digits_data(c); ec=ae.EvalConfig(classifier_epochs=c.digit_classifier_epochs,profile=c.profile,workers=c.workers,samples_per_source=c.samples_per_group,sample_seed=c.sample_seed,repeats=c.repeats)
        nets,clmeta=ae.train_classifiers(cfg,ec,tr,device); meta['classifiers']=clmeta; indices=[x.tolist() for x in ae.sample_indices(tests,ec)]; names=list(m.DOMAINS); meta['sample_ids']={n:i for n,i in zip(names,indices)}
    del tr; cleanup()
    return cfg,tests,nets,indices,names,man,meta

def load_eval_banks(c,device):
    mdan=cycles=jscc=None
    if 'MDAN' in c.eval_methods: mdan=load_task(c,'mdan','mdan',device)['g']
    if 'CycleGAN (DA)' in c.eval_methods:
        def gen_pair(name):
            net=load_task(c,name,'cycle',device); return nn.ModuleDict({'ab':net['ab'],'ba':net['ba']})
        if c.dataset=='celeba': cycles=[gen_pair('cycle_'+t) for t in ('black','blond','gender','age')]
        else: cycles={(a,b):gen_pair(f'cycle_{a}_{b}') for a,b in itertools.combinations(range(4),2)}
    if set(c.eval_methods)&set(METHODS[1:]):
        names=GROUPS if c.dataset=='celeba' else m.DOMAINS; jscc=[load_task(c,'jscc_'+t,'jscc',device) for t in names]
    return mdan,cycles,jscc

def face_outputs(c,method,x,y,t,snr,cr,g,mdan,cycles,jscc):
    target,col=face_target(y,t)
    if method=='MASCN': return g(x,snr,target),target,col
    if method=='DeepJSCC-V (Retrained)':
        # Upper reference: reconstruct native examples in requested population. For flip tasks,
        # encode native gender/age and score original bit, not an impossible paired target identity.
        if t<2:
            ix=y[:,col]==1; x=x[ix]; y=y[ix]; snr=snr[ix]
            if not len(x): return x,y,col
        return jscc_tx(jscc,x,snr,cr,face_codec_groups(y,t)),y,col
    if method=='MDAN': x=mdan(x,target)
    elif method=='CycleGAN (DA)': x=face_cycle(cycles,x,y,target,t)
    return jscc_tx(jscc,x,snr,cr,face_codec_groups(target,t)),target,col

def digit_outputs(c,method,x,s,t,snr,cr,g,mdan,cycles,jscc):
    target=torch.full((len(x),),t,device=x.device,dtype=torch.long)
    if method=='MASCN': return g(x,'AWGN',snr,target)
    if method=='MDAN': x=mdan(x,target)
    elif method=='CycleGAN (DA)': x=digit_cycle(cycles,x,s,t)
    return jscc_tx(jscc,x,snr,cr,target)

def available_cr(c,cfg):
    if 'MASCN' not in c.eval_methods: return list(c.eval_crs)
    crs=[]
    for cr in c.eval_crs:
        p=task_dir(c,f'mascn_cr_{cr:.3f}')/'final.pt' if c.dataset=='celeba' else m.model_dir(cfg,cr)/'final_gen.pt'
        if p.is_file(): crs.append(cr)
        elif not c.eval_partial: raise FileNotFoundError(f'Missing MASCN: {p}. For shard preview use eval_partial=True.')
    if not crs: raise ValueError('No completed requested CR')
    return crs

def file_identity(p):
    p=Path(p); st=p.stat(); return {'path':str(p),'size':st.st_size,'mtime_ns':st.st_mtime_ns}

def eval_signature(c,cfg,crs,man,meta):
    paths=[]
    if 'MASCN' in c.eval_methods:
        for cr in crs: paths.append(task_dir(c,f'mascn_cr_{cr:.3f}')/'final.pt' if c.dataset=='celeba' else m.model_dir(cfg,cr)/'final_gen.pt')
    if 'MDAN' in c.eval_methods: paths.append(need(c,'mdan'))
    if 'CycleGAN (DA)' in c.eval_methods:
        names=['cycle_'+t for t in ('black','blond','gender','age')] if c.dataset=='celeba' else [f'cycle_{a}_{b}' for a,b in itertools.combinations(range(4),2)]
        paths.extend(need(c,n) for n in names)
    if set(c.eval_methods)&set(METHODS[1:]): paths.extend(need(c,'jscc_'+t) for t in (GROUPS if c.dataset=='celeba' else m.DOMAINS))
    if c.dataset=='celeba': paths.extend([need(c,'classifier'),task_dir(c,'classifier')/'best.pt'])
    return {'version':VERSION,'train':c.identity(),'eval':{'crs':crs,'snrs':c.snrs,'methods':c.eval_methods,'noise_seed':c.noise_seed,'sample_seed':c.sample_seed,'repeats':c.repeats,'lpips':c.lpips,'eval_batch_size':c.eval_batch_size,'grid_samples':c.grid_samples},'data':man,'test_and_classifier':meta,'checkpoints':[file_identity(p) for p in paths],'protocol':'Balanced unique source groups; digits upper reference native target; noDA and CycleGAN primary cross-only; MDAN and MASCN all balanced; matched-target upper reference is not same-source transformation; source attr annotations and independent classifier.'}

@torch.inference_mode()
def clean_accuracy(c,tests,nets,indices,names,device,out):
    rows=[]
    for s,(ds,ix,name) in enumerate(zip(tests,indices,names)):
        correct=np.zeros(5 if c.dataset=='celeba' else 1); count=0
        for x,y,_ in loader(ds,c,device,c.eval_batch_size,ix):
            x=x.to(device); y=y.to(device)
            if c.dataset=='celeba': correct+=( (nets[0](x)>0)==y.bool()).sum(0).cpu().numpy()
            else: correct[0]+=int((nets[s](x).argmax(1)==y).sum())
            count+=len(x)
        rows.append({'source':name,'n':count,**{a:100*correct[k]/count for k,a in enumerate(ATTRS if c.dataset=='celeba' else ('digit_accuracy',))}})
    atomic_csv(pd.DataFrame(rows),out/'clean_classifier_accuracy.csv'); print(pd.DataFrame(rows).to_string(index=False))

@torch.inference_mode()
def evaluate_cell(c,cfg,tests,nets,indices,names,device,cr,snr,t,rep,g,d,mdan,cycles,jscc):
    face=c.dataset=='celeba'; rows=[]
    for s,(ds,ix,name) in enumerate(zip(tests,indices,names)):
        accum={method:{'n':0,'correct':0,'all5_correct':0,'joint_correct':0,'non_target_correct':0,'non_target_n':0,'changed_correct':0,'changed_n':0,'hair_correct':0} for method in c.eval_methods}
        for b,(x,y,_) in enumerate(loader(ds,c,device,c.eval_batch_size,ix)):
            x=x.to(device); y=y.to(device); sv=torch.full((len(x),1),float(snr),device=device)
            for method in c.eval_methods:
                if not face and method=='DeepJSCC-V (Retrained)' and s!=t: continue
                # All methods receive reproducible independent draws; same starting seed per batch.
                m.seed_all(c.noise_seed+rep*1000003+s*10007+t*1009+b*17)
                if face:
                    im,goal,col=face_outputs(c,method,x,y,t,sv,cr,g,mdan,cycles,jscc)
                    if not len(im): continue
                    z=nets[0](im)>0; ok=z==goal.bool(); n=len(im); correct=int(ok[:,col].sum()); all5=int(ok.all(1).sum()); joint=int(((d(im)[2]>0)==goal.bool())[:,col].sum()) if method=='MASCN' and d is not None else 0
                    other=[j for j in range(5) if j not in ([0,1,2] if t<2 else [col])]; preserve=int(ok[:,other].sum()); preserve_n=n*len(other)
                    hair=int(ok[:,:3].all(1).sum())
                    changed=(y[:,col]!=goal[:,col]) if method!='DeepJSCC-V (Retrained)' else torch.zeros(n,device=x.device,dtype=torch.bool)
                    changed_n=int(changed.sum()); changed_correct=int((ok[:,col]&changed).sum())
                else:
                    im=digit_outputs(c,method,x,s,t,sv,cr,g,mdan,cycles,jscc); n=len(y); correct=int((nets[t](im).argmax(1)==y).sum()); all5=preserve=preserve_n=hair=changed_n=changed_correct=0; joint=int((d(im)[2].argmax(1)==y).sum()) if method=='MASCN' and d is not None else 0
                a=accum[method]; a['n']+=n; a['correct']+=correct; a['all5_correct']+=all5; a['joint_correct']+=joint; a['non_target_correct']+=preserve; a['non_target_n']+=preserve_n; a['hair_correct']+=hair; a['changed_correct']+=changed_correct; a['changed_n']+=changed_n
        for method,a in accum.items():
            if not a['n']: continue
            rows.append(dict(method=method,cr=cr,snr_db=snr,target=(FACE_TARGETS if face else m.DOMAINS)[t],source=name,repeat=rep,actual_cbr=rates(c,cr,method,cfg),**a))
    return rows

@torch.inference_mode()
def identity_metrics(c,tests,indices,device,cr,snr,g,lp,out):
    p=out/'identity'/f'cr{cr:.3f}_snr{snr}.csv'
    if p.is_file(): return pd.read_csv(p).to_dict('records')
    rows=[]
    for s,(ds,ix) in enumerate(zip(tests,indices)):
        sums=np.zeros(3); n=0
        for b,(x,y,_) in enumerate(loader(ds,c,device,c.eval_batch_size,ix)):
            x=x.to(device); y=y.to(device); sv=torch.full((len(x),1),float(snr),device=device); m.seed_all(c.noise_seed+777+s*10007+b*17)
            im=g(x,sv,y); a=(x+1)/2; z=(im+1)/2; mse=(a-z).square().flatten(1).mean(1)
            ps=-10*torch.log10(mse.clamp_min(1e-12)); ss=m.ssim_per_image(a,z); ll=lp(x,im).flatten(1).mean(1) if lp is not None else torch.full_like(ps,float('nan'))
            sums+=torch.stack((ps,ss,ll),1).sum(0).cpu().numpy(); n+=len(x)
        rows.append({'cr':cr,'snr_db':snr,'source_group':GROUPS[s],'n':n,'psnr_db':sums[0]/n,'ssim':sums[1]/n,'lpips':sums[2]/n})
    atomic_csv(pd.DataFrame(rows),p); return rows

@torch.inference_mode()
def grids(c,cfg,tests,indices,nets,device,cr,g,mdan,cycles,jscc,out):
    import matplotlib.pyplot as plt
    face=c.dataset=='celeba'
    if not any(abs(cr-q)<1e-6 for q in (.2,.7)) or 3 not in c.snrs: return
    methods=[q for q in ('CycleGAN (DA)','MDAN','MASCN') if q in c.eval_methods]
    if not methods: return
    # Fixed, non-cherry-picked examples. Digit paper panels use MNIST and SYN; include all sources.
    cases=[(0,indices[0][:c.grid_samples])] if face else [(s,indices[s][:c.grid_samples]) for s in range(4)]
    if face:
        flat=[i for group in indices for i in group]; cases=[(0,flat[:c.grid_samples])]
    for s,ix in cases:
        ds=tests[s]; batch=next(iter(loader(ds,c,device,len(ix),ix))); x,y,_=batch; x=x.to(device); y=y.to(device)
        sv=torch.full((len(x),1),3.,device=device); targets=FACE_TARGETS if face else m.DOMAINS
        for k in range(len(x)):
            fig,axs=plt.subplots(len(methods),5,figsize=(10,2.15*len(methods)),squeeze=False)
            for j,method in enumerate(methods):
                imglist=[x[k]]
                for t in range(4):
                    m.seed_all(c.noise_seed+s*10007+t*1009+k)
                    if face: im,_,_=face_outputs(c,method,x[k:k+1],y[k:k+1],t,sv[k:k+1],cr,g,mdan,cycles,jscc)
                    else: im=digit_outputs(c,method,x[k:k+1],s,t,sv[k:k+1],cr,g,mdan,cycles,jscc)
                    imglist.append(im[0])
                for a,im,title in zip(axs[j],imglist,['Input',*targets]):
                    a.imshow(((im.cpu().permute(1,2,0).numpy()+1)/2).clip(0,1)); a.set_xticks([]);a.set_yticks([])
                    if j==0: a.set_title(title,fontsize=10)
                axs[j,0].set_ylabel(method,fontsize=10)
            fig.suptitle(f'CR={cr:g}, SNR=3 dB | held-out example {ix[k]}');fig.tight_layout(); path=out/'grids'/f'fig{7 if face else 5}_source{s}_id{ix[k]}_cr{cr:.1f}.png';path.parent.mkdir(exist_ok=True);fig.savefig(path,dpi=160);plt.close(fig)

def combine_qualitative(c,out):
    # Paper-style two-panel figure using fixed, held-out samples. No cherry-picking by score.
    import matplotlib.pyplot as plt
    face=c.dataset=='celeba'; number=7 if face else 5
    left=sorted((out/'grids').glob(f'fig{number}_source0_id*_cr0.2.png'))
    right=sorted((out/'grids').glob(f'fig{number}_source{0 if face else 2}_id*_cr0.7.png'))
    if not left or not right: return
    fig,axs=plt.subplots(1,2,figsize=(15,5.5))
    for a,p,title in zip(axs,[left[0],right[0]],['(a) CR=0.2, SNR=3 dB','(b) CR=0.7, SNR=3 dB']):
        a.imshow(plt.imread(p));a.axis('off');a.set_title(title)
    fig.tight_layout();fig.savefig(out/f'Fig{number}_qualitative_comparison.png',dpi=180,bbox_inches='tight');plt.close(fig)
    m.atomic_json({'left':left[0].name,'right':right[0].name,'note':'fixed held-out examples; not the exact original paper images'},out/f'Fig{number}_sample_manifest.json')

def summarize(c,raw,out):
    import matplotlib.pyplot as plt
    atomic_csv(raw,out/'accuracy_source_target_repeats.csv'); raw=raw.copy()
    # Every source count is retained. Paper Fig. 4 repo evaluates CycleGAN on other domains,
    # retrained on native target, MDAN/MASCN mixed. Primary no-DA uses cross-only.
    if c.dataset=='digits':
        p=raw[(~raw.method.isin(['CycleGAN (DA)','DeepJSCC-V (no DA)']))|(raw.source!=raw.target)].copy()
    else: p=raw.copy()
    def summary(frame):
        keys=['method','cr','snr_db','target','actual_cbr']; counts=['n','correct','all5_correct','joint_correct','non_target_correct','non_target_n','changed_correct','changed_n','hair_correct']
        r=frame.groupby(keys+['repeat'],as_index=False)[counts].sum(); r['accuracy_pct']=100*r.correct/r.n
        r['joint_pct']=np.where(r.method=='MASCN',100*r.joint_correct/r.n,np.nan)
        r['all5_pct']=100*r.all5_correct/r.n if c.dataset=='celeba' else np.nan
        r['preserved_pct']=100*r.non_target_correct/r.non_target_n.replace(0,np.nan)
        r['changed_only_pct']=100*r.changed_correct/r.changed_n.replace(0,np.nan)
        r['hair_triplet_pct']=100*r.hair_correct/r.n if c.dataset=='celeba' else np.nan
        s=r.groupby(keys,as_index=False).agg(accuracy_pct=('accuracy_pct','mean'),noise_sd_pp=('accuracy_pct','std'),joint_pct=('joint_pct','mean'),all5_pct=('all5_pct','mean'),preserved_pct=('preserved_pct','mean'),changed_only_pct=('changed_only_pct','mean'),hair_triplet_pct=('hair_triplet_pct','mean'),n=('n','first'),changed_n=('changed_n','first'),repeats=('repeat','nunique')); return r,s
    r,s=summary(p); atomic_csv(r,out/'accuracy_target_repeats.csv'); atomic_csv(s,out/'accuracy_target_summary.csv')
    _,a=summary(raw); atomic_csv(a,out/'all_available_sources_summary.csv')
    if c.dataset=='digits':
        _,cross=summary(raw[(raw.source!=raw.target)&(raw.method!='DeepJSCC-V (Retrained)')]); atomic_csv(cross,out/'cross_only_summary.csv')
    targets=FACE_TARGETS if c.dataset=='celeba' else ('MNIST','USPS','MNISTM','SYN'); fig,axes=plt.subplots(4,len(c.snrs),figsize=(max(8,4.5*len(c.snrs)),11),squeeze=False,sharex=True)
    for i,t in enumerate(targets):
        for j,snr in enumerate(c.snrs):
            ax=axes[i,j]
            for method in METHODS:
                q=s[(s.target==t)&(s.snr_db==snr)&(s.method==method)].sort_values('cr')
                if len(q): ax.plot(q.cr,q.accuracy_pct,'o-',label=method,ms=3,color=COLORS[method])
            ax.set_title(f'{t} | {snr} dB'); ax.set_ylim(0,101); ax.set_xticks(sorted(s.cr.unique()));ax.grid(alpha=.25)
            if j==0:ax.set_ylabel('Accuracy (%)')
            if i==3:ax.set_xlabel('Nominal CR (repo convention)')
    handles,labels=axes[0,0].get_legend_handles_labels(); fig.legend(handles,labels,loc='upper center',ncol=min(5 if len(c.snrs)>1 else 3,len(labels)),frameon=False);fig.tight_layout(rect=(0,0,1,.92 if len(c.snrs)==1 else .95));fig.savefig(out/f'Fig{6 if c.dataset=="celeba" else 4}_classification_accuracy.png',dpi=180,bbox_inches='tight');plt.close(fig)
    # CBR curves make non-equivalent nominal CRs transparent.
    fig,axes=plt.subplots(4,len(c.snrs),figsize=(max(8,4.5*len(c.snrs)),11),squeeze=False,sharex=True)
    for i,t in enumerate(targets):
        for j,snr in enumerate(c.snrs):
            ax=axes[i,j]
            for method in METHODS:
                q=s[(s.target==t)&(s.snr_db==snr)&(s.method==method)].sort_values('actual_cbr');
                if len(q): ax.plot(q.actual_cbr,q.accuracy_pct,'o-',label=method,ms=3,color=COLORS[method])
            ax.set_title(f'{t} | {snr} dB');ax.set_ylim(0,101);ax.grid(alpha=.25)
            if j==0:ax.set_ylabel('Accuracy (%)')
            if i==3:ax.set_xlabel('Complex uses / RGB source value')
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=min(5 if len(c.snrs)>1 else 3,len(labels)),frameon=False);fig.tight_layout(rect=(0,0,1,.92 if len(c.snrs)==1 else .95));fig.savefig(out/'actual_CBR_accuracy.png',dpi=170,bbox_inches='tight');plt.close(fig)
    if c.dataset=='digits':
        paper=pd.read_csv(Path(__file__).with_name('paper_fig4_mascn_approx.csv')); q=s[s.method=='MASCN'].merge(paper,on=['cr','snr_db','target'],how='left'); q['minus_paper_pp']=q.accuracy_pct-q.paper_fig4_approx_pct;atomic_csv(q,out/'mascn_vs_paper_fig4_approx.csv')
    return s


def run_eval(c,device):
    c.validate(); cfg,tests,nets,indices,names,man,meta=eval_setup(c,device); verify_data_manifest(c,man); crs=available_cr(c,cfg); sig=eval_signature(c,cfg,crs,man,meta)
    out=c.root/'evaluation'/digest(sig);out.mkdir(parents=True,exist_ok=True);m.atomic_json(sig,out/'manifest.json')
    clean_accuracy(c,tests,nets,indices,names,device,out)
    mdan,cycles,jscc=load_eval_banks(c,device); rows=[]; rd=[]
    lp=m.make_lpips(device) if c.dataset=='celeba' and c.lpips and 'MASCN' in c.eval_methods else None
    for cr in crs:
        g=d=None
        if 'MASCN' in c.eval_methods:
            if c.dataset=='celeba': net=load_task(c,f'mascn_cr_{cr:.3f}','mascn',device,cr); g,d=net['g'],net['d']; del net
            else:
                g,d,old_meta=ae.check_pair(cfg,cr,device)
                old=old_meta['signature']['datasets']
                for a,b in zip(old,man['train']):
                    for key in ('name','shape','dtype','used','file_size','minimum','maximum','scale','mtime_ns'):
                        if a[key]!=b[key]: raise ValueError(f'Original digit MASCN training data mismatch: {a["name"]} {key}')
        for snr in c.snrs:
            for t in range(4):
                for rep in range(c.repeats):
                    path=out/'parts'/f'cr{cr:.3f}_snr{snr}_target{t}_rep{rep}.csv'
                    if path.is_file(): part=pd.read_csv(path).to_dict('records')
                    else:
                        part=evaluate_cell(c,cfg,tests,nets,indices,names,device,cr,snr,t,rep,g,d,mdan,cycles,jscc); atomic_csv(pd.DataFrame(part),path)
                    rows.extend(part)
                print('Evaluated',cr,snr,t,'rows',len(rows))
            if c.dataset=='celeba' and g is not None: rd.extend(identity_metrics(c,tests,indices,device,cr,snr,g,lp,out))
        grids(c,cfg,tests,indices,nets,device,cr,g,mdan,cycles,jscc,out);del g,d;cleanup()
    raw=pd.DataFrame(rows); s=summarize(c,raw,out); combine_qualitative(c,out)
    if rd:
        import matplotlib.pyplot as plt
        df=pd.DataFrame(rd);atomic_csv(df,out/'identity_metrics_by_group.csv');agg=df.groupby(['cr','snr_db'],as_index=False)[['psnr_db','ssim','lpips']].mean();atomic_csv(agg,out/'identity_metrics_macro.csv')
        for col in ('psnr_db','ssim','lpips'):
            if agg[col].isna().all():continue
            fig,ax=plt.subplots(figsize=(6,4))
            for snr in c.snrs:
                q=agg[agg.snr_db==snr].sort_values('cr');ax.plot(q.cr,q[col],'o-',label=f'{snr} dB')
            ax.set(xlabel='Nominal CR',ylabel=col);ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(out/f'CR_{col}.png',dpi=180);plt.close(fig)
    expected={(float(cr),int(snr),t,method) for cr in crs for snr in c.snrs for t in (FACE_TARGETS if c.dataset=='celeba' else m.DOMAINS) for method in c.eval_methods}
    actual=set(zip(s.cr.astype(float),s.snr_db.astype(int),s.target,s.method)); missing=expected-actual
    if missing: raise RuntimeError(f'Missing eval combinations: {missing}')
    m.atomic_json({'conditions':len(actual),'expected_conditions':len(expected),'complete_full_sweep':len(crs)==9 and set(c.eval_methods)==set(METHODS) and len(c.snrs)==3,'profile':c.profile,'reference':'Reconstructed training/evaluation, not author checkpoint equality'},out/'COMPLETE.json')
    # Export only results, not giant checkpoints or private raw datasets.
    archive=out/'results_for_review.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in out.rglob('*'):
            if p.is_file() and p!=archive and p.suffix in ('.csv','.json','.png'): z.write(p,p.relative_to(out))
    print('Results saved:',out);return out
