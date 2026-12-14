"""New, full-data, full-rate CelebA MASCN experiments. No old run is read or changed.
Use launch_fullrate.py; physical device mapping is enforced by the launcher.
"""
from __future__ import annotations
import argparse, contextlib, fcntl, hashlib, json, math, os, random, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import full_repro as r
import monitor as mon

VERSION='fullrate-v1.0'
CRS=tuple(i/10 for i in range(1,10)); ORDER=(.2,.7,.1,.3,.4,.5,.6,.8,.9); SNRS=(3,10,18)
ARMS={
 '01_original_joint':(1.,1.,'joint','constant'),
 '02_very_weak_joint':(1.,.05,'joint','constant'),
 '03_no_task':(1.,0.,'none','constant'),
 '04_weak_domain_no_task':(.2,0.,'none','constant'),
 '05_frozen_constant':(1.,.05,'frozen','constant'),
 '06_frozen_curriculum':(1.,.05,'frozen','ramp'),
 '07_joint_curriculum':(1.,.05,'joint','ramp'),
}
SHORT=('Original joint','Weak joint','No task','Weak domain','Frozen constant','Frozen curriculum','Joint curriculum')
BASES=('MDAN','CycleGAN (DA)','DeepJSCC-V (no DA)','DeepJSCC-V (Retrained)')
TARGETS=tuple(r.FACE_TARGETS); ATTRS=tuple(r.ATTRS)
BASE_TASKS=[('mdan','mdan',None)]+[('cycle_'+s,'cycle',j) for j,s in enumerate(('black','blond','gender','age'))]+[('jscc_'+s,'jscc',j) for j,s in enumerate(r.GROUPS)]

def canonical(x): return json.loads(json.dumps(x,sort_keys=True))
def digest(x): return r.digest(canonical(x))
def jwrite(x,p): r.m.atomic_json(canonical(x),p)
def csvwrite(rows,p): r.atomic_csv(pd.DataFrame(rows),p)
def save(x,p): r.m.atomic_save(x,p)
def load(p): return r.load(p)
def seed(n): r.m.seed_all(int(n)%(2**31-1))
def info(p):
 p=Path(p); s=p.stat();return {'path':str(p),'size':s.st_size,'mtime_ns':s.st_mtime_ns}
def codehash():
 p=Path(__file__).resolve().parent; h=hashlib.sha256()
 for n in ('fullrate.py','full_repro.py','madeepsc.py','monitor.py','orig_face_mascn.py','orig_face_mdan.py','orig_face_cycle.py','orig_jsccv.py'):
  h.update(n.encode());h.update((p/n).read_bytes())
 return h.hexdigest()

@contextlib.contextmanager
def lock(p):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('a') as f:
  try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError: raise RuntimeError(f'Another process owns {p}')
  try:yield
  finally:fcntl.flock(f,fcntl.LOCK_UN)

def config(root):
 c=json.loads((root/'config.json').read_text())
 if c['version']!=VERSION or c['code_sha256']!=codehash():raise ValueError('Code version changed; use a new run directory, do not mix old checkpoints.')
 return c

def model_cfg(c):
 return r.Config(dataset='celeba',profile='full',data_dir=c['data_dir'],output_dir=c['output_dir'],batch_size=c['batch'],classifier_batch=c['classifier_batch'],epochs=c['epochs'],cycle_epochs=c['epochs'],classifier_epochs=c['classifier_epochs'],face_conv=c['face_conv'],cycle_conv=c['cycle_conv'],jscc_width=c['jscc_width'],lr=c['lr'],noise_mode='repo_iid',seed=c['seed'],lambda_rec=10.,lambda_gp=10.,n_critic=c['n_critic'])

def init(root,a):
 root=Path(root);root.mkdir(parents=True,exist_ok=True)
 c=canonical(dict(version=VERSION,code_sha256=codehash(),data_dir=str(Path(a.data).expanduser().resolve()),output_dir=str(root.resolve()),profile=a.profile,seed=a.seed,split_seed=1234,validation_seed=8711,test_seed=20261126,noise_seed=7310,epochs=a.epochs,classifier_epochs=a.classifier_epochs,batch=a.batch,classifier_batch=a.classifier_batch,eval_batch=a.eval_batch,n_critic=5,lr=1e-4,crs=CRS,order=ORDER,snrs=SNRS,repeats=a.repeats,precision=a.precision,tf32=True,face_conv=64 if a.profile=='full' else 2,cycle_conv=16 if a.profile=='full' else 2,jscc_width=256 if a.profile=='full' else 4,test_size=2000 if a.profile=='full' else 28,val_size=2000 if a.profile=='full' else 28,live_per_group=12 if a.profile=='full' else 1,workers=a.workers,checkpoint_steps=a.checkpoint_steps,log_steps=a.log_steps,live_steps=[100,250,500,1000],primary_norm='input_stats',gpu_cache=a.gpu_cache,lpips=not a.no_lpips,keep_optimizer=a.keep_optimizer,arms=ARMS,rec_weight=10.,gp_weight=10.,curriculum={'warmup_fraction':.5,'ramp_fraction':.25},source_commit=r.m.SOURCE_COMMIT))
 if a.profile=='full' and a.no_lpips: print('WARNING: LPIPS disabled explicitly; do not claim LPIPS results.')
 if a.profile=='full' and (a.epochs<20 or a.classifier_epochs<15):raise ValueError('Full profile requires >=20 GAN/codec and >=15 classifier epochs.')
 p=root/'config.json'
 if p.exists():
  if json.loads(p.read_text())!=c:raise ValueError(f'Run config mismatch: {p}. Resume using identical flags or a fresh output directory.')
 else:
  if any(root.iterdir()):raise ValueError(f'Refusing to use nonempty unrecognized run: {root}')
  jwrite(c,p)
 print('Run:',root, '| full rate/arms:',len(CRS),len(ARMS), '| epochs:',c['epochs'], '| batch:',c['batch'],flush=True)
 return c

def prepare(root,c):
 cache=root/'cache';cache.mkdir(exist_ok=True)
 with lock(root/'prepare.lock'):
  if (cache/'READY.json').exists():
   verify_cache(root,c); print('Shared cache ready',flush=True);return
  images,attr=r.find_celeba(c['data_dir'],str(cache/'extracted'))
  lines=attr.read_text().strip().splitlines(); header=lines[1].split(); cols=[header.index(a) for a in ATTRS]; rec=[]
  for line in lines[2:]:
   q=line.split(); assert len(q)==len(header)+1 and all(q[1+j] in ('-1','1') for j in cols)
   rec.append((q[0],[int(q[1+j]=='1') for j in cols]))
  if len(rec)!=int(lines[0]) or len({x[0] for x in rec})!=len(rec):raise ValueError('Malformed attributes')
  if c['profile']=='full' and len(rec)!=202599:raise ValueError(f'Full experiment requires 202599 images, got {len(rec)}')
  random.Random(c['split_seed']).shuffle(rec); n=len(rec); nt=c['test_size']; nv=c['val_size']; assert n>nt+nv+c['batch']
  names=[x[0] for x in rec]; y=np.array([x[1] for x in rec],np.uint8)
  files={p.name for p in images.iterdir() if p.suffix.lower()=='.jpg'}
  if not set(names)<=files:raise FileNotFoundError('Missing JPEGs, e.g. '+str(sorted(set(names)-files)[:5]))
  # Disjoint random test, validation and all remaining training. Never use test for selection.
  test=np.arange(nt,dtype=np.int64); val=np.arange(nt,nt+nv,dtype=np.int64); tr=np.arange(nt+nv,n,dtype=np.int64)
  def transform(name):
   with Image.open(images/name) as im:
    im=im.convert('RGB');w,h=im.size
    if min(w,h)<178:raise ValueError(f'Image too small: {name}')
    l=(w-178)//2;t=(h-178)//2
    return np.array(im.crop((l,t,l+178,t+178)).resize((128,128),Image.Resampling.BILINEAR),dtype=np.uint8).transpose(2,0,1)
  dst=cache/'images.npy'; tmp=cache/'images.partial.npy'; shape=(n,3,128,128)
  print('Preprocessing entire data once, cache GiB=',round(np.prod(shape)/2**30,2),flush=True)
  mm=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.uint8,shape=shape)
  # Bounded chunks avoid submitting 200k futures at once.
  with ThreadPoolExecutor(max_workers=max(1,c['workers'])) as ex:
   for i in range(0,n,512):
    mm[i:i+512]=np.stack(list(ex.map(transform,names[i:i+512])))
    if i%8192==0: print('Cached',i,'/',n,flush=True)
  mm.flush();del mm;os.replace(tmp,dst)
  np.save(cache/'labels.npy',y);np.savez(cache/'splits.npz',train=tr,val=val,test=test);jwrite(names,cache/'filenames.json')
  ident={'config_hash':digest(c),'attr_sha256':r.sha(attr),'names_hash':digest(names),'labels_sha256':hashlib.sha256(y.tobytes()).hexdigest(),'shape':list(shape),'train_n':len(tr),'val_n':len(val),'test_n':len(test),'image_source':str(images),'file_bytes':dst.stat().st_size,'split':'seed 1234 shuffled, first 2000 test, next 2000 validation (full); all remaining train'}
  jwrite(ident,cache/'READY.json'); print('READY:',ident,flush=True)

def verify_cache(root,c):
 cache=root/'cache';m=json.loads((cache/'READY.json').read_text());assert m['config_hash']==digest(c),'Cache/config mismatch'
 arr=np.load(cache/'images.npy',mmap_mode='r');y=np.load(cache/'labels.npy');names=json.loads((cache/'filenames.json').read_text())
 assert list(arr.shape)==m['shape'] and arr.dtype==np.uint8 and (cache/'images.npy').stat().st_size==m['file_bytes']
 assert digest(names)==m['names_hash'] and hashlib.sha256(y.tobytes()).hexdigest()==m['labels_sha256']
 with np.load(cache/'splits.npz') as z:sp={k:z[k].copy() for k in ('train','val','test')}
 comb=np.concatenate(list(sp.values()));assert len(comb)==len(arr) and len(np.unique(comb))==len(arr) and comb.min()==0 and comb.max()==len(arr)-1
 return arr,y,names,sp,m

class Bank:
 def __init__(self,root,c,dev,cache_gpu=True):
  self.arr,self.labels,self.names,self.sp,self.meta=verify_cache(root,c);self.dev=dev;self.gpu=None
  self.y=torch.from_numpy(self.labels).to(dev,dtype=torch.float32)
  if cache_gpu and dev.type=='cuda' and c['gpu_cache']!='off':
   free,total=torch.cuda.mem_get_info();need=self.arr.nbytes
   if free>=need+48*2**30 or c['gpu_cache']=='on':
    if free<need+16*2**30:raise RuntimeError('Not enough free VRAM for forced GPU data cache. Use --gpu-cache off in a new run.')
    self.gpu=torch.empty(self.arr.shape,dtype=torch.uint8,device=dev)
    for i in range(0,len(self.arr),1024):self.gpu[i:i+1024].copy_(torch.from_numpy(np.array(self.arr[i:i+1024],copy=True)))
    print(f'GPU dataset cache {need/2**30:.2f} GiB, full data',flush=True)
  print('Split sizes:',{k:len(v) for k,v in self.sp.items()},'GPU cache:',self.gpu is not None,flush=True)
 def batch(self,ix,flip_seed=None):
  ix=np.asarray(ix,dtype=np.int64);t=torch.as_tensor(ix,device=self.dev)
  x=self.gpu[t] if self.gpu is not None else torch.from_numpy(np.array(self.arr[ix],copy=True)).to(self.dev)
  if flip_seed is not None:
   flip=np.random.default_rng(flip_seed).random(len(ix))<.5
   if flip.any():
    mask=torch.as_tensor(flip,device=self.dev);x[mask]=x[mask].flip(-1)
  return x.float().div_(127.5).sub_(1.),self.y[t]
 def group(self,ix,j):
  col,bit=((0,1),(1,1),(2,1),(3,1),(3,0),(4,1),(4,0))[j]
  return ix[self.labels[ix,col]==bit]
 def balanced(self,ix,seed_,cap=None):
  pools=[np.random.default_rng(seed_+j*1009).permutation(self.group(ix,j)) for j in range(7)]
  n=min(min(map(len,pools)),len(ix)//7,cap if cap is not None else len(ix))
  order=sorted(range(7),key=lambda j:len(pools[j]))
  while n:
   used=set();out={}
   for j in order:
    q=[int(i) for i in pools[j] if int(i) not in used][:n]
    if len(q)!=n:break
    out[j]=q;used.update(q)
   if len(out)==7:return np.array([i for j in range(7) for i in out[j]],np.int64)
   n-=1
  raise ValueError('Cannot construct balanced seven-domain subset')

def dev_get(cpu=False):
 if cpu:torch.set_num_threads(2);return torch.device('cpu')
 if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError('Use launcher: exactly one CUDA device must be visible per worker.')
 d=torch.device('cuda:0');torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
 print('GPU:',torch.cuda.get_device_name(0),'visible',os.environ.get('CUDA_VISIBLE_DEVICES'),flush=True);return d

def amp(c,dev):return torch.autocast(dev.type,dtype=torch.bfloat16,enabled=c['precision']=='bf16' and dev.type=='cuda')
def batches(ix,b):
 for i in range(0,len(ix),b):yield ix[i:i+b]
def lr_factor(epoch,epochs):
 half=max(1,epochs//2);return 1. if epoch<half else (epochs-epoch)/max(1,epochs-half)
def finite_update(opt,loss):
 if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss, checkpoint preserved')
 opt.zero_grad(set_to_none=True);loss.backward();opt.step()

def sig(c,bank,task,extra=None):return canonical({'config_hash':digest(c),'data_hash':digest(bank.meta),'task':task,'extra':extra})
def chk(p,s):
 z=load(p)
 if z['signature']!=s:raise ValueError(f'Checkpoint signature mismatch: {p}')
 return z

def classifier_path(root,role):return root/'classifiers'/role

@torch.inference_mode()
def classifier_metrics(net,bank,ix,b):
 net.eval();correct=np.zeros(5);pos=np.zeros(5);tp=np.zeros(5);tn=np.zeros(5);n=0
 for ids in batches(ix,b):
  x,y=bank.batch(ids);z=net(x)>0;yy=y.bool();n+=len(y);correct+=(z==yy).sum(0).cpu().numpy();pos+=yy.sum(0).cpu().numpy();tp+=(z&yy).sum(0).cpu().numpy();tn+=((~z)&(~yy)).sum(0).cpu().numpy()
 rows=[]
 for j,a in enumerate(ATTRS):
  tpr=tp[j]/pos[j] if pos[j] else np.nan;tnr=tn[j]/(n-pos[j]) if n>pos[j] else np.nan
  rows.append(dict(attribute=a,n=n,pos_n=int(pos[j]),accuracy_pct=100*correct[j]/n,tpr_pct=100*tpr,tnr_pct=100*tnr,balanced_accuracy_pct=50*(tpr+tnr)))
 return rows

def train_classifier(root,c,bank,role,dev):
 p=classifier_path(root,role);p.mkdir(parents=True,exist_ok=True);s=sig(c,bank,'classifier_'+role);end=p/'final.pt';last=p/'latest.pt';best=p/'best.pt'
 with lock(p/'task.lock'):
  if end.exists():chk(end,s);chk(best,s);print('Skip finished classifier',role,flush=True);return
  key=c['seed']+(8127 if role=='teacher' else 19237);seed(key);net=r.FaceClassifier().to(dev);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=1e-4);ep0=0;off=0;bestv=-1.;hist=[];step=0
  if last.exists():
   z=chk(last,s);net.load_state_dict(z['net']);opt.load_state_dict(z['opt']);ep0,off,step,bestv,hist=(z[k] for k in ('epoch','offset','step','best','history'));del z
  def ck(ep,offset):save(dict(signature=s,net=net.state_dict(),opt=opt.state_dict(),epoch=ep,offset=offset,step=step,best=bestv,history=hist),last)
  tr=bank.sp['train'];bs=c['classifier_batch'];steps=math.ceil(len(tr)/bs)
  for ep in range(ep0,c['classifier_epochs']):
   net.train();order=np.random.default_rng(key+ep).permutation(tr);start=off if ep==ep0 else 0
   for o in opt.param_groups:o['lr']=.001*lr_factor(ep,c['classifier_epochs'])
   for i,ids in enumerate(batches(order[start*bs:],bs),start):
    seed(key+step*17);x,y=bank.batch(ids,key+step*17)
    with amp(c,dev):loss=F.binary_cross_entropy_with_logits(net(x),y)
    finite_update(opt,loss);step+=1
    if step%c['checkpoint_steps']==0:ck(ep,i+1)
    if step%c['log_steps']==0:print(role,'step',step,'loss',float(loss.detach()),flush=True)
   val=classifier_metrics(net,bank,bank.sp['val'],c['eval_batch']);score=float(pd.DataFrame(val).balanced_accuracy_pct.mean());hist.append({'epoch':ep+1,'step':step,'val_balanced_pct':score,'val_accuracy_pct':float(pd.DataFrame(val).accuracy_pct.mean())})
   if score>bestv:
    bestv=score;save(dict(signature=s,net=net.state_dict(),epoch=ep+1,step=step,score=score),best)
   ck(ep+1,0);csvwrite(hist,p/'train_log.csv');print(role,hist[-1],flush=True)
  final_net={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};net.load_state_dict(chk(best,s)['net']);csvwrite(classifier_metrics(net,bank,bank.sp['test'],c['eval_batch']),p/'clean_test.csv');save(dict(signature=s,net=final_net,epoch=c['classifier_epochs'],step=step),end)
  if not c['keep_optimizer']:last.unlink(missing_ok=True)

def frozen_classifier(root,c,bank,role,dev):
 p=classifier_path(root,role);s=sig(c,bank,'classifier_'+role);chk(p/'final.pt',s);z=chk(p/'best.pt',s);net=r.FaceClassifier().to(dev);net.load_state_dict(z['net']);return net.eval().requires_grad_(False)

def task_weights(arm,step,total):
 cls,final,mode,policy=ARMS[arm];scale=1.
 if policy=='ramp':scale=min(1.,max(0.,(step/total-.5)/.25))
 return cls,final*scale,mode

def mascn_step(models,opts,teacher,c,arm,x,y,step,total,dev):
 g,d=models['g'],models['d'];go,do=opts;wcls,wprg,mode=task_weights(arm,step,total);target=y[torch.randperm(len(y),device=dev)];snr=torch.randint(0,28,(len(y),1),device=dev).float()
 with torch.no_grad(),amp(c,dev):fake=g(x,snr,target)
 with amp(c,dev):
  dr=d(x);df=d(fake);adv=df[0].float().mean()-dr[0].float().mean();cls=r.bce_sum(dr[1].reshape_as(y).float(),y);prg=F.binary_cross_entropy_with_logits(dr[2].float(),y)
 gp=r.m.gradient_penalty(x,fake,d);dprg=wprg if mode=='joint' else 0.;dl=adv+wcls*cls+dprg*prg+10*gp;finite_update(do,dl)
 vals={'D_total':dl,'D_adv':adv,'D_cls_raw':cls,'D_cls_weighted':wcls*cls,'D_prg_raw':prg,'D_prg_weighted':dprg*prg,'D_gp':gp,'w_cls':wcls,'w_prg_G':wprg,'w_prg_D':dprg}
 if (step+1)%c['n_critic']==0:
  d.requires_grad_(False)
  try:
   with amp(c,dev):
    fake=g(x,snr,target);ff=d(fake);rec=g(fake,snr,y);adv=-ff[0].float().mean();cls=r.bce_sum(ff[1].reshape_as(target).float(),target);l1=F.l1_loss(rec.float(),x)
    # Frozen weights, NOT torch.no_grad: gradients must flow from teacher to generated image.
    prg=F.binary_cross_entropy_with_logits((teacher(fake) if mode=='frozen' else ff[2]).float(),target) if wprg>0 else adv.new_zeros(())
    gl=adv+wcls*cls+10*l1+wprg*prg
   finite_update(go,gl);vals.update(G_total=gl,G_adv=adv,G_cls_raw=cls,G_cls_weighted=wcls*cls,G_prg_raw=prg,G_prg_weighted=wprg*prg,G_rec_raw=l1,G_rec_weighted=10*l1)
  finally:d.requires_grad_(True)
 return {k:float(v.detach()) if isinstance(v,torch.Tensor) else v for k,v in vals.items()}

def arm_dir(root,arm,cr):return root/arm/f'cr_{cr:.3f}'
def base_dir(root,name):return root/'baselines'/name

def train_baseline_step(models,opts,c,kind,x,y,other,step,dev):
 # FP32 / TF32 baseline reference; BF16 option applies to MASCN and classifiers only.
 cc=model_cfg(c);b=[(x,y,torch.zeros(len(y),device=dev,dtype=torch.long))]
 if other is not None:b.append((other,None,None))
 return r.step_batch(models,opts,kind,b,cc,step,dev,None)

@torch.inference_mode()
def live_monitor(g,bank,evaluator,c,dev,cr,step,arm,p):
 ids=bank.balanced(bank.sp['val'],c['validation_seed'],c['live_per_group']);x,y=bank.batch(ids);x=x.cpu();y=y.cpu()
 st=mon.Settings(cr=cr,val_batch=min(c['eval_batch'],32),train_batch=c['batch'],samples_per_group=c['live_per_group'],snrs=tuple(c['snrs']),preview_n=min(2,len(ids)),primary_norm=c['primary_norm'],gradient_probe=False)
 rows,pre=mon.validate_model(g,'mascn',evaluator,x,y,st,dev,step,arm);rows=[dict(cr=cr,**q) for q in rows];mon.plot_previews(pre,p/'previews'/f'step_{step:07d}.png',f'{arm} CR {cr:g} D step {step}',False)
 q=pd.DataFrame(rows);q=q[(q.norm==c['primary_norm'])&(q.snr=='3dB')&q.target.isin(TARGETS)];score=float(.5*q.changed_only_pct.mean()+.5*q.preserve_pct.mean())
 print('LIVE',arm,'CR',cr,'step',step,'score',round(score,2),q[['target','changed_only_pct','target_accuracy_pct']].round(1).to_dict('records'),flush=True);return rows,score

def train_task(root,c,bank,dev,kind,name,cr=None,arm=None,group=None,teacher=None,evaluator=None):
 p=arm_dir(root,arm,cr) if arm else base_dir(root,name);p.mkdir(parents=True,exist_ok=True);last=p/'latest.pt';end=p/'final.pt';best=p/'best_generator.pt';s=sig(c,bank,name,{'kind':kind,'arm':arm,'cr':cr,'group':group})
 with lock(p/'task.lock'):
  if end.exists():
   z=chk(end,s);assert z['epoch']==c['epochs'];del z;print('Already complete',p,flush=True);return
  tr=bank.sp['train'];sets=[tr]
  if kind=='cycle':
   col=(0,1,3,4)[group];sets=[tr[bank.labels[tr,col]==v] for v in (0,1)]
  elif kind=='jscc':sets=[bank.group(tr,group)]
  bs=c['batch'];n=min(map(len,sets));steps=math.ceil(n/bs);total=steps*c['epochs'];assert n>0
  # Same init and permutations across all MASCN arms at a given CR.
  key=c['seed']+(int(round(cr*1000)) if arm else int(hashlib.sha256(name.encode()).hexdigest()[:6],16));seed(key)
  models=r.build(model_cfg(c),kind,cr).to(dev);opts=r.opts_for(models,kind,model_cfg(c));ep0=off=step=0;hist=[];losses=[];bestv=-1.;beststep=-1
  if last.exists():
   z=chk(last,s);models.load_state_dict(z['models']);[o.load_state_dict(v) for o,v in zip(opts,z['opts'])];ep0,off,step,hist,losses,bestv,beststep=(z[k] for k in ('epoch','offset','step','history','losses','best','beststep'));del z;print('Resume',p,step,'/',total,flush=True);csvwrite(losses,p/'train_loss.csv') if losses else None;csvwrite(hist,p/'validation.csv') if hist else None
  def ck(ep,offset):save(dict(signature=s,models=models.state_dict(),opts=[o.state_dict() for o in opts],epoch=ep,offset=offset,step=step,history=hist,losses=losses,best=bestv,beststep=beststep),last)
  def live():
   nonlocal bestv,beststep
   rows,score=live_monitor(models['g'],bank,evaluator,c,dev,cr,step,arm,p);hist.extend(rows)
   if np.isfinite(score) and score>bestv:
    bestv=score;beststep=step;save(dict(signature=s,g=models['g'].state_dict(),step=step,score=score),best)
   csvwrite(hist,p/'validation.csv');mon.plot_history(pd.DataFrame(hist),pd.DataFrame(losses),mon.Settings(primary_norm=c['primary_norm']),p/'live_curves.png',False)
  if arm and not hist:live();ck(ep0,off)
  start_time=time.monotonic();start_step=step;window={}
  for ep in range(ep0,c['epochs']):
   models.train();orders=[np.random.default_rng(key+ep*1009+j).permutation(a)[:n] for j,a in enumerate(sets)];start=off if ep==ep0 else 0
   for opt in opts:
    for pg in opt.param_groups:pg['lr']=c['lr']*lr_factor(ep,c['epochs'])
   for i,ids in enumerate(batches(orders[0][start*bs:],bs),start):
    seed(key+step*17);x,y=bank.batch(ids,key+step*17)
    other=bank.batch(orders[1][i*bs:i*bs+len(ids)],key+step*17+1)[0] if len(sets)==2 else None
    vals=mascn_step(models,opts,teacher,c,arm,x,y,step,total,dev) if arm else train_baseline_step(models,opts,c,kind,x,y,other,step,dev);step+=1
    for k,v in vals.items():window.setdefault(k,[]).append(v)
    is_log=step%c['log_steps']==0 or i==steps-1 or step in c['live_steps'];is_live=bool(arm and (step in c['live_steps'] or i==steps-1))
    if is_log:
     losses.append(dict(step=step,epoch=ep+1,**{k:float(np.mean(v)) for k,v in window.items()}));window.clear();csvwrite(losses,p/'train_loss.csv');print(name,'CR',cr,'step',step,'/',total,'epoch',ep+1,'it/s',round((step-start_step)/max(.001,time.monotonic()-start_time),2),{k:round(v,4) for k,v in losses[-1].items() if k.startswith('G_') or k in ('D_total','mse','rec','d','g')},flush=True)
    if is_live:live();models.train()
    if is_live or step%c['checkpoint_steps']==0:ck(ep,i+1)
   ck(ep+1,0)
  assert step==total
  save(dict(signature=s,models=models.state_dict(),epoch=c['epochs'],step=step,images_per_epoch=n,best_step=beststep,best_score=bestv),end)
  jwrite({'epochs':c['epochs'],'step':step,'images_per_epoch':n,'G_updates':step//c['n_critic'] if kind in ('mascn','mdan') else step,'best_step':beststep},p/'COMPLETE.json')
  if not c['keep_optimizer']:last.unlink(missing_ok=True)
  print('COMPLETE',p,flush=True);del models,opts;r.cleanup()

def train_arm(root,c,bank,dev,gpu):
 arm=list(ARMS)[gpu-1];teacher=frozen_classifier(root,c,bank,'teacher',dev) if ARMS[arm][2]=='frozen' else None;evaluator=frozen_classifier(root,c,bank,'evaluator',dev)
 for cr in c['order']:train_task(root,c,bank,dev,'mascn',f'{arm}_cr_{cr:.3f}',cr,arm,teacher=teacher,evaluator=evaluator)

def train_bases(root,c,bank,dev,gpu):
 for j,(name,kind,group) in enumerate(BASE_TASKS):
  if j%7==gpu-1:train_task(root,c,bank,dev,kind,name,group=group)

def get_model(root,c,bank,dev,kind,name,cr=None,arm=None,group=None):
 p=arm_dir(root,arm,cr) if arm else base_dir(root,name);s=sig(c,bank,name,{'kind':kind,'arm':arm,'cr':cr,'group':group});z=chk(p/'final.pt',s);assert z['epoch']==c['epochs'];models=r.build(model_cfg(c),kind,cr);models.load_state_dict(z['models']);return models.to(dev).eval().requires_grad_(False),info(p/'final.pt')

@torch.inference_mode()
def measure(g,method,bank,evaluator,ids,balanced,cr,snr,rep,c,dev,lp=None,mdan=None,cycles=None,jscc=None):
 # All held-out test IDs; balanced and all-test aggregations from the same outputs.
 rows=[];acc={};pre=[];visids=ids[:min(3,len(ids),c['eval_batch'])]
 for t in range(5 if method in ARMS else 4):
  for i,ix in enumerate(batches(ids,c['eval_batch'])):
   x,y=bank.batch(ix);sv=torch.full((len(x),1),float(snr),device=dev);target,col=r.face_target(y,t) if t<4 else (y,None);mask0=np.isin(ix,balanced)
   seed(c['noise_seed']+int(snr)*101+rep*100003+t*1009+i*17)
   if method in ARMS:out=g(x,sv,target);goal=target;keep=np.ones(len(ix),bool)
   else:
    out,goal,col=r.face_outputs(model_cfg(c),method,x,y,t,sv,cr,None,mdan,cycles,jscc);keep=(y[:,col]==1).cpu().numpy() if method=='DeepJSCC-V (Retrained)' and t<2 else np.ones(len(ix),bool)
    if not len(out):continue
   xx=x[torch.as_tensor(keep,device=dev)];yy=y[torch.as_tensor(keep,device=dev)];mask0=mask0[keep]
   if not torch.isfinite(out).all():raise FloatingPointError('Nonfinite output')
   pred=evaluator(out)>0;ok=pred==goal.bool()
   if t==4:
    a=(xx+1)/2;b=(out+1)/2;mse=(a-b).square().flatten(1).mean(1);ps=-10*torch.log10(mse.clamp_min(1e-12));ss=r.m.ssim_per_image(a,b);ll=lp(xx,out).flatten(1).mean(1) if lp is not None else None
   else:
    changed=yy[:,col]!=goal[:,col];other=[j for j in range(5) if j not in ([0,1,2] if t<2 else [col])]
   for protocol,mask in [('balanced',torch.as_tensor(mask0,device=dev)),('all_test',torch.ones(len(out),dtype=torch.bool,device=dev))]:
    if not mask.any():continue
    a=acc.setdefault((protocol,t),dict(n=0,correct=0,changed_n=0,changed_correct=0,preserve_n=0,preserve_correct=0,psnr_sum=0.,ssim_sum=0.,lpips_sum=0.,lpips_n=0));a['n']+=int(mask.sum())
    if t<4:
     a['correct']+=int(ok[mask,col].sum());a['changed_n']+=int((changed&mask).sum());a['changed_correct']+=int((changed&mask&ok[:,col]).sum());a['preserve_n']+=int(mask.sum())*len(other);a['preserve_correct']+=int(ok[mask][:,other].sum())
    else:
     a['correct']+=int(ok[mask].all(1).sum());a['psnr_sum']+=float(ps[mask].sum());a['ssim_sum']+=float(ss[mask].sum());
     if ll is not None:a['lpips_sum']+=float(ll[mask].sum());a['lpips_n']+=int(mask.sum())
   if i==0 and rep==0 and method!='DeepJSCC-V (Retrained)':pre.append(out[:len(visids)].cpu())
 for (proto,t),a in acc.items():
  n=a['n'];rows.append(dict(method=method,cr=cr,actual_cbr=(int(48*cr) if method in ARMS else round(48*cr))/96,snr_db=snr,repeat=rep,protocol=proto,target=TARGETS[t] if t<4 else 'Identity',n=n,changed_n=a['changed_n'],accuracy_pct=100*a['correct']/n,changed_only_pct=100*a['changed_correct']/a['changed_n'] if a['changed_n'] else np.nan,preserve_pct=100*a['preserve_correct']/a['preserve_n'] if a['preserve_n'] else np.nan,psnr_db=a['psnr_sum']/n if t==4 else np.nan,ssim=a['ssim_sum']/n if t==4 else np.nan,lpips=a['lpips_sum']/a['lpips_n'] if a['lpips_n'] else np.nan))
 return rows,pre

def eval_inputs(root,c,bank):
 ids=bank.sp['test'];bal=bank.balanced(ids,c['test_seed']);assert len(np.unique(bal))==len(bal);return ids,bal

def evaluate_one(root,c,bank,dev,method,cr,evaluator,lp=None,banks=None):
 if method in ARMS:
  models,meta=get_model(root,c,bank,dev,'mascn',f'{method}_cr_{cr:.3f}',cr,method);g=models['g'];del models
 else:g=None;meta=banks[3]
 # Every part is keyed by checkpoint identity; no silent stale-cache use.
 eid=digest({'checkpoint':meta,'eval':info(classifier_path(root,'evaluator')/'best.pt'),'config':digest(c),'norm':c['primary_norm']});p=root/'evaluation'/method.replace('/','_')/f'cr_{cr:.3f}';p.mkdir(parents=True,exist_ok=True);mp=p/'manifest.json';data={'id':eid,'method':method,'cr':cr,'checkpoints':meta}
 if mp.exists() and json.loads(mp.read_text())!=canonical(data):raise ValueError(f'Evaluation cache incompatible {p}')
 jwrite(data,mp);ids,bal=eval_inputs(root,c,bank);allrows=[]
 with lock(p/'eval.lock'):
  ctx=mon.norm_mode(g,c['primary_norm']) if g is not None else contextlib.nullcontext()
  with ctx:
   for snr in c['snrs']:
    for rep in range(c['repeats']):
     cp=p/f'snr{snr}_r{rep}.csv';pp=p/f'preview_snr{snr}.pt';need_preview=(rep==0 and method!='DeepJSCC-V (Retrained)' and not pp.exists())
     if cp.exists() and not need_preview:rows=pd.read_csv(cp).to_dict('records')
     else:
      rows,pre=measure(g,method,bank,evaluator,ids,bal,cr,snr,rep,c,dev,lp,*(banks[:3] if banks else (None,None,None)));csvwrite(rows,cp)
      if rep==0 and pre:save({'ids':torch.as_tensor(ids[:min(3,len(ids),c['eval_batch'])]),'input':bank.batch(ids[:min(3,len(ids),c['eval_batch'])])[0].cpu(),'outputs':torch.stack(pre,dim=1)},pp)
     allrows.extend(rows);print('EVAL',method,cr,snr,rep,flush=True)
  csvwrite(allrows,p/'metrics.csv');jwrite({'conditions':len(allrows),'balanced_n':len(bal),'all_test_n':len(ids)},p/'COMPLETE.json')
 if g is not None:del g;r.cleanup()

def eval_arm(root,c,bank,dev,gpu):
 arm=list(ARMS)[gpu-1];evaluator=frozen_classifier(root,c,bank,'evaluator',dev);lp=r.m.make_lpips(dev) if c['lpips'] else None
 for cr in c['order']:evaluate_one(root,c,bank,dev,arm,cr,evaluator,lp)

def eval_bases(root,c,bank,dev,gpu):
 # Each rate belongs to just one GPU; shared baseline bank loaded once per worker.
 crs=[v for j,v in enumerate(c['crs']) if j%7==gpu-1]
 if not crs:return
 evaluator=frozen_classifier(root,c,bank,'evaluator',dev);mdan0,im=get_model(root,c,bank,dev,'mdan','mdan');mdan=mdan0['g'];del mdan0;cycles=[];jscc=[];metas=[im]
 for name,kind,j in BASE_TASKS[1:]:
  model,meta=get_model(root,c,bank,dev,kind,name,group=j);metas.append(meta)
  if kind=='cycle':cycles.append(nn.ModuleDict({'ab':model['ab'],'ba':model['ba']}))
  else:jscc.append(model)
 # MDAN uses per-instance statistics as the original generator inference convention.
 with mon.norm_mode(mdan,c['primary_norm']):
  for cr in crs:
   for method in BASES:evaluate_one(root,c,bank,dev,method,cr,evaluator,None,(mdan,cycles,jscc,metas))

def main():
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--stage',required=True,choices=['prepare','classifier','train-arm','train-baselines','eval-arm','eval-baselines']);p.add_argument('--gpu',type=int,default=1);p.add_argument('--role',choices=['teacher','evaluator']);p.add_argument('--cpu-smoke',action='store_true');a=p.parse_args();root=Path(a.run).resolve();c=config(root)
 if a.stage=='prepare':prepare(root,c);return
 if a.cpu_smoke and c['profile']!='pilot':raise ValueError('CPU smoke only for pilot')
 if not 1<=a.gpu<=7:raise ValueError('GPU worker ID must be 1..7')
 dev=dev_get(a.cpu_smoke);bank=Bank(root,c,dev)
 if a.stage=='classifier':train_classifier(root,c,bank,a.role,dev)
 elif a.stage=='train-arm':train_arm(root,c,bank,dev,a.gpu)
 elif a.stage=='train-baselines':train_bases(root,c,bank,dev,a.gpu)
 elif a.stage=='eval-arm':eval_arm(root,c,bank,dev,a.gpu)
 elif a.stage=='eval-baselines':eval_bases(root,c,bank,dev,a.gpu)
if __name__=='__main__':main()
