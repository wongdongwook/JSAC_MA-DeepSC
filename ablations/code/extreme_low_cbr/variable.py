"""CelebA variable-rate/SNR MASCN: new experiment, not original fixed-rate weights.
Reuse data/classifier and source-derived architectures from the preceding package.
Each active space-to-depth plane is 256 real coordinates (128 complex uses).
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, time, gc, contextlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
import fullrate as f
import orig_face_mascn as orig
import full_repro as r
import live_plots as lpplot

VERSION='variable-v1.1-live'
UNITS=(1,2,4,8,16,24,36,48,64,96,132,172)
MAX_UNITS=192
SNRS=(3,10,18)
MILESTONES=(100000,200000,250000,300000,400000)
TARGETS=tuple(r.FACE_TARGETS)+('Identity',)
METRICS=('accuracy_pct','changed_only_pct','preserve_pct','psnr_db','ssim','lpips')
BASELINE_NAMES=('Separate_MDAN_JSCC','JSCC_no_DA')


def codehash():
 h=hashlib.sha256(); root=Path(__file__).parent
 for p in sorted(root.glob('*.py')):
  if p.name.startswith('test_'):continue
  h.update(p.name.encode());h.update(p.read_bytes())
 return h.hexdigest()


def config(root):
 c=json.loads((Path(root)/'config.json').read_text())
 if c['version']!=VERSION or c['code_sha256']!=codehash():raise ValueError('Different code/version: preserve the old run and use a new output directory.')
 return c


def init(root,a):
 root=Path(root);root.mkdir(parents=True,exist_ok=True)
 units=sorted(set(map(int,a.rate_units.split(','))))
 if len(units)<2 or not all(1<=k<=MAX_UNITS for k in units):raise ValueError('rate units must be distinct integers in 1..192')
 if a.arm_a==a.arm_b or a.arm_a not in f.ARMS or a.arm_b not in f.ARMS:raise ValueError('Choose two different known loss arms')
 if not 0<a.low_mass<1:raise ValueError('low-mass must be strictly between 0 and 1, so every rate remains trainable')
 if min(a.steps,a.batch,a.classifier_batch,a.classifier_epochs,a.eval_batch,a.repeats,a.checkpoint_steps,a.log_steps,a.live_interval,a.sweep_interval,a.live_per_group,a.workers)<1 or a.batch<2:raise ValueError('Invalid training configuration')
 if a.steps%5:raise ValueError('D update budget must be a multiple of 5')
 if a.profile=='full' and (a.steps<250000 or a.classifier_epochs<15):raise ValueError('Full experiment requires >=250k D updates and >=15 classifier epochs')
 if not a.low_cut>=1:raise ValueError('invalid low-rate threshold')
 c=f.canonical(dict(version=VERSION,code_sha256=codehash(),data_dir=str(Path(a.data).expanduser().resolve()),output_dir=str(root.resolve()),profile=a.profile,seed=a.seed,split_seed=1234,validation_seed=8711,test_seed=20261126,noise_seed=7310,epochs=max(2,math.ceil(a.steps/(3104 if a.profile=='full' else 7))),classifier_epochs=a.classifier_epochs,batch=a.batch,classifier_batch=a.classifier_batch,eval_batch=a.eval_batch,n_critic=5,lr=a.lr,steps=a.steps,baseline_steps=a.baseline_steps or a.steps,snrs=SNRS,repeats=a.repeats,precision=a.precision,face_conv=64 if a.profile=='full' else 2,cycle_conv=16,jscc_width=256,test_size=2000 if a.profile=='full' else 28,val_size=2000 if a.profile=='full' else 28,live_per_group=a.live_per_group if a.profile=='full' else 1,workers=a.workers,checkpoint_steps=a.checkpoint_steps,log_steps=a.log_steps,live_interval=a.live_interval,sweep_interval=a.sweep_interval,primary_norm='input_stats',gpu_cache=a.gpu_cache,lpips=not a.no_lpips,keep_optimizer=True,rate_units=units,low_cut=a.low_cut,low_mass=a.low_mass,sampling=a.sampling,snr_policy=a.snr_policy,noise_convention=a.noise_convention,arm_a=a.arm_a,arm_b=a.arm_b,gpu7=a.gpu7,task_start=a.task_start,task_ramp=a.task_ramp,lr_decay_fraction=.5,lr_end_ratio=.1,source_commit=r.m.SOURCE_COMMIT))
 if c['baseline_steps']<5 or c['baseline_steps']%5:raise ValueError('baseline steps must be divisible by 5')
 if not 0<=c['task_start']<c['task_ramp']<=c['steps']:raise ValueError('Require 0 <= task_start < task_ramp <= steps')
 p=root/'config.json'
 if p.exists():
  if json.loads(p.read_text())!=c:raise ValueError(f'Immutable run configuration differs: {p}')
 else:
  if any(root.iterdir()):raise ValueError('Refusing to use an unrelated nonempty output directory')
  f.jwrite(c,p)
 return c


def jobs(c):
 # 3 paired seeds: same data, initialization and conditions for the two arms.
 out={i+1:dict(name=f'{c["arm_a"]}_seed{i+1}',arm=c['arm_a'],seed=c['seed']+i*100003,kind='mascn') for i in range(3)}
 out.update({i+4:dict(name=f'{c["arm_b"]}_seed{i+1}',arm=c['arm_b'],seed=c['seed']+i*100003,kind='mascn') for i in range(3)})
 out[7]=dict(name='separate_baseline',arm='separate',seed=c['seed'],kind='separate') if c['gpu7']=='separate' else dict(name='01_original_joint_control_seed1',arm='01_original_joint',seed=c['seed'],kind='mascn')
 return out


def per_image_norm(net):
 # No running-stat buffers. Training and inference use identical per-image statistics.
 for m in net.modules():
  if isinstance(m,nn.InstanceNorm2d):
   m.track_running_stats=False;m.running_mean=None;m.running_var=None;m.num_batches_tracked=None
 return net


class DualAF(nn.Module):
 def __init__(self,old):
  super().__init__();self.fc1=nn.Linear(old.fc1.in_features+1,old.fc1.out_features);self.fc2=nn.Linear(old.fc2.in_features,old.fc2.out_features)
 def forward(self,x,cond):
  v=torch.cat((x.mean((2,3)),cond.to(x.dtype)),1)
  return x*torch.sigmoid(self.fc2(F.relu(self.fc1(v))))[:,:,None,None]


def apply_layers(layers,x,cond):
 for layer in layers:x=layer(x,cond) if isinstance(layer,DualAF) else layer(x)
 return x


def masked_channel(z,units,snr,noise_convention='repo',noise=None,return_info=False):
 # Full-size tensor is only the zero-padded simulator representation. Only
 # prefix planes are active and noisy. No transmission/noise on inactive planes.
 b=z.shape[0];packed=F.pixel_unshuffle(z,2).float();n=packed.shape[1]
 assert n==MAX_UNITS and packed.shape[-2:]==(16,16),packed.shape
 u=units.to(device=z.device,dtype=torch.long).reshape(b,1,1,1)
 mask=(torch.arange(n,device=z.device)[None,:,None,None]<u)
 active=packed*mask; real_count=u.float()*256
 energy=active.square().sum((1,2,3),keepdim=True)
 tx=active*(real_count/energy.clamp_min(1e-12)).sqrt()
 noise=torch.randn_like(tx) if noise is None else noise.to(tx)
 p=2. if noise_convention=='repo' else 1.
 sigma=(p*torch.pow(10.,-snr.float().reshape(b,1,1,1)/10.)).sqrt()
 rx=(tx+noise*sigma)*mask
 restored=F.pixel_shuffle(rx.to(z.dtype),2)
 return (restored,tx,rx,mask) if return_info else restored


class VariableGenerator(nn.Module):
 def __init__(self,width=64,noise_convention='repo'):
  super().__init__();self.encoder=orig.Encoder(width,5,3,CR=1);self.decoder=orig.Decoder(48,width*4,3);self.noise_convention=noise_convention
  for layers in (self.encoder.layers,self.decoder.layers):
   for j,layer in enumerate(layers):
    if isinstance(layer,orig.AF_block):layers[j]=DualAF(layer)
  per_image_norm(self)
 def forward(self,x,snr,target,units):
  b=len(x);u=units.reshape(b).float();cond=torch.stack((snr.reshape(b).float()/27.,torch.log(u)/math.log(MAX_UNITS)),dim=1)
  z=apply_layers(self.encoder.layers,torch.cat((x,target[:,:,None,None].expand(-1,-1,x.shape[-2],x.shape[-1])),1),cond)
  z=masked_channel(z,units,snr,self.noise_convention)
  return apply_layers(self.decoder.layers,z,cond)


def probabilities(c):
 u=np.asarray(c['rate_units']);p=np.ones(len(u))/len(u)
 low=u<=c['low_cut']
 if c['sampling']=='low_focus' and low.any() and (~low).any():p=np.where(low,c['low_mass']/low.sum(),(1-c['low_mass'])/(~low).sum())
 return p


def sample_conditions(c,key,step,b,dev):
 # Randomized stratified uniforms per batch, independent permutations for rate and SNR.
 rng=np.random.default_rng((int(key)+int(step)*104729+92821)%(2**63-1))
 def stratified():return rng.permutation((np.arange(b)+rng.random(b))/b)
 u=np.array(c['rate_units'])[np.minimum(np.searchsorted(np.cumsum(probabilities(c)),stratified(),side='right'),len(c['rate_units'])-1)]
 lo=0
 if c['snr_policy']=='curriculum':lo=int(round(18*max(0.,1-step/max(1,c['steps']*.25))))
 snr=lo+np.floor(stratified()*(28-lo)).astype(int)
 return torch.as_tensor(u,device=dev,dtype=torch.long),torch.as_tensor(snr,device=dev,dtype=torch.float32).reshape(-1,1)


def task_weights(c,arm,step):
 wcls,wprg,mode,policy=f.ARMS[arm]
 if policy=='ramp':wprg*=min(1.,max(0.,(step-c['task_start'])/(c['task_ramp']-c['task_start'])))
 return wcls,wprg,mode


def build(c,kind):
 if kind=='mascn':return nn.ModuleDict({'g':VariableGenerator(c['face_conv'],c['noise_convention']),'d':r.FacePragmaticD(c['face_conv'])})
 if kind=='codec':return nn.ModuleDict({'g':VariableGenerator(c['face_conv'],c['noise_convention'])})
 if kind=='mdan':return per_image_norm(r.build(f.model_cfg(c),'mdan'))
 raise ValueError(kind)


def opts_for(c,model,kind):
 opt=lambda m:torch.optim.Adam(m.parameters(),lr=c['lr'],betas=(.5,.999))
 return [opt(model['g'])]+([] if kind=='codec' else [opt(model['d'])])


def step_update(c,model,opts,teacher,arm,kind,x,y,u,snr,step,dev):
 g=model['g'];go=opts[0]
 if kind=='codec':
  with f.amp(c,dev):out=g(x,snr,torch.zeros_like(y),u);loss=F.mse_loss((out.float()+1)/2,(x+1)/2)
  f.finite_update(go,loss);return {'codec_mse':float(loss.detach())}
 d=model['d'];do=opts[1];goal=y[torch.randperm(len(y),device=dev)]
 wcls,wprg,mode=task_weights(c,arm,step) if kind=='mascn' else (1.,0.,'none')
 def gen(a,b):return g(a,snr,b,u) if kind=='mascn' else g(a,b)
 with torch.no_grad(),f.amp(c,dev):fake=gen(x,goal)
 with f.amp(c,dev):
  real=d(x);ff=d(fake);da=ff[0].float().mean()-real[0].float().mean();dc=r.bce_sum(real[1].float(),y)
  dp=F.binary_cross_entropy_with_logits(real[2].float(),y) if mode=='joint' and wprg>0 else da.new_zeros(())
 gp=r.m.gradient_penalty(x,fake,d);dl=da+wcls*dc+10*gp+(wprg*dp if mode=='joint' else 0.)
 f.finite_update(do,dl);out={'D_total':dl,'D_adv':da,'D_cls':dc,'D_prg':dp,'D_gp':gp,'w_cls':wcls,'w_task':wprg}
 if (step+1)%c['n_critic']==0:
  d.requires_grad_(False)
  try:
   with f.amp(c,dev):
    fake=gen(x,goal);ff=d(fake);rec=gen(fake,y);ga=-ff[0].float().mean();gcls=r.bce_sum(ff[1].float(),goal);l1=F.l1_loss(rec.float(),x)
    # Frozen teacher parameters; gradient passes through the image, never through teacher weights.
    prg=F.binary_cross_entropy_with_logits((teacher(fake) if mode=='frozen' else ff[2]).float(),goal) if wprg>0 else ga.new_zeros(())
    gl=ga+wcls*gcls+10*l1+wprg*prg
   f.finite_update(go,gl);out.update(G_total=gl,G_adv=ga,G_cls=gcls,G_cycle=l1,G_task=prg,G_cls_weighted=wcls*gcls,G_cycle_weighted=10*l1,G_task_weighted=wprg*prg)
  finally:d.requires_grad_(True)
 return {k:float(v.detach()) if isinstance(v,torch.Tensor) else v for k,v in out.items()}


def task_dir(root,job,kind):return Path(root)/'models'/job['name']/kind

def total_steps(c,kind):return c['steps'] if kind=='mascn' else c['baseline_steps']

def task_sig(c,bank,job,kind):return f.sig(c,bank,job['name']+'/'+kind,job)

def lr_at(c,step,total):
 a=step/total;half=c['lr_decay_fraction'];return c['lr']*(1. if a<half else 1.-(1.-c['lr_end_ratio'])*(a-half)/(1.-half))


def pct(n,d):return 100*n/d if d else float('nan')


@torch.inference_mode()
def measure(c,bank,evaluator,dev,models,kind,method,unit,snr,ids,balanced,rep,lp=None,preview_ids=None):
 # Shared held-out IDs/noise seeds across arms and rate settings. No pooled repeated n.
 keys={};pre=[];bsize=c['eval_batch'];models.eval();ids=np.asarray(ids);balanced=np.asarray(balanced)
 def infer(x,y,t):
  if kind=='mdan':return models['g'](x,t)
  if kind=='mascn':return models['g'](x,sv,t,uv)
  if kind=='separate':
   v=models['mdan'](x,t) if method==BASELINE_NAMES[0] else x
   return models['codec'](v,sv,torch.zeros_like(y),uv)
  return models['g'](x,sv,torch.zeros_like(y),uv)
 for t,name in enumerate(TARGETS):
  for j,ix in enumerate(f.batches(ids,bsize)):
   x,y=bank.batch(ix);goal,col=r.face_target(y,t) if t<4 else (y,None)
   sv=torch.full((len(x),1),float(snr),device=dev);uv=torch.full((len(x),),int(unit),dtype=torch.long,device=dev)
   f.seed(c['noise_seed']+rep*100003+int(snr)*101+t*1009+j*17)
   out=infer(x,y,goal);pred=evaluator(out)>0;ok=pred==goal.bool()
   if not torch.isfinite(out).all():raise FloatingPointError('Nonfinite output')
   if t<4:
    changed=goal[:,col]!=y[:,col];other=[i for i in range(5) if i not in ([0,1,2] if t<2 else [col])]
   else:
    a=(x+1)/2;b=(out+1)/2;ps=-10*torch.log10((a-b).square().flatten(1).mean(1).clamp_min(1e-12));ss=r.m.ssim_per_image(a,b);ll=lp(x,out).flatten(1).mean(1) if lp is not None else None
   for proto,mask in [('all',torch.ones(len(x),device=dev,dtype=torch.bool)),('balanced',torch.as_tensor(np.isin(ix,balanced),device=dev))]:
    if not mask.any():continue
    v=keys.setdefault((proto,name),dict(n=0,correct=0,changed_n=0,changed_correct=0,preserve_n=0,preserve_correct=0,psnr=0.,ssim=0.,lpips=0.,lpips_n=0));n=int(mask.sum());v['n']+=n
    if t<4:
     v['correct']+=int(ok[mask,col].sum());v['changed_n']+=int((mask&changed).sum());v['changed_correct']+=int((mask&changed&ok[:,col]).sum());v['preserve_n']+=n*len(other);v['preserve_correct']+=int(ok[mask][:,other].sum())
    else:
     v['correct']+=int(ok[mask].all(1).sum());v['psnr']+=float(ps[mask].sum());v['ssim']+=float(ss[mask].sum())
     if ll is not None:v['lpips']+=float(ll[mask].sum());v['lpips_n']+=n
 rows=[]
 for (proto,name),v in keys.items():
  rows.append(dict(method=method,units=unit,actual_cbr=unit/384,real_coordinates=unit*256,complex_uses=unit*128,snr_db=snr,repeat=rep,protocol=proto,target=name,n=v['n'],changed_n=v['changed_n'],accuracy_pct=pct(v['correct'],v['n']),changed_only_pct=pct(v['changed_correct'],v['changed_n']),preserve_pct=pct(v['preserve_correct'],v['preserve_n']),psnr_db=v['psnr']/v['n'] if name=='Identity' else np.nan,ssim=v['ssim']/v['n'] if name=='Identity' else np.nan,lpips=v['lpips']/v['lpips_n'] if v['lpips_n'] else np.nan))
 preview=None
 if preview_ids is not None:
  x,y=bank.batch(preview_ids);sv=torch.full((len(x),1),float(snr),device=dev);uv=torch.full((len(x),),int(unit),dtype=torch.long,device=dev)
  for t in range(5):
   goal,_=r.face_target(y,t) if t<4 else (y,None);f.seed(c['noise_seed']+55555+int(snr)*101+t*1009);pre.append(infer(x,y,goal).cpu())
  preview={'ids':torch.as_tensor(preview_ids),'input':x.cpu(),'outputs':torch.stack(pre,dim=1)}
 return rows,preview


def anchors(c):
 # Fixed low, middle and high conditions for live monitoring, not cherry-picked.
 u=c['rate_units'];return sorted({u[0],min(u,key=lambda k:abs(k-8)),min(u,key=lambda k:abs(k-36)),u[-1]})


def preview_plot(pre,p,title):
 import matplotlib.pyplot as plt
 p.parent.mkdir(parents=True,exist_ok=True);n=len(pre['ids']);fig,axes=plt.subplots(n,6,figsize=(11,max(2,n*2)),squeeze=False)
 for i in range(n):
  for j,im in enumerate([pre['input'][i],*pre['outputs'][i]]):
   ax=axes[i,j];ax.imshow(((im.float().permute(1,2,0).numpy()+1)/2).clip(0,1));ax.axis('off')
   if i==0:ax.set_title(('Input','Black hair','Blond hair','Gender','Age','Identity')[j],fontsize=10)
 fig.suptitle(title);fig.tight_layout();lpplot.atomic_png(fig,p)


def full_sweep_due(c,step,stop):
 return step>0 and (step==5000 or step%c['sweep_interval']==0 or step in MILESTONES or step==stop)


def live(c,bank,dev,model,job,kind,evaluator,step,p,full=False,lp=None):
 ids=bank.balanced(bank.sp['val'],c['validation_seed'],c['live_per_group']);rows=[]
 # MDAN has no channel; its monitor is a direct DA diagnostic only.
 full=bool(full and kind!='mdan');units=(c['rate_units'] if full else anchors(c)) if kind!='mdan' else [anchors(c)[-1]]
 snrs=c['snrs'] if full else ((3,18) if kind!='mdan' else (18,))
 f.jwrite(dict(validation_ids=ids.tolist(),n=len(ids),draws=1,note='Fixed held-out validation subset; no test data, no model selection from test.'),p/'validation_samples.json')
 for u in units:
  for snr in snrs:
   pre_ids=ids[:2] if (u in anchors(c) and (snr==3 or kind=='mdan')) else None
   q,pre=measure(c,bank,evaluator,dev,model,kind,job['name'],u,snr,ids,ids,0,lp if full else None,preview_ids=pre_ids);rows.extend([dict(step=step,g_updates=step if kind=='codec' else step//5,sweep='full' if full else 'anchor',**v) for v in q if v['protocol']=='balanced'])
   if pre is not None:
    preview_plot(pre,p/'previews'/f'step{step:07d}_u{u:03d}_snr{snr}.png',f'{job["name"]} {kind} | D/opt step {step} | CBR {u/384:.5f} | {snr} dB')
 q=pd.DataFrame(rows);q0=q[q.target!='Identity'];print('LIVE',job['name'],kind,step,'full sweep' if full else 'anchor','changed mean',round(q0.changed_only_pct.mean(),2),'preserve',round(q0.preserve_pct.mean(),2),'identity PSNR',round(q[q.target=='Identity'].psnr_db.mean(),2),flush=True)
 if full:lpplot.plot_snapshot(rows,p/'live_figures',step,f'{job["name"]} | D/opt {step:,}, G/opt {step if kind=="codec" else step//5:,}')
 return rows


def train_task(root,c,bank,dev,job,kind,teacher,evaluator,until=None):
 p=task_dir(root,job,kind);p.mkdir(parents=True,exist_ok=True);last=p/'latest.pt';end=p/'final.pt';signature=task_sig(c,bank,job,kind);total=total_steps(c,kind);stop=min(total,until if until is not None else total)
 with f.lock(p/'task.lock'):
  if end.is_file():z=f.chk(end,signature);assert z['step']==total;print('Already complete',p,flush=True);return True
  key=job['seed']+(0 if kind=='mascn' else (12345 if kind=='mdan' else 23456));f.seed(key);model=build(c,kind).to(dev);opts=opts_for(c,model,kind);step=0;hist=[];losses=[];rate_hist=np.zeros(MAX_UNITS+1,dtype=np.int64);snr_hist=np.zeros(28,dtype=np.int64);images_seen=0
  train_sec=0.;eval_sec=0.;io_sec=0.;eval_count=0;pending=False;pending_full=False;lp=None
  if last.exists():
   z=f.chk(last,signature);model.load_state_dict(z['models']);[o.load_state_dict(s) for o,s in zip(opts,z['opts'])];step=z['step'];hist=z['history'];losses=z['losses'];rate_hist=np.array(z['rate_hist']);snr_hist=np.array(z['snr_hist']);images_seen=z['images_seen'];train_sec=z.get('train_sec',0.);eval_sec=z.get('eval_sec',0.);io_sec=z.get('io_sec',0.);eval_count=z.get('eval_count',0);pending=z.get('pending',False);pending_full=z.get('pending_full',False);del z
  tr=bank.sp['train'];bs=c['batch'];per_epoch=math.ceil(len(tr)/bs);cached_ep=-1;window={};session_start=step;session_train0=train_sec
  def progress(phase):
   speed=(step-session_start)/max(1e-9,train_sec-session_train0) if step>session_start else (step/train_sec if train_sec>0 else 0.)
   # Estimate training only and monitoring overhead separately from observed history. Excludes initial classifiers/final test.
   remain=max(0,total-step);train_eta=remain/speed if speed>0 else None
   avg_eval=eval_sec/eval_count if eval_count else 0.;eval_eta=(math.ceil(remain/c['live_interval'])+math.ceil(remain/c['sweep_interval']))*avg_eval
   eta=train_eta+eval_eta if train_eta is not None else None
   f.jwrite(dict(phase=phase,step=step,total_steps=total,g_updates=step if kind=='codec' else step//5,total_g_updates=total if kind=='codec' else total//5,epoch_equivalent=images_seen/len(tr),images_seen=images_seen,train_seconds=train_sec,validation_seconds=eval_sec,checkpoint_seconds=io_sec,validation_count=eval_count,train_steps_per_second=speed,estimated_remaining_train_hours=train_eta/3600 if train_eta is not None else None,estimated_remaining_with_validation_hours=eta/3600 if eta is not None else None,estimate_note='Per task, observed training speed + approximate validation overhead; excludes final test, future separate jobs, I/O and interruptions',updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())),p/'progress.json')
  def checkpoint():
   nonlocal io_sec
   t=time.monotonic()
   f.save(dict(signature=signature,models=model.state_dict(),opts=[o.state_dict() for o in opts],step=step,history=hist,losses=losses,rate_hist=rate_hist.tolist(),snr_hist=snr_hist.tolist(),images_seen=images_seen,train_sec=train_sec,eval_sec=eval_sec,io_sec=io_sec,eval_count=eval_count,pending=pending,pending_full=pending_full),last)
   if losses:f.csvwrite(losses,p/'train_loss.csv')
   if hist:f.csvwrite(hist,p/'validation.csv')
   f.csvwrite([dict(units=k,actual_cbr=k/384,n=int(rate_hist[k])) for k in c['rate_units']],p/'rate_sampling_counts.csv');f.csvwrite([dict(snr_db=k,n=int(snr_hist[k])) for k in range(28)],p/'snr_sampling_counts.csv')
   io_sec+=time.monotonic()-t;progress('checkpointed')
  def monitor(force_full=False):
   nonlocal pending,pending_full,eval_sec,eval_count,lp,hist
   full=bool((pending_full or force_full or full_sweep_due(c,step,stop)) and kind!='mdan')
   if not pending:pending=True;pending_full=full;checkpoint()
   progress('validation_full' if full else 'validation_anchor');t=time.monotonic()
   if full and c['lpips'] and lp is None:lp=r.m.make_lpips(dev)
   hist=[row for row in hist if row['step']!=step]
   hist.extend(live(c,bank,dev,model,job,kind,evaluator,step,p,full,lp));model.train()
   lpplot.plot_learning(hist,p/'live_figures',job['name'],anchors(c));eval_sec+=time.monotonic()-t;eval_count+=1;pending=False;pending_full=False;checkpoint()
  if not hist or pending:monitor()
  if step>=stop:
   if step<total:print('Already reached requested step',step,flush=True);progress('paused_at_budget');return False
  while step<stop:
   t=time.monotonic();ep,offset=divmod(step,per_epoch)
   if ep!=cached_ep:order=np.random.default_rng(key+ep*1009).permutation(tr);cached_ep=ep
   ix=order[offset*bs:(offset+1)*bs];f.seed(key+step*17);x,y=bank.batch(ix,key+step*17);u,snr=sample_conditions(c,key,step,len(x),dev)
   if kind!='mdan':
    rate_hist+=np.bincount(u.cpu().numpy(),minlength=MAX_UNITS+1);snr_hist+=np.bincount(snr.cpu().numpy().astype(int).ravel(),minlength=28)
   lr=lr_at(c,step,total)
   for opt in opts:
    for pg in opt.param_groups:pg['lr']=lr
   vals=step_update(c,model,opts,teacher,job['arm'],kind,x,y,u,snr,step,dev);step+=1;images_seen+=len(x);train_sec+=time.monotonic()-t
   for k,val in vals.items():window.setdefault(k,[]).append(val)
   is_live=step in (100,250,500,1000,5000,10000,*MILESTONES) or step%c['live_interval']==0 or full_sweep_due(c,step,stop) or step==stop
   is_save=step%c['checkpoint_steps']==0 or is_live or step==stop
   if step%c['log_steps']==0 or is_save:
    losses.append(dict(step=step,g_updates=step if kind=='codec' else step//5,epoch_equivalent=images_seen/len(tr),lr=lr,train_seconds=train_sec,validation_seconds=eval_sec,**{k:float(np.mean(val)) for k,val in window.items()}));window.clear();f.csvwrite(losses,p/'train_loss.csv');progress('training');print(job['name'],kind,'step',step,'/',total,'G/opt',losses[-1]['g_updates'],'epoch-equiv',round(images_seen/len(tr),2),'train it/s',round(step/max(.01,train_sec),2),'train h remaining',round((total-step)*train_sec/max(1,step)/3600,2),flush=True)
   if is_live:monitor()
   elif is_save:checkpoint()
   if step in MILESTONES:f.save(dict(signature=signature,models=model.state_dict(),step=step,images_seen=images_seen),p/f'milestone_{step:07d}.pt')
  if step==total:
   f.save(dict(signature=signature,models=model.state_dict(),step=step,images_seen=images_seen),end);f.jwrite(dict(step=step,g_updates=step if kind=='codec' else step//5,images_seen=images_seen,epochs_equivalent=images_seen/len(tr)),p/'COMPLETE.json');progress('complete')
  else:progress('paused_at_budget')
  del model,opts,lp;gc.collect();r.cleanup();return step==total


def run_train(root,c,bank,dev,gpu,until=None):
 job=jobs(c)[gpu];evaluator=f.frozen_classifier(root,c,bank,'evaluator',dev)
 if job['kind']=='mascn':
  teacher=f.frozen_classifier(root,c,bank,'teacher',dev) if f.ARMS[job['arm']][2]=='frozen' else None
  return train_task(root,c,bank,dev,job,'mascn',teacher,evaluator,until)
 # The separate reference is a newly trained pooled-image codec, not the paper's per-domain weights.
 # Train both jobs up to the requested milestone, so early diagnostics exist for both.
 a=train_task(root,c,bank,dev,job,'mdan',None,evaluator,until);b=train_task(root,c,bank,dev,job,'codec',None,evaluator,until);return a and b


def load_final(root,c,bank,dev,job,kind):
 p=task_dir(root,job,kind)/'final.pt';z=f.chk(p,task_sig(c,bank,job,kind));assert z['step']==total_steps(c,kind)
 m=build(c,kind);m.load_state_dict(z['models']);return m.to(dev).eval().requires_grad_(False),f.info(p)


def run_eval(root,c,bank,dev,gpu):
 job=jobs(c)[gpu];evaluator=f.frozen_classifier(root,c,bank,'evaluator',dev);lp=r.m.make_lpips(dev) if c['lpips'] else None
 if job['kind']=='mascn':model,meta=load_final(root,c,bank,dev,job,'mascn');methods=[job['arm']];kind='mascn';metas=[meta]
 else:
  a,ma=load_final(root,c,bank,dev,job,'mdan');b,mb=load_final(root,c,bank,dev,job,'codec');model=nn.ModuleDict({'mdan':a['g'],'codec':b['g']});del a,b;methods=list(BASELINE_NAMES);kind='separate';metas=[ma,mb]
 ids=bank.sp['test'];balanced=bank.balanced(ids,c['test_seed']);preview_ids=balanced[:3];base=Path(root)/'evaluation'/job['name'];base.mkdir(parents=True,exist_ok=True)
 manifest=f.canonical(dict(checkpoints=metas,evaluator=f.info(f.classifier_path(root,'evaluator')/'best.pt'),config_hash=f.digest(c),all_ids=ids.tolist(),balanced_ids=balanced.tolist(),preview_ids=preview_ids.tolist(),protocol='real held-out test, 7 balanced disjoint attribute groups; three channel draws, same examples; no validation selection'))
 p=base/'manifest.json'
 if p.exists() and json.loads(p.read_text())!=manifest:raise ValueError('Evaluation cache mismatches checkpoint identity')
 f.jwrite(manifest,p)
 for method in methods:
  for u in c['rate_units']:
   path=base/method/f'u{u:03d}';path.mkdir(parents=True,exist_ok=True)
   for snr in c['snrs']:
    for rep in range(c['repeats']):
     cp=path/f'snr{snr}_rep{rep}.csv';pp=path/f'preview_snr{snr}.pt'
     if cp.exists() and (rep!=0 or pp.exists()):continue
     q,pre=measure(c,bank,evaluator,dev,model,kind,method,u,snr,ids,balanced,rep,lp,preview_ids if rep==0 else None)
     f.csvwrite([dict(job=job['name'],seed=job['seed'],**x) for x in q],cp)
     if pre is not None:f.save(pre,pp)
     print('EVAL',job['name'],method,'CBR',u/384,'SNR',snr,'repeat',rep,flush=True)
 f.jwrite(dict(methods=methods,rates=c['rate_units'],snrs=c['snrs'],repeats=c['repeats']),base/'COMPLETE.json')


def worker():
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--stage',choices=['classifier','train','evaluate'],required=True);p.add_argument('--gpu',type=int,required=True);p.add_argument('--role',choices=['teacher','evaluator']);p.add_argument('--until-step',type=int);a=p.parse_args();root=Path(a.run).resolve();c=config(root)
 assert 1<=a.gpu<=7;dev=f.dev_get();bank=f.Bank(root,c,dev)
 if a.stage=='classifier':f.train_classifier(root,c,bank,a.role,dev)
 elif a.stage=='train':run_train(root,c,bank,dev,a.gpu,a.until_step)
 else:run_eval(root,c,bank,dev,a.gpu)

if __name__=='__main__':worker()
