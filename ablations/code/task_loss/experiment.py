"""Seven single-GPU CelebA MASCN ablations. No training uses GPU 0.
Paper-faithful reference = previous reconstructed repo architecture/loss, not author weights.
All other arms explicitly change ONLY classification supervision, not channel or G architecture.
"""
from __future__ import annotations
import argparse, contextlib, fcntl, hashlib, json, os, signal, time, sys
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import full_repro as r
import monitor as v

VERSION='h100-7arms-v1'
ARMS={
  1: ('01_original_joint',1.,1.,'joint','constant'),
  2: ('02_very_weak_joint',1.,.01,'joint','constant'),
  3: ('03_no_task',1.,0.,'off','constant'),
  4: ('04_weak_domain_no_task',.1,0.,'off','constant'),
  5: ('05_frozen_constant',1.,.05,'frozen','constant'),
  6: ('06_frozen_curriculum',1.,.05,'frozen','ramp'),
  7: ('07_joint_curriculum',1.,.05,'joint','ramp'),
}
DEFAULT_MONITORS=(0,100,250,500,1000,2000,3000,5000,7500,10000,12500,15000,20000,30000,50000)
SNAPSHOTS=(2000,5000,10000,15000,20000,30000,50000)
STOP=False

def on_signal(signum,frame):
    global STOP
    STOP=True
    print('Stop requested; will save at next completed D update.',flush=True)

def json_read(p): return json.loads(Path(p).read_text())

def sha(p): return r.sha(p)

def source_digest():
    root=Path(__file__).resolve().parent
    return {p.name:sha(p) for p in sorted(root.glob('*.py')) if not p.name.startswith('test_')}

@contextlib.contextmanager
def lock(p):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a+') as f:
        try: fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError(f'Another process owns {p}; refusing duplicate run.')
        try: yield
        finally: fcntl.flock(f.fileno(),fcntl.LOCK_UN)

def device_from_env():
    if not torch.cuda.is_available(): raise RuntimeError('CUDA GPU required. CPU is only for test_h100.py.')
    if torch.cuda.device_count()!=1: raise RuntimeError('Expose exactly one GPU via launch.py / CUDA_VISIBLE_DEVICES. Refusing ambiguous GPU mapping.')
    device=torch.device('cuda:0');torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    print('Visible GPU:',os.environ.get('CUDA_VISIBLE_DEVICES'),'logical cuda:0',torch.cuda.get_device_name(0),flush=True)
    return device

def weight(gpu,step,warmup,ramp):
    _,cls,peak,mode,schedule=ARMS[gpu]
    prg=peak if schedule=='constant' else peak*min(1.,max(0.,(step-warmup)/ramp))
    return cls,prg,mode

def config_from_args(a):
    return {'version':VERSION,'data':str(Path(a.data).expanduser().resolve()),'out':str(Path(a.out).expanduser().resolve()),'cr':a.cr,'seed':a.seed,'warmup':a.warmup,'ramp':a.ramp,'batch':a.batch,'samples_per_group':a.samples_per_group,'classifier_epochs':a.classifier_epochs,'classifier_batch':a.classifier_batch,'classifier_lr':.001,'evaluator_checkpoint':str(Path(a.evaluator_checkpoint).expanduser().resolve()) if a.evaluator_checkpoint else None,'lpips':a.lpips,'face_conv':64,'planned_epochs':20,'n_critic':5,'lambda_rec':10.,'lambda_gp':10.,'lr':1e-4,'noise_mode':'repo_iid','validation_seed':8711,'snrs':[3,18],'primary_norm':'input_stats','source':source_digest()}

def base_config(c,workers):
    return r.Config(data_dir=c['data'],output_dir=c['out'],face_cache=str(Path(c['out'])/'cache'),workers=workers,face_conv=c['face_conv'],batch_size=c['batch'],classifier_batch=c['classifier_batch'],seed=2026,split_seed=1234,face_test_size=2000,noise_mode=c['noise_mode'],lpips=False)

def settings(c):
    return v.Settings(cr=c['cr'],seed=c['seed'],validation_seed=c['validation_seed'],samples_per_group=c['samples_per_group'],val_batch=min(16,c['batch']),train_batch=c['batch'],n_critic=c['n_critic'],lambda_rec=c['lambda_rec'],lambda_gp=c['lambda_gp'],lr=c['lr'],planned_epochs=c['planned_epochs'],snrs=tuple(c['snrs']),primary_norm=c['primary_norm'],preview_n=2,gradient_probe=True,tf32=True)

def splits(tr,old,c):
    # Preserve previous original classifier's 90/10 split so imported best.pt is compatible.
    ix=np.random.default_rng(old.seed+8127).permutation(len(tr));nv=max(1,int(.1*len(ix)))
    live_ids=ix[:nv];gan_ids=ix[nv:]
    # Internal classifier model selection split, separate from GAN live validation/test.
    q=np.random.default_rng(c['seed']+4441).permutation(gan_ids);n=max(1,int(.05*len(q)))
    return live_ids,gan_ids,q[n:],q[:n]

def clean_dataset(tr,inds): return r.FaceData(tr.images,[tr.records[int(i)] for i in inds],False,tr.seed)

def build_classifier(role):
    # Separate weights and architectures, both trained exclusively on real images.
    if role=='evaluator': return r.FaceClassifier()
    from torchvision.models import mobilenet_v3_small
    return mobilenet_v3_small(weights=None,num_classes=5)

@torch.inference_mode()
def cls_score(net,ds,c,device):
    net.eval(); tp=torch.zeros(5,dtype=torch.float64);tn=tp.clone();pos=tp.clone();neg=tp.clone(); total=0.;n=0
    for x,y,_ in r.loader(ds,c,device,c.classifier_batch):
        x,y=x.to(device),y.to(device);z=net(x); pred=z>0; truth=y.bool();
        tp+=(pred&truth).sum(0).cpu();tn+=((~pred)&(~truth)).sum(0).cpu();pos+=truth.sum(0).cpu();neg+=(~truth).sum(0).cpu();total+=float(F.binary_cross_entropy_with_logits(z,y,reduction='sum'));n+=len(y)
    tpr=tp/pos.clamp_min(1);tnr=tn/neg.clamp_min(1);valid=(pos>0)&(neg>0);ba=(tpr+tnr)/2
    if not valid.all():raise ValueError('Classifier internal validation missing positive/negative examples; need full real dataset.')
    return dict(n=n,bce=total/(5*n),mean_balanced_accuracy=float(ba.mean()),mean_accuracy=float((tp+tn).sum()/(5*n)),balanced_accuracy_by_attr=ba.tolist())

def classifier_fit(role,root,c,old,tr,fit_ids,val_ids,device):
    path=root/'classifiers'/role;path.mkdir(parents=True,exist_ok=True)
    seed=c['seed']+(61001 if role=='teacher' else 91003)
    sig={'version':VERSION,'role':role,'seed':seed,'epochs':c['classifier_epochs'],'batch':c['classifier_batch'],'train':tr.info,'fit_ids':hashlib.sha256(fit_ids.tobytes()).hexdigest(),'val_ids':hashlib.sha256(val_ids.tobytes()).hexdigest()}
    best=path/'best.pt';last=path/'latest.pt';done=path/'COMPLETE.json'
    if done.exists():
        ck=r.load(best)
        if ck['signature']!=sig:raise ValueError(f'Classifier configuration mismatch {best}')
        print('Reuse',role,best,flush=True);return best
    r.m.seed_all(seed);net=build_classifier(role).to(device);opt=torch.optim.AdamW(net.parameters(),lr=c['classifier_lr'],weight_decay=1e-4);start=0;best_score=-1.;history=[]
    # Real images only; imbalance weighting intentionally NOT introduced to GAN loss.
    lab=tr.labels[fit_ids];pos=lab.sum(0);neg=len(lab)-pos
    if (pos==0).any() or (neg==0).any():raise ValueError('Classifier train split missing one attribute class')
    # Unweighted BCE, same labels/calibration threshold as prior evaluator.
    val=clean_dataset(tr,val_ids)
    if last.exists():
        ck=r.load(last)
        if ck['signature']!=sig:raise ValueError('Classifier resume signature mismatch')
        net.load_state_dict(ck['net']);opt.load_state_dict(ck['opt']);start=ck['epoch'];best_score=ck['best_score'];history=ck['history'];del ck
    for epoch in range(start,c['classifier_epochs']):
        r.m.seed_all(seed+epoch);tr.epoch=epoch;net.train();order=np.random.default_rng(seed+epoch).permutation(fit_ids)
        n=0;ls=0.
        for b,(x,y,_) in enumerate(r.loader(tr,old,device,c['classifier_batch'],order)):
            x,y=x.to(device,non_blocking=True),y.to(device,non_blocking=True);z=net(x);loss=F.binary_cross_entropy_with_logits(z,y);r.update(opt,loss);n+=len(y);ls+=float(loss.detach())*len(y)
            if (b+1)%200==0:print(f'{role}: epoch {epoch+1}/{c["classifier_epochs"]}, batch {b+1}, BCE {ls/n:.4f}',flush=True)
        score=cls_score(net,val,old,device);row={'epoch':epoch+1,'train_bce':ls/n,**score};history.append(row)
        if score['mean_balanced_accuracy']>best_score:
            best_score=score['mean_balanced_accuracy'];r.m.atomic_save({'signature':sig,'net':net.state_dict(),'score':score,'epoch':epoch+1},best)
        r.m.atomic_save({'signature':sig,'net':net.state_dict(),'opt':opt.state_dict(),'epoch':epoch+1,'best_score':best_score,'history':history},last);r.atomic_csv(pd.DataFrame(history),path/'history.csv');print(role,row,flush=True)
        if STOP: raise InterruptedError('Classifier stopped after saved epoch.')
    r.m.atomic_json({'best_sha256':sha(best),'epochs':c['classifier_epochs']},done);del net,opt;r.cleanup();return best

def import_evaluator(src,root,tr,live):
    # Original full_repro best.pt uses models['g.*'] and stores exact training/validation info.
    src=Path(src);ck=r.load(src);sig=ck.get('signature',{});ds=sig.get('datasets',{})
    if sig.get('kind')!='classifier' or ds.get('train')!=tr.info or ds.get('validation_ids')!=live.info:
        raise ValueError('Existing evaluator checkpoint not compatible with original dataset and split. Use no --evaluator-checkpoint to train a new one.')
    net=build_classifier('evaluator');net.load_state_dict({k[2:]:x for k,x in ck['models'].items() if k.startswith('g.')});p=root/'classifiers'/'evaluator'/'best.pt';p.parent.mkdir(parents=True,exist_ok=True)
    r.m.atomic_save({'net':net.state_dict(),'signature':{'role':'evaluator','imported_sha256':sha(src),'train':tr.info,'val':live.info},'score':ck.get('val'),'epoch':ck['epoch']},p);return p

def load_classifier(role,p,device):
    ck=r.load(p);net=build_classifier(role);net.load_state_dict(ck['net']);return net.to(device).eval().requires_grad_(False)

def prepare(a,device):
    c=config_from_args(a);root=Path(c['out']);root.mkdir(parents=True,exist_ok=True)
    assert 0<c['cr']<=1 and c['warmup']>=0 and c['ramp']>0 and c['batch']>=2 and c['classifier_epochs']>=1 and c['samples_per_group']>=1
    with lock(root/'prepare.lock'):
        path=root/'config.json'
        if path.exists() and json_read(path)!=c:raise ValueError('Run configuration changed; use a NEW --out or repeat original arguments. --steps/workers/gpus may change.')
        if not path.exists():r.m.atomic_json(c,path)
        old=base_config(c,a.workers);tr,te,man=r.face_data(old)
        live_ids,gan_ids,fit_ids,clsval_ids=splits(tr,old,c);live=clean_dataset(tr,live_ids)
        groups=r.face_balanced(live,replace(old,samples_per_group=c['samples_per_group'],sample_seed=c['validation_seed']))
        ix=[int(i) for k in range(7) for i in groups[k]];x,y=v.cache_samples(live,ix,old,device,settings(c).val_batch)
        split_info={'train':man['train'],'test':man['test'],'attr_sha256':man['attr_sha256'],'gan_ids_sha':hashlib.sha256(gan_ids.tobytes()).hexdigest(),'live':live.info,'live_sample_ids':[live.records[i][0] for i in ix],'internal_classifier_val_sha':hashlib.sha256(clsval_ids.tobytes()).hexdigest()}
        ready=root/'READY.json'
        if ready.exists():
            info=json_read(ready)
            if info['data']!=split_info:raise ValueError('Prepared data or sample split changed')
            for role in ('teacher','evaluator'):
                if sha(root/'classifiers'/role/'best.pt')!=info[role+'_sha256']:raise ValueError('Prepared classifier weights changed')
            print('READY: reuse verified classifiers and data',root,flush=True);return
        if c['evaluator_checkpoint']:
            ep=import_evaluator(c['evaluator_checkpoint'],root,tr,live)
        else:ep=classifier_fit('evaluator',root,c,old,tr,fit_ids,clsval_ids,device)
        tp=classifier_fit('teacher',root,c,old,tr,fit_ids,clsval_ids,device)
        for role,p in [('teacher',tp),('evaluator',ep)]:
            net=load_classifier(role,p,device);score=v.clean_control(net,x,y,device,settings(c).val_batch);r.atomic_csv(score,root/f'{role}_clean_live.csv');print(role,score.to_string(index=False),flush=True)
            if (score.balanced_accuracy_pct<70).any():print(f'WARNING {role}: at least one live-subset attribute balanced accuracy below 70%. Interpret task guidance with caution; no test tuning.',flush=True)
            del net;r.cleanup()
        if c['lpips']:
            lp=r.m.make_lpips(device);del lp;r.cleanup()
        r.m.atomic_save({'x':x,'y':y,'gan_ids':torch.from_numpy(gan_ids.copy()),'split_info':split_info},root/'shared_validation.pt')
        r.m.atomic_json({'data':split_info,'evaluator_sha256':sha(ep),'teacher_sha256':sha(tp),'validation_sha256':sha(root/'shared_validation.pt')},ready)
        print('READY:',root,flush=True)

def load_prepared(root,workers,device):
    c=json_read(root/'config.json');info=json_read(root/'READY.json')
    if c['version']!=VERSION or c['source']!=source_digest():raise ValueError('Source code changed after preparation; use new output root.')
    old=base_config(c,workers);tr,te,man=r.face_data(old)
    if any(man[k]!=info['data'][k] for k in ('train','test','attr_sha256')):raise ValueError('Dataset changed')
    p=root/'shared_validation.pt'
    if sha(p)!=info['validation_sha256']:raise ValueError('Live validation cache changed')
    d=r.load(p);train_ids=d['gan_ids'].numpy();live_ids,expected,*_=splits(tr,old,c)
    if not np.array_equal(train_ids,expected) or d['split_info']!=info['data']:raise ValueError('Split mismatch')
    data=v.Data(tr,None,[],train_ids,d['x'],d['y'],te,info['data']);nets={}
    for role in ('teacher','evaluator'):
        p=root/'classifiers'/role/'best.pt'
        if sha(p)!=info[role+'_sha256']:raise ValueError('Classifier changed')
        nets[role]=load_classifier(role,p,device)
    return c,old,data,nets,info

# -------------------- identical GAN, only classification supervision differs -----------------
def train_step(models,opts,x,y,s,gpu,step,device,teacher,warmup,ramp):
    g,d=models['g'],models['d'];go,do=opts;wc,wp,mode=weight(gpu,step,warmup,ramp)
    x=x.to(device,non_blocking=True);y=y.to(device,non_blocking=True);target=y[torch.randperm(len(y),device=device)];snr=torch.randint(0,28,(len(x),1),device=device).float()
    with torch.no_grad():fake=g(x,snr,target)
    dr,df=d(x),d(fake);adv=df[0].mean()-dr[0].mean();cls=r.bce_sum(dr[1].reshape_as(y),y);gp=r.m.gradient_penalty(x,fake,d);dl=adv+s.lambda_gp*gp
    if wc:dl=dl+wc*cls
    prg=F.binary_cross_entropy_with_logits(dr[2],y) if mode=='joint' else adv.new_zeros(())
    if mode=='joint' and wp:dl=dl+wp*prg
    r.update(do,dl)
    vals={'D_total':dl,'D_adv':adv,'D_cls_raw':cls,'D_cls_weighted':wc*cls,'D_prg_raw':prg,'D_prg_weighted':wp*prg if mode=='joint' else prg,'D_gp':gp,'D_real_attr_pct':100*((dr[1].reshape_as(y)>0)==y.bool()).float().mean()}
    if (step+1)%s.n_critic==0:
        d.requires_grad_(False)
        try:
            fake=g(x,snr,target);ff=d(fake);cyc=g(fake,snr,y);adv=-ff[0].mean();cls=r.bce_sum(ff[1].reshape_as(target),target);rec=F.l1_loss(cyc,x);gl=adv+s.lambda_rec*rec
            if wc:gl=gl+wc*cls
            prg=adv.new_zeros(())
            if mode=='joint':prg=F.binary_cross_entropy_with_logits(ff[2],target)
            elif mode=='frozen' and wp:
                # DO NOT use no_grad here: the frozen teacher must differentiate w.r.t. generated image.
                teacher.eval();prg=F.binary_cross_entropy_with_logits(teacher(fake),target)
            if wp:gl=gl+wp*prg
            r.update(go,gl)
            vals.update(G_total=gl,G_adv=adv,G_cls_raw=cls,G_cls_weighted=wc*cls,G_prg_raw=prg,G_prg_weighted=wp*prg,G_rec_raw=rec,G_rec_weighted=s.lambda_rec*rec,G_joint_domain_pct=100*((ff[1].reshape_as(target)>0)==target.bool()).float().mean())
        finally:d.requires_grad_(True)
    return {'lambda_cls':wc,'lambda_prg':wp,**{k:float(z.detach()) for k,z in vals.items()}}

def gradient_probe(models,teacher,x,y,s,gpu,step,device,warmup,ramp):
    g,d=models['g'],models['d'];wc,wp,mode=weight(gpu,step,warmup,ramp);x=x[:2].to(device);y=y[:2].to(device);goal,_=r.face_target(y,0);snr=torch.full((len(x),1),3.,device=device);last=next(z.weight for z in reversed(list(g.modules())) if isinstance(z,nn.Conv2d));oldmode=d.training;d.eval().requires_grad_(False)
    try:
        with v.norm_mode(g,s.primary_norm),torch.enable_grad():
            r.m.seed_all(s.validation_seed+1777);fake=g(x,snr,goal);ff=d(fake);cyc=g(fake,snr,y)
            terms={'adv':(-ff[0].mean(),1.),'cls':(r.bce_sum(ff[1].reshape_as(goal),goal),wc),'rec':(F.l1_loss(cyc,x),s.lambda_rec)}
            if mode=='joint':terms['prg']=(F.binary_cross_entropy_with_logits(ff[2],goal),wp)
            elif mode=='frozen':terms['prg']=(F.binary_cross_entropy_with_logits(teacher(fake),goal),wp)
            grads={k:torch.autograd.grad(loss,last,retain_graph=True)[0].detach().float().flatten() for k,(loss,_) in terms.items()}
            return [dict(step=step,term=k,raw_loss=float(loss.detach()),weight=w,raw_grad_norm=float(grads[k].norm()),weighted_grad_norm=float(grads[k].norm())*w,cosine_with_rec=float(F.cosine_similarity(grads[k],grads['rec'],dim=0,eps=1e-12))) for k,(loss,w) in terms.items()]
    finally:d.requires_grad_(True);d.train(oldmode)

def arm_summary(rows,s):
    a=pd.DataFrame(rows);p=a[(a['norm']==s.primary_norm)&(a['snr']=='3dB')];t=p[p.target.isin(v.TARGETS)];i=p[p.target=='Identity'].iloc[0]
    return {'changed_only_pct':float(t.changed_only_pct.mean()),'target_accuracy_pct':float(t.target_accuracy_pct.mean()),'preserve_pct':float(t.preserve_pct.mean()),'identity_psnr_db':float(i.psnr_db),'identity_ssim':float(i.ssim),'identity_lpips':float(i.lpips),'normalization':s.primary_norm}

def train_arm(root,c,old,data,nets,info,gpu,target,device,monitors=DEFAULT_MONITORS,checkpoint_every=500,log_every=50):
    name,*_=ARMS[gpu];p=root/name;p.mkdir(exist_ok=True);s=settings(c);nsteps=len(data.train_ids)//s.train_batch;total=s.planned_epochs*nsteps
    if not 0<=target<=total:raise ValueError(f'Target {target} exceeds configured 20-epoch step budget {total}')
    sig={'config':c,'data':info,'gpu_arm':gpu,'arm':ARMS[gpu]};teacher=nets['teacher'];evaluator=nets['evaluator'];teacher.eval().requires_grad_(False);evaluator.eval().requires_grad_(False)
    with lock(p/'run.lock'):
        r.m.seed_all(s.seed);models=r.build(old,'mascn',s.cr).to(device);opts=r.opts_for(models,'mascn',old);step=0;hist=[];losses=[];grads=[];summaries=[];window=defaultdict(list);last=p/'latest.pt';start_time=time.monotonic();start_step=0
        if last.exists():
            ck=r.load(last)
            if ck['signature']!=sig:raise ValueError('Checkpoint signature mismatch')
            models.load_state_dict(ck['models']);[o.load_state_dict(state) for o,state in zip(opts,ck['opts'])];step=ck['step'];hist=ck['history'];losses=ck['losses'];grads=ck['grads'];summaries=ck['summaries'];del ck;start_step=step;print(name,'resume from',step,flush=True)
        if step>target:raise ValueError('Already beyond requested steps. Increase --steps; do not overwrite.')
        lp=r.m.make_lpips(device) if c['lpips'] else None
        def flush():
            if window:losses.append({'step':step,**{k:float(np.mean(z)) for k,z in window.items()}});window.clear()
        def save(status):
            flush();r.m.atomic_save({'signature':sig,'models':models.state_dict(),'opts':[o.state_dict() for o in opts],'step':step,'history':hist,'losses':losses,'grads':grads,'summaries':summaries},last)
            r.atomic_csv(pd.DataFrame(losses),p/'train_loss.csv');r.atomic_csv(pd.DataFrame(hist),p/'validation.csv');r.atomic_csv(pd.DataFrame(grads),p/'gradient_probe.csv');r.atomic_csv(pd.DataFrame(summaries),p/'summary.csv')
            wc,wp,mode=weight(gpu,step,c['warmup'],c['ramp']);r.m.atomic_json({'arm':name,'physical_gpu':gpu,'step':step,'target_steps':target,'g_updates':step//s.n_critic,'lambda_cls':wc,'lambda_prg':wp,'mode':mode,'status':status,'latest_validation':summaries[-1] if summaries else None},p/'status.json')
        def monitor_step():
            rows,prev=v.validate_model(models['g'],'mascn',evaluator,data.x,data.y,s,device,step,name,lpips_model=lp);hist.extend(rows);grads.extend(gradient_probe(models,teacher,data.x,data.y,s,gpu,step,device,c['warmup'],c['ramp']));wc,wp,mode=weight(gpu,step,c['warmup'],c['ramp']);summary={'arm':name,'step':step,'lambda_cls':wc,'lambda_prg':wp,**arm_summary(rows,s)};summaries.append(summary)
            save('running');v.plot_previews(prev,p/'previews'/f'step_{step:07d}.png',name+' | D step '+str(step),False);v.plot_history(pd.DataFrame(hist),pd.DataFrame(losses),s,p/'live_curves.png',False)
            if step in SNAPSHOTS or step==target:r.m.atomic_save({'signature':sig,'g':models['g'].state_dict(),'step':step},p/'snapshots'/f'g_{step:07d}.pt')
            print('VALIDATION',json.dumps(summary,allow_nan=True),flush=True)
        if not hist:monitor_step()
        boundaries={int(t) for t in monitors if 0<t<=target}|{target,c['warmup'],c['warmup']+c['ramp']}
        while step<target and not STOP:
            epoch,offset=divmod(step,nsteps);data.tr.epoch=epoch;order=np.random.default_rng(s.seed+epoch*1009).permutation(data.train_ids)[:nsteps*s.train_batch];stable=s.planned_epochs//2;factor=1. if epoch<stable else max(1e-6,(s.planned_epochs-epoch)/(s.planned_epochs-stable))
            for o in opts:
                for pg in o.param_groups:pg['lr']=s.lr*factor
            models.train()
            for x,y,_ in r.loader(data.tr,old,device,s.train_batch,order[offset*s.train_batch:]):
                r.m.seed_all(s.seed+step*17);vals=train_step(models,opts,x,y,s,gpu,step,device,teacher,c['warmup'],c['ramp']);step+=1
                for k,z in vals.items():window[k].append(z)
                if step%log_every==0:
                    flush();print(f'{name} {step}/{target} | {(step-start_step)/max(time.monotonic()-start_time,1e-6):.2f} D it/s | '+', '.join(f'{k}={z:.4f}' for k,z in losses[-1].items() if k in ('D_total','G_total','G_prg_weighted','G_rec_weighted','lambda_prg')),flush=True)
                if step in boundaries:monitor_step();models.train()
                elif step%checkpoint_every==0:save('running')
                if STOP or step>=target:break
        # Persist exact completed step even if stop occurs between monitor points.
        save('stopped' if STOP else 'complete');del models,opts;r.cleanup();return pd.DataFrame(summaries)

# -------------------- CLI --------------------
def add_prepare_args(p):
    p.add_argument('--data',required=True,help='Directory containing official aligned CelebA ZIP or extracted jpgs + list_attr_celeba.txt');p.add_argument('--out',required=True);p.add_argument('--cr',type=float,default=.7);p.add_argument('--seed',type=int,default=20261201);p.add_argument('--warmup',type=int,default=5000);p.add_argument('--ramp',type=int,default=5000);p.add_argument('--batch',type=int,default=16);p.add_argument('--samples-per-group',type=int,default=12);p.add_argument('--classifier-epochs',type=int,default=10);p.add_argument('--classifier-batch',type=int,default=64);p.add_argument('--workers',type=int,default=2);p.add_argument('--evaluator-checkpoint',default=None);p.add_argument('--lpips',action='store_true')

def main():
    p=argparse.ArgumentParser();subs=p.add_subparsers(dest='cmd',required=True);a=subs.add_parser('prepare');add_prepare_args(a);b=subs.add_parser('train');b.add_argument('--out',required=True);b.add_argument('--arm',type=int,choices=tuple(ARMS),required=True);b.add_argument('--steps',type=int,default=15000);b.add_argument('--workers',type=int,default=2);b.add_argument('--checkpoint-every',type=int,default=500)
    args=p.parse_args();signal.signal(signal.SIGTERM,on_signal);signal.signal(signal.SIGINT,on_signal);device=device_from_env()
    if args.cmd=='prepare':prepare(args,device)
    else:
        root=Path(args.out).resolve();c,old,data,nets,info=load_prepared(root,args.workers,device);train_arm(root,c,old,data,nets,info,args.arm,args.steps,device,checkpoint_every=args.checkpoint_every)
if __name__=='__main__':main()
