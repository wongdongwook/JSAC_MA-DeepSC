"""Live CelebA loss ablation, using unchanged public-derived model architectures.
Original experiment checkpoints are read-only. Validation is from original classifier's
validation split, excluded from ALL new generator training. Final test is optional.
"""
from __future__ import annotations
import contextlib, gc, hashlib, json, math, time
from pathlib import Path
from dataclasses import asdict, dataclass, replace
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
import matplotlib.pyplot as plt
import full_repro as r

VERSION='live-1.0'
# cls, pragmatic. MDAN has no pragmatic head. All other terms fixed.
ARMS={'MDAN_original':('mdan',1.,0.), 'MASCN_original':('mascn',1.,1.),
      'MASCN_no_prg':('mascn',1.,0.), 'MASCN_no_class':('mascn',0.,0.),
      'MDAN_no_class':('mdan',0.,0.), 'MASCN_cls_0p2_no_prg':('mascn',.2,0.)}
DEFAULT_ARMS=('MDAN_original','MASCN_original','MASCN_no_prg','MASCN_no_class')
TARGETS=tuple(r.FACE_TARGETS)

@dataclass
class Settings:
    cr: float=.7
    seed: int=20261201
    validation_seed: int=8711
    samples_per_group: int=12
    val_batch: int=12
    train_batch: int=16
    n_critic: int=5
    lambda_rec: float=10.
    lambda_gp: float=10.
    lr: float=1e-4
    planned_epochs: int=20
    snrs: tuple=(3,18)
    primary_norm: str='input_stats'
    preview_n: int=2
    gradient_probe: bool=True
    tf32: bool=True
    def validate(self):
        assert 0<self.cr<=1 and self.train_batch>=2 and self.val_batch>=1
        assert self.n_critic>=1 and self.planned_epochs>=2 and self.samples_per_group>=1
        assert self.primary_norm in ('input_stats','running_stats')
        assert self.preview_n>=1 and 3 in self.snrs

@dataclass
class Data:
    tr: object
    val: object
    val_indices: list
    train_ids: np.ndarray
    x: torch.Tensor
    y: torch.Tensor
    te: object
    signature: dict


def file_id(p):
    p=Path(p); st=p.stat(); return {'path':str(p),'bytes':st.st_size,'mtime_ns':st.st_mtime_ns}

def load_data(old,s,device):
    s.validate()
    tr,te,manifest=r.face_data(old)
    # Same split used by the previous independent ResNet18 classifier.
    ix=np.random.default_rng(old.seed+8127).permutation(len(tr)); nv=max(1,int(.1*len(ix)))
    val=r.FaceData(tr.images,[tr.records[i] for i in ix[:nv]],False,old.seed)
    train_ids=ix[nv:]
    assert set(train_ids.tolist()).isdisjoint(ix[:nv].tolist())
    cldir=old.root/'checkpoints'/'classifier'; cp=cldir/'best.pt'
    ck=r.load(cp); sig=ck['signature']
    if sig['datasets']['train']!=manifest['train'] or sig['datasets']['validation_ids']!=val.info:
        raise ValueError('Original classifier split or data changed. Do not reuse it silently.')
    del ck
    classifier=r.load_task(old,'classifier','classifier',device,best=True)['g']
    groups=r.face_balanced(val,replace(old,samples_per_group=s.samples_per_group,sample_seed=s.validation_seed))
    inds=[int(i) for k in range(7) for i in groups[k]]
    assert len(set(inds))==len(inds)
    x,y=cache_samples(val,inds,old,device,s.val_batch)
    meta={'train_manifest':manifest['train'],'validation_manifest':val.info,
          'train_ids_sha':hashlib.sha256(train_ids.tobytes()).hexdigest(),
          'val_ids':{r.GROUPS[k]:[val.records[i][0] for i in groups[k]] for k in groups},
          'classifier':file_id(cp),'old_model_root':str(old.root),
          'note':'Validation from original classifier held-out split; excluded from all NEW GAN training. Old GANs saw this split, so old-checkpoint results are diagnostic, not independent.'}
    print(f'New GAN train pool={len(train_ids):,}; validation pool={len(val):,}; fixed live validation subset={len(inds)}; untouched final test={len(te)}')
    return Data(tr,val,inds,train_ids,x,y,te,meta),classifier

def cache_samples(ds,inds,c,device,batch):
    xx=[]; yy=[]
    for x,y,_ in r.loader(ds,c,device,batch,inds): xx.append(x.cpu()); yy.append(y.cpu())
    return torch.cat(xx),torch.cat(yy)

@contextlib.contextmanager
def norm_mode(net,mode):
    states=[(m,m.training) for m in net.modules()]; changed=[]; net.eval()
    if mode=='input_stats':
        for m in net.modules():
            if isinstance(m,nn.InstanceNorm2d):
                changed.append((m,m.track_running_stats,m.running_mean,m.running_var))
                m.track_running_stats=False; m.running_mean=None; m.running_var=None
    try: yield
    finally:
        for m,t,mu,var in changed: m.track_running_stats=t; m.running_mean=mu; m.running_var=var
        for m,t in states: m.training=t


def generate(g,kind,x,y,snr,no_awgn=False):
    if kind=='mdan': return g(x,y)
    if not no_awgn: return g(x,snr,y)
    # Identical AF conditioning and power normalization; omit only channel noise.
    c=y[:,:,None,None].expand(-1,-1,x.shape[-2],x.shape[-1]); z=g.encoder(torch.cat((x,c),1),snr)
    flat=z.flatten(1).float(); flat=flat/flat.square().mean(1,keepdim=True).clamp_min(1e-12).sqrt()
    return g.decoder(flat.to(z.dtype).reshape_as(z),snr)

@torch.inference_mode()
def clean_control(classifier,x,y,device,batch):
    probs=torch.cat([(classifier(a.to(device))>0).cpu() for a in x.split(batch)])
    y=y.bool(); rows=[]
    for j,name in enumerate(r.ATTRS):
        pos=y[:,j]; neg=~pos; pred=probs[:,j]
        tpr=float(pred[pos].float().mean()) if pos.any() else float('nan'); tnr=float((~pred[neg]).float().mean()) if neg.any() else float('nan')
        rows.append(dict(attribute=name,n=len(y),positive_n=int(pos.sum()),accuracy_pct=100*float((pred==pos).float().mean()),tpr_pct=100*tpr,tnr_pct=100*tnr,balanced_accuracy_pct=50*(tpr+tnr)))
    return pd.DataFrame(rows)

@torch.inference_mode()
def validate_model(g,kind,classifier,xall,yall,s,device,step,arm,*,snrs=None,noise_free=False, lpips_model=None):
    """Same fixed sample IDs and random seeds for all arms/steps. No model state mutation."""
    rows=[]; previews={}; snrs=(None,) if kind=='mdan' else (s.snrs if snrs is None else snrs)
    for snr in snrs:
        for mode in ('running_stats','input_stats'):
            sums=defaultdict(lambda:defaultdict(float)); first=[]
            with norm_mode(g,mode):
                for b,(xx,yy) in enumerate(zip(xall.split(s.val_batch),yall.split(s.val_batch))):
                    x=xx.to(device); y=yy.to(device); sv=torch.full((len(x),1),float(snr or 3),device=device)
                    ims=[x[:s.preview_n].cpu()]
                    for t in range(5):
                        goal,col=r.face_target(y,t) if t<4 else (y,None)
                        r.m.seed_all(s.validation_seed+7919*b+101*t+int(snr or 0)*17)
                        im=generate(g,kind,x,goal,sv,noise_free); pred=classifier(im)>0
                        ok=pred==goal.bool(); v=sums[TARGETS[t] if t<4 else 'Identity']; v['n']+=len(x)
                        if t<4:
                            changed=goal[:,col]!=y[:,col]; other=[j for j in range(5) if j not in ([0,1,2] if t<2 else [col])]
                            v['correct']+=int(ok[:,col].sum()); v['changed_n']+=int(changed.sum());v['changed_correct']+=int((ok[:,col]&changed).sum());v['preserve_correct']+=int(ok[:,other].sum());v['preserve_n']+=len(x)*len(other);v['all5']+=int(ok.all(1).sum());v['predicted_positive']+=int(pred[:,col].sum())
                            if t<2: v['hair_triplet']+=int(ok[:,:3].all(1).sum())
                            if t==0:
                                # First translation and back to source, as paper cycle loss.
                                rec=generate(g,kind,im,y,sv,noise_free)
                                mse=((rec-x)/2).square().flatten(1).mean(1)
                                sums['Cycle']['n']+=len(x);sums['Cycle']['psnr_sum']+=float((-10*torch.log10(mse.clamp_min(1e-12))).sum());sums['Cycle']['l1_sum']+=float((rec-x).abs().flatten(1).mean(1).sum()); sums['Cycle']['ssim_sum']+=float(r.m.ssim_per_image((rec+1)/2,(x+1)/2).sum()); sums['Cycle']['lpips_sum']+=float(lpips_model(rec,x).sum()) if lpips_model is not None else 0.
                        else:
                            mse=((im-x)/2).square().flatten(1).mean(1);v['psnr_sum']+=float((-10*torch.log10(mse.clamp_min(1e-12))).sum());v['l1_sum']+=float((im-x).abs().flatten(1).mean(1).sum());v['ssim_sum']+=float(r.m.ssim_per_image((im+1)/2,(x+1)/2).sum());v['lpips_sum']+=float(lpips_model(im,x).sum()) if lpips_model is not None else 0.;v['all5']+=int(ok.all(1).sum())
                        ims.append(im[:s.preview_n].cpu())
                    if b==0: first=torch.stack(ims,dim=1)
            key='direct' if snr is None else f'{snr}dB'+('_noAWGN' if noise_free else '')
            previews[(key,mode)]=first
            for t,v in sums.items():
                def pct(a,b):return 100*v[a]/v[b] if v[b]>0 else float('nan')
                rows.append(dict(arm=arm,step=step,snr=key,norm=mode,target=t,n=int(v['n']),changed_n=int(v['changed_n']),target_accuracy_pct=pct('correct','n') if t in TARGETS else float('nan'),changed_only_pct=pct('changed_correct','changed_n'),preserve_pct=pct('preserve_correct','preserve_n'),all5_pct=pct('all5','n') if t!='Cycle' else float('nan'),predicted_positive_pct=pct('predicted_positive','n') if t in TARGETS else float('nan'),hair_triplet_pct=pct('hair_triplet','n') if t in TARGETS[:2] else float('nan'),psnr_db=v['psnr_sum']/v['n'] if t in ('Identity','Cycle') else float('nan'),l1=v['l1_sum']/v['n'] if t in ('Identity','Cycle') else float('nan'),ssim=v['ssim_sum']/v['n'] if t in ('Identity','Cycle') else float('nan'),lpips=v['lpips_sum']/v['n'] if lpips_model is not None and t in ('Identity','Cycle') else float('nan')))
    return rows,previews


def plot_previews(previews,path,title,show=True):
    # Display both modes for the low-SNR (or direct MDAN) setting. Other metrics are in CSV.
    keys=[k for k in previews if k[0] in ('3dB','direct','3dB_noAWGN')]
    n=previews[keys[0]].shape[0]; fig,axes=plt.subplots(len(keys)*n,6,figsize=(12,2.15*len(keys)*n),squeeze=False)
    for j,key in enumerate(keys):
        a=previews[key]
        for k in range(n):
            for i,label in enumerate(('Input','Black hair','Blond hair','Gender','Age','Identity')):
                ax=axes[j*n+k,i]; ax.imshow(((a[k,i].permute(1,2,0)+1)/2).clamp(0,1)); ax.set_xticks([]);ax.set_yticks([])
                if j==0 and k==0: ax.set_title(label)
                if i==0: ax.set_ylabel(key[0]+'\n'+key[1],fontsize=8)
    fig.suptitle(title);fig.tight_layout();path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,dpi=120)
    if show: plt.show()
    plt.close(fig)


def train_step(models,opts,x,y,s,kind,wcls,wprg,step,device):
    g,d=models['g'],models['d']; go,do=opts
    x=x.to(device,non_blocking=True); y=y.to(device,non_blocking=True)
    # Original training: shuffle complete attribute vectors, integer SNR 0..27 dB.
    target=y[torch.randperm(len(y),device=device)]; snr=torch.randint(0,28,(len(y),1),device=device).float()
    def gen(a,b):return generate(g,kind,a,b,snr)
    with torch.no_grad(): fake=gen(x,target)
    dr=d(x); df=d(fake); adv=df[0].mean()-dr[0].mean(); cls=r.bce_sum(dr[1].reshape(len(x),-1),y)
    prg=F.binary_cross_entropy_with_logits(dr[2],y) if kind=='mascn' else adv.new_zeros(())
    gp=r.m.gradient_penalty(x,fake,d); dl=adv+wcls*cls+wprg*prg+s.lambda_gp*gp
    r.update(do,dl)
    vals={'D_total':dl,'D_adv':adv,'D_cls_raw':cls,'D_cls_weighted':wcls*cls,'D_prg_raw':prg,'D_prg_weighted':wprg*prg,'D_gp_raw':gp,'D_gp_weighted':s.lambda_gp*gp,'D_real_attr_pct':100*((dr[1].reshape_as(y)>0)==y.bool()).float().mean()}
    if kind=='mascn':vals['D_real_prg_pct']=100*((dr[2]>0)==y.bool()).float().mean()
    if (step+1)%s.n_critic==0:
        d.requires_grad_(False)
        try:
            fake=gen(x,target); ff=d(fake); rec=gen(fake,y)
            adv=-ff[0].mean(); cls=r.bce_sum(ff[1].reshape(len(x),-1),target); prg=F.binary_cross_entropy_with_logits(ff[2],target) if kind=='mascn' else adv.new_zeros(())
            recon=F.l1_loss(rec,x); gl=adv+wcls*cls+wprg*prg+s.lambda_rec*recon
            r.update(go,gl)
            vals.update(G_total=gl,G_adv=adv,G_cls_raw=cls,G_cls_weighted=wcls*cls,G_prg_raw=prg,G_prg_weighted=wprg*prg,G_rec_raw=recon,G_rec_weighted=s.lambda_rec*recon,G_joint_domain_pct=100*((ff[1].reshape_as(target)>0)==target.bool()).float().mean())
            if kind=='mascn': vals['G_joint_prg_pct']=100*((ff[2]>0)==target.bool()).float().mean()
        finally: d.requires_grad_(True)
    return {k:float(v.detach()) for k,v in vals.items()}


def probe_grad(models,kind,x,y,s,device,wcls,wprg,step,arm):
    """Gradient norms on FINAL generator convolution only; diagnostic proxy, not whole-model norm."""
    g,d=models['g'],models['d']; x=x[:2].to(device);y=y[:2].to(device);goal,_=r.face_target(y,0);sv=torch.full((len(x),1),3.,device=device)
    last=next(m.weight for m in reversed(list(g.modules())) if isinstance(m,nn.Conv2d)); modes=[(m,m.training) for m in d.modules()]; req=[(p,p.requires_grad) for p in d.parameters()]; d.eval();d.requires_grad_(False)
    try:
        with norm_mode(g,s.primary_norm), torch.enable_grad():
            r.m.seed_all(s.validation_seed+1777); im=generate(g,kind,x,goal,sv); f=d(im); cyc=generate(g,kind,im,y,sv)
            terms={'adv':(-f[0].mean(),1.),'cls':(r.bce_sum(f[1].reshape_as(goal),goal),wcls),'rec':(F.l1_loss(cyc,x),s.lambda_rec)}
            if kind=='mascn':terms['prg']=(F.binary_cross_entropy_with_logits(f[2],goal),wprg)
            grads={}; rows=[]
            for k,(loss,w) in terms.items():
                z=torch.autograd.grad(loss,last,retain_graph=True)[0].detach().float().flatten();grads[k]=z
                rows.append(dict(arm=arm,step=step,term=k,raw_loss=float(loss.detach()),weight=w,raw_grad_norm=float(z.norm()),weighted_grad_norm=float(z.norm())*abs(w)))
            for row in rows:
                a,b=grads[row['term']],grads['rec']; row['cosine_with_rec']=float(F.cosine_similarity(a,b,dim=0,eps=1e-12))
    finally:
        for p,flag in req:p.requires_grad_(flag)
        for m,flag in modes:m.training=flag
    return rows


def summarize_step(rows,s):
    df=pd.DataFrame(rows); x=df[(df['norm']==s.primary_norm)&(df['target'].isin(TARGETS))&df['snr'].isin(['3dB','direct'])]
    return float(.5*x.changed_only_pct.mean()+.5*x.preserve_pct.mean())


def plot_history(frame,losses,s,path,show=True):
    fig,ax=plt.subplots(2,2,figsize=(12,7))
    if not frame.empty:
        d=frame[(frame['norm']==s.primary_norm)&frame['snr'].isin(['3dB','direct'])]
        for t in TARGETS:
            a=d[d.target==t].sort_values('step'); ax[0,0].plot(a.step,a.changed_only_pct,'o-',label=t,ms=3)
        for mode in ('running_stats','input_stats'):
            a=frame[(frame['norm']==mode)&frame['snr'].isin(['3dB','direct'])&frame.target.isin(TARGETS)].groupby('step').changed_only_pct.mean();ax[0,1].plot(a.index,a.values,'o-',label=mode,ms=3)
        for t in ('Identity','Cycle'):
            a=d[d.target==t].sort_values('step');ax[1,0].plot(a.step,a.psnr_db,'o-',label=t,ms=3)
    if not losses.empty:
        for key in ('G_adv','G_cls_weighted','G_prg_weighted','G_rec_weighted'):
            if key in losses:ax[1,1].plot(losses.step,losses[key],label=key)
    for a,title in zip(ax.flat,['Changed-only accuracy (%)','Norm-mode comparison (%)','Reconstruction PSNR (dB)','Weighted G loss terms']):
        a.set_title(title);a.set_xlabel('D updates');a.grid(alpha=.2)
        if a.get_legend_handles_labels()[0]:a.legend(fontsize=8)
    ax[0,0].set_ylim(0,101);ax[0,1].set_ylim(0,101);fig.tight_layout();fig.savefig(path,dpi=130)
    if show:plt.show()
    plt.close(fig)


def display_df(df):
    try:
        from IPython.display import display
        display(df)
    except ImportError:print(df.to_string(index=False))


def run_old_diagnostic(old,s,data,classifier,device,out,crs=(.2,.7),show=True):
    out=Path(out);out.mkdir(parents=True,exist_ok=True); allrows=[]
    for name,cr in [('mdan',None)]+[('mascn',c) for c in crs]:
        task='mdan' if cr is None else f'mascn_cr_{cr:.3f}'
        p=old.root/'checkpoints'/task
        if not (p/'final.pt').is_file():print('Missing old checkpoint; skip',p);continue
        log=p/'train_log.csv'
        if log.exists():r.atomic_csv(pd.read_csv(log),out/f'{task}_old_train_log.csv')
        net=r.load_task(old,task,name,device,cr);g=net['g'];label='old_'+task
        rows,prev=validate_model(g,name,classifier,data.x,data.y,s,device,0,label);allrows.extend(rows)
        plot_previews(prev,out/f'{label}_awgn.png',label+' | old checkpoint (diagnostic, not held-out)',show)
        if cr is not None:
            rows,prev=validate_model(g,name,classifier,data.x,data.y,s,device,0,label,snrs=(3,),noise_free=True);allrows.extend(rows)
            plot_previews(prev,out/f'{label}_no_awgn.png',label+' | AWGN bypass',show)
        del net,g;r.cleanup()
    df=pd.DataFrame(allrows);r.atomic_csv(df,out/'old_diagnostic.csv')
    if not df.empty:display_df(df[df.target.isin(TARGETS)].pivot_table(index=['arm','snr','norm'],columns='target',values='changed_only_pct').round(2))
    return df


def experiment_root(old,s,data):
    sig={'version':VERSION,'settings':asdict(s),'source_commit':r.m.SOURCE_COMMIT,'data':data.signature,'original_config':old.identity()}
    # JSON normalizes tuples/lists; torch checkpoint uses exact same Python signature on resume.
    root=old.root/'monitored_ablation'/r.digest(sig);root.mkdir(parents=True,exist_ok=True);r.m.atomic_json(sig,root/'manifest.json');return root,sig


def run_arm(old,s,data,classifier,device,root,sig,arm,target_steps,monitor_steps,log_every=50,show=True):
    if arm not in ARMS:raise ValueError(arm)
    kind,wcls,wprg=ARMS[arm];cr=s.cr if kind=='mascn' else None
    c=replace(old,batch_size=s.train_batch,lr=s.lr,n_critic=s.n_critic,lambda_cls=wcls,lambda_prg=wprg,lambda_rec=s.lambda_rec,lambda_gp=s.lambda_gp)
    p=root/arm;p.mkdir(exist_ok=True);last=p/'latest.pt';best=p/'best_generator.pt'; signature={'run':sig,'arm':arm,'kind':kind,'cr':cr,'lambda_cls':wcls,'lambda_prg':wprg}
    nsteps=len(data.train_ids)//s.train_batch; total=s.planned_epochs*nsteps
    if not 0<=target_steps<=total:raise ValueError(f'target steps {target_steps}, planned {total}')
    # Identical initialization and batch/noise/target seeds across arms of the same architecture.
    r.m.seed_all(s.seed); models=r.build(c,kind,cr).to(device);opts=r.opts_for(models,kind,c)
    step=0;history=[];losses=[];gradrows=[];best_score=-float('inf');best_step=-1
    if last.exists():
        ck=r.load(last)
        if ck['signature']!=signature:raise ValueError('Incompatible run signature')
        models.load_state_dict(ck['models']);[opt.load_state_dict(v) for opt,v in zip(opts,ck['opts'])]
        step=ck['step'];history=ck['history'];losses=ck['losses'];gradrows=ck['gradrows'];best_score=ck['best_score'];best_step=ck['best_step'];del ck
        print(f'Resume {arm} at D step {step}; requested {target_steps}')
    if step>target_steps:raise ValueError('Already trained beyond requested budget; use a larger target_steps or review stored CSV.')
    window=defaultdict(list); start_time=time.monotonic();start_step=step
    def flush():
        if window:
            losses.append(dict(step=step,**{k:float(np.mean(v)) for k,v in window.items()}));window.clear()
    def monitor():
        nonlocal best_score,best_step
        flush();rows,previews=validate_model(models['g'],kind,classifier,data.x,data.y,s,device,step,arm);history.extend(rows)
        if s.gradient_probe:gradrows.extend(probe_grad(models,kind,data.x,data.y,s,device,wcls,wprg,step,arm))
        score=summarize_step(rows,s)
        if np.isfinite(score) and score>best_score:
            best_score=score;best_step=step;r.m.atomic_save({'signature':signature,'g':models['g'].state_dict(),'step':step,'score':score,'score_note':'mean of changed-only accuracy and non-target preservation on predeclared primary norm and 3 dB/direct; not a proof of visual quality'},best)
        r.m.atomic_save({'signature':signature,'models':models.state_dict(),'opts':[o.state_dict() for o in opts],'step':step,'history':history,'losses':losses,'gradrows':gradrows,'best_score':best_score,'best_step':best_step},last)
        r.atomic_csv(pd.DataFrame(history),p/'validation.csv');r.atomic_csv(pd.DataFrame(losses),p/'train_loss.csv');r.atomic_csv(pd.DataFrame(gradrows),p/'gradient_probe.csv')
        elapsed=time.monotonic()-start_time
        print(f'{arm} | D step {step}/{target_steps} | G updates {step//s.n_critic} | best step {best_step} | elapsed {elapsed/60:.1f} min',flush=True)
        df=pd.DataFrame(rows);display_df(df[df.target.isin(TARGETS)].pivot_table(index=['snr','norm'],columns='target',values='changed_only_pct').round(1))
        plot_previews(previews,p/'previews'/f'step_{step:07d}.png',f'{arm} | D step {step}',show)
        plot_history(pd.DataFrame(history),pd.DataFrame(losses),s,p/'live_curves.png',show)
    if not history:monitor()
    boundaries=set(int(t) for t in monitor_steps if 0<t<=target_steps);boundaries.add(target_steps)
    while step<target_steps:
        epoch,offset=divmod(step,nsteps);data.tr.epoch=epoch
        order=np.random.default_rng(s.seed+epoch*1009).permutation(data.train_ids)[:nsteps*s.train_batch]
        stable=s.planned_epochs//2; factor=1. if epoch<stable else max(1e-6,(s.planned_epochs-epoch)/(s.planned_epochs-stable))
        for o in opts:
            for pg in o.param_groups:pg['lr']=s.lr*factor
        models.train()
        for x,y,_ in r.loader(data.tr,c,device,s.train_batch,order[offset*s.train_batch:]):
            r.m.seed_all(s.seed+step*17);vals=train_step(models,opts,x,y,s,kind,wcls,wprg,step,device);step+=1
            for k,v in vals.items():window[k].append(v)
            if step%log_every==0:
                flush(); print(f'{arm}: {step}/{target_steps} D updates; {(step-start_step)/max(time.monotonic()-start_time,1e-6):.2f} it/s | '+', '.join(f'{k}={v:.3f}' for k,v in losses[-1].items() if k in ('D_total','G_total','G_cls_weighted','G_prg_weighted','G_rec_weighted')),flush=True)
            if step in boundaries:monitor();models.train()
            if step>=target_steps:break
    del models,opts;r.cleanup()
    return pd.DataFrame(history)


def compare(root,arms,s,show=True):
    frames=[]
    for a in arms:
        p=root/a/'validation.csv'
        if p.is_file():frames.append(pd.read_csv(p))
    if not frames:return None
    df=pd.concat(frames,ignore_index=True);r.atomic_csv(df,root/'all_validation.csv')
    d=df[(df['norm']==s.primary_norm)&df['snr'].isin(['direct','3dB'])]; q=d[d.target.isin(TARGETS)].groupby(['arm','step'],as_index=False)[['changed_only_pct','preserve_pct']].mean(); rd=d[d.target=='Identity'][['arm','step','psnr_db']]; q=q.merge(rd,on=['arm','step'],how='left');r.atomic_csv(q,root/'comparison.csv')
    fig,axs=plt.subplots(1,3,figsize=(14,4))
    for name,dd in q.groupby('arm'):
        for ax,key in zip(axs,['changed_only_pct','preserve_pct','psnr_db']):ax.plot(dd.step,dd[key],'o-',ms=3,label=name)
    for ax,title in zip(axs,['Changed-only accuracy (%)','Non-target preservation (%)','Identity PSNR (dB)']):ax.set(xlabel='D updates',title=title);ax.grid(alpha=.2)
    axs[0].set_ylim(0,101);axs[1].set_ylim(0,101);axs[2].legend(fontsize=7);fig.tight_layout();fig.savefig(root/'comparison.png',dpi=150)
    if show:plt.show()
    plt.close(fig)
    display_df(q.sort_values(['arm','step']).groupby('arm').tail(1).round(2));return q


def final_test(old,s,data,classifier,device,root,sig,arm,use_best=True):
    # Call only after choosing an arm/normalization using validation. Never use test to choose it.
    kind,wcls,wprg=ARMS[arm];cr=s.cr if kind=='mascn' else None
    ck=r.load(root/arm/('best_generator.pt' if use_best else 'latest.pt'))
    expected={'run':sig,'arm':arm,'kind':kind,'cr':cr,'lambda_cls':wcls,'lambda_prg':wprg}
    if ck['signature']!=expected:raise ValueError('Wrong checkpoint')
    g=r.build(old,kind,cr)['g'];g.load_state_dict(ck['g'] if use_best else {k[2:]:v for k,v in ck['models'].items() if k.startswith('g.')});g.to(device).eval().requires_grad_(False)
    groups=r.face_balanced(data.te,replace(old,samples_per_group=None,sample_seed=old.sample_seed));ix=[int(i) for k in range(7) for i in groups[k]];x,y=cache_samples(data.te,ix,old,device,s.val_batch)
    rows,_=validate_model(g,kind,classifier,x,y,s,device,ck['step'],arm,snrs=tuple(old.snrs));df=pd.DataFrame(rows);df=df[df['norm']==s.primary_norm].copy();out=root/'heldout_test'/arm;out.mkdir(parents=True,exist_ok=True);r.atomic_csv(df,out/'test.csv');r.m.atomic_json({'checkpoint':file_id(root/arm/('best_generator.pt' if use_best else 'latest.pt')),'norm':s.primary_norm,'sample_ids':[data.te.records[i][0] for i in ix],'note':'One chosen variant, one noise draw per SNR, not full Fig. 6 sweep'},out/'manifest.json');display_df(df);return df
