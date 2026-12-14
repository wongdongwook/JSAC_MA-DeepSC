"""Evaluation with fixed samples, fixed channel seeds, and separate reconstruction/edit protocols."""
import math,time
from pathlib import Path
import numpy as np,pandas as pd,torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import full_repro as r
import rf_models as M

METRICS=('psnr_db','ssim','lpips','mse','accuracy_pct','changed_only_pct','preserve_pct')

def savefig(fig,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.stem+'.tmp'+path.suffix)
    fig.savefig(tmp,dpi=140,bbox_inches='tight');tmp.replace(path);plt.close(fig)

def eval_ids(cache,split,cfg,full):
    if split=='test':return np.arange(len(cache.x[split]))
    if full:return cache.balanced(split,cfg['val_per_group'],cfg['eval_seed'])
    return cache.balanced(split,cfg['quick_per_group'],cfg['eval_seed'])

def quality_reference(rows):
    q=pd.DataFrame(rows); q=q[q.target=='Identity'].copy(); q['rate_bin']=np.where(q.units<=24,'low','high');q['snr_bin']=np.where(q.snr_db<=3,'low','high')
    out={f'{a}_{b}':{k:float(v) for k,v in d[['psnr_db','ssim','lpips']].mean().items()} for (a,b),d in q.groupby(['rate_bin','snr_bin'])}
    for u,s in [(1,-6),(1,3),(172,18)]:
        a=q[(q.units==u)&(q.snr_db==s)]
        if len(a):out[f'anchor_u{u}_snr{s}']={k:float(v) for k,v in a[['psnr_db','ssim','lpips']].mean().items()}
    return out

def check_gate(ref,current,cfg):
    if not ref or set(ref)!=set(current):return False,{'reason':'missing comparable full-sweep reconstruction reference'}
    checks={};ok=True
    for k,b in ref.items():
        a=current[k]; delta={m:a[m]-b[m] for m in ('psnr_db','ssim','lpips')}
        good=(delta['psnr_db']>=-cfg['gate_psnr_drop'] and delta['ssim']>=-cfg['gate_ssim_drop'] and delta['lpips']<=cfg['gate_lpips_rise'])
        checks[k]={'passed':bool(good),'delta':delta};ok=ok and good
    return bool(ok),checks

@torch.inference_mode()
def evaluate(callback,cache,classifier,lpips,cfg,split,units,snrs,ids,repeats,method,gstep,preview_dir=None,edit=True,balanced_ids=None,native_reference=False):
    # callback(x,y,target,t,u,snr) -> output; native_reference changes the
    # evaluated task to native-label reconstruction, not an attribute edit.
    # no source GT labels are passed to identity codec callbacks except where explicitly documented.
    rows=[]; dev=cache.dev; batches=cfg['eval_batch']; indices=np.asarray(ids,dtype=np.int64); flags=None if balanced_ids is None else np.isin(indices,balanced_ids)
    targets=range(5) if edit else (4,)
    preview_ids=indices[:cfg['preview_n']]
    if preview_dir is not None:Path(preview_dir).mkdir(parents=True,exist_ok=True)
    for u in units:
      for sn in snrs:
        totals={p:{t:np.zeros(10,dtype=np.float64) for t in targets} for p in (['all','balanced'] if flags is not None else ['all' if split=='test' else 'balanced'])}
        # Independent channel draws but same seed across all methods. Preserve training RNG.
        devices=[dev.index or 0] if dev.type=='cuda' else []
        with torch.random.fork_rng(devices=devices):
          for rep in range(repeats):
            for start in range(0,len(indices),batches):
                ix=indices[start:start+batches];x,y=cache.get(split,ix); n=len(x)
                uu=torch.full((n,),u,device=dev,dtype=torch.long);ss=torch.full((n,),float(sn),device=dev)
                ims=[x[:cfg['preview_n']].cpu()]
                for t in targets:
                    if t==4:goal=y; col=None
                    else:goal,col=r.face_target(y,t)
                    valid=torch.ones(n,device=dev,dtype=torch.bool)
                    if native_reference and t<4:
                        goal=y
                        if t<2:valid=y[:,col]>0
                    torch.manual_seed(cfg['eval_seed']+rep*10000019+u*10007+int(sn+40)*997+start*31+t)
                    out=callback(x,y,goal,t,uu,ss).float().clamp(-1,1)
                    if t==4:
                        ms=M.mse_per(out,x); ps=-10*ms.clamp_min(1e-12).log10(); ssim=r.m.ssim_per_image((out+1)/2,(x+1)/2); lp=lpips(out,x).reshape(n,-1).mean(1)
                        p=(classifier(out)>0)==y.bool(); mat=torch.stack((valid.float(),ps,ssim,lp,ms,p.all(1).float(),torch.zeros_like(ps),torch.zeros_like(ps),torch.zeros_like(ps),torch.zeros_like(ps)),1)
                    else:
                        p=(classifier(out)>0)==goal.bool(); changed=y[:,col]!=goal[:,col]; others=[j for j in range(5) if j not in ([0,1,2] if t<2 else [col])]
                        mat=torch.stack((valid.float(),torch.zeros(n,device=dev),torch.zeros(n,device=dev),torch.zeros(n,device=dev),torch.zeros(n,device=dev),p[:,col].float(),changed.float(),(changed&p[:,col]).float(),p[:,others].float().mean(1),torch.ones(n,device=dev)),1)
                    mat=mat*valid[:,None]; mat=mat.cpu().numpy().astype(np.float64)
                    for protocol,d in totals.items():
                        d[t]+=mat[flags[start:start+n]].sum(0) if protocol=='balanced' and flags is not None else mat.sum(0)
                    if rep==0 and start==0:ims.append(out[:cfg['preview_n']].cpu())
                if rep==0 and start==0 and preview_dir is not None and u in (1,8,36,172) and sn in (-6,0,3,18):
                    cols=['Input']+['Identity' if t==4 else ('Native_'+M.TARGETS[t] if native_reference else M.TARGETS[t]) for t in targets]; a=torch.stack(ims,1)
                    name=f'u{u:03d}_snr{sn:+d}'
                    # Store raw uint8 images (no repeated noisy JPEG conversion), for final combined grids.
                    tmp=Path(preview_dir)/f'{name}.tmp.npz'; np.savez_compressed(tmp,images=((a+1)*127.5).clamp(0,255).byte().numpy(),columns=np.array(cols),ids=ix[:len(a)]);tmp.replace(Path(preview_dir)/f'{name}.npz')
                    fig,axs=plt.subplots(len(a),len(cols),figsize=(2*len(cols),2*len(a)),squeeze=False)
                    for i in range(len(a)):
                        for j in range(len(cols)):
                            ax=axs[i,j];ax.imshow(((a[i,j].permute(1,2,0)+1)/2).clamp(0,1));ax.axis('off')
                            if i==0:ax.set_title(cols[j],fontsize=10)
                    fig.suptitle(f'{method} | G {gstep:,} | CBR {M.cbr(u):.5f} | SNR {sn} dB');savefig(fig,Path(preview_dir)/f'{name}.png')
        for protocol,d in totals.items():
            for t,v in d.items():
                n,ps,ss,lp,ms,correct,nchanged,correct_changed,preserve,pn=v
                if not n:continue
                rows.append(dict(method=method,g_updates=gstep,split=split,protocol=protocol,units=u,cbr=M.cbr(u),snr_db=sn,target='Identity' if t==4 else M.TARGETS[t],n_images=int(n/repeats),n_draws=int(n),noise_repeats=repeats,n_changed_draws=int(nchanged),accuracy_pct=100*correct/n,changed_only_pct=100*correct_changed/nchanged if nchanged else np.nan,preserve_pct=100*preserve/pn if pn else np.nan,psnr_db=ps/n if t==4 else np.nan,ssim=ss/n if t==4 else np.nan,lpips=lp/n if t==4 else np.nan,mse=ms/n if t==4 else np.nan,task_protocol='native' if native_reference else ('identity_only' if not edit else 'requested_edit')))
    return [{k:(v.item() if isinstance(v,np.generic) else v) for k,v in row.items()} for row in rows]


def curves(rows,out,stem='rate'):
    q=pd.DataFrame(rows)
    if q.empty:return
    q=q[q.protocol==('balanced' if 'balanced' in set(q.protocol) else 'all')]
    q=q[q.g_updates==q.g_updates.max()]; snrs=sorted(q.snr_db.unique()); methods=q.method.unique()
    for met in ('psnr_db','ssim','lpips','accuracy_pct','changed_only_pct','preserve_pct'):
        d=q[q.target=='Identity'] if met in ('psnr_db','ssim','lpips') else q[q.target!='Identity']
        if d.empty or not d[met].notna().any():continue
        fig,ax=plt.subplots(1,len(snrs),figsize=(3.1*len(snrs),3.3),squeeze=False,sharey=True)
        for a,s in zip(ax[0],snrs):
            for name,x in d[d.snr_db==s].groupby('method'):
                p=x.groupby('cbr')[met].mean().sort_index();a.plot(p.index,p.values,'o-',label=name,ms=3)
            a.set_xscale('log');a.set_title(f'{s} dB');a.set_xlabel('CBR (complex uses / source scalar)');a.grid(alpha=.25)
        ax[0,0].set_ylabel(met);ax[0,-1].legend(fontsize=7,loc='best');fig.suptitle(stem+' | '+met);savefig(fig,Path(out)/f'{stem}_{met}.png')
    d=q[q.target!='Identity'];
    if not d.empty:
        fig,axs=plt.subplots(4,len(snrs),figsize=(3.1*len(snrs),11),squeeze=False,sharey=True)
        for i,t in enumerate(M.TARGETS):
          for j,s in enumerate(snrs):
            a=axs[i,j]
            for name,x in d[(d.snr_db==s)&(d.target==t)].groupby('method'):
                p=x.groupby('cbr').accuracy_pct.mean();a.plot(p.index,p.values,'o-',label=name,ms=3)
            a.set_xscale('log');a.set_ylim(0,102);a.grid(alpha=.25);a.set_title(f'{t}, {s} dB',fontsize=9)
            if j==0:a.set_ylabel('Accuracy (%)')
            if i==3:a.set_xlabel('CBR')
        axs[0,-1].legend(fontsize=6);savefig(fig,Path(out)/f'{stem}_Fig6.png')


def learning(rows,out):
    if not rows:return
    q=pd.DataFrame(rows);q=q[(q.split=='val')&(q.protocol=='balanced')&(q.units.isin([1,8,36,172]))&(q.snr_db.isin([-6,3,18]))]
    if q.empty:return
    fig,axs=plt.subplots(3,2,figsize=(11,10));
    for a,met in zip(axs.flat,('psnr_db','ssim','lpips','accuracy_pct','changed_only_pct','preserve_pct')):
        d=q[q.target=='Identity'] if met in ('psnr_db','ssim','lpips') else q[q.target!='Identity']
        for (u,s),v in d.groupby(['units','snr_db']):
            p=v.groupby('g_updates')[met].mean();a.plot(p.index,p.values,label=f'{M.cbr(u):.4f}/{s}dB')
        a.set(xlabel='G / codec optimizer updates',ylabel=met);a.grid(alpha=.2)
    axs[0,1].legend(fontsize=6,ncol=2);savefig(fig,Path(out)/'learning_latest.png')
