"""Aggregate live/held-out results without pooling independent seeds or native/edit protocols."""
import json,zipfile
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rf_eval import savefig
from rf_models import TARGETS

LABELS={'01_rec_seed1':'Reconstruction-first','02_rec_seed2':'Reconstruction-first','03_late_task_seed1':'Late adaptive task','04_late_task_seed2':'Late adaptive task','05_original_joint':'Original-loss variable MASCN','06_jscc_mse':'Generic JSCC (MSE)','06_jscc_perceptual':'Generic JSCC (perceptual)','07_mdan':'MDAN (no channel)'}

def aggregate(q):
    q=q.copy();q['strategy']=q.method.map(lambda x:LABELS.get(x,x));keys=['strategy','protocol','units','cbr','snr_db','target','task_protocol'];mets=['psnr_db','ssim','lpips','mse','accuracy_pct','changed_only_pct','preserve_pct'];out=q.groupby(keys,dropna=False)[mets].agg(['mean','std']).reset_index();out.columns=[a if not b else f'{a}_{b}' for a,b in out.columns];counts=q.groupby(keys,dropna=False).method.nunique().reset_index(name='seed_count');return out.merge(counts,on=keys)

def plot(q,out,stem):
    if q.empty:return
    methods=q.strategy.unique();snrs=sorted(q.snr_db.unique());colors={n:plt.get_cmap('tab10')(i%10) for i,n in enumerate(methods)}
    for met in ('psnr_db','ssim','lpips','accuracy_pct','changed_only_pct','preserve_pct'):
        d=q[q.target=='Identity'] if met in ('psnr_db','ssim','lpips') else q[(q.target!='Identity')&(q.task_protocol!='native')]
        if d.empty or not d[f'{met}_mean'].notna().any():continue
        fig,axs=plt.subplots(2,3,figsize=(15,8),squeeze=False,sharey=True)
        for a,s in zip(axs.flat,snrs):
            for name,v in d[d.snr_db==s].groupby('strategy'):
                p=v.groupby('cbr')[[f'{met}_mean',f'{met}_std']].mean().sort_index();a.plot(p.index,p[f'{met}_mean'],'o-',label=name,color=colors[name],ms=3)
                # In per-target macro plots a mean of per-target SDs is NOT the SD of macro accuracy.
                # Only draw bands for identity metrics, which are one value per seed/condition.
                if met in ('psnr_db','ssim','lpips') and p[f'{met}_std'].notna().any():
                    x=p.index.to_numpy();mu=p[f'{met}_mean'].to_numpy();sd=p[f'{met}_std'].to_numpy();a.fill_between(x,mu-sd,mu+sd,color=colors[name],alpha=.12)
            a.set_xscale('log');a.set_title(f'SNR {s} dB');a.set_xlabel('Actual CBR');a.set_ylabel(met);a.grid(alpha=.25)
        for a in list(axs.flat)[len(snrs):]:a.axis('off')
        h,l=axs.flat[0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',bbox_to_anchor=(.5,.99),ncol=3,fontsize=8);fig.subplots_adjust(top=.84,hspace=.35,wspace=.20);savefig(fig,out/f'{stem}_{met}.png')
    for protocol in ('requested_edit','native'):
        d=q[(q.target!='Identity')&(q.task_protocol==protocol)]
        if d.empty:continue
        fig,axs=plt.subplots(4,len(snrs),figsize=(3.2*len(snrs),10.5),sharey=True,squeeze=False)
        for i,t in enumerate(TARGETS):
            for j,s in enumerate(snrs):
                ax=axs[i,j]
                for name,v in d[(d.target==t)&(d.snr_db==s)].groupby('strategy'):
                    p=v.sort_values('cbr');mu=p.accuracy_pct_mean.to_numpy();sd=p.accuracy_pct_std.to_numpy();x=p.cbr.to_numpy();ax.plot(x,mu,'o-',color=colors[name],label=name,ms=3)
                    if np.isfinite(sd).any():ax.fill_between(x,mu-sd,mu+sd,color=colors[name],alpha=.12)
                ax.set_xscale('log');ax.set_ylim(0,102);ax.grid(alpha=.2);ax.set_title(f'{t} / {s} dB',fontsize=9)
                if j==0:ax.set_ylabel('Accuracy (%)')
                if i==3:ax.set_xlabel('CBR')
        h,l=axs[0,0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',bbox_to_anchor=(.5,.99),ncol=3,fontsize=8);fig.subplots_adjust(top=.9,hspace=.35);savefig(fig,out/f'{stem}_Fig6_{protocol}.png')

def preview_montage(root,out):
    root=Path(root); dirs=sorted(root.glob('evaluation/*/*/previews'))
    for u in (1,8,36,172):
        for sn in (-6,0,3,18):
            found=[]
            for p in dirs:
                f=p/f'u{u:03d}_snr{sn:+d}.npz'
                if f.exists():
                    n=np.load(f,allow_pickle=False);found.append((p.parent.name,n['images'],n['columns'],n['ids']))
            if not found:continue
            base=found[0][3]
            found=[a for a in found if np.array_equal(a[3],base)]
            if not found:continue
            for i in range(min(len(found[0][1]),2)):
                labels=['Input','Black_Hair','Blond_Hair','Gender','Age','Identity'];fig,axs=plt.subplots(len(found),6,figsize=(12,1.9*len(found)),squeeze=False)
                for row,(name,imgs,cols,_) in enumerate(found):
                    for j,c in enumerate(labels):
                        ax=axs[row,j];ax.set_xticks([]);ax.set_yticks([])
                        if c in cols:ax.imshow(imgs[i,list(cols).index(c)].transpose(1,2,0))
                        if row==0:ax.set_title(c,fontsize=9)
                        if j==0:ax.set_ylabel(name,fontsize=7,rotation=0,labelpad=55,va='center')
                fig.suptitle(f'CBR {u/384:.6f}, SNR {sn} dB, test row {int(base[i])}');savefig(fig,out/f'Fig7_u{u:03d}_snr{sn:+d}_sample{i}.png')

def report(root,live=False):
    root=Path(root);out=root/('live_figures' if live else 'paper_figures');out.mkdir(parents=True,exist_ok=True)
    if live:
        frames=[]
        for p in sorted(root.glob('0*/validation.csv')):
            d=pd.read_csv(p);frames.append(d)
        if not frames:print('No validation yet');return
        full=pd.concat(frames,ignore_index=True);full.to_csv(out/'validation_history.csv',index=False)
        # common full-sweep G counts across main four arms; phase-1 identity-only points intentionally lack edit metrics.
        d=full[(full.sweep=='full')&full.method.isin(list(LABELS)[:4])]; names=list(LABELS)[:4];steps=[set(d[d.method==k].g_updates) for k in names];shared=set.intersection(*steps) if all(steps) else set()
        if shared:
            step=max(shared);q=d[d.g_updates==step];agg=aggregate(q);agg.to_csv(out/'common_step_summary.csv',index=False);plot(agg,out,f'common_G{step}')
        else:print('No common full-sweep step yet; per-job figures still available')
        rows=[]
        for (name,u,s,g),v in d.groupby(['method','units','snr_db','g_updates']):
            a=v[v.target=='Identity'];b=v[v.target!='Identity'];rows.append({'method':name,'units':u,'snr_db':s,'g_updates':g,'psnr_db':a.psnr_db.mean(),'ssim':a.ssim.mean(),'lpips':a.lpips.mean(),'accuracy_pct':b.accuracy_pct.mean()})
        frame=pd.DataFrame(rows)
        if not frame.empty:
            for u in (1,8,36,172):
                fig,axs=plt.subplots(2,2,figsize=(11,7));v=frame[(frame.units==u)&(frame.snr_db==-6)]
                for ax,metric in zip(axs.flat,('psnr_db','ssim','lpips','accuracy_pct')):
                    for name,a in v.groupby('method'):ax.plot(a.g_updates,a[metric],'.-',label=name)
                    ax.set_xlabel('G updates');ax.set_ylabel(metric);ax.grid(alpha=.2)
                axs[0,0].legend(fontsize=7);savefig(fig,out/f'learning_u{u:03d}_snr-6.png')
        print('Live reports:',out);return
    frames=[];expected=['01_rec_seed1','02_rec_seed2','03_late_task_seed1','04_late_task_seed2','05_original_joint','06_jscc_mse','06_jscc_perceptual','separated'];missing=[]
    for job in expected:
        p=root/'evaluation'/job
        if not (p/'COMPLETE.json').is_file():missing.append(job);continue
        for f in p.glob('*/metrics.csv'):frames.append(pd.read_csv(f))
    if not frames:raise RuntimeError('No complete final evaluation jobs')
    q=pd.concat(frames,ignore_index=True);q.to_csv(out/'metrics_by_seed.csv',index=False);agg=aggregate(q);agg.to_csv(out/'metrics_summary.csv',index=False)
    for protocol in ('all','balanced'):plot(agg[agg.protocol==protocol],out,f'{protocol}_'+('final' if not missing else 'PARTIAL'))
    preview_montage(root,out)
    status={p.parent.name:json.loads(p.read_text()) for p in root.glob('*/status.json')}
    gates={p.parent.name:json.loads(p.read_text()) for p in root.glob('*/gate_history.json')}
    (out/'report_manifest.json').write_text(json.dumps({'complete':not missing,'missing':missing,'config':json.loads((root/'config.json').read_text()),'job_status':status,'gate_history':gates,'protocol':'Native reconstruction and requested edits are distinct. Identity PSNR/SSIM/LPIPS against true input. Original-loss arm receives source label for identity; primary arms do not. MDAN and no-DA target bank are frozen after initial native-domain training. Curves use actual CBR, exclude control metadata overhead. Two independent seeds per primary arm; other references one seed.'},indent=2))
    for p in (root/'classifiers').glob('*/validation.csv'):
        (out/f'{p.parent.name}_validation.csv').write_bytes(p.read_bytes())
    zpath=root/('paper_figures.zip' if not missing else 'paper_figures_partial.zip')
    with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.glob('*')):
            if p.is_file():z.write(p,'paper_figures/'+p.name)
    print('Report:',zpath,'missing:',missing)
