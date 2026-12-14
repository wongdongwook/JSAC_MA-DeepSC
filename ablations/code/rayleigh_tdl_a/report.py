"""Only compare like-for-like conditions. Live report uses full validation sweeps."""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import JOBS,NAMES,csv_write,read_json,json_write

def plot(df,out,stem):
    if df.empty:return
    mets=('psnr_db','ssim','lpips','accuracy_pct','changed_only_pct','preserve_pct')
    for met in mets:
        q=df[df.target=='Identity'] if met in mets[:3] else df[df.target!='Identity'];q=q[q[met].notna()];snrs=sorted(q.snr_db.unique());
        if not snrs:continue
        fig,ax=plt.subplots(2,int(np.ceil(len(snrs)/2)),figsize=(5*int(np.ceil(len(snrs)/2)),7),squeeze=False,sharey=True)
        for a,s in zip(ax.flat,snrs):
            for name,v in q[q.snr_db==s].groupby('label'):
                x=v.groupby('cbr')[met].mean().sort_index();a.plot(x.index,x.values,'o-',label=name,ms=3)
            a.set_xscale('log');a.set(xlabel='CBR (complex data symbols/source scalar)',title=f'Es/N0 {s} dB',ylabel=met);a.grid(alpha=.2)
        for a in list(ax.flat)[len(snrs):]:a.axis('off')
        ax.flat[0].legend(fontsize=7);fig.suptitle(stem);fig.tight_layout();fig.savefig(out/f'{stem}_{met}.png',dpi=150);plt.close(fig)

def report(root,live=True):
    root=Path(root);out=root/('live_report' if live else 'paper_figures');out.mkdir(exist_ok=True);allq=[];hist=[]
    for job,(channel,model) in JOBS.items():
        p=root/job
        if (p/'history.csv').exists():
            d=pd.read_csv(p/'history.csv');d['job']=job;hist.append(d)
        if live:
            # Explicitly use each model's most recent *complete* full validation sweep.
            hp=p/'history.csv'
            if not hp.exists():continue
            h=pd.read_csv(hp);h=h[h.full==True];g=int(h.step.max()) if len(h) else 0
            for tag,f in [('AWGN reference',p/'sionna_awgn_val.csv'),('Zero-shot',p/'zero_val.csv'),(f'Latest G+{g}',p/f'val_{g:06d}.csv' if g else p/'zero_val.csv')]:
                if not f.is_file():continue
                q=pd.read_csv(f);q['label']=NAMES[model]+' / '+tag;q['job']=job;q['channel']=channel;allq.append(q)
        else:
            if not (p/'EVAL_COMPLETE.json').exists():continue
            q=pd.read_csv(p/'test_metrics.csv');q=q[q.variant!='native'].copy();q['label']=q.source_model+' / '+q.variant;q['channel']=channel;allq.append(q)
    if hist:
        h=pd.concat(hist,ignore_index=True);csv_write(out/'learning.csv',h);fig,axs=plt.subplots(2,2,figsize=(12,8));
        for a,met in zip(axs.flat,('psnr_db','ssim','lpips','edit_accuracy')):
            for job,q in h[h.full==True].groupby('job'):a.plot(q.step,q[met],'o-',label=job,ms=3)
            a.set(xlabel='Additional optimizer steps (full validation only)',ylabel=met);a.grid(alpha=.2)
        axs[0,0].legend(fontsize=7);fig.tight_layout();fig.savefig(out/'learning_full.png',dpi=140);plt.close(fig)
    if allq:
        d=pd.concat(allq,ignore_index=True);csv_write(out/'metrics.csv',d)
        for c,q in d.groupby('channel'):plot(q,out,c+('_validation_latest_unequal_steps' if live else '_independent_test'))
    json_write(out/'manifest.json',{'live':live,'complete_test_jobs':[j for j in JOBS if (root/j/'EVAL_COMPLETE.json').exists()],'expected_jobs':list(JOBS),'note':'Live latest validation checkpoints can have unequal adaptation budgets; final selected on validation. Channels plotted separately. Missing jobs are not fabricated.'})
    qualitative(root,out,live)
    digital_image_report(root,out)
    print('Report:',out,flush=True)


def qualitative(root,out,live):
    # Align exact fixed sample indices; don't assemble unlike images.
    for channel in ('flat','tdl'):
      for u,s in [(1,-6),(1,3),(36,3),(172,18)]:
        arrays=[];base_ids=None
        for job,(c,m) in JOBS.items():
            if c!=channel:continue
            p=root/job
            if live:
                hp=p/'history.csv'
                if not hp.exists():continue
                q=pd.read_csv(hp);q=q[q.full==True];g=int(q.step.max()) if len(q) else 0
                folders=[('zero',p/'previews'/'zero'),(f'G+{g}',p/'previews'/f'step{g:06d}' if g else p/'previews'/'zero')]
            else:folders=[(mode,p/'test'/mode/'previews') for mode in ('zero','adapted')]
            for label,folder in folders:
                fp=folder/f'u{u:03d}_snr{s:+d}.npz'
                if not fp.is_file():continue
                with np.load(fp,allow_pickle=False) as data:
                    ids=data['ids'];im=data['images'];cols=data['columns']
                    if base_ids is None:base_ids=ids
                    if not np.array_equal(ids,base_ids):continue
                    arrays.append((NAMES[m]+' / '+label,im[0],cols))
        if not arrays:continue
        cols=arrays[0][2];fig,axs=plt.subplots(len(arrays),len(cols),figsize=(2.05*len(cols),1.75*len(arrays)),squeeze=False)
        for i,(label,img,names) in enumerate(arrays):
            if not np.array_equal(names,cols):continue
            for j,a in enumerate(axs[i]):
                a.imshow(img[j].transpose(1,2,0));a.set_xticks([]);a.set_yticks([])
                if i==0:a.set_title(cols[j],fontsize=9)
                if j==0:a.set_ylabel(label,fontsize=8)
        fig.suptitle(f'{channel} | CBR {u/384:.6f} | Es/N0 {s} dB | '+('validation latest' if live else 'independent test'));fig.tight_layout();fig.savefig(out/f'Fig7_{channel}_u{u:03d}_snr{s:+d}.png',dpi=140);plt.close(fig)


def digital_image_report(root,out):
    frames=[]
    for m in NAMES:
        p=root/'digital_image'/m/'metrics.csv'
        if p.exists() and (p.parent/'COMPLETE.json').exists():frames.append(pd.read_csv(p))
    if not frames:return
    d=pd.concat(frames,ignore_index=True);csv_write(out/'digital_image_metrics.csv',d)
    d=d[d['actual_digital_cbr'].notna()].copy();d['cbr']=d.actual_digital_cbr;d['label']=d.source_model+' / '+d['mode'];plot(d,out,'digital_image_actual_cbr')
