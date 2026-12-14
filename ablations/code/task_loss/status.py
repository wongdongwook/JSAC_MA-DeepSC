#!/usr/bin/env python3
"""CPU-only progress and fair same-step comparison. No checkpoint edits."""
import argparse,json,os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def report(root):
    root=Path(root);rows=[];frames=[];raw=[]
    for i in range(1,8):
        dirs=list(root.glob(f'{i:02d}_*'))
        if len(dirs)!=1:print(f'GPU {i}: not started');continue
        p=dirs[0];f=p/'status.json'
        if not f.is_file():print(f'GPU {i}: starting / no checkpoint yet');continue
        s=json.loads(f.read_text());q=s.get('latest_validation') or {};rows.append({'gpu':i,'arm':p.name,'step':s['step'],'target':s['target_steps'],'state':s['status'],'prg_now':s['lambda_prg'],'val_step':q.get('step'),**{k:q.get(k) for k in ('changed_only_pct','target_accuracy_pct','preserve_pct','identity_psnr_db','identity_ssim','identity_lpips')}})
        for fname,dest in [('summary.csv',frames),('validation.csv',raw)]:
            if (p/fname).is_file():
                try:dest.append(pd.read_csv(p/fname))
                except pd.errors.EmptyDataError:pass
    if rows:print(pd.DataFrame(rows).round(4).to_string(index=False))
    if not frames:return
    df=pd.concat(frames,ignore_index=True);out=root/'comparison';out.mkdir(exist_ok=True);df.to_csv(out/'all_steps.csv',index=False)
    arms=df.arm.unique();sets=[set(df[df.arm==a].step) for a in arms];common=set.intersection(*sets)
    if common:
        k=max(common);at=df[df.step==k].sort_values('arm');at.to_csv(out/'same_step.csv',index=False);print(f'\nLatest common monitored step among {len(arms)}/7 arms: {k}. Do not compare unequal budgets as final results.');print(at.round(4).to_string(index=False))
    metrics=[('changed_only_pct','Changed-only accuracy (%)'),('preserve_pct','Non-target attribute preservation (%)'),('identity_psnr_db','Identity PSNR (dB)'),('identity_ssim','Identity SSIM'),('identity_lpips','Identity LPIPS (lower better)'),('lambda_prg','Task weight (at validation boundary)')]
    fig,axs=plt.subplots(2,3,figsize=(16,8))
    for ax,(key,label) in zip(axs.flat,metrics):
        for arm,q in df.groupby('arm'):
            q=q.sort_values('step');ax.plot(q.step,q[key],'o-',ms=3,label=arm)
        ax.set(xlabel='Discriminator updates',title=label);ax.grid(alpha=.2)
        if key.endswith('_pct'):ax.set_ylim(0,101)
    h,l=axs[0,0].get_legend_handles_labels();fig.legend(h,l,loc='lower center',ncol=3,fontsize=8,frameon=False);fig.tight_layout(rect=(0,.1,1,1));fig.savefig(out/'comparison.png',dpi=160);plt.close(fig)
    if raw:
        detail=pd.concat(raw,ignore_index=True);detail.to_csv(out/'per_attribute_and_norm.csv',index=False)
        if common:
            q=detail[(detail.step==k)&(detail.snr=='3dB')];q.to_csv(out/'same_step_per_attribute_and_norm.csv',index=False)
    print('Plots and CSV:',out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);report(p.parse_args().out)
