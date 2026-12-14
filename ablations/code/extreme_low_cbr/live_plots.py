"""Validation-only dashboards. Atomic PNG writes so readers never see partial images."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def atomic_png(fig,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.stem+'.tmp.png')
    fig.savefig(temp,dpi=140,bbox_inches='tight');os.replace(temp,path);plt.close(fig)


def plot_snapshot(rows,folder,step,title,archive=True):
    q=pd.DataFrame(rows);folder=Path(folder);snrs=sorted(q.snr_db.unique())
    if not len(q):return
    attrs=('Black_Hair','Blond_Hair','Gender','Age')
    fig,axs=plt.subplots(4,len(snrs),figsize=(max(5,4*len(snrs)),10),squeeze=False,sharex=True)
    for i,a in enumerate(attrs):
        for j,s in enumerate(snrs):
            ax=axs[i,j];z=q[(q.target==a)&(q.snr_db==s)].sort_values('actual_cbr')
            ax.plot(z.actual_cbr,z.accuracy_pct,'o-',label='Target accuracy',ms=4)
            ax.plot(z.actual_cbr,z.changed_only_pct,'s--',label='Changed-only',ms=3)
            ax.set(xscale='log',ylim=(0,101),title=f'{a.replace("_"," ")} | {s:g} dB');ax.grid(alpha=.25)
            if j==0:ax.set_ylabel('Accuracy (%)')
            if i==3:ax.set_xlabel('Actual complex CBR')
    h,l=axs[0,0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',bbox_to_anchor=(.5,.965),ncol=2,frameon=False);fig.suptitle(title+' | held-out validation',y=.995);fig.tight_layout(rect=(0,0,1,.91))
    p=folder/'rate_accuracy_latest.png';atomic_png(fig,p)
    if archive:
        import shutil;shutil.copyfile(p,folder/f'rate_accuracy_step{step:07d}.png')
    fig,axs=plt.subplots(1,3,figsize=(12,3.8),squeeze=False)
    for ax,metric,label in zip(axs[0],('psnr_db','ssim','lpips'),('PSNR (dB)','SSIM','LPIPS')):
        for s in snrs:
            z=q[(q.target=='Identity')&(q.snr_db==s)].sort_values('actual_cbr')
            if z[metric].notna().any():ax.plot(z.actual_cbr,z[metric],'o-',ms=4,label=f'{s:g} dB')
        ax.set(xscale='log',xlabel='Actual complex CBR',ylabel=label);ax.grid(alpha=.25)
        if ax.lines:ax.legend(fontsize=8)
        else:ax.text(.5,.5,'Not measured in this check',ha='center',va='center',transform=ax.transAxes,fontsize=9)
    fig.suptitle(title+' | identity reconstruction');fig.tight_layout();p=folder/'rate_quality_latest.png';atomic_png(fig,p)
    if archive:shutil.copyfile(p,folder/f'rate_quality_step{step:07d}.png')


def plot_learning(rows,folder,title,anchor_units):
    q=pd.DataFrame(rows);q=q[(q.snr_db==3)&q.units.isin(anchor_units)].copy()
    if q.empty:return
    fig,axs=plt.subplots(2,2,figsize=(11,7),sharex=True)
    for u,z in q.groupby('units'):
        a=z[z.target!='Identity'].groupby('g_updates')[['accuracy_pct','changed_only_pct','preserve_pct']].mean();b=z[z.target=='Identity'].sort_values('g_updates')
        label=f'CBR {u/384:.5f}'
        for ax,k in zip(axs.flat[:3],('accuracy_pct','changed_only_pct','preserve_pct')):ax.plot(a.index,a[k],'o-',label=label,ms=3)
        axs.flat[3].plot(b.g_updates,b.psnr_db,'o-',label=label,ms=3)
    for ax,t in zip(axs.flat,('Mean target accuracy (%)','Mean changed-only accuracy (%)','Mean non-target preservation (%)','Identity PSNR (dB)')):
        ax.set(xlabel='G updates (codec: optimizer updates)',title=t);ax.grid(alpha=.25)
    h,l=axs[0,0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',bbox_to_anchor=(.5,.955),ncol=4,fontsize=8,frameon=False);fig.suptitle(title+' | validation SNR 3 dB',y=.995);fig.tight_layout(rect=(0,0,1,.88));atomic_png(fig,Path(folder)/'learning_latest.png')
