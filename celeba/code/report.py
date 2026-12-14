"""Render measured full-rate results; refuse incomplete runs unless --partial."""
from pathlib import Path
import argparse, json, zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import fullrate as f
from matplotlib.lines import Line2D

COLORS=plt.get_cmap('tab10').colors
ALL=list(f.ARMS)+list(f.BASES)
NAMES=dict(zip(f.ARMS,f.SHORT)); NAMES.update({x:x for x in f.BASES})

def savefig(fig,p):
 fig.savefig(p.with_suffix('.png'),dpi=180,bbox_inches='tight');fig.savefig(p.with_suffix('.pdf'),bbox_inches='tight');plt.close(fig)

def read_results(root,c,partial,include_bases):
 rows=[];missing=[];bad=[];methods=ALL if include_bases else list(f.ARMS)
 for name in methods:
  for cr in c['crs']:
   p=root/'evaluation'/name/f'cr_{cr:.3f}';path=p/'metrics.csv'
   if not (path.is_file() and (p/'COMPLETE.json').is_file()):missing.append(f'{name}/cr_{cr:.3f}');continue
   q=pd.read_csv(path);targets=list(f.TARGETS)+(['Identity'] if name in f.ARMS else [])
   expect={(float(s),int(rep),t,proto) for s in c['snrs'] for rep in range(c['repeats']) for t in targets for proto in ['balanced','all_test']}
   actual=set(zip(q.snr_db.astype(float),q.repeat.astype(int),q.target,q.protocol))
   if actual!=expect or len(q)!=len(expect) or not (q.n>0).all() or set(q.method)!={name} or not np.allclose(q.cr,cr):bad.append(str(p));continue
   rows.append(q)
 if bad:raise ValueError('Invalid metrics: '+str(bad))
 if missing and not partial:raise RuntimeError(f'{len(missing)} missing method/rate evaluations. First: {missing[:10]}. Use --partial only for provisional figures.')
 if not rows:raise RuntimeError('No completed evaluations yet.')
 raw=pd.concat(rows,ignore_index=True);keys=['method','cr','actual_cbr','snr_db','protocol','target'];metrics=['accuracy_pct','changed_only_pct','preserve_pct','psnr_db','ssim','lpips'];agg={k:(k,'mean') for k in metrics};agg.update({k+'_noise_sd':(k,'std') for k in metrics});agg.update(n=('n','first'),changed_n=('changed_n','first'),repeats=('repeat','nunique'))
 summary=raw.groupby(keys,as_index=False).agg(**agg);return raw,summary,missing

def accuracy_plot(q,c,methods,p,metric='accuracy_pct',xkey='cr',title=''):
 fig,axs=plt.subplots(4,3,figsize=(14,11),sharex=True,squeeze=False)
 for i,t in enumerate(('Blond_Hair','Black_Hair','Gender','Age')):
  for j,snr in enumerate(c['snrs']):
   ax=axs[i,j]
   for name in methods:
    d=q[(q.method==name)&(q.target==t)&(q.snr_db==snr)].sort_values(xkey)
    if len(d):
     color=COLORS[ALL.index(name)%len(COLORS)];ax.plot(d[xkey],d[metric],'o-' if name in f.ARMS else 's--',label=NAMES[name],ms=3,color=color);sd=d[metric+'_noise_sd'].to_numpy(float);y=d[metric].to_numpy(float);x=d[xkey].to_numpy(float)
     if np.isfinite(sd).any():ax.fill_between(x,y-sd,y+sd,color=color,alpha=.08)
   ax.set_title(f'{t.replace("_"," ")} | {snr} dB');ax.set_ylim(0,101);ax.grid(alpha=.2)
   if xkey=='cr':ax.set_xticks(c['crs'])
   if i==3:ax.set_xlabel('Repository nominal r' if xkey=='cr' else 'Complex uses / RGB scalar')
   if j==0:ax.set_ylabel('Accuracy (%)' if metric=='accuracy_pct' else 'Changed-only accuracy (%)')
 h,l=axs[0,0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',bbox_to_anchor=(.5,.958),ncol=min(4,len(h)) or 1,frameon=False,fontsize=9);fig.suptitle(title,y=.995,fontsize=13);fig.tight_layout(rect=(0,0,1,.89));savefig(fig,p)

def rd_plot(q,c,out):
 for metric,ylabel in [('psnr_db','PSNR (dB)'),('ssim','SSIM'),('lpips','LPIPS (AlexNet)')]:
  d=q[q.target=='Identity'];
  if d[metric].isna().all():continue
  fig,axs=plt.subplots(1,3,figsize=(13.5,4),sharey=True,squeeze=False)
  for j,snr in enumerate(c['snrs']):
   ax=axs[0,j]
   for k,name in enumerate(f.ARMS):
    a=d[(d.method==name)&(d.snr_db==snr)].sort_values('cr');ax.plot(a.cr,a[metric],'o-',ms=3,label=NAMES[name],color=COLORS[k])
   ax.set_title(f'{snr} dB');ax.set_xlabel('Repository nominal r');ax.set_xticks(c['crs']);ax.grid(alpha=.25)
  axs[0,0].set_ylabel(ylabel);h,l=axs[0,0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',ncol=4,frameon=False,fontsize=8);fig.tight_layout(rect=(0,0,1,.84));savefig(fig,out/f'CR_{metric}')

def preview(root,out,c,partial):
 for cr in (.2,.7):
  for snr in c['snrs']:
   items=[]
   for name in list(f.ARMS)+['MDAN','CycleGAN (DA)','DeepJSCC-V (no DA)']:
    p=root/'evaluation'/name/f'cr_{cr:.3f}'/f'preview_snr{snr}.pt'
    if p.exists():items.append((name,f.load(p)))
   if not items:continue
   ref=items[0][1];n=len(ref['ids']);assert all(np.array_equal(a['ids'],ref['ids']) and np.array_equal(a['input'],ref['input']) for _,a in items)
   def render(items,tag):
    for k in range(n):
     fig,axs=plt.subplots(len(items),6,figsize=(12,1.9*len(items)),squeeze=False)
     for i,(name,a) in enumerate(items):
      ims=[a['input'][k],*a['outputs'][k]]
      for j in range(6):
       ax=axs[i,j];ax.set_xticks([]);ax.set_yticks([])
       if j<len(ims):ax.imshow(((ims[j].permute(1,2,0).numpy()+1)/2).clip(0,1))
       else:ax.axis('off')
       if i==0:ax.set_title(['Input','Black hair','Blond hair','Gender','Age','Identity'][j],fontsize=10)
       if j==0:ax.set_ylabel(NAMES[name],fontsize=9)
     fig.suptitle(f'CR={cr:g}, SNR={snr} dB | test ID {int(ref["ids"][k])}'+(' | provisional' if partial else ''));fig.tight_layout();savefig(fig,out/f'Fig7_{tag}_cr{cr:g}_snr{snr}_sample{k:02d}')
   render(items,'all')
   if snr==3:
    for name in f.ARMS:
     sub=[x for x in items if x[0] in (name,'MDAN','CycleGAN (DA)')]
     if any(x[0]==name for x in sub):render(sub,name[:2])

def live(root,c,out):
 frames=[]
 for arm in f.ARMS:
  for cr in c['crs']:
   p=f.arm_dir(root,arm,cr)/'validation.csv'
   if p.exists():frames.append(pd.read_csv(p))
 if not frames:return
 q=pd.concat(frames,ignore_index=True);f.csvwrite(q,out/'live_validation_all.csv')
 for cr in c['crs']:
  a=q[(q.cr==cr)&(q.norm==c['primary_norm'])&(q.snr=='3dB')];fig,axs=plt.subplots(1,3,figsize=(13,4))
  for j,name in enumerate(f.ARMS):
   z=a[a.arm==name];d=z[z.target.isin(f.TARGETS)].groupby('step')[['changed_only_pct','preserve_pct']].mean();rd=z[z.target=='Identity'].sort_values('step')
   axs[0].plot(d.index,d.changed_only_pct,label=NAMES[name],color=COLORS[j]);axs[1].plot(d.index,d.preserve_pct,color=COLORS[j]);axs[2].plot(rd.step,rd.psnr_db,color=COLORS[j])
  for ax,t in zip(axs,['Changed-only accuracy (%)','Non-target preservation (%)','Identity PSNR (dB)']):ax.set(xlabel='D updates',title=t);ax.grid(alpha=.2)
  h,l=axs[0].get_legend_handles_labels();fig.legend(h,l,ncol=4,loc='upper center',frameon=False,fontsize=8);fig.tight_layout(rect=(0,0,1,.85));savefig(fig,out/f'learning_cr{cr:g}')

def report(root,partial=False,include_bases=True):
 root=Path(root).resolve();c=f.config(root);raw,s,missing=read_results(root,c,partial,include_bases);out=root/('paper_figures_partial' if missing or not include_bases else 'paper_figures');out.mkdir(exist_ok=True);f.csvwrite(raw,out/'metrics_repeats.csv');f.csvwrite(s,out/'metrics_summary.csv');q=s[s.protocol=='balanced'];tag=' (provisional)' if missing or not include_bases else '';accuracy_plot(q,c,list(f.ARMS),out/'Fig6_all_7_strategies',title='MASCN | full-rate task-loss comparison'+tag);accuracy_plot(q,c,list(f.ARMS),out/'Fig6_changed_only',metric='changed_only_pct',title='MASCN | actual changed targets'+tag);accuracy_plot(q,c,list(f.ARMS),out/'Fig6_actual_CBR',xkey='actual_cbr',title='MASCN | physical dimension accounting'+tag)
 if include_bases:
  for name in f.ARMS:accuracy_plot(q,c,[name,*f.BASES],out/f'Fig6_{name[:2]}_vs_baselines',title=NAMES[name]+' vs shared reference methods'+tag)
 rd_plot(q,c,out);preview(root,out,c,bool(tag));live(root,c,out)
 f.jwrite({'complete':not missing and include_bases and c['profile']=='full','missing':missing,'methods':list(f.ARMS)+(list(f.BASES) if include_bases else []),'crs':c['crs'],'snrs':c['snrs'],'repeat_note':'noise realizations, not independent training seeds','selected_checkpoint':'final equal-budget checkpoint; best validation checkpoint saved separately','protocol':'balanced seven disjoint source groups; all_test secondary; native retrained reference has different inputs for hair','profile':c['profile']},out/'report_manifest.json')
 archive=root/(out.name+'.zip')
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for p in sorted(out.iterdir()):
   if p.is_file():z.write(p,p.relative_to(root))
 print('Report:',archive,flush=True);return out

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--partial',action='store_true');p.add_argument('--arms-only',action='store_true');a=p.parse_args();report(a.run,a.partial,not a.arms_only)
