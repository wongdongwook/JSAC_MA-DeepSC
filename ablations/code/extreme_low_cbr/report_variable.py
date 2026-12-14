"""Generate paper-style plots without retraining. Test results only from completed checkpoints."""
from pathlib import Path
import argparse, zipfile, json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import variable as v
import fullrate as f


def savefig(fig,p):
 p=Path(p);fig.savefig(p.with_suffix('.png'),dpi=180,bbox_inches='tight');fig.savefig(p.with_suffix('.pdf'),bbox_inches='tight');plt.close(fig)


def label(method):
 return {'03_no_task':'No task','06_frozen_curriculum':'Frozen task curriculum','04_weak_domain_no_task':'Weak domain / no task','05_frozen_constant':'Frozen constant','01_original_joint':'Original joint','02_very_weak_joint':'Weak joint','07_joint_curriculum':'Joint curriculum','Separate_MDAN_JSCC':'MDAN + adaptive codec','JSCC_no_DA':'Adaptive codec (no DA)'}.get(method,method)


def read(root,c):
 frames=[];missing=[]
 for job in v.jobs(c).values():
  base=root/'evaluation'/job['name'];methods=[job['arm']] if job['kind']=='mascn' else v.BASELINE_NAMES
  for name in methods:
   for u in c['rate_units']:
    for snr in c['snrs']:
     for rep in range(c['repeats']):
      p=base/name/f'u{u:03d}'/f'snr{snr}_rep{rep}.csv'
      if not p.exists():missing.append(str(p.relative_to(root)));continue
      q=pd.read_csv(p);assert len(q)==10 and not q.duplicated(['target','protocol']).any() and set(q.target)==set(v.TARGETS) and set(q.protocol)=={'balanced','all'} and (q.n>0).all(),p
      assert (q.units==u).all() and (q.snr_db==snr).all() and (q.repeat==rep).all() and (q.job==job['name']).all() and (q.method==name).all() and (q.seed==job['seed']).all(),p
      frames.append(q)
  if not (base/'COMPLETE.json').exists():missing.append(str((base/'COMPLETE.json').relative_to(root)))
 if not frames:return None,None,None,missing
 raw=pd.concat(frames,ignore_index=True);keys=['job','method','seed','units','actual_cbr','snr_db','protocol','target'];agg={k:(k,'mean') for k in v.METRICS};agg.update({k+'_noise_sd':(k,'std') for k in v.METRICS});agg.update(repeats=('repeat','nunique'),n=('n','first'),changed_n=('changed_n','first'))
 seeds=raw.groupby(keys,as_index=False).agg(**agg)
 # A job is one independent training run; repeated noise draws are averaged FIRST.
 keys=['method','units','actual_cbr','snr_db','protocol','target'];agg={k:(k,'mean') for k in v.METRICS};agg.update({k+'_seed_sd':(k,'std') for k in v.METRICS});agg.update({k+'_mean_noise_sd':(k+'_noise_sd','mean') for k in v.METRICS});agg.update(seed_count=('job','nunique'),min_repeats=('repeats','min'),n=('n','first'))
 summary=seeds.groupby(keys,as_index=False).agg(**agg);return raw,seeds,summary,missing


def styles(c):
 methods=[c['arm_a'],c['arm_b']]+(list(v.BASELINE_NAMES) if c['gpu7']=='separate' else ['01_original_joint']);return {name:color for name,color in zip(dict.fromkeys(methods),('tab:blue','tab:green','tab:orange','tab:gray'))}


def accuracy(q,c,out,metric,scale,partial,context=None):
 fig,axs=plt.subplots(4,len(c['snrs']),figsize=(13,10.4),sharex=True,squeeze=False);colors=styles(c)
 for i,t in enumerate(v.TARGETS[:4]):
  for j,snr in enumerate(c['snrs']):
   ax=axs[i,j]
   for name,color in colors.items():
    a=q[(q.method==name)&(q.target==t)&(q.snr_db==snr)].sort_values('actual_cbr');x=a.actual_cbr.to_numpy(float);y=a[metric].to_numpy(float);sd=a[metric+'_seed_sd'].to_numpy(float)
    if not len(a):continue
    ax.plot(x,y,'o-' if name in (c['arm_a'],c['arm_b']) else 's--',ms=3,label=label(name),color=color);ax.fill_between(x,y-sd,y+sd,alpha=.12,color=color) if np.isfinite(sd).any() else None
   ax.set_xscale(scale);ax.set_title(f'{t.replace("_"," ")} | {snr} dB');ax.set_ylim(0,101);ax.grid(alpha=.2)
   if i==3:ax.set_xlabel('Actual complex CBR')
   if j==0:ax.set_ylabel({'accuracy_pct':'Target accuracy (%)','changed_only_pct':'Changed-only accuracy (%)','preserve_pct':'Other attribute accuracy (%)'}[metric])
 h,l=axs[0,0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',bbox_to_anchor=(.5,.96),ncol=3,fontsize=9,frameon=False);fig.suptitle(context or ('Variable-rate CelebA | independent evaluator'+(' | provisional' if partial else '')),y=.995);fig.tight_layout(rect=(0,0,1,.91));savefig(fig,out/f'Fig6_{metric}_{scale}')


def rd(q,c,out,metric,partial,context=None):
 fig,axs=plt.subplots(1,len(c['snrs']),figsize=(13,4),squeeze=False);colors=styles(c)
 for j,snr in enumerate(c['snrs']):
  ax=axs[0,j]
  for name,color in colors.items():
   a=q[(q.method==name)&(q.snr_db==snr)&(q.target=='Identity')].sort_values('actual_cbr');x=a.actual_cbr.to_numpy(float);y=a[metric].to_numpy(float);sd=a[metric+'_seed_sd'].to_numpy(float)
   if not np.isfinite(y).any():continue
   ax.plot(x,y,'o-',label=label(name),color=color,ms=3);ax.fill_between(x,y-sd,y+sd,color=color,alpha=.12) if np.isfinite(sd).any() else None
  ax.set_xscale('log');ax.set_title(f'{snr} dB');ax.set_xlabel('Actual complex CBR');ax.grid(alpha=.2)
 axs[0,0].set_ylabel({'psnr_db':'PSNR (dB)','ssim':'SSIM','lpips':'LPIPS (AlexNet)'}[metric]);h,l=axs[0,0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',bbox_to_anchor=(.5,.96),ncol=3,fontsize=9,frameon=False);fig.suptitle(context or ('Paired identity reconstruction'+(' | provisional' if partial else '')),y=.995);fig.tight_layout(rect=(0,0,1,.77));savefig(fig,out/f'CR_{metric}')


def qualitative(root,c,out):
 jobs=v.jobs(c);u_list=v.anchors(c)
 # Predeclare seeds 1 on each arm, not whichever looks best. Also save all-seed grids.
 selected=[jobs[g] for g in (1,4,7)]
 for u in u_list:
  for snr in c['snrs']:
   for tag,js in [('paired_seed1',selected),('all_seeds',list(jobs.values()))]:
    data=[]
    for job in js:
     methods=[job['arm']] if job['kind']=='mascn' else v.BASELINE_NAMES
     for method in methods:
      p=root/'evaluation'/job['name']/method/f'u{u:03d}'/f'preview_snr{snr}.pt'
      if p.exists():data.append((label(method)+(f' | seed {job["name"].rsplit("seed",1)[-1]}' if job['kind']=='mascn' else ''),f.load(p)))
    if not data:continue
    ref=data[0][1];assert all(torch.equal(x['ids'],ref['ids']) and torch.equal(x['input'],ref['input']) for _,x in data)
    for k in range(len(ref['ids'])):
     fig,axs=plt.subplots(len(data),6,figsize=(12,1.8*len(data)),squeeze=False)
     for i,(name,q) in enumerate(data):
      for j,im in enumerate([q['input'][k],*q['outputs'][k]]):
       ax=axs[i,j];ax.imshow(((im.float().permute(1,2,0).numpy()+1)/2).clip(0,1));ax.set_xticks([]);ax.set_yticks([])
       if j==0:ax.set_ylabel(name,fontsize=8)
       if i==0:ax.set_title(('Input','Black hair','Blond hair','Gender','Age','Identity')[j],fontsize=9)
     fig.suptitle(f'Actual CBR={u/384:.6f} ({u*128} complex uses) | SNR={snr} dB | ID {int(ref["ids"][k])}');fig.tight_layout();savefig(fig,out/f'Fig7_{tag}_u{u:03d}_snr{snr}_sample{k:02d}')


def live(root,c,out):
 frames=[]
 for job in v.jobs(c).values():
  for kind in ('mascn',) if job['kind']=='mascn' else ('mdan','codec'):
   p=v.task_dir(root,job,kind)/'validation.csv'
   if p.exists():frames.append(pd.read_csv(p).assign(job=job['name'],kind=kind,arm=job['arm']))
 if not frames:return
 q=pd.concat(frames,ignore_index=True);f.csvwrite(q,out/'live_validation.csv');q=q[(q.kind=='mascn')&(q.snr_db==3)];colors=styles(c)
 for u in sorted(q.units.unique()):
  fig,axs=plt.subplots(1,3,figsize=(12.8,4));a=q[q.units==u]
  for job,z in a.groupby('job'):
   arm=z.arm.iloc[0];col=colors.get(arm,'gray');z=z.sort_values('step');m=z[z.target!='Identity'].groupby('step')[['changed_only_pct','preserve_pct']].mean();d=z[z.target=='Identity']
   axs[0].plot(m.index,m.changed_only_pct,label=job,color=col,alpha=.78);axs[1].plot(m.index,m.preserve_pct,color=col,alpha=.78);axs[2].plot(d.step,d.psnr_db,color=col,alpha=.78)
  for ax,title in zip(axs,('Changed-only accuracy (%)','Other attribute accuracy (%)','Identity PSNR (dB)')):ax.set(xlabel='D updates',title=title);ax.grid(alpha=.2)
  h,l=axs[0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',bbox_to_anchor=(.5,.94),ncol=3,fontsize=7,frameon=False);fig.suptitle(f'Validation | actual CBR={u/384:.6f}',y=.995);fig.tight_layout(rect=(0,0,1,.78));savefig(fig,out/f'learning_u{u:03d}')


def live_report(root,c):
 """Compare all adaptive arms at a COMMON completed validation step. No test inference."""
 root=Path(root);out=root/'live_figures';out.mkdir(exist_ok=True)
 with f.lock(out/'report.lock'):
  live(root,c,out)
  jobs=[j for j in v.jobs(c).values() if j['kind']=='mascn'];expected={j['name'] for j in jobs};frames=[]
  for job in jobs:
   p=v.task_dir(root,job,'mascn')/'validation.csv'
   if p.exists():
    q=pd.read_csv(p);q=q[q.sweep=='full'];frames.append(q.assign(job=job['name'],seed=job['seed'],method=job['arm']))
  if not frames or not any(len(q) for q in frames):
   print('No full validation sweep yet. Per-model preview and anchor learning curves are available during training.',flush=True);return out
  q=pd.concat(frames,ignore_index=True)
  # Require each contributing run to contain exactly all rate/SNR/target conditions.
  count=len(c['rate_units'])*len(c['snrs'])*len(v.TARGETS)
  g=q.groupby(['job','step']).size();good=set(g[g==count].index)
  q=q[[ (j,s) in good for j,s in zip(q.job,q.step) ]]
  if q.empty:return out
  by_step={int(s):set(z.job) for s,z in q.groupby('step')};common=[s for s,j in by_step.items() if j==expected]
  # If full synchronization is not available, report the newest common step
  # among the maximum available number of runs, with explicit missing run names.
  step=max(common) if common else max(by_step,key=lambda s:(len(by_step[s]),s));z=q[q.step==step].copy()
  keys=['method','units','actual_cbr','snr_db','target','protocol'];agg={k:(k,'mean') for k in v.METRICS};agg.update({k+'_seed_sd':(k,'std') for k in v.METRICS});agg.update(seed_count=('job','nunique'),n=('n','first'))
  summary=z.groupby(keys,as_index=False).agg(**agg);f.csvwrite(z,out/'common_step_by_seed.csv');f.csvwrite(summary,out/'common_step_summary.csv')
  title=f'Validation only | D {step:,}, G {step//5:,} | {len(by_step[step])}/{len(expected)} adaptive runs'
  for metric in ('accuracy_pct','changed_only_pct','preserve_pct'):accuracy(summary,c,out,metric,'log',True,title)
  for metric in ('psnr_db','ssim','lpips'):
   if summary[metric].notna().any():rd(summary,c,out,metric,True,title+' | identity')
  chosen=[j for j in (v.jobs(c)[1],v.jobs(c)[4],v.jobs(c)[7]) if j['kind']=='mascn' and j['name'] in by_step[step]]
  for u in v.anchors(c):
   files=[(j['name'],v.task_dir(root,j,'mascn')/'previews'/f'step{step:07d}_u{u:03d}_snr3.png') for j in chosen]
   files=[(n,p) for n,p in files if p.exists()]
   if not files:continue
   fig,axs=plt.subplots(len(files),1,figsize=(12,4*len(files)),squeeze=False)
   for ax,(n,p) in zip(axs[:,0],files):ax.imshow(plt.imread(p));ax.axis('off')
   fig.suptitle(f'Fixed validation faces | D {step:,}, G {step//5:,} | CBR {u/384:.6f} | SNR 3 dB');fig.tight_layout(rect=(0,0,1,.94));v.lpplot.atomic_png(fig,out/f'Fig7_live_u{u:03d}_snr3.png')
  f.jwrite(dict(step=step,g_updates=step//5,complete_runs=sorted(by_step[step]),missing_runs=sorted(expected-by_step[step]),validation_only=True,notes='Common training step; fixed validation IDs; one AWGN draw; mean/SD across available seeds, not final test scores'),out/'common_step_manifest.json')
  print('LIVE REPORT',out,'step',step,'missing',sorted(expected-by_step[step]),flush=True);return out


def report(root,c,partial=False):
 root=Path(root);raw,seeds,summary,missing=read(root,c)
 if missing and not partial:raise RuntimeError(f'Incomplete evaluation: {len(missing)} missing files. Use --partial for provisional output. First: {missing[:5]}')
 out=root/('paper_figures_partial' if partial or missing or c['profile']!='full' else 'paper_figures');out.mkdir(exist_ok=True)
 # Each report is a fresh rendering. Do not leave stale figure files if a partial report changes.
 for p in out.iterdir():
  if p.is_file() and p.suffix in ('.png','.pdf','.csv','.json'):p.unlink()
 live(root,c,out)
 if raw is not None:
  f.csvwrite(raw,out/'metrics_repeats.csv');f.csvwrite(seeds,out/'metrics_by_seed.csv');f.csvwrite(summary,out/'metrics_summary.csv');q=summary[summary.protocol=='balanced']
  for metric in ('accuracy_pct','changed_only_pct','preserve_pct'):
   for scale in ('linear','log'):accuracy(q,c,out,metric,scale,bool(partial or missing))
  for metric in ('psnr_db','ssim','lpips'):
   if q[metric].notna().any():rd(q,c,out,metric,bool(partial or missing))
  qualitative(root,c,out)
 f.csvwrite([dict(units=k,complex_uses=k*128,actual_cbr=k/384,repo_nominal_equivalent=k/192,train_probability=float(p)) for k,p in zip(c['rate_units'],v.probabilities(c))],out/'rate_table.csv')
 f.jwrite(dict(complete=not missing and c['profile']=='full',missing=missing,profile=c['profile'],strategies=[c['arm_a'],c['arm_b']],noise_convention=c['noise_convention'],rate_definition='complex uses / (3*128*128), one 16x16 plane =128 complex uses, no side-information overhead',statistics='noise repeats averaged per independent training seed; plotted bands +/- one sample SD across seeds, baseline single seed no SD; no significance claim',comparison='New separation baseline, not original paper fixed-domain pretrained DeepJSCC-V. Native no-DA reconstruction is scored against requested attributes as control. Fixed-rate paper numerical comparisons need matched physical rate and channel.'),out/'report_manifest.json')
 archive=root/(out.name+'.zip')
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for p in out.iterdir():
   if p.is_file():z.write(p,p.relative_to(root))
 print('Saved',archive,'missing:',len(missing),flush=True);return out

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--partial',action='store_true');a=p.parse_args();root=Path(a.run);report(root,v.config(root),a.partial)
