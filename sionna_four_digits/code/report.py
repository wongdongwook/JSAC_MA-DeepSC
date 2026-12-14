"""Create source-data tables, curves, qualitative panels, usage diagnostics and portable weight exports.
No test-based model selection; full/dense and nominal/actual rate protocols remain separate.
"""
from settings import *
import pandas as pd,numpy as np,zipfile,math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def savefig(fig,p):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);fig.savefig(p,dpi=140,bbox_inches='tight');plt.close(fig)

def aggregate(df,cross=False):
 q=df.copy()
 if cross:q=q[(q.source_index!=q.target_index)|(q.target=='Identity')|(q.protocol=='native_target_reference')]
 else:q=q[q.paper_primary]
 cols=[k for k in ('experiment','checkpoint','trained_steps','common_base_steps','grid','method','cr','actual_cbr','symbols','snr_db','target','protocol','snr_convention') if k in q];metrics=[k for k in ('accuracy_pct','psnr_db','ssim','lpips','mse','tx_energy','zero_prefix_fraction','payload_ber','d_domain_accuracy_pct','d_label_accuracy_pct') if k in q];ag={k:(k,'mean') for k in metrics};ag.update(n_images=('n_images','sum'),n_draws=('n_draws','sum'),noise_repeats=('noise_repeats','min'))
 return q.groupby(cols,dropna=False,as_index=False).agg(**ag)

def line_grid(data,metric,x,col,panels,dest,title):
 n=len(panels);nc=min(n,3);nr=(n+nc-1)//nc;fig,axs=plt.subplots(nr,nc,figsize=(5.4*nc,3.6*nr),squeeze=False);handles={}
 for ax,v in zip(axs.flat,panels):
  dd=data[data[col]==v]
  for name,z in dd.groupby('method'):
   g=z.groupby(x)[metric].mean().dropna().sort_index()
   if g.empty:continue
   line,=ax.plot(g.index,g.values,'o-',ms=2.5,lw=1.4,label=name);handles[name]=line
  ax.set(title=f'{col}={v:g}' if isinstance(v,(int,float,np.integer,np.floating)) else f'{col}={v}',xlabel=x.replace('_',' '),ylabel=metric.replace('_',' '));ax.grid(alpha=.25)
  if x=='actual_cbr':ax.set_xscale('log')
  if metric.endswith('accuracy_pct'):ax.set_ylim(0,100)
 for a in list(axs.flat)[n:]:a.axis('off')
 if handles:fig.legend(handles.values(),handles.keys(),loc='lower center',ncol=min(4,len(handles)),fontsize=8);fig.tight_layout(rect=(0,.09,1,.94))
 fig.suptitle(title);savefig(fig,dest)

def make_curves(df,root):
 for exp in df.experiment.unique():
  v=df[df.experiment==exp];configs=[('final','legacy')] if exp!='sionna_finite_alphabet' else [(a,b) for a in ('latest','selected') for b in ('full','dense')]
  for ck,grid in configs:
   x=v[(v.grid==grid)&(v.checkpoint.isin([ck,'base_frozen']))];p=root/exp/f'{ck}_{grid}';p.mkdir(parents=True,exist_ok=True)
   if x.empty:continue
   atomic_csv(p/'plotted_metrics.csv',x)
   if exp=='paper_reproduction':x=x[x.snr_db.isin((3,10,18))]
   identity=x[x.target=='Identity'];task=x[x.target!='Identity'];xrate='cr' if exp=='paper_reproduction' else 'actual_cbr';snrs=[s for s in (-6,3,10,18) if s in x.snr_db.unique()];snrs=snrs or sorted(x.snr_db.unique())[:3]
   for metric in ('psnr_db','ssim','lpips','accuracy_pct','payload_ber','tx_energy','zero_prefix_fraction'):
    d=task if metric=='accuracy_pct' else identity
    if d.empty or d[metric].notna().sum()==0:continue
    rates=sorted(d.actual_cbr.unique());anchors=sorted(set(min(rates,key=lambda z:abs(z-k/3072)) for k in (8,128,1056)))
    line_grid(d,metric,'snr_db','cr' if exp=='paper_reproduction' else 'actual_cbr',[.2,.7] if exp=='paper_reproduction' else anchors,p/f'snr_{metric}.png',f'{exp} / {ck} / {grid}')
    line_grid(d,metric,xrate,'snr_db',snrs,p/f'{xrate}_{metric}.png',f'{exp} / {ck} / {grid}')
    if exp=='paper_reproduction':line_grid(d,metric,'actual_cbr','snr_db',snrs,p/f'actual_cbr_{metric}.png','Actual channel uses; equal-rate reconstruction')
   for s in snrs:
    q=task[task.snr_db==s]
    if not q.empty:line_grid(q,'accuracy_pct',xrate,'target',list(DOMAINS),p/f'task_by_target_snr{s:g}.png','Native target references and cross-domain results (paper protocol)')
   if exp=='sionna_finite_alphabet' and grid=='full':
    cols=['psnr_db','ssim','lpips','tx_energy','payload_ber','zero_prefix_fraction'];a=identity.groupby('method')[cols].mean().join(task.groupby('method').accuracy_pct.mean());atomic_csv(p/'summary_full_conditions.csv',a.reset_index())

def usage_report(root,figdir):
 frames=[];summaries=[];aggregate_counts=[]
 for file in sorted((root/'evaluation').rglob('*_usage.csv.gz')):
  d=pd.read_csv(file);d['verified']=False;key=[k for k in ('experiment','checkpoint','trained_steps','grid','method','symbols','snr_db','source','target','M') if k in d];k2=[k for k in key if k not in ('source','target')]
  def calc(z):
   q=z['count'].to_numpy();n=int(q.sum());assert n==int(z.expected_total.iloc[0]),str(file);a=q[q>0]/n;h=float(-(a*np.log(a)).sum());return pd.Series({'n_symbols':n,'used_points':int((q>0).sum()),'entropy_bits':h/np.log(2),'q_eff':float(np.exp(h)),'q_eff_over_M':np.exp(h)/len(q),'verified':True})
  for kval,z in d.groupby(key,dropna=False):
   rec=dict(zip(key,kval));rec.update(calc(z).to_dict());summaries.append(rec)
  for kval,z in d.groupby(k2,dropna=False):
   q=z.groupby('index')['count'].sum().sort_index();n=int(q.sum());pr=q[q>0]/n;h=float(-(pr*np.log(pr)).sum());rec=dict(zip(k2,kval));aggregate_counts.append({**rec,'n_symbols':n,'used_points':int((q>0).sum()),'entropy_bits':h/np.log(2),'q_eff':np.exp(h),'q_eff_over_M':np.exp(h)/len(q),'verified':True});frames.extend({**rec,'index':int(i),'count':int(v)} for i,v in q.items())
 if not summaries:return
 p=figdir/'symbol_usage';p.mkdir(exist_ok=True);s=pd.DataFrame(summaries);a=pd.DataFrame(aggregate_counts);f=pd.DataFrame(frames);atomic_csv(p/'by_source_target.csv',s);atomic_csv(p/'aggregate_usage.csv',a);atomic_csv(p/'aggregate_counts.csv.gz',f)
 for ck in ('initial','latest','selected'):
  dd=a[(a.checkpoint==ck)&(a.grid=='diagnostic')];q=dd[dd.symbols.isin((8,128,1056))]
  if not q.empty:line_grid(q.assign(actual_cbr=q.symbols/3072),'q_eff_over_M','snr_db','symbols',[8,128,1056],p/f'qeff_{ck}.png','Effective codebook fraction; actual counted symbol indices')
 # Usage histograms for three anchor rates/SNR, task-resolved counts stay in per-cell CSVs.
 for name,z in f[(f.checkpoint=='latest')&(f.grid=='full')&(f.symbols==128)&(f.snr_db==3)].groupby('method'):
  fig,ax=plt.subplots(figsize=(8,3));ax.bar(z['index'],z['count']/z['count'].sum(),width=.9);ax.set(xlabel='constellation index',ylabel='empirical probability',title=f'{name}: k=128, Es/N0=3 dB');savefig(fig,p/f'{slug(name)}_histogram.png')

def training_report(root,figdir):
 hs=[];coords=[];p=figdir/'training';p.mkdir(exist_ok=True)
 sampling=root/'paper_mascn'/'checkpoints'/'variable_cr'/'rate_sampling.csv'
 if sampling.exists():
  q=pd.read_csv(sampling);fig,axs=plt.subplots(1,2,figsize=(10,3.6));axs[0].hist(q.requested_cr,bins=np.linspace(.1,1,19));axs[1].hist(q.snr_db,bins=np.linspace(0,27,28));axs[0].set(xlabel='Requested CR',ylabel='Training iterations');axs[1].set(xlabel='Physical Es/N0 (dB)',ylabel='Training iterations');fig.tight_layout();savefig(fig,p/'paper_cr_snr_sampling.png')
  atomic_json(p/'paper_sampling_summary.json',{'n_logged_iterations':len(q),'requested_cr_min':float(q.requested_cr.min()),'requested_cr_max':float(q.requested_cr.max()),'snr_min':float(q.snr_db.min()),'snr_max':float(q.snr_db.max()),'all_in_support':bool(q.requested_cr.between(.1,1).all() and q.snr_db.between(0,27).all()),'max_abs_rounding_error':float((q.actual_cbr-q.requested_cr).abs().max())})
 for arm in ['variable_base',*ARMS]:
  q=root/'extension'/arm;h=q/'history.csv'
  if h.exists():d=pd.read_csv(h);d['method']=arm;hs.append(d)
  for f in q.glob('constellation_*.csv'):
   d=pd.read_csv(f);a=d[['I','Q']].to_numpy();st=int(f.stem.split('_')[-1]);dist=np.linalg.norm(a[:,None]-a[None,:],axis=-1);np.fill_diagonal(dist,np.inf);coords.append({'method':arm,'step':st,'M':len(a),'min_distance':float(dist.min()),'median_nearest_neighbor':float(np.median(dist.min(1)))})
  if (q/'selection.json').exists() and list(q.glob('constellation_*.csv')):
   ss=read(q/'selection.json')['step'];st=max(int(f.stem.split('_')[-1]) for f in q.glob('constellation_*.csv'));fig,axs=plt.subplots(1,3,figsize=(10,3),squeeze=False)
   for ax,k,l in zip(axs.flat,(0,ss,st),('Initial','Selected','Latest')):
    f=q/f'constellation_{k:06d}.csv'
    if f.exists():d=pd.read_csv(f);ax.scatter(d.I,d.Q,s=8)
    ax.set(title=f'{l} {k}',xlabel='I',ylabel='Q',aspect='equal');ax.grid(alpha=.2)
   fig.suptitle(arm);fig.tight_layout();savefig(fig,p/f'{arm}_constellations.png')
 if coords:atomic_csv(p/'constellation_distances.csv',pd.DataFrame(coords))
 if hs:
  d=pd.concat(hs,ignore_index=True);atomic_csv(p/'history_all.csv',d);fig,axs=plt.subplots(1,2,figsize=(12,4))
  for name,q in d.groupby('method'):
   axs[0].plot(q.step,q.psnr_db,label=name);axs[1].plot(q.step,q.accuracy_pct,label=name)
  for ax,m in zip(axs,('PSNR (dB)','Digit accuracy (%)')):ax.set(xlabel='updates in this stage',ylabel=m);ax.grid(alpha=.3)
  axs[1].legend(fontsize=7);fig.tight_layout();savefig(fig,p/'learning_curves.png')

def panels(root,figdir):
 p=figdir/'qualitative';p.mkdir(exist_ok=True);records=[];sets={}
 for f in (root/'evaluation').rglob('*_panels.npz'):
  rel=f.relative_to(root/'evaluation');j=rel.parts[0];key=f.name.replace('_panels.npz','')
  if j.startswith('eval_paper_') or j=='eval_prefix_ood':group=(j,'final',key)
  else:group=('direct',rel.parts[1],key)
  sets.setdefault(group,[]).append(f)
 # Include exact frozen base reference in selected panels as well.
 for group,files in list(sets.items()):
  if group[0]=='direct' and group[1]=='selected':files.extend(f for f in sets.get(('direct','latest',group[2]),[]) if f.relative_to(root/'evaluation').parts[0]=='eval_analog_frozen')
 for group,files in sets.items():
  arrays={};inputs={};panel_ids={}
  for f in files:
   raw=f.with_name(f.name.replace('_panels.npz','_samples.npz'))
   with np.load(raw) as rr:
    for s in range(4):
     ix=rr[f'ids__{s}'];old=panel_ids.get(s);assert old is None or np.array_equal(old,ix),'Mismatched panel IDs';panel_ids[s]=ix
   with np.load(f) as d:
    for k in d.files:
     a=d[k]
     if k.startswith('input__'):
      s=int(k.split('__')[-1]);assert s not in inputs or np.array_equal(inputs[s],a),'Mismatched input images';inputs[s]=a
     else:arrays[k]=a
  methods=sorted(set(k.rsplit('__',2)[0] for k in arrays));gname,choice,key=group
  for s in range(4):
   if s not in inputs:continue
   for i in range(len(inputs[s])):
    regular=[v for v in methods if all(f'{v}__{s}__{t}' in arrays for t in range(4))]
    native=[v for v in methods if v not in regular and f'{v}__{s}__{s}' in arrays]
    if not regular:continue
    fig,axs=plt.subplots(len(regular),5,figsize=(10,1.65*len(regular)),squeeze=False)
    for j,name in enumerate(regular):
     vals=[inputs[s][i],*[arrays[f'{name}__{s}__{t}'][i] for t in range(4)]]
     for col,(ax,a) in enumerate(zip(axs[j],vals)):
      ax.imshow(a.transpose(1,2,0));ax.set_xticks([]);ax.set_yticks([])
      if j==0:ax.set_title(('Input',*DOMAINS)[col],fontsize=9)
      if col==0:ax.set_ylabel(name,fontsize=7)
    fig.suptitle(f'{gname} | {choice} | {key} | {DOMAINS[s]}:{panel_ids[s][i]}',fontsize=10);fig.tight_layout();dest=p/gname/choice/key/f'{DOMAINS[s]}_{i}.png';savefig(fig,dest);records.append({'file':str(dest.relative_to(figdir)),'sample_id':f'{DOMAINS[s]}:{panel_ids[s][i]}','methods':regular,'protocol':'same-input'})
    for name in native:
     fig,axs=plt.subplots(1,2,figsize=(4,2));axs[0].imshow(inputs[s][i].transpose(1,2,0));axs[1].imshow(arrays[f'{name}__{s}__{s}'][i].transpose(1,2,0))
     for ax,t in zip(axs,('Native input','Native reference')):ax.set_title(t);ax.axis('off')
     dest=p/gname/choice/key/'native_reference'/f'{DOMAINS[s]}_{i}.png';savefig(fig,dest);records.append({'file':str(dest.relative_to(figdir)),'sample_id':f'{DOMAINS[s]}:{panel_ids[s][i]}','methods':[name],'protocol':'native reference only'})
 atomic_json(p/'panel_manifest.json',records)

def export_weights(root):
 import torch
 dest=root/'weights_release';dest.mkdir(exist_ok=True);rows=[];sources=[]
 for p in sorted((root/'paper_mascn'/'checkpoints').glob('variable_cr/final_gen.pt')):sources.append((p,'g',p.parent.name+'/generator.pt'));sources.append((p.parent/'latest.pt','d',p.parent.name+'/discriminator.pt'))
 for p in sorted((root/'paper_baselines'/'checkpoints').glob('*/final.pt')):sources.append((p,'models','baselines/'+p.parent.name+'.pt'))
 for p in sorted((root/'paper_mascn'/'accuracy_eval'/'classifiers').glob('*/*/best.pt')):sources.append((p,'net','classifiers/'+p.parent.name+'.pt'))
 for arm in ['variable_base',*ARMS]:
  for ck in ('initial','selected','latest'):
   p=root/'extension'/arm/f'{ck}.pt'
   if p.exists():sources.append((p,'model',f'extension/{arm}/{ck}.pt'))
 for p,key,name in sources:
  if not p.exists():continue
  h=sha(p);to=dest/name;mf=to.with_suffix('.json');to.parent.mkdir(parents=True,exist_ok=True)
  if not to.exists() or not mf.exists() or read(mf).get('source_sha256')!=h:
   ck=torch.load(p,map_location='cpu',weights_only=True);tmp=to.with_suffix('.tmp.pt');torch.save({'state_dict':ck[key],'source_sha256':h,'signature':ck.get('signature'),'step':ck.get('step'),'epoch':ck.get('epoch'),'kind':key},tmp);os.replace(tmp,to);atomic_json(mf,{'source_sha256':h,'step':ck.get('step'),'epoch':ck.get('epoch')});del ck
  rows.append({'file':str(to.relative_to(root)),'source':str(p.relative_to(root)),'sha256':sha(to),'source_sha256':h,'bytes':to.stat().st_size,**read(mf)})
 if rows:atomic_csv(root/'checkpoint_manifest.csv',pd.DataFrame(rows))
 # Full optimizer checkpoints remain local; all original .pt files are preserved.


def pack(root,dest,files):
 tmp=dest.with_suffix('.tmp.zip');seen=set()
 with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
  for f in files:
   if not f.is_file():continue
   n=str(f.relative_to(root))
   if n in seen:continue
   z.write(f,n);seen.add(n)
 os.replace(tmp,dest);print('ZIP',dest.name,round(dest.stat().st_size/2**20,2),'MiB',flush=True)

def report(root):
 root=Path(root);c=read(root/'config.json');p=root/'paper_figures';p.mkdir(exist_ok=True);paths=[f for f in (root/'evaluation').rglob('*.csv') if f.parent.name=='cells'];frames=[pd.read_csv(f) for f in paths];df=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()
 if len(df):
  atomic_csv(p/'by_source_target.csv',df);q=aggregate(df);atomic_csv(p/'all_metrics.csv',q);atomic_csv(p/'cross_only_metrics.csv',aggregate(df,True));make_curves(q,p);usage_report(root,p);panels(root,p)
 training_report(root,p);export_weights(root)
 statuses={j:read(root/'status'/f'{j}.json') if (root/'status'/f'{j}.json').exists() else {'state':'pending'} for j in jobs(c)};full=all(x['state']=='complete' for x in statuses.values());atomic_json(p/'report_status.json',{'all_jobs_complete':full,'pilot':c['pilot'],'jobs':statuses,'evaluation_cells':len(paths),'warning':'Pilot never represents scientific results. Full test uses equal source weights; dense subset separate. Native references are not translations. Single seed. All v2 experiments use physical Es/N0. Paper CR is requested rate; actual CBR includes nearest-symbol rounding.'})
 # Small review archive. All per-image arrays, usage-count cells and optimizer checkpoints remain on server.
 base=[root/'config.json',root/'asset_inventory.json',root/'job_plan.json',root/'PREFLIGHT.json',root/'reuse_manifest.json',root/'checkpoint_manifest.csv',root/'data'/'manifest.json']
 for directory in ('paper_mascn','paper_baselines','extension','evaluation','status','paper_figures'):
  for f in (root/directory).rglob('*'):
   if f.is_file() and f.suffix in ('.csv','.json') and 'cells' not in f.parts and 'qualitative' not in f.parts:base.append(f)
 base.extend((p/'symbol_usage').glob('*.csv.gz'));pack(root,root/'review_metrics.zip',base)
 pack(root,root/'review_figures.zip',[f for f in p.rglob('*.png') if 'qualitative' not in f.parts])
 pack(root,root/'review_private_images.zip',[f for f in (p/'qualitative').rglob('*') if f.suffix in ('.png','.json')])
 print('REPORT DONE',flush=True)
