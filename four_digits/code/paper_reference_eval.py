"""Frozen fixed-CR paper reconstruction: actual notebook models, independent evaluators.
Native-reference and same-input protocols are explicitly distinguished. No parent writes.
"""
from common import *
import argparse,contextlib,math,itertools,types
sys.path.insert(0,str(HERE/'legacy'))
import full_repro as r
import madeepsc as m
import accuracy_eval as ae
import numpy as np,pandas as pd,torch
from PIL import Image

class LocalConfig(r.Config):
 @property
 def root(self):return self._root if hasattr(self,'_root') else super().root

def config_from(root,data,digit_root,workers,cache,trusted=False):
 root=Path(root); recorded=read(root/'train_config.json');keys=set(r.Config.__dataclass_fields__)
 kw={k:v for k,v in recorded.items() if k in keys};kw.update(data_dir=str(data),digit_run_root=str(digit_root or ''),workers=workers,face_cache=str(cache),trusted_pt=trusted)
 c=LocalConfig(**kw);c._root=root
 if c.identity()!=recorded:raise RuntimeError(f'Config not identical to notebook identity: {root}')
 if c.profile!='full':raise RuntimeError('Pilot checkpoints cannot be used in full release evaluation')
 c.eval_crs=CRS;c.snrs=SNRS;c.repeats=3;c.eval_methods=r.METHODS;c.validate();return c

def check_manifest(old,new,relocated=False):
 def norm(x):
  if isinstance(x,dict):return {k:norm(v) for k,v in x.items() if k not in ('path','image_dir') and not (relocated and k=='mtime_ns')}
  if isinstance(x,list):return [norm(v) for v in x]
  return x
 if norm(old)!=norm(new):raise RuntimeError('Dataset manifest differs. Check original data and split before comparing.')

def data_bundle(c,relocated):
 if c.dataset=='digits':
  cfg=ae.make_cfg(c.data_dir,c.digit_run_root,c.workers,c.trusted_pt);cfg.cache_local=False
  tr=m.load_domains(cfg,'train');te=m.load_domains(cfg,'test');man={'train':[d.info for d in tr],'test':[d.info for d in te]}
 else:cfg=None;tr,te,man=r.face_data(c)
 if not (c.root/'data_manifest.json').is_file():raise FileNotFoundError('Missing original paper data_manifest.json')
 check_manifest(read(c.root/'data_manifest.json'),man,relocated);return cfg,tr,te,man

def digit_classifiers(cfg,tr,c,out,relocated,train_missing):
 ec=ae.EvalConfig(classifier_epochs=c.digit_classifier_epochs,workers=c.workers,profile=c.profile)
 paths=[]
 for folder in sorted((cfg.root/'accuracy_eval'/'classifiers').glob('*')):
  if all((folder/d/'best.pt').is_file() for d in m.DOMAINS):
   try:
    sig=read(folder/'manifest.json');check_manifest(sig['train'],[d.info for d in tr],relocated)
    if sig['profile']!='full' or sig['architecture']!='DigitCNN-32-64-128' or sig['epochs']!=ec.classifier_epochs:continue
    paths.append(folder)
   except Exception:continue
 if not paths and train_missing:
  from dataclasses import replace
  local=replace(cfg,output_dir=str(out/'new_training'),run_name='digit_evaluator',cache_local=False)
  nets,meta=ae.train_classifiers(local,ec,tr,r.device_get());return nets,[Path(q['checkpoint']['path']) for q in meta]
 folder=unique_path(paths,'independent digit classifier bank');nets=[];ps=[]
 for name in m.DOMAINS:
  p=folder/name/'best.pt';ck=r.load(p);check_manifest(ck['signature'],read(folder/'manifest.json'),False)
  if ck['domain']!=name:raise RuntimeError('Incorrect digit evaluator domain')
  net=ae.DigitClassifier();net.load_state_dict(ck['net'],strict=True);nets.append(net.to(r.device_get()).eval().requires_grad_(False));ps.append(p)
 return nets,ps

def filemeta(p):return {'path':str(p),'sha256':sha(p),'bytes':Path(p).stat().st_size}

def load_bank(c,dev):
 # Entire shared bank is required for the original comparison, no fake substitutes.
 mdan=cycles=jscc=None;available=['MASCN'];missing={};paths=[]
 try:
  mdan=r.load_task(c,'mdan','mdan',dev)['g'];paths.append(r.need(c,'mdan'))
 except (FileNotFoundError,ValueError,RuntimeError) as e:missing['MDAN']=str(e)
 try:
  names=['cycle_'+t for t in ('black','blond','gender','age')] if c.dataset=='celeba' else [f'cycle_{a}_{b}' for a,b in itertools.combinations(range(4),2)]
  nets=[r.load_task(c,n,'cycle',dev) for n in names];pairs=[torch.nn.ModuleDict({'ab':n['ab'],'ba':n['ba']}) for n in nets];cycles=pairs if c.dataset=='celeba' else dict(zip(itertools.combinations(range(4),2),pairs));paths.extend(r.need(c,n) for n in names)
 except (FileNotFoundError,ValueError,RuntimeError) as e:missing['CycleGAN (DA)']=str(e)
 try:
  names=r.GROUPS if c.dataset=='celeba' else m.DOMAINS;jscc=[r.load_task(c,'jscc_'+n,'jscc',dev) for n in names];paths.extend(r.need(c,'jscc_'+n) for n in names)
  available+=['MDAN'] if mdan is not None else [];available+=['CycleGAN (DA)'] if cycles is not None else [];available+=['DeepJSCC-V (no DA)','DeepJSCC-V (Retrained)']
 except (FileNotFoundError,ValueError,RuntimeError) as e:
  missing.update({k:'Shared domain-specific JSCC bank missing or incompatible: '+str(e) for k in r.METHODS[1:]})
 return mdan,cycles,jscc,available,missing,paths

@contextlib.contextmanager
def prefix_probe(g,jscc,k):
 """Separate OOD test: fixed trained architecture, transmit 2*k real prefix values only.
 Use original repository noise convention and zero-fill nontransmitted coordinates.
 """
 if k is None:yield;return
 old=m.channel; originals=[]
 def chan(z,snr,channel_type='AWGN'):
  if 2*k>z.shape[1]:raise ValueError('Requested prefix exceeds latent size')
  active=z[:,:2*k]; y=old(active,snr,channel_type);return torch.cat((y,torch.zeros_like(z[:,2*k:])),1)
 m.channel=chan
 try:
  for net in (jscc or []):
   model=net['g'];originals.append((model,model.forward))
   def forward(self,x,snr,cr):
    z=self.encoder((x+1)/2,snr).float()
    if 2*k>z.shape[1]:raise ValueError('Requested prefix exceeds JSCC latent size')
    a=z[:,:2*k];a=a/a.square().mean(1,keepdim=True).clamp_min(1e-12).sqrt();p=1. if self.noise_mode=='paper_iid' else 2.
    a=a+torch.randn_like(a)*(p*10**(-snr.float().reshape(-1,1)/10)).sqrt()
    return self.decoder(torch.cat((a,torch.zeros_like(z[:,2*k:])),1),snr)*2-1
   model.forward=types.MethodType(forward,model)
  yield
 finally:
  m.channel=old
  for mod,fn in originals:mod.forward=fn

@torch.inference_mode()
def predict(c,method,x,y,s,t,cr,snr,g,mdan,cycles,jscc,nets):
 """Returns output, index into source batch, correctness, predictions, target, preservation."""
 face=c.dataset=='celeba';sv=torch.full((len(x),1),float(snr),device=x.device);allix=torch.arange(len(x),device=x.device)
 if t==-1:
  # Identity reconstruction: all methods see same source; native codec for separate JSCC.
  if method=='MASCN':im=g(x,sv,y) if face else g(x,'AWGN',sv,torch.full((len(x),),s,device=x.device,dtype=torch.long))
  else:
   x1=x
   if method=='MDAN':x1=mdan(x,y if face else torch.full((len(x),),s,device=x.device,dtype=torch.long))
   im=r.jscc_tx(jscc,x1,sv,cr,torch.full((len(x),),s,device=x.device,dtype=torch.long))
  p=nets[0](im)>0 if face else nets[s](im).argmax(1);ok=(p==y.bool()).all(1) if face else p==y
  return im,allix,ok,p,y,torch.full_like(ok,float('nan'),dtype=torch.float32),torch.zeros_like(ok)
 if face:
  if method=='DeepJSCC-V (Retrained)' and t<2:
   idx=allix[y[:,t]==1]
   if len(idx)==0:return None
  else:idx=allix
  im,goal,col=r.face_outputs(c,method,x,y,t,sv,cr,g,mdan,cycles,jscc)
  if len(im)==0:return None
  p=nets[0](im)>0;correct=p[:,col]==goal[:,col].bool();other=[j for j in range(5) if j not in ([0,1,2] if t<2 else [col])];pres=(p[:,other]==goal[:,other].bool()).float().mean(1);changed=y[idx,col]!=goal[:,col]
 else:
  if method=='DeepJSCC-V (Retrained)' and s!=t:return None
  idx=allix;im=r.digit_outputs(c,method,x,s,t,sv,cr,g,mdan,cycles,jscc);p=nets[t](im).argmax(1);correct=p==y;goal=y;pres=torch.full_like(correct,float('nan'),dtype=torch.float32);changed=torch.full_like(correct,s!=t)
 return im,idx,correct,p,goal,pres,changed

def seed_for(c,rep,s,t,b):return c.noise_seed+rep*1000003+s*10007+(t+1)*1009+b*17

def sample_name(c,ds,s,i):return ds.records[i][0] if c.dataset=='celeba' else f'{m.DOMAINS[s]}:{i}'

def tensor_rows(a):
 a=a.detach().cpu().numpy();return a.tolist() if a.ndim==1 else [';'.join(map(str,v.astype(int).tolist())) for v in a]

def latency_call(fn,dev):
 if dev.type=='cuda':
  a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);a.record();result=fn();b.record();b.synchronize();return result,a.elapsed_time(b)
 t=time.perf_counter();v=fn();return v,(time.perf_counter()-t)*1000

@torch.inference_mode()
def cell(c,cfg,tests,nets,indices,names,dev,cr,snr,methods,g,mdan,cycles,jscc,lp,out,repeats,k=None):
 face=c.dataset=='celeba';targets=r.FACE_TARGETS if face else m.DOMAINS;rate_key=f'k{k:04d}' if k else f'cr{cr:.3f}';p=out/'cells'/f'{rate_key}_snr{snr:+g}.csv.gz';timing=p.with_name(p.name.replace('.csv.gz','_timing.csv'))
 if p.is_file() and timing.is_file():return
 rows=[];lat=[]
 with prefix_probe(g,jscc,k):
  for s,(ds,ix,name) in enumerate(zip(tests,indices,names)):
   # Same fixed source test IDs, same ordering and independent noise repeats for all methods.
   for b,(x,y,_) in enumerate(r.loader(ds,c,dev,c.eval_batch_size,ix)):
    x=x.to(dev);y=y.to(dev);batch_ids=np.array(ix[b*c.eval_batch_size:b*c.eval_batch_size+len(x)],dtype=int)
    for rep in range(repeats):
     for t in (-1,0,1,2,3):
      for method in methods:
       m.seed_all(seed_for(c,rep,s,t,b));res,ms=latency_call(lambda:predict(c,method,x,y,s,t,cr,snr,g,mdan,cycles,jscc,nets),dev)
       if res is None:continue
       im,ii,ok,pred,goal,preserve,changed=res;ii=ii.cpu().numpy();n=len(ii);ids=batch_ids[ii];native=method=='DeepJSCC-V (Retrained)' and t!=-1
       # Paper's primary cross-only protocol differs from all-source comparisons.
       protocol='identity' if t==-1 else 'native_target_reference' if native else 'requested_edit'
       include=not (not face and t!=-1 and method in ('CycleGAN (DA)','DeepJSCC-V (no DA)') and s==t)
       vals=np.full((n,4),np.nan)
       if t==-1:vals=m.metrics_batch(x[torch.as_tensor(ii,device=x.device)],im,lp).cpu().numpy()
       actual=k/(3*32*32) if k else r.rates(c,cr,method,cfg)
       frame=pd.DataFrame({'dataset':c.dataset,'method':method,'cr':cr,'actual_cbr':actual,'snr_db':snr,'source':name,'source_index':s,'target':'Identity' if t==-1 else targets[t],'target_index':t,'protocol':protocol,'paper_primary':include,'sample_index':ids,'sample_id':[sample_name(c,ds,s,int(i)) for i in ids],'repeat':rep,'batch_index':b,'accuracy_pct':100*ok.cpu().numpy().astype(float),'changed':changed.cpu().numpy(),'preserve_pct':100*preserve.cpu().numpy(),'prediction':tensor_rows(pred),'goal':tensor_rows(goal),'psnr_db':vals[:,0],'ssim':vals[:,1],'lpips':vals[:,2],'mse':vals[:,3],'prefix_ood':k is not None})
       rows.append(frame)
       # Includes classifier in predict(); not pure PHY latency. Report clearly, separate from dedicated forward benchmark.
       lat.append({'method':method,'source':name,'target':frame.target.iloc[0],'batch':b,'repeat':rep,'n_input':len(x),'n_output':n,'pipeline_ms_including_classifier':ms,'cr':cr,'snr_db':snr,'actual_cbr':actual})
  if not rows:raise RuntimeError('No evaluation rows')
  atomic_csv(timing,pd.DataFrame(lat));atomic_csv(p,pd.concat(rows,ignore_index=True));print('Cell complete',p,flush=True)

def summarize(out):
 import matplotlib;matplotlib.use('Agg')
 rows=[]
 keys=['dataset','method','cr','actual_cbr','snr_db','source','target','protocol','paper_primary','prefix_ood']
 for p in sorted((out/'cells').glob('*.csv.gz')):
  d=pd.read_csv(p);d['changed_only_pct']=d.accuracy_pct.where(d.changed);gg=d.groupby(keys,dropna=False);s=gg[['accuracy_pct','changed_only_pct','preserve_pct','psnr_db','ssim','lpips','mse']].mean().reset_index();s['n_draws']=gg.size().to_numpy();s['n_images']=gg.sample_id.nunique().to_numpy();s['noise_repeats']=gg.repeat.nunique().to_numpy();rows.append(s)
 if not rows:return
 full=pd.concat(rows,ignore_index=True);atomic_csv(out/'by_source_target.csv',full)
 # Equal source-group weighting. Native reference remains a separately named method and protocol.
 primary=full[full.paper_primary].copy();grp=['dataset','method','cr','actual_cbr','snr_db','target','protocol','prefix_ood'];z=primary.groupby(grp,as_index=False).agg(**{k:(k,'mean') for k in ('accuracy_pct','changed_only_pct','preserve_pct','psnr_db','ssim','lpips','mse')},n_draws=('n_draws','sum'),n_images=('n_images','sum'),noise_repeats=('noise_repeats','min'));atomic_csv(out/'metrics.csv',z)
 return z

@torch.inference_mode()
def qualitative(c,cfg,tests,nets,indices,names,dev,cr,methods,g,mdan,cycles,jscc,out,source_cell,k=None):
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 face=c.dataset=='celeba';targets=r.FACE_TARGETS if face else m.DOMAINS;d=pd.read_csv(source_cell);d=d[d.repeat==0];q=d[(d.method=='MASCN')&(d.target=='Identity')];choose=[]
 # Fixed representative plus predeclared PSNR quantiles. Add examples of task success/failure.
 for s,name in enumerate(names):
  ids=list(indices[s]);a=q[q.source_index==s].sort_values(['psnr_db','sample_index']);choose.append((s,ids[0],'representative'))
  if len(a):
   for f,lab in [(0.9,'high_quality'),(.5,'median_quality'),(.1,'low_quality')]:choose.append((s,int(a.iloc[round((len(a)-1)*f)].sample_index),lab))
  t=d[(d.source_index==s)&(d.method=='MASCN')&(d.protocol=='requested_edit')].groupby('sample_index').accuracy_pct.mean()
  for name1,ii in [('task_success',t[t==100]),('task_failure',t[t<100])]:
   if len(ii):choose.append((s,int(ii.sort_index().index[0]),name1))
 manifest=[];panel=out/'qualitative_review';natives=[]
 with prefix_probe(g,jscc,k):
  for s,i,category in choose:
   ix=list(indices[s]);b=ix.index(i)//c.eval_batch_size;start=b*c.eval_batch_size;batch_ids=ix[start:start+c.eval_batch_size];pos=batch_ids.index(i);ds=tests[s]
   x,y,_=next(iter(r.loader(ds,c,dev,len(batch_ids),batch_ids)));x=x.to(dev);y=y.to(dev);snr=3
   name=sample_name(c,ds,s,i);same=[v for v in methods if v!='DeepJSCC-V (Retrained)'];fig,axs=plt.subplots(len(same),6,figsize=(11,1.9*len(same)),squeeze=False)
   for j,method in enumerate(same):
    titles=['Input','Identity',*targets];vals=[x[pos]];txt=['']
    for t in (-1,0,1,2,3):
     m.seed_all(seed_for(c,0,s,t,b));res=predict(c,method,x,y,s,t,cr,snr,g,mdan,cycles,jscc,nets)
     im,ids,ok,*_=res;idx=(ids==pos).nonzero().flatten();assert len(idx)==1;vals.append(im[idx[0]]);sub=d[(d.sample_index==i)&(d.source_index==s)&(d.method==method)&(d.target_index==t)];assert len(sub)==1
     row=sub.iloc[0];txt.append(f'{row.psnr_db:.1f} dB' if t==-1 else ('correct' if row.accuracy_pct==100 else 'wrong'))
    for col,(ax,im,title,subtitle) in enumerate(zip(axs[j],vals,titles,txt)):
     ax.imshow(((im.cpu().permute(1,2,0).numpy()+1)/2).clip(0,1));ax.set_xticks([]);ax.set_yticks([])
     if j==0:ax.set_title(title,fontsize=10)
     if col==0:ax.set_ylabel(method,fontsize=8)
     if subtitle:ax.set_xlabel(subtitle,fontsize=8)
   fig.suptitle(f'{category}: {name} | '+(f'OOD CBR={k/3072:.6f}' if k else f'Nominal CR={cr:g}')+' | SNR=3 dB, draw 0');fig.tight_layout();dest=panel/category/f'{slug(name)}_{"k"+str(k) if k else "cr"+str(cr)}.png';dest.parent.mkdir(parents=True,exist_ok=True);fig.savefig(dest,dpi=150,bbox_inches='tight');plt.close(fig)
   manifest.append({'sample_id':name,'source_index':s,'sample_index':i,'category':category,'cr':cr,'prefix_symbols':k,'snr_db':snr,'repeat':0,'batch':b,'file':str(dest.relative_to(out)),'note':'Same input for all translation/control rows; native reference is separate.'})
   if 'DeepJSCC-V (Retrained)' in methods:
    # Native target references cannot perform translation. Show genuine native source and reconstruction.
    fig,ax=plt.subplots(1,2,figsize=(4.4,2.5));m.seed_all(seed_for(c,0,s,-1,b));im,*_=predict(c,'DeepJSCC-V (Retrained)',x,y,s,-1,cr,snr,g,mdan,cycles,jscc,nets)
    for a,v,title in zip(ax,(x[pos],im[pos]),('Native input','Retrained JSCC-V')):a.imshow(((v.cpu().permute(1,2,0).numpy()+1)/2).clip(0,1));a.axis('off');a.set_title(title,fontsize=9)
    fig.suptitle(f'Native reference only: {name}');fig.tight_layout();dest=panel/'native_target_reference'/f'{slug(name)}_{"k"+str(k) if k else "cr"+str(cr)}.png';dest.parent.mkdir(parents=True,exist_ok=True);fig.savefig(dest,dpi=150);plt.close(fig);natives.append({'sample_id':name,'file':str(dest.relative_to(out)),'protocol':'native reference; no domain conversion'})
 atomic_json(panel/f'selected_samples_{"k"+str(k) if k else "cr"+str(cr)}.json',{'comparison':manifest,'native_references':natives,'selection':'fixed first ID, identity PSNR p90/p50/p10, first ID with all requested edits correct or at least one incorrect; descriptive, not model selection'})

@torch.inference_mode()
def benchmark(c,cfg,tests,nets,indices,dev,cr,g,mdan,cycles,jscc,methods,out,k=None):
 # Actual pipeline (including independent classifier), measured in separate warmup loop.
 rows=[];x,y,_=next(iter(r.loader(tests[0],c,dev,min(c.eval_batch_size,len(indices[0])),indices[0][:c.eval_batch_size])));x=x.to(dev);y=y.to(dev)
 with prefix_probe(g,jscc,k):
  for bs in sorted(set([1,len(x)])):
   for method in methods:
    fn=lambda:predict(c,method,x[:bs],y[:bs],0,0,cr,3,g,mdan,cycles,jscc,nets)
    for _ in range(5):fn()
    vals=[latency_call(fn,dev)[1] for _ in range(20)];rows.append({'method':method,'cr':cr,'prefix_symbols':k,'batch':bs,'snr_db':3,'mean_ms':np.mean(vals),'p50_ms':np.median(vals),'p95_ms':np.quantile(vals,.95),'ms_per_input':np.mean(vals)/bs,'includes':'model, channel and classifier; excludes disk, metric and plots','gpu':torch.cuda.get_device_name(0) if dev.type=='cuda' else 'cpu'})
 atomic_csv(out/f'latency_{"k"+str(k) if k else "cr"+str(cr)}.csv',pd.DataFrame(rows))

def run(a):
 dev=r.device_get();assert dev.type=='cuda','H200 evaluation expects CUDA';out=Path(a.out);out.mkdir(parents=True,exist_ok=True);c=config_from(a.paper_root,a.data,a.digit_root,a.workers,out/'cache',a.trusted_pt);c.eval_batch_size=a.batch or (128 if c.dataset=='digits' else 16);c.repeats=a.repeats;c.samples_per_group=a.samples_per_group
 cfg,tr,te,man=data_bundle(c,a.accept_relocated_data)
 if c.dataset=='digits':nets,clfpaths=digit_classifiers(cfg,tr,c,out,a.accept_relocated_data,a.train_missing_classifier);ec=ae.EvalConfig(samples_per_source=a.samples_per_group,repeats=a.repeats,sample_seed=c.sample_seed);indices=[x.tolist() for x in ae.sample_indices(te,ec)];tests=te;names=list(m.DOMAINS)
 else:
  clf=r.load_task(c,'classifier','classifier',dev,best=True)['g'];nets=[clf];clfpaths=[r.task_dir(c,'classifier')/'best.pt'];groups=r.face_balanced(te,c);indices=[groups[k] for k in range(7)];tests=[te]*7;names=list(r.GROUPS)
 mdan,cycles,jscc,available,missing,paths=load_bank(c,dev);paths+=clfpaths
 crs=(.1,) if a.extreme else CRS;models={}
 for cr in crs:
  p=r.task_dir(c,f'mascn_cr_{cr:.3f}')/'final.pt' if cfg is None else m.model_dir(cfg,cr)/'final_gen.pt'
  if p.is_file():models[cr]=p;paths.append(p)
  else:missing[f'MASCN CR={cr}']=str(p)
 # Record exact model hashes, IDs and source data provenance. Relocation override explicitly marked.
 sig={'dataset':c.dataset,'profile':'full' if a.samples_per_group is None and a.repeats==3 else 'subset_review','crs':list(crs),'snrs':[-6,-3,0,3,10,18,27] if a.extreme else list(SNRS),'prefix_ood':a.extreme,'repeats':a.repeats,'eval_batch':c.eval_batch_size,'sample_seed':c.sample_seed,'noise_seed':c.noise_seed,'sample_ids':{name:[sample_name(c,ds,s,i) for i in ix] for s,(ds,ix,name) in enumerate(zip(tests,indices,names))},'data':man,'train_config':c.identity(),'allow_relocated_timestamp':a.accept_relocated_data,'checkpoints':[filemeta(p) for p in sorted(set(paths))],'source_hashes':{p.name:sha(p) for p in (HERE/'legacy').glob('*.py')},'protocol':'Reconstructed repo AWGN convention; original fixed CR; identity PSNR/SSIM/LPIPS only; native retrained reference; per-image metrics, no test-based checkpoint selection'}
 verify_immutable(out/'manifest.json',sig);atomic_json(out/'missing.json',missing)
 # Explicit split manifest. Original test IDs, train IDs or data indices (no raw image bytes).
 if c.dataset=='celeba':atomic_json(out/'dataset_split.json',{'train':[v[0] for v in tr.records],'test':[v[0] for v in te.records],'classifier_val_seed':c.seed+8127,'attr_sha256':man['attr_sha256']})
 else:atomic_json(out/'dataset_split.json',{'train':[d.info for d in tr],'test':[d.info for d in te],'sample_ids':sig['sample_ids'],'sha256':{str(p.name):sha(p) for p in Path(c.data_dir).glob('*.pt')}})
 del tr;r.cleanup();lp=m.make_lpips(dev)
 r.clean_accuracy(c,tests,nets,indices,names,dev,out)
 params=[]
 for name,net in [('MDAN',mdan),*[(f'JSCC bank {i}',b['g']) for i,b in enumerate(jscc or [])],*[(f'Classifier {i}',n) for i,n in enumerate(nets)]]:
  if net is not None:params.append({'model':name,'parameters':sum(p.numel() for p in net.parameters())})
 for cr in crs:
  g=None;methods=[x for x in available if x!='MASCN']
  if cr in models:
   if cfg is None:g=r.load_task(c,f'mascn_cr_{cr:.3f}','mascn',dev,cr)['g']
   else:
    g,meta=m.load_generator(cfg,cr,dev);ck=r.load(models[cr]);check_manifest(ck['signature']['datasets'],man['train'],a.accept_relocated_data);g.requires_grad_(False)
   methods=['MASCN',*methods];params.append({'model':f'MASCN CR={cr}','parameters':sum(p.numel() for p in g.parameters())})
  if not methods:continue
  kk=(8,16,32,64,128,256) if a.extreme else (None,)
  for k in kk:
   for snr in sig['snrs']:cell(c,cfg,tests,nets,indices,names,dev,cr,snr,methods,g,mdan,cycles,jscc,lp,out,c.repeats,k)
   key=f'k{k:04d}' if k else f'cr{cr:.3f}'
   if a.extreme or cr in (.2,.7):qualitative(c,cfg,tests,nets,indices,names,dev,cr,methods,g,mdan,cycles,jscc,out,out/'cells'/f'{key}_snr+3.csv.gz',k);benchmark(c,cfg,tests,nets,indices,dev,cr,g,mdan,cycles,jscc,methods,out,k)
  del g;r.cleanup()
 atomic_csv(out/'model_parameters.csv',pd.DataFrame(params));summarize(out)
 full=not missing and set(available)==set(r.METHODS) and len(models)==len(crs) and sig['profile']=='full'
 atomic_json(out/'COMPLETE.json',{'all_methods_complete':full,'missing':missing,'profile':sig['profile'],'prefix_ood':a.extreme,'warning':'Extreme-low-CBR prefix test is frozen OOD diagnostic, NOT trained rate-adaptive model.' if a.extreme else 'Reconstructed baseline and evaluator weights, not exact paper-author checkpoints.'})

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--paper-root',required=True);p.add_argument('--data',required=True);p.add_argument('--digit-root');p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=2);p.add_argument('--batch',type=int);p.add_argument('--samples-per-group',type=int);p.add_argument('--repeats',type=int,default=3);p.add_argument('--accept-relocated-data',action='store_true');p.add_argument('--trusted-pt',action='store_true');p.add_argument('--train-missing-classifier',action='store_true');p.add_argument('--extreme',action='store_true');a=p.parse_args();run(a)
