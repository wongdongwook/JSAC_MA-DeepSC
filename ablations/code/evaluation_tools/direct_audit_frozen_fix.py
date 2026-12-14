"""Read-only checkpoint diagnostics through the existing Direct Long worker.
No guessed model reconstruction. Strict checkpoint signatures, source hashes, and
count reconciliation. GPU inference only, no optimizer or weight writes.
"""
from common import *
import argparse,inspect,collections,traceback,subprocess,linecache
import numpy as np,pandas as pd,torch
from torch.utils._python_dispatch import TorchDispatchMode

class AssignmentCounter(TorchDispatchMode):
 """Capture actual nearest-point integer assignments (not posterior probabilities).
 Only candidate-axis reductions inside original direct_link.py are considered.
 A candidate is accepted only if exactly one site reconciles with transmitted uses.
 """
 def __init__(self,Q):super().__init__();self.Q=Q;self.counts={}
 def __torch_dispatch__(self,func,types,args=(),kwargs=None):
  kwargs=kwargs or {};out=func(*args,**kwargs);name=str(func)
  if self.Q and name in ('aten.argmin.default','aten.min.dim','aten.topk.default','aten.sort.default') and args and isinstance(args[0],torch.Tensor):
   dim=args[1] if len(args)>1 else kwargs.get('dim',None)
   if name=='aten.topk.default':
    if len(args)<2 or args[1]!=1:return out
    dim=args[2] if len(args)>2 else kwargs.get('dim',-1)
   if name=='aten.sort.default':return out # not a unique hard assignment
   x=args[0]
   if dim is None or not isinstance(dim,int) or x.ndim<2 or x.shape[dim]!=self.Q:return out
   f=inspect.currentframe().f_back;site=None;preview=False
   while f:
    if 'preview' in f.f_code.co_name.lower():preview=True
    if site is None and Path(f.f_code.co_filename).name=='direct_link.py':site=(f.f_code.co_name,f.f_lineno,name)
    f=f.f_back
   if not site or preview:return out
   z=out if name=='aten.argmin.default' else out[1];v=z.detach().cpu().numpy().reshape(-1)
   if len(v) and v.min()>=0 and v.max()<self.Q:
    self.counts.setdefault(site,np.zeros(self.Q,np.int64));self.counts[site]+=np.bincount(v,minlength=self.Q)
  return out

def reconcile(counter,expected,site=None):
 candidates={k:v for k,v in counter.counts.items() if v.sum()==expected and (site is None or k[1]==site)}
 if len(candidates)!=1:return None,{'status':'UNVERIFIED','expected_assignments':expected,'candidates':[{ 'function':k[0],'line':k[1],'operator':k[2],'count':int(v.sum())} for k,v in counter.counts.items()],'reason':'No unique source-site count matches actual channel uses. Inspect server direct_link.py; do not infer usage from coordinates.'}
 key,counts=next(iter(candidates.items()));return counts,{'status':'VERIFIED_COUNT','expected_assignments':expected,'function':key[0],'line':key[1],'operator':key[2],'count':int(counts.sum())}

def usage_stats(counts):
 p=counts/counts.sum();v=p[p>0];return {'q_eff':float(np.exp(-(v*np.log(v)).sum())),'used_symbols':int((counts>0).sum()),'max_usage_probability':float(p.max()),'entropy_bits':float(-(v*np.log2(v)).sum())}

def measured_grid(W,net,data,clf,lp,ec,ids,cal,mode,st,out,cell,repeats=1):
 return W.eval_grid(net,data,clf,lp,ec,ids,repeats,'test',cal,mode,st,out,[cell])

def run(a):
 root=Path(a.workspace).expanduser().resolve();src=root/DIRECT_CODE;run=root/DIRECT_DIR;out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 if a.job!='analog_joint':raise ValueError('This repair is only for analog_joint')
 frozen=out/'sample_review'/'latest'/'analog_frozen'
 if frozen.exists() and any(frozen.rglob('sample_metrics.csv')):
  existing=[pd.read_csv(p) for p in frozen.rglob('sample_metrics.csv')]
  if any(not (d.g_updates==0).all() for d in existing):raise RuntimeError('Move old latest/analog_frozen directory outside release output before repair. Never mix frozen and joint rows.')
 if not (src/'worker.py').is_file():raise FileNotFoundError(f'Missing original server code {src}/worker.py')
 sys.path.insert(0,str(src));import worker as W
 # Earlier supplied server package owns these APIs. Refuse incompatible revisions.
 c=read(run/'config.json');assert c['version']=='padc-direct-mascn-long-v2' and c['steps']==120000
 assert W.code_hash(src)==c['code_sha'],'Server code hash differs from trained run'
 assert W.source_hashes(c)==c['source_hashes'],'Source weights/code/data fingerprint differs'
 assert read(run/'PREFLIGHT.json')['passed']
 dev=torch.device('cuda:0');assert torch.cuda.is_available();job=a.job;parent=run/job
 done=read(parent/'FIT_COMPLETE.json');assert done['trained_steps']==120000
 mf=read(parent/'test_n2000_r3_latest_dense'/'manifest.json');ms=read(parent/'test_n2000_r3_selected_dense'/'manifest.json');assert mf['ids']==ms['ids'] and mf['signature']==ms['signature'] and len(mf['ids'])==2000
 all_ids=np.array(mf['ids'],dtype=int);rng=np.random.default_rng(20261212);order=rng.permutation(len(all_ids));panel_ids=all_ids[order[:min(a.panel_n,len(all_ids))]];usage_ids=all_ids[order[:min(a.usage_n,len(all_ids))]]
 cells=[(u,s) for u in (1,16,132) for s in (-6.,0.,3.,18.)];ucells=[(u,s) for u in (1,16,132) for s in (-6.,3.,18.)];assert all(list(x) in mf['conditions'] for x in cells)
 paths={k:parent/v for k,v in [('initial','initial.pt'),('selected','selected.pt'),('latest','latest.pt')]};hashes={k:sha(p) for k,p in paths.items()};assert hashes['latest']==mf['checkpoint_sha'] and hashes['selected']==ms['checkpoint_sha']
 sig0={'job':job,'source_config_sha':sha(run/'config.json'),'checkpoint_sha':hashes,'source_code_sha':c['code_sha'],'test_ids_sha':digest(all_ids.tolist()),'panel_ids':panel_ids.tolist(),'usage_ids':usage_ids.tolist(),'panel_cells':[list(x) for x in cells],'usage_cells':[list(x) for x in ucells],'panel_repeats':a.panel_repeats,'usage_repeats':1,'note':'Inference-only private review. Full 2000x3 aggregate metrics are reused; per-sample diagnostic is a predeclared subset.'};verify_immutable(out/'manifest.json',sig0)
 net,teacher,data,clf,lp,ec,old,sig=W.setup(c,job,dev)
 Q={'analog_joint':0,'q16_neural':16,'q64_neural':64,'q128_neural':128,'q256_neural':256,'q64_app':64}[job];usage=[];details=[];lat=[];params=[]
 for ckname,path in paths.items():
  ck=W.load(path);assert ck['signature']==sig and ck['step']=={'initial':0,'selected':ms['step'],'latest':120000}[ckname]
  net.restore(ck['model']);net.eval().requires_grad_(False);st=int(ck['step']);cal=ck['calibration'];print(job,ckname,st,flush=True)
  params.append({'job':job,'checkpoint':ckname,'step':st,'parameters':sum(p.numel() for p in net.parameters())})
  # The exact checkpoint calibration (including condition-dependent TX scale) is passed unchanged.
  if Q:
   for u,s in ucells:
    dest=out/'symbol_usage'/ckname/f'u{u:03d}_s{s:+g}';resfile=dest/'counts.csv';meta=dest/'verification.json'
    if not (resfile.exists() and meta.exists()):
     # Existing eval cache would bypass instrumented mapping. Force a fresh isolated scratch cell.
     import tempfile
     with tempfile.TemporaryDirectory(prefix='usage_',dir=out) as tmp:
      counter=AssignmentCounter(Q)
      with torch.inference_mode(),counter:
       d=measured_grid(W,net,data,clf,lp,ec,usage_ids,cal,'joint',st,Path(tmp),(u,s))
      d=pd.DataFrame(d);expected=int((d.n_draws.astype(int)*d.transmitted_symbols_per_image.astype(int)).sum());assert expected==len(usage_ids)*128*u*len(d),'Unexpected evaluation draws or symbol count'
      counts,info=reconcile(counter,expected,a.assignment_line);info.update({'source_context': [f'{i}: {linecache.getline(str(src/"direct_link.py"),i).rstrip()}' for i in range(max(1,info.get('line',1)-3),info.get('line',1)+4)] if counts is not None else [],'job':job,'checkpoint':ckname,'step':st,'units':u,'actual_cbr':u/384,'snr_db':s,'sample_count':len(usage_ids),'targets':d.target.tolist()});atomic_json(meta,info)
      if counts is not None:atomic_csv(resfile,pd.DataFrame({'index':np.arange(Q),'count':counts,'probability':counts/counts.sum()}))
    info=read(meta);details.append(info)
    if resfile.exists():
     x=pd.read_csv(resfile);assert int(x['count'].sum())==info['expected_assignments'] and info['status']=='VERIFIED_COUNT';usage.append({**{k:info[k] for k in ('job','checkpoint','step','units','actual_cbr','snr_db','sample_count')},**usage_stats(x['count'].to_numpy()),'Q':Q,'source_line':info['line']})
  if ckname=='initial':continue
  modes=mf['modes']
  for mode in modes:
   if ckname=='selected' and mode=='analog_frozen':continue # frozen teacher already covered in latest
   # Restore the actual source model for the frozen analog reference.
   # The mode argument alone is only a label; it does not restore model weights.
   mode_st,mode_cal=st,cal
   if mode=='analog_frozen':
    assert job=='analog_joint' and ckname=='latest'
    net.link.base.load_state_dict(teacher.state_dict(),strict=True)
    mode_st=0
    mode_cal={str(u):[1.]*len(W.CAL_SNRS) for u in W.UNITS}
   else:
    net.restore(ck['model'])
   # One-ID calls preserve source evaluation semantics and expose per-sample metrics.
   for i in panel_ids:
    for u,s in cells:
     dest=out/'sample_review'/ckname/mode/f'id{int(i):05d}'/f'u{u:03d}_s{s:+g}';result=dest/'sample_metrics.csv';dest.mkdir(parents=True,exist_ok=True)
     if result.is_file():continue
     with torch.inference_mode():d=measured_grid(W,net,data,clf,lp,ec,np.array([i],dtype=int),mode_cal,mode,mode_st,dest,(u,s),a.panel_repeats)
     d=pd.DataFrame(d);assert (d.n_images==1).all();d['sample_id']=int(i);d['checkpoint']=ckname;d['job']=job;d['mode']=mode;atomic_csv(result,d)
   # Time the real link model forward only if the actual eval entrypoint invokes Module.__call__.
   # Do not mistake evaluation/plotting wall time for inference time.
   if mode=='joint' and ckname=='latest':
    import tempfile
    events=[];starts=[]
    def pre(mod,args):e=torch.cuda.Event(enable_timing=True);e.record();starts.append(e)
    def post(mod,args,res):e=torch.cuda.Event(enable_timing=True);e.record();events.append((starts.pop(),e))
    if isinstance(net,torch.nn.Module):
     h1=net.register_forward_pre_hook(pre);h2=net.register_forward_hook(post)
     try:
      with tempfile.TemporaryDirectory(prefix='timing_',dir=out) as tmp,torch.inference_mode():measured_grid(W,net,data,clf,lp,ec,usage_ids[:min(32,len(usage_ids))],cal,mode,st,Path(tmp),(16,3.))
      torch.cuda.synchronize();times=[x.elapsed_time(y) for x,y in events][3:]
      if times:lat.append({'job':job,'checkpoint':ckname,'mode':mode,'mean_forward_ms':float(np.mean(times)),'p50_ms':float(np.median(times)),'p95_ms':float(np.quantile(times,.95)),'calls':len(times),'note':'net forward CUDA events, first 3 dropped; batch sizes are inherited from original evaluator'})
     finally:h1.remove();h2.remove()
 # Maintain sample-level audit data and explicit unresolved measurement statuses.
 frames=[pd.read_csv(p) for p in out.glob('sample_review/**/sample_metrics.csv')];
 if frames:
  merged=pd.concat(frames,ignore_index=True);fixed=merged[merged['mode']=='analog_frozen'];assert len(fixed)==len(panel_ids)*len(cells)*5 and (fixed.g_updates==0).all(), 'Frozen reference incomplete or wrong checkpoint'
  atomic_csv(out/'sample_metrics.csv.gz',merged)
 if usage:atomic_csv(out/'symbol_usage_summary.csv',pd.DataFrame(usage))
 atomic_json(out/'symbol_usage_verification.json',details);atomic_csv(out/'model_parameters.csv',pd.DataFrame(params));
 if lat:atomic_csv(out/'latency.csv',pd.DataFrame(lat))
 atomic_json(out/'COMPLETE.json',{'sample_panel_complete':bool(frames),'symbol_usage_complete':Q==0 or len(usage)==3*len(ucells),'latency_measured':bool(lat),'warning':'No training; finite-alphabet symbol usage accepted only after exact count reconciliation.'})

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--workspace',required=True);p.add_argument('--out',required=True);p.add_argument('--job',choices=DIRECT_JOBS,required=True);p.add_argument('--panel-n',type=int,default=16);p.add_argument('--usage-n',type=int,default=256);p.add_argument('--panel-repeats',type=int,default=1);p.add_argument('--assignment-line',type=int);a=p.parse_args();assert a.panel_n>0 and a.usage_n>0 and a.panel_repeats>0;run(a)
