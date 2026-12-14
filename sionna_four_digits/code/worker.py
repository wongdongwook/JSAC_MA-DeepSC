"""One independent training/evaluation worker per physical GPU. No source-run writes."""
from settings import *
import argparse,math,shutil,torch,numpy as np,pandas as pd
from data import m,r,ae,configs,prepare,Bank
from evaluate import condition,aggregate,load_clfs
from train_ext import fit,load_ext,model_call,new_link,make_source,ckload
from link import Direct,seed_phy,OFFSET
from paper_reference_eval import prefix_probe,check_manifest
from torch.utils.data import ConcatDataset


def verify_legacy_data(old,new,allow):
 check_manifest(old,new,allow)
 # Old notebooks have metadata but no byte hashes. Relocation requires explicit authorization.


def import_mascn(root,c,pc,bank,cr):
 if not c.get('import_mascn'):return False
 src=Path(c['import_mascn'])/'checkpoints'/f'cr_{cr:.3f}';dest=m.model_dir(pc,cr)
 if (dest/'IMPORTED.json').exists():return True
 if not (src/'final_gen.pt').exists() or not (src/'latest.pt').exists():return False
 if (dest/'latest.pt').exists():return False
 a,b=[r.load(src/n) for n in ('final_gen.pt','latest.pt')];sig=a['signature'];expected=m.training_signature(pc,cr,bank.man['info']['train']);assert pc.recipe=='repo100';assert a['epoch']==b['epoch']==pc.epochs and a['step']==b['step'] and b['offset']==0 and 'd' in b
 assert sig==b['signature'];assert {k:v for k,v in sig.items() if k!='datasets'}=={k:v for k,v in expected.items() if k!='datasets'};verify_legacy_data(sig['datasets'],expected['datasets'],c['accept_legacy_relocated']);assert all(torch.equal(v,b['g'][k]) for k,v in a['g'].items());del a,b
 dest.mkdir(parents=True,exist_ok=True);hashes={}
 for n in ('latest.pt','final_gen.pt','train_log.csv','config.json'):
  if (src/n).is_file():shutil.copy2(src/n,dest/n);hashes[n]=sha(dest/n)
 atomic_json(dest/'IMPORTED.json',{'from':str(src),'sha256':hashes,'verification':'checkpoint metadata and weights; legacy source has no data SHA; relocation explicitly allowed' if c['accept_legacy_relocated'] else 'checkpoint metadata and weights; legacy source has no data SHA'});return True


def baseline_spec(job,tr,bank):
 sig=bank.man['info']['train']
 if job=='mdan':return 'mdan',[ConcatDataset(tr)],sig
 if job.startswith('cycle_'):
  a,b=map(int,job.split('_')[1:]);return 'cycle',[tr[a],tr[b]],{'train':sig,'pair':[a,b]}
 k=DOMAINS.index(job[len('jscc_'):]);return 'jscc',[tr[k]],{'train':sig,'group':k}


def import_baseline(c,bc,bank,job,kind,sets,ds_sig):
 if not c.get('import_baselines'):return False
 root=Path(c['import_baselines']);src=root/'checkpoints'/job;dest=r.task_dir(bc,job)
 if (dest/'IMPORTED.json').exists():return True
 if not (src/'final.pt').exists() or (dest/'latest.pt').exists():return False
 assert read(root/'train_config.json')==bc.identity();old=r.load(src/'final.pt');sig=old['signature'];n=bc.cycle_epochs if kind=='cycle' else bc.epochs;expected=r.signature(bc,job,kind,None,n,ds_sig,[len(s) for s in sets]);assert old['epoch']==n
 verify_legacy_data(sig,expected,c['accept_legacy_relocated']);del old
 dest.mkdir(parents=True,exist_ok=True);hashes={}
 for name in ('latest.pt','final.pt','train_log.csv','manifest.json'):
  if (src/name).is_file():shutil.copy2(src/name,dest/name);hashes[name]=sha(dest/name)
 atomic_json(dest/'IMPORTED.json',{'from':str(src),'sha256':hashes,'legacy_data_hash_unavailable':True});return True


def reuse_channel_independent(root,c,bc,bank,job,kind,sets,ds_sig):
 # MDAN and CycleGAN do not use the channel or rate. Old checkpoints may be
 # resumed only after proving the single irrelevant config difference.
 if not c.get('reuse_from') or kind not in ('mdan','cycle'):return
 src=Path(c['reuse_from'])/'paper_baselines'/'checkpoints'/job;dest=r.task_dir(bc,job)
 if not (src/'latest.pt').exists() or (dest/'latest.pt').exists() or (dest/'final.pt').exists():return
 epochs=bc.cycle_epochs if kind=='cycle' else bc.epochs
 expected=r.signature(bc,job,kind,None,epochs,ds_sig,[len(z) for z in sets]);old_cfg=read(Path(c['reuse_from'])/'paper_baselines'/'train_config.json');new_cfg=expected['config']
 if {k:v for k,v in old_cfg.items() if k!='noise_mode'}!={k:v for k,v in new_cfg.items() if k!='noise_mode'} or old_cfg.get('noise_mode')!='repo_iid':
  print('Not reusing incompatible baseline',job,flush=True);return
 oldsig={**expected,'config':old_cfg};states={};hashes={}
 for name in ('latest.pt','final.pt'):
  f=src/name
  if not f.exists():continue
  ck=r.load(f);assert ck['signature']==oldsig,'Archived baseline signature differs';assert ck['epoch']<=epochs;ck['signature']=expected;states[name]=ck;hashes[name]=sha(f)
 if 'final.pt' in states:assert states['final.pt']['epoch']==epochs and states['latest.pt']['epoch']==epochs
 dest.mkdir(parents=True,exist_ok=True)
 for name,ck in states.items():m.atomic_save(ck,dest/name)
 for name in ('train_log.csv','progress.json'):
  if (src/name).exists():shutil.copy2(src/name,dest/name)
 atomic_json(dest/'REUSED.json',{'source':str(src),'sha256':hashes,'changed_field':'noise_mode only; no channel used in MDAN/CycleGAN training','checkpoint_steps':{k:v['step'] for k,v in states.items()}});print('Verified reuse',job,flush=True)


def train_paper(root,c,pc,bc,ec,bank,dev,job):
 tr=bank.ds['train'];torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 if job==PAPER_JOB:
  cr=1.;dest=m.model_dir(pc,cr);m.train_one(pc,cr,tr,dev)
  g,d,meta=ae.check_pair(pc,cr,dev);ck=r.load(dest/'final_gen.pt');assert ck['signature']['rate_mode']=='paper_cbr' and ck['signature']['recipe']=='paper20';atomic_json(dest/'COMPLETE.json',{'epoch':ck['epoch'],'d_updates':ck['step'],'g_updates':ck['step']//pc.n_critic,'recipe':pc.recipe,'sha256':sha(dest/'final_gen.pt'),'rate_policy':ck['signature']['cr_policy']});return
 if job in CLFS:
  domain=DOMAINS.index(job[len('classifier_'):]);ae.train_classifiers(pc,ec,tr,dev,only=[domain]);return
 kind,sets,ds_sig=baseline_spec(job,tr,bank)
 reuse_channel_independent(root,c,bc,bank,job,kind,sets,ds_sig)
 if not import_baseline(c,bc,bank,job,kind,sets,ds_sig):r.train_task(bc,job,kind,sets,ds_sig,dev)
 net=r.load_task(bc,job,kind,dev);del net


def paper_eval(root,c,pc,bc,ec,bank,dev,job):
 cr=None if job=='eval_prefix_ood' else float(job.split('_')[-1]);p=Path(root)/'evaluation'/job;p.mkdir(parents=True,exist_ok=True);g,d,meta=ae.check_pair(pc,1.,dev);nets,paths=load_clfs(root,pc,ec,bank,dev);lp=m.make_lpips(dev)
 mdan,cycles,jscc=r.load_eval_banks(bc,dev);methods=list(r.METHODS);ids=bank.samples('test',c['test_n'],ec.sample_seed);prefix=job=='eval_prefix_ood'
 if prefix:ids=[v[:c['dense_n']] if c['dense_n'] else v for v in ids]
 cells=[(k,s) for k in (8,16,32,64,128,256) for s in (-6,-3,0,3,10,18,27)] if prefix else [(round(cr*3072),s) for s in (3,10,18)]
 if c['pilot']:cells=cells[:1]
 cps=[m.model_dir(pc,1.)/'final_gen.pt',m.model_dir(pc,1.)/'latest.pt',*[r.need(bc,x) for x in BASES],*paths];sig={'config':c,'job':job,'requested_cr':cr,'cells':[[k,s] for k,s in cells],'ids':[x.tolist() for x in ids],'weights':{str(q):sha(q) for q in cps},'snr_convention':'physical Es/N0; all methods same actual channel uses; prefix OOD outside train support'};verify_immutable(p/'manifest.json',sig)
 def call(name,x,y,dm,goal,s,t,k,snr,seed):
  sv=torch.full((len(x),1),float(snr),device=dev);q={'symbols':k}
  if name=='MASCN':
   pred=g(x,'AWGN',sv,goal,k=k);_,dd,ll=d(pred);q.update(d_domain_correct=dd.argmax(1)==goal,d_label_correct=ll.argmax(1)==y)
  else:pred=r.digit_outputs(bc,name,x,s,t,sv,k/3072,g,mdan,cycles,jscc)
  return pred,q
 for count,(k,s) in enumerate(cells,1):
  key=f'k{k:04d}_snr{s:+06.2f}'
  if not (p/'cells'/f'{key}.csv').exists():
   condition(bank,nets,lp,'test',ids,methods,call,k,s,c['repeats'],c['eval_batch'],p/'cells',key,c['panel_n'] if (s==3 and (prefix or cr in (.2,.7))) or c['pilot'] else 0,{'experiment':'frozen_prefix_ood' if prefix else 'paper_reproduction','checkpoint':'final','cr':cr if cr is not None else k/3072,'grid':'legacy','snr_convention':'physical_esn0','paper_condition':not prefix})
  atomic_json(p/'progress.json',{'step':count,'total':len(cells),'phase':'evaluation'})
 atomic_json(p/'COMPLETE.json',{'cells':len(cells),'status':'complete'})


def ext_eval(root,c,pc,bc,ec,bank,dev,job):
 arm=job[len('eval_'):];override=None
 if arm=='analog_frozen':source='variable_base';name='analog_base_frozen';choices=('latest',)
 elif arm=='q64_cross_app':source='q64_neural';name='q64_neural_cross_app';override='app';choices=('latest','selected')
 else:source=arm;name=arm;choices=('latest','selected')
 p=Path(root)/'evaluation'/job;p.mkdir(parents=True,exist_ok=True);g,critic,_=make_source(pc,dev);del g;nets,paths=load_clfs(root,pc,ec,bank,dev);lp=m.make_lpips(dev);coarse=grid();dense=grid(True);n=c['test_n'];full_ids=bank.samples('test',n,ec.sample_seed);dense_ids=[x[:c['dense_n']] if c['dense_n'] else x for x in full_ids]
 if c['pilot']:coarse=coarse[:2];dense=[]
 jobs=[(ck,'full',full_ids,coarse) for ck in choices]+[(ck,'dense',dense_ids,dense) for ck in choices if dense]
 if source in ARMS and ARMS[source][0] and override is None and not c['pilot']:
  jobs.extend((ck,'diagnostic',[v[:256] for v in full_ids],[(k,s) for k in (8,128,1056) for s in (-6,3,18)]) for ck in ('initial','latest','selected'))
 total=sum(len(a[3]) for a in jobs);count=0
 for choice,tag,ids,cells in jobs:
  net,ck,ckpath=load_ext(root,c,pc,dev,source,choice);st=ck['step'];dest=p/choice/tag;dest.mkdir(parents=True,exist_ok=True);sig={'config':c,'job':job,'source_arm':source,'checkpoint':choice,'step':st,'repeats':1 if tag=='diagnostic' else c['repeats'],'sha256':sha(ckpath),'classifiers':[sha(x) for x in paths],'ids':[x.tolist() for x in ids],'cells':[[k,s] for k,s in cells],'receiver_override':override};verify_immutable(dest/'manifest.json',sig)
  # Reuse only if selected and latest weights, including calibrated power, are bitwise identical.
  identical=False
  if choice=='selected':
   latest=ckload(Path(root)/'extension'/source/'latest.pt');identical=latest['step']==st and latest['model'].keys()==ck['model'].keys() and all(torch.equal(v,latest['model'][n]) for n,v in ck['model'].items());del latest
  other=p/'latest'/tag
  for k,s in cells:
   key=f'k{k:04d}_snr{s:+06.2f}'
   if not (dest/'cells'/f'{key}.csv').exists() and identical and (other/'COMPLETE.json').is_file():
    old=read(other/'manifest.json');assert old['ids']==sig['ids'] and old['cells']==sig['cells'] and old['step']==st and old['receiver_override']==override and old['classifiers']==sig['classifiers']
    target_dir=dest/'cells';target_dir.mkdir(exist_ok=True)
    for file in (other/'cells').glob(key+'_*'):
     to=target_dir/file.name
     if file.name.endswith('_usage.csv.gz'):
      df=pd.read_csv(file);df['checkpoint']='selected';atomic_csv(to,df)
     elif file.name.endswith('_confusion.json'):
      q=read(file)
      for row in q:row['checkpoint']='selected'
      atomic_json(to,q)
     elif not to.exists():
      try:os.link(file,to)
      except OSError:shutil.copy2(file,to)
    df=pd.read_csv(other/'cells'/f'{key}.csv');df['checkpoint']='selected';atomic_csv(target_dir/f'{key}.csv',df)
   if not (dest/'cells'/f'{key}.csv').exists():
    panel=c['panel_n'] if (tag=='full' and k in (8,128,1056) and s in (-6,3,18)) or c['pilot'] else 0
    condition(bank,nets,lp,'test',ids,[name],model_call(net,critic,override),k,s,1 if tag=='diagnostic' else c['repeats'],c['eval_batch'],dest/'cells',key,panel,{'experiment':'sionna_finite_alphabet','checkpoint':'base_frozen' if arm=='analog_frozen' else choice,'trained_steps':st,'common_base_steps':c['base_steps'] if source!='variable_base' else 0,'grid':tag,'snr_convention':'physical_esn0','cr':np.nan,'M':net.M})
   count+=1;atomic_json(p/'progress.json',{'step':count,'total':total,'phase':'evaluation','checkpoint':choice,'grid':tag})
  atomic_json(dest/'COMPLETE.json',{'cells':len(cells),'status':'complete','step':st});del net,ck;torch.cuda.empty_cache()
 atomic_json(p/'COMPLETE.json',{'cells':total,'status':'complete'})


def latency(root,c,pc,bc,ec,bank,dev):
 # One GPU for all comparisons, excluding metric/classifier; repeated warmups.
 p=Path(root)/'evaluation'/'latency';p.mkdir(parents=True,exist_ok=True);rows=[];ids=bank.samples('test',min(64,min(map(len,bank.ds['test']))),ec.sample_seed);x,y,d=bank.get('test',ids[0]);spec=[('variable_base','latest','analog_base_frozen',None)]+[(a,'latest',a,None) for a in ARMS]+[('q64_neural','latest','q64_neural_cross_app','app')]
 for a,choice,name,override in spec:
  net,ck,path=load_ext(root,c,pc,dev,a,choice)
  with torch.inference_mode():
   for k in (8,128,1056):
    for bs in (1,len(x)):
     fn=lambda:net(x[:bs],k,3.,d[:bs],rx_override=override)
     for _ in range(10):fn()
     vals=[];torch.cuda.synchronize()
     for _ in range(30):
      ev1=torch.cuda.Event(enable_timing=True);ev2=torch.cuda.Event(enable_timing=True);ev1.record();fn();ev2.record();ev2.synchronize();vals.append(ev1.elapsed_time(ev2))
     rows.append({'method':name,'step':ck['step'],'symbols':k,'actual_cbr':k/3072,'snr_db':3,'batch':bs,'mean_ms':float(np.mean(vals)),'p50_ms':float(np.median(vals)),'p95_ms':float(np.quantile(vals,.95)),'ms_per_image':float(np.mean(vals)/bs),'params':sum(v.numel() for v in net.parameters()),'gpu':torch.cuda.get_device_name(0),'checkpoint_sha256':sha(path),'includes':'encoder, mapping, Sionna AWGN, soft reconstruction, decoder; excludes classifier, metrics, CPU and disk'})
  del net,ck
 atomic_csv(p/'latency.csv',pd.DataFrame(rows));atomic_json(p/'COMPLETE.json',{'status':'complete'})


def preflight(root,c,dev):
 import sionna,torchvision,lpips,math
 from link import quantize,norm_points,init_points
 assert torch.cuda.is_available();assert str(sionna.__version__).startswith('2.2.'), 'Use prior working Sionna 2.2.x environment';print('ENV',torch.__version__,torchvision.__version__,sionna.__version__,torch.cuda.get_device_name(0),flush=True)
 from sionna.phy import config as phy_config
 phy_config.precision='single'
 metric=m.make_lpips(dev);x=torch.rand(2,3,32,32,device=dev)*2-1;d=torch.tensor([0,1],device=dev);g=m.Generator(CR=1.,rate_mode="paper_cbr").to(dev).eval();out=[]
 for a,(M,rx) in ARMS.items():
  net=Direct(g if a=='analog_joint' else __import__('copy').deepcopy(g),M,rx,c['chunk']).to(dev).eval();pred,info=net(x,128,-6,d,st=True);loss=(pred-x).square().mean();net.zero_grad(set_to_none=True);loss.backward();norms={p['name']:sum(float(v.grad.abs().sum()) for v in p['params'] if v.grad is not None) for p in net.groups()};assert all(np.isfinite(v) and v>0 for v in norms.values()),(a,norms);assert info['n_symbols']==256
  if not M:
   k=g.bottleneck*32;native=torch.randn_like
   try:
    torch.randn_like=lambda a,*args,**kwargs:torch.zeros_like(a);expected=g(x,'AWGN',torch.full((2,1),3.,device=dev),d,k=k);got=net.clean_teacher(x,3,d);assert torch.allclose(expected,got,atol=2e-5,rtol=1e-5),'Noiseless native parity failed'
   finally:torch.randn_like=native
   assert k==3072
   for ktest in (8,307,3072):
    with torch.no_grad():
     pp,qq=net(x,ktest,3.,d);assert qq['n_symbols']==len(x)*ktest and torch.isfinite(pp).all()
   no=torch.tensor(.5,device=dev);z=torch.zeros(65536,dtype=torch.complex64,device=dev);noise=net.awgn(z,no);assert abs(float(noise.abs().square().mean())-.5)<.02,'Sionna AWGN power failed'
  assert torch.isfinite(metric(pred.detach(),x)).all();out.append({'arm':a,'image_only_gradient_l1':norms,'n_symbols':256});del net,pred,loss
 atomic_json(Path(root)/'PREFLIGHT.json',{'passed':True,'torch':torch.__version__,'cuda':torch.version.cuda,'sionna':sionna.__version__,'gpu':torch.cuda.get_device_name(0),'checks':out});print('PREFLIGHT PASSED',flush=True)


def run(root,job,c,dev):
 if job=='prepare':prepare(root,c);return
 if job=='preflight':preflight(root,c,dev);return
 pc,bc,ec=configs(root,c);bank=Bank(root,c,dev);bank.install();m.seed_all(c['seed']);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 if job=='variable_base' or job.startswith('fit_') or (job.startswith('eval_') and not job.startswith('eval_paper_') and job!='eval_prefix_ood') or job=='latency':
  torch.backends.cuda.matmul.allow_tf32=c['tf32_extension'];torch.backends.cudnn.allow_tf32=c['tf32_extension']
 if job=='clean_eval':
  nets,_=load_clfs(root,pc,ec,bank,dev);out=Path(root)/'evaluation'/job;out.mkdir(parents=True,exist_ok=True);ae.clean_controls(pc,ec,bank.ds['test'],nets,bank.samples('test',c['test_n'],ec.sample_seed),dev,out);atomic_json(out/'COMPLETE.json',{'status':'complete'});return
 if job in CLFS or job in BASES or job==PAPER_JOB:train_paper(root,c,pc,bc,ec,bank,dev,job)
 elif job=='variable_base' or job.startswith('fit_'):fit(root,c,pc,ec,bank,dev,job[4:] if job.startswith('fit_') else job)
 elif job.startswith('eval_paper_') or job=='eval_prefix_ood':paper_eval(root,c,pc,bc,ec,bank,dev,job)
 elif job=='latency':latency(root,c,pc,bc,ec,bank,dev)
 elif job.startswith('eval_'):ext_eval(root,c,pc,bc,ec,bank,dev,job)
 else:raise ValueError(job)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--job',required=True);a=p.parse_args();root=Path(a.out).resolve();c=read(root/'config.json');assert c['code_sha']==code_sha();torch.set_num_threads(2);dev=torch.device('cpu' if a.job=='prepare' else 'cuda');assert dev.type=='cpu' or torch.cuda.is_available();run(root,a.job,c,dev)
