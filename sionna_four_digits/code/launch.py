"""H200 dynamic DAG scheduler. Single GPU per independent task. Source paths read only."""
from settings import *
import argparse,subprocess,fcntl,signal,shlex,sys,os,time
OUT='runs/fourdigits_variable_v2';DATA_LINK='https://drive.google.com/drive/folders/1joqfCtRxitmrTZao49smzVnLT_6FSNRQ?usp=sharing'

def discover(workspace):
 found=[];mascn=[];baselines=[]
 for dp,ds,fs in os.walk(workspace,followlinks=False):
  p=Path(dp);ds[:]=[d for d in ds if not d.startswith('.') and d not in ('__pycache__','site-packages','img_align_celeba','images','cells','weights_release','data','logs') and not (p/d).is_relative_to(HERE)]
  if all(f'{d}_{s}.pt' in fs for d in DOMAINS for s in ('train','test')):found.append(str(p));ds[:]=[]
  if 'last_requested_config.json' in fs and (p/'checkpoints').is_dir():
   try:
    c=read(p/'last_requested_config.json')['config']
    if c.get('rate_mode')=='repo' and c.get('conv_dim')==64 and c.get('epochs')==100 and c.get('recipe','repo100')=='repo100':mascn.append(str(p))
   except Exception:pass
  if 'train_config.json' in fs and (p/'checkpoints').is_dir():
   try:
    if read(p/'train_config.json').get('dataset')=='digits':baselines.append(str(p))
   except Exception:pass
 return {'datasets':sorted(set(found)),'legacy_mascn_roots':sorted(set(mascn)),'legacy_baseline_roots':sorted(set(baselines))}

def gpu_map(gpus):
 out=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],text=True);mp={}
 for row in out.strip().splitlines():
  a,b,c=[v.strip() for v in row.split(',')];mp[int(a)]=(b,int(c))
 app=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True).splitlines();busy={line.split(',')[0].strip() for line in app if ',' in line}
 for g in gpus:
  if g not in mp:raise RuntimeError(f'GPU {g} not found')
  if mp[g][0] in busy or mp[g][1]>512:raise RuntimeError(f'GPU {g} occupied: {mp[g]}. Specify free GPUs only; no process will be killed.')
 return {g:mp[g][0] for g in gpus}

def read_status(root,j):
 p=Path(root)/'status'/f'{j}.json';return read(p) if p.exists() else {'state':'pending'}

def show(root):
 if not (root/'config.json').exists():print('Waiting for initial config / dataset discovery; inspect launcher log.');return
 c=read(root/'config.json');plan=jobs(c);states={j:read_status(root,j) for j in plan};print('Run:',root,'|',c['recipe'],'| base',c['base_steps'],'+ branches',c['joint_steps'],'| done',sum(v['state']=='complete' for v in states.values()),'/',len(plan),flush=True)
 for j,d in states.items():
  p=ckpath(root,j)/'progress.json';progress={}
  if j in CLFS:
   matches=list((Path(root)/'paper_mascn'/'accuracy_eval'/'classifiers').glob(f'*/{j[len("classifier_"):]}/progress.json'));p=matches[0] if len(matches)==1 else p
  if p.exists():progress=read(p)
  step=progress.get('step');total=progress.get('total');pct=f'{step}/{total} ({100*step/total:.1f}%)' if step is not None and total else ''
  print(f'{j:27s} {d["state"]:15s} GPU {d.get("gpu","-")} {pct} {progress.get("phase","")} {progress.get("checkpoint","")} '+(f'selected={progress["selected_step"]}' if 'selected_step' in progress else ''))
 print('PREFLIGHT:',(Path(root)/'PREFLIGHT.json').exists(),'| report:',(Path(root)/'review_metrics.zip').exists(),'| ALL COMPLETE:',(Path(root)/'RUN_COMPLETE.json').exists())

def main():
 p=argparse.ArgumentParser();p.add_argument('--workspace',default='~/sclee/JSAC');p.add_argument('--out',default=OUT);p.add_argument('--gpus',default='0,1,2,3,4,5,6,7');p.add_argument('--stage',choices=('all','audit','status','report','preflight','live-report'),default='all');p.add_argument('--data');p.add_argument('--download-data',action='store_true');p.add_argument('--import-mascn');p.add_argument('--import-baselines');p.add_argument('--accept-legacy-relocated',action='store_true');p.add_argument('--recipe',choices=('paper20',));p.add_argument('--reuse-from');p.add_argument('--base-steps',type=int);p.add_argument('--joint-steps',type=int);p.add_argument('--batch',type=int);p.add_argument('--eval-batch',type=int);p.add_argument('--test-n',type=int);p.add_argument('--repeats',type=int);p.add_argument('--dense-n',type=int);p.add_argument('--task-weight',type=float);p.add_argument('--edit-every',type=int);p.add_argument('--trusted-pt',action='store_true');p.add_argument('--no-gpu-cache',action='store_true');p.add_argument('--no-tf32-extension',action='store_true');p.add_argument('--pilot',action='store_true');a=p.parse_args();ws=Path(a.workspace).expanduser().resolve();root=Path(a.out).expanduser().resolve() if Path(a.out).is_absolute() else (ws/a.out).resolve();cp=root/'config.json'
 if a.stage=='status':show(root);return
 if a.stage=='audit':print(json.dumps(discover(ws),indent=2));return
 if a.stage=='live-report':
  from report import training_report
  dest=root/'live_report';dest.mkdir(parents=True,exist_ok=True);training_report(root,dest);print(dest);return
 if a.stage=='report':
  from report import report
  report(root);return
 root.mkdir(parents=True,exist_ok=True);lock=(root/'launcher.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 overrides={k:getattr(a,k) for k in ('recipe','base_steps','joint_steps','batch','eval_batch','test_n','repeats','dense_n','task_weight','edit_every') if getattr(a,k) is not None}
 for k in ('import_mascn','import_baselines','reuse_from'):
  if getattr(a,k):overrides[k]=str(Path(getattr(a,k)).expanduser().resolve())
 if a.import_mascn or a.import_baselines:raise ValueError('Fixed-CR legacy checkpoints cannot be imported into variable paper-v2. Use --reuse-from only for data/classifiers.')
 if a.data:overrides['data']=str(Path(a.data).expanduser().resolve())
 if a.trusted_pt:overrides['trusted_pt']=True
 if a.accept_legacy_relocated:overrides['accept_legacy_relocated']=True
 if a.no_gpu_cache:overrides['gpu_cache']=False
 if a.no_tf32_extension:overrides['tf32_extension']=False
 if a.pilot:overrides['pilot']=True
 if cp.exists():
  c=read(cp);assert c['code_sha']==code_sha(),'Code changed; use a new output directory';assert all(c.get(k)==v for k,v in overrides.items()),'Immutable config changed; use a new output directory'
 else:
  c={**DEFAULTS,'import_mascn':None,'import_baselines':None,'accept_legacy_relocated':False,'reuse_from':None,**overrides}
  if c['pilot']:
   if c['import_mascn'] or c['import_baselines']:raise ValueError('Pilot is independent, cannot import full weights')
   c.update(paper_epochs=1,baseline_epochs=1,classifier_epochs=1,base_steps=2,joint_steps=2,paper_batch=4,batch=4,eval_batch=4,test_n=4,repeats=1,dense_n=4,val_n=2,panel_n=2,phy_warmup=2)
  else:
   if c['import_mascn'] and a.recipe is None:c['recipe']='repo100'
   if c['import_mascn'] and c['recipe']!='repo100':raise ValueError('Existing Colab MASCN can only be imported into repo100 recipe')
   c['paper_epochs']=100 if c['recipe']=='repo100' else 20
  found=discover(ws);atomic_json(root/'asset_inventory.json',found)
  if not c.get('data'):
   if len(found['datasets'])==1:c['data']=found['datasets'][0]
   elif not found['datasets'] and a.download_data:
    dest=ws/'datasets'/'FourDigits_original';dest.mkdir(parents=True,exist_ok=True);print('Downloading official repository Four Digits folder:',DATA_LINK,flush=True);subprocess.run([sys.executable,'-m','gdown','--folder',DATA_LINK,'-O',str(dest)],check=True);found=discover(ws);c['data']=str(unique_path(found['datasets'],'official Four Digits .pt folder'))
   else:raise RuntimeError(f'Four Digits data not uniquely found: {found}. Pass --data /path/to/8_pt_files, or --download-data if missing. See README for Colab transfer.')
  for d in DOMAINS:
   for s in ('train','test'):assert (Path(c['data'])/f'{d}_{s}.pt').is_file(),f'Missing {d}_{s}.pt under {c["data"]}'
  for k in ('data','import_mascn','import_baselines','reuse_from'):
   if c.get(k):
    q=Path(c[k]);assert q!=root and q not in root.parents and root not in q.parents,'Output must be separate from inputs'
  assert all(c[k]>0 for k in ('base_steps','joint_steps','batch','eval_batch','repeats','edit_every')) and c['test_n']>=0 and c['dense_n']>=0 and c['task_weight']>=0
  c.update(version=VERSION,code_sha=code_sha());atomic_json(cp,c)
 gpus=tuple(map(int,a.gpus.split(',')));assert gpus and len(set(gpus))==len(gpus) and all(0<=g<=7 for g in gpus)
 mp=gpu_map(gpus);(root/'logs').mkdir(exist_ok=True);plan=jobs(c);atomic_json(root/'job_plan.json',plan)
 # Use existing interpreter exactly; don't reinstall environments. CPU preparation is atomic.
 env={**os.environ,'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','PYTHONUNBUFFERED':'1'};env.pop('CUDA_VISIBLE_DEVICES',None)
 def cmd(j):return [sys.executable,'-u',str(HERE/'worker.py'),'--out',str(root),'--job',j]
 def one(j,g=None):
  e={**env,'CUDA_VISIBLE_DEVICES':'' if g is None else mp[g]};log=root/'logs'/f'{j}.log';print('START',j,'GPU',g,flush=True)
  with log.open('a') as f:rc=subprocess.call(cmd(j),env=e,stdout=f,stderr=subprocess.STDOUT)
  if rc:raise RuntimeError(f'{j} exited {rc}; see {log}')
 one('prepare')
 if not (root/'PREFLIGHT.json').exists() or a.stage=='preflight':one('preflight',gpus[0]);assert read(root/'PREFLIGHT.json')['passed']
 if a.stage=='preflight':return
 pending=[j for j in plan if read_status(root,j)['state']!='complete'];done=set(plan)-set(pending);failed=set();running={};stop=False
 def request_stop(*_):
  nonlocal stop
  stop=True;print('STOP requested; children will be terminated. Resume from last atomic checkpoint.',flush=True)
 signal.signal(signal.SIGINT,request_stop);signal.signal(signal.SIGTERM,request_stop)
 while pending or running:
  for g,(j,proc,log) in list(running.items()):
   rc=proc.poll()
   if rc is None:continue
   log.close();running.pop(g);state='complete' if rc==0 else 'failed';status(root,j,state=state,gpu=g,returncode=rc);print('END',j,g,rc,flush=True);(done if rc==0 else failed).add(j)
  if stop:
   for j,proc,log in running.values():proc.terminate()
   for g,(j,proc,log) in running.items():proc.wait();log.close();status(root,j,state='paused',gpu=g,returncode=proc.returncode)
   return
  for j in pending[:]:
   if set(plan[j])&failed:pending.remove(j);failed.add(j);status(root,j,state='blocked_dependency',gpu='-',dependencies=plan[j])
  for g in gpus:
   if g in running:continue
   j=next((j for j in pending if set(plan[j])<=done),None)
   if j is None:continue
   pending.remove(j);log=(root/'logs'/f'{j}.log').open('a');proc=subprocess.Popen(cmd(j),env={**env,'CUDA_VISIBLE_DEVICES':mp[g]},stdout=log,stderr=subprocess.STDOUT);running[g]=(j,proc,log);status(root,j,state='running',gpu=g,pid=proc.pid);print('START',j,'GPU',g,flush=True)
  if pending and not running:raise RuntimeError(f'Unresolved dependencies {pending}')
  if running:time.sleep(3)
 from report import report
 report(root)
 if not failed and len(done)==len(plan):atomic_json(root/'RUN_COMPLETE.json',{'status':'complete','jobs':len(done),'config_sha256':sha(cp)});print('ALL COMPLETE',flush=True)
 else:raise RuntimeError(f'Partial results saved; failed or blocked jobs: {sorted(failed)}. See logs. Rerun same command after fixing cause.')
if __name__=='__main__':main()
