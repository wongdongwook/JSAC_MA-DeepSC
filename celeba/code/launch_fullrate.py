"""Launch 7 isolated physical GPU workers; never use GPU 0. Resume with same config."""
import argparse, os, sys, subprocess, json, time, threading
from pathlib import Path
import fullrate as f

HERE=Path(__file__).resolve().parent

def gpu_map(ids):
 raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.total,memory.free','--format=csv,noheader'],text=True)
 m={}
 for row in raw.splitlines():
  i,uid,*rest=[x.strip() for x in row.split(',')];m[int(i)]=uid
  if int(i) in ids: print('Selected physical GPU',i,uid,', '.join(rest),flush=True)
 if not set(ids)<=set(m):raise ValueError('Requested physical GPU(s) absent')
 return m

def status(root):
 c=f.config(root);print('Run:',root,'| epochs',c['epochs'],'| batch',c['batch']);cache=root/'cache'/'READY.json';print('Data ready:',cache.is_file())
 if cache.exists():print('Data split:',{k:v for k,v in json.loads(cache.read_text()).items() if k.endswith('_n')})
 for i,a in enumerate(f.ARMS,1):
  done=[];active=[];ev=[]
  for cr in c['crs']:
   p=f.arm_dir(root,a,cr)
   if (p/'final.pt').exists() and (p/'COMPLETE.json').exists():done.append(cr)
   elif (p/'train_loss.csv').exists():
    try:
     d=f.pd.read_csv(p/'train_loss.csv');active.append((cr,int(d.iloc[-1].step),int(d.iloc[-1].epoch)))
    except Exception:active.append((cr,'log pending'))
   if (root/'evaluation'/a/f'cr_{cr:.3f}'/'COMPLETE.json').exists():ev.append(cr)
  print(f'GPU {i} {a:25s} trained {len(done)}/9 {done}; eval {len(ev)}/9; active {active}',flush=True)
 print('Shared baseline train:',sum((f.base_dir(root,n)/'final.pt').is_file() for n,_,_ in f.BASE_TASKS),'/',len(f.BASE_TASKS))

def launch(root,ids,stages,m):
 logs=root/'logs';logs.mkdir(exist_ok=True);errors=[];mutex=threading.Lock()
 def worker(gpu,seq):
  env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=m[gpu],PYTHONUNBUFFERED='1',MPLBACKEND='Agg',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
  for stage,role in seq:
   label=f'gpu{gpu}_{stage}'+('_'+role if role else '');path=logs/(label+'.log');cmd=[sys.executable,'-u',str(HERE/'fullrate.py'),'--run',str(root),'--stage',stage,'--gpu',str(gpu)]+(['--role',role] if role else [])
   print('START',label,'->',path,flush=True)
   with path.open('a',buffering=1) as out:
    out.write('\n=== '+time.strftime('%Y-%m-%d %H:%M:%S')+' '+str(cmd)+' ===\n');rc=subprocess.call(cmd,env=env,cwd=HERE,stdout=out,stderr=subprocess.STDOUT)
   print('END',label,'exit',rc,flush=True)
   if rc:
    with mutex:errors.append((label,rc,str(path)))
    break
 threads=[threading.Thread(target=worker,args=(g,stages[g])) for g in ids if stages.get(g)]
 for t in threads:t.start()
 for t in threads:t.join()
 if errors:raise RuntimeError('Failed workers (others completed their own jobs): '+str(errors))

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',help='CelebA dataset root, required for a NEW run');p.add_argument('--out',default='runs/celeba_h200_fullrate_bs64');p.add_argument('--gpus',default='1,2,3,4,5,6,7');p.add_argument('--stage',choices=['all','prepare','classifiers','train','baselines','evaluate','report','status'],default='all');p.add_argument('--batch',type=int,default=64);p.add_argument('--classifier-batch',type=int,default=128);p.add_argument('--eval-batch',type=int,default=64);p.add_argument('--epochs',type=int,default=20);p.add_argument('--classifier-epochs',type=int,default=15);p.add_argument('--precision',choices=['fp32','bf16'],default='fp32');p.add_argument('--gpu-cache',choices=['auto','on','off'],default='auto');p.add_argument('--workers',type=int,default=8);p.add_argument('--checkpoint-steps',type=int,default=1000);p.add_argument('--log-steps',type=int,default=100);p.add_argument('--repeats',type=int,default=3);p.add_argument('--seed',type=int,default=20261201);p.add_argument('--profile',choices=['full','pilot'],default='full');p.add_argument('--no-lpips',action='store_true');p.add_argument('--keep-optimizer',action='store_true');p.add_argument('--arms-only',action='store_true',help='Skip shared baselines explicitly; not full paper comparison');p.add_argument('--partial',action='store_true',help='Provisional report only');a=p.parse_args();root=Path(a.out).resolve();ids=[int(s) for s in a.gpus.split(',')];assert ids and len(ids)==len(set(ids)) and all(1<=i<=7 for i in ids),'GPU 0 is reserved; use physical IDs 1..7 only'
 if min(a.batch,a.classifier_batch)<2 or min(a.eval_batch,a.epochs,a.classifier_epochs,a.repeats,a.workers,a.checkpoint_steps,a.log_steps)<1:raise ValueError('Invalid hyperparameters')
 if a.data:c=f.init(root,a)
 else:
  if not (root/'config.json').exists():p.error('--data required for new run')
  c=f.config(root);print('Resuming stored immutable configuration. Hyperparameter flags are used only with --data.',flush=True)
 if a.stage=='status':status(root);return
 if a.stage=='report':
  import report;report.report(root,a.partial,not a.arms_only);return
 if a.stage in ('all','prepare'):f.prepare(root,c)
 if a.stage=='prepare':return
 if a.stage=='all' and sorted(ids)!=list(range(1,8)):raise ValueError('Full all-stage execution needs GPUs 1..7. Use individual stages to resume a subset.')
 m=gpu_map(ids)
 if a.stage=='all' and c['lpips']:
  # Check/download the real metric weights before days of training, once, on CPU.
  print('Preflight: pretrained LPIPS on CPU (no GPU 0 use)',flush=True)
  env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
  subprocess.check_call([sys.executable,'-c','import torch, madeepsc as m; p=m.make_lpips(torch.device("cpu")); print("LPIPS pretrained weights ready")'],cwd=HERE,env=env)
 if a.stage in ('all','classifiers'):
  roles={g:[] for g in ids};roles[ids[0]].append(('classifier','teacher'));roles[ids[1] if len(ids)>1 else ids[0]].append(('classifier','evaluator'));launch(root,ids,roles,m)
 if a.stage=='classifiers':return
 if a.stage=='all':
  seq=[('train-arm',None)]+([] if a.arms_only else [('train-baselines',None)])+[('eval-arm',None)]
  launch(root,ids,{g:seq for g in ids},m)
  if not a.arms_only:launch(root,ids,{g:[('eval-baselines',None)] for g in ids},m)
  import report;report.report(root,False,not a.arms_only)
 elif a.stage=='train':launch(root,ids,{g:[('train-arm',None)] for g in ids},m)
 elif a.stage=='baselines':launch(root,ids,{g:[('train-baselines',None)] for g in ids},m)
 elif a.stage=='evaluate':
  launch(root,ids,{g:[('eval-arm',None)] for g in ids},m)
  if not a.arms_only:launch(root,ids,{g:[('eval-baselines',None)] for g in ids},m)
  if sorted(ids)==list(range(1,8)):
   import report;report.report(root,a.partial,not a.arms_only)
if __name__=='__main__':main()
