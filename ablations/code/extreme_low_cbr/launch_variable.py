"""Full adaptive-rate experiment launcher. GPU physical IDs 1--7 only."""
import argparse, os, sys, subprocess, threading, time, json
from pathlib import Path
import variable as v
import fullrate as f
HERE=Path(__file__).resolve().parent

def gpu_map(ids,allow_busy=False):
 raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.total,memory.used','--format=csv,noheader'],text=True);m={}
 for line in raw.splitlines():
  i,u,*rest=[s.strip() for s in line.split(',')];m[int(i)]=u
  if int(i) in ids:print('Physical GPU',i,u,', '.join(rest),flush=True)
 if not set(ids)<=set(m):raise ValueError('Requested GPU missing')
 if not allow_busy:
  ps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
  busy=[x for x in ps.splitlines() if x.split(',')[0].strip() in {m[i] for i in ids}]
  if busy:raise RuntimeError('Selected GPU(s) already have compute processes; old jobs are NOT stopped automatically. Inspect nvidia-smi first. '+str(busy))
 return m

def status(root,c):
 print('Run',root,'| steps',c['steps'],'| G updates',c['steps']//5,'| batch',c['batch'],'| rates',[(k,round(k/384,6)) for k in c['rate_units']]);print('Data ready:',(root/'cache'/'READY.json').exists())
 for role in ('teacher','evaluator'):print(role,'complete:',(f.classifier_path(root,role)/'final.pt').exists())
 for gpu,job in v.jobs(c).items():
  kinds=('mascn',) if job['kind']=='mascn' else ('mdan','codec')
  for k in kinds:
   p=v.task_dir(root,job,k);total=v.total_steps(c,k);step=0
   if (p/'COMPLETE.json').exists():step=json.loads((p/'COMPLETE.json').read_text())['step']
   elif (p/'train_loss.csv').exists():
    try:step=int(f.pd.read_csv(p/'train_loss.csv').iloc[-1].step)
    except Exception:pass
   timing=''
   if (p/'progress.json').exists():
    a=json.loads((p/'progress.json').read_text());step=a['step'];eta=a['estimated_remaining_with_validation_hours'];timing=f" | {a['phase']} | {a['train_steps_per_second']:.2f} it/s | ETA ~{eta:.1f} h" if eta is not None else f" | {a['phase']} | ETA pending"
   print(f'GPU {gpu}: {job["name"]:34s} {k:6s} {step:7d}/{total} ({100*step/total:5.1f}%) G/opt={step if k=="codec" else step//5}; eval={ (root/"evaluation"/job["name"]/"COMPLETE.json").exists()}{timing}')

def launch(root,ids,seq,m,until=None):
 logs=root/'logs';logs.mkdir(exist_ok=True);errors=[];mutex=threading.Lock()
 def worker(g):
  env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=m[g],PYTHONUNBUFFERED='1',MPLBACKEND='Agg',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
  for stage,role in seq.get(g,[]):
   label=f'gpu{g}_{stage}'+('_'+role if role else '');path=logs/(label+'.log');cmd=[sys.executable,'-u',str(HERE/'variable.py'),'--run',str(root),'--stage',stage,'--gpu',str(g)]
   if role:cmd+=['--role',role]
   if until is not None and stage=='train':cmd+=['--until-step',str(until)]
   print('START',label,'->',path,flush=True)
   with path.open('a',buffering=1) as out:
    out.write('\n=== '+time.strftime('%Y-%m-%d %H:%M:%S')+' '+str(cmd)+' ===\n');rc=subprocess.call(cmd,env=env,cwd=HERE,stdout=out,stderr=subprocess.STDOUT)
   print('END',label,'exit',rc,flush=True)
   if rc:
    with mutex:errors.append((label,rc,str(path)))
    break
 ts=[threading.Thread(target=worker,args=(g,)) for g in ids if seq.get(g)]
 for t in ts:t.start()
 for t in ts:t.join()
 if errors:raise RuntimeError('Worker errors (other jobs preserved): '+str(errors))

def parser():
 p=argparse.ArgumentParser();p.add_argument('--data');p.add_argument('--out',default='runs/celeba_h200_variable_lowrate_v1');p.add_argument('--gpus',default='1,2,3,4,5,6,7');p.add_argument('--stage',choices=['all','prepare','classifiers','train','evaluate','report','live-report','status'],default='all');p.add_argument('--steps',type=int,default=400000);p.add_argument('--baseline-steps',type=int,default=0);p.add_argument('--until-step',type=int);p.add_argument('--batch',type=int,default=64);p.add_argument('--classifier-batch',type=int,default=128);p.add_argument('--classifier-epochs',type=int,default=15);p.add_argument('--eval-batch',type=int,default=64);p.add_argument('--lr',type=float,default=1e-4);p.add_argument('--arm-a',choices=list(f.ARMS),default='03_no_task');p.add_argument('--arm-b',choices=list(f.ARMS),default='06_frozen_curriculum');p.add_argument('--gpu7',choices=['separate','original'],default='separate');p.add_argument('--task-start',type=int,default=100000);p.add_argument('--task-ramp',type=int,default=200000);p.add_argument('--rate-units',default=','.join(map(str,v.UNITS)));p.add_argument('--sampling',choices=['low_focus','uniform'],default='low_focus');p.add_argument('--low-cut',type=int,default=24);p.add_argument('--low-mass',type=float,default=.60);p.add_argument('--snr-policy',choices=['uniform','curriculum'],default='uniform');p.add_argument('--noise-convention',choices=['repo','physical'],default='repo');p.add_argument('--precision',choices=['fp32','bf16'],default='fp32');p.add_argument('--gpu-cache',choices=['auto','on','off'],default='auto');p.add_argument('--workers',type=int,default=8);p.add_argument('--checkpoint-steps',type=int,default=2000);p.add_argument('--log-steps',type=int,default=250);p.add_argument('--live-interval',type=int,default=10000);p.add_argument('--sweep-interval',type=int,default=25000);p.add_argument('--live-per-group',type=int,default=16);p.add_argument('--repeats',type=int,default=3);p.add_argument('--seed',type=int,default=20261201);p.add_argument('--profile',choices=['full','pilot'],default='full');p.add_argument('--no-lpips',action='store_true');p.add_argument('--allow-busy',action='store_true');p.add_argument('--partial',action='store_true');return p

def main():
 p=parser();a=p.parse_args();root=Path(a.out).resolve();ids=[int(s) for s in a.gpus.split(',')];assert ids and len(set(ids))==len(ids) and all(1<=i<=7 for i in ids),'Physical GPU 0 is reserved'
 if a.until_step is not None and (a.until_step<=0 or a.until_step%5):raise ValueError('until-step must be a positive multiple of 5')
 if a.data:c=v.init(root,a)
 else:
  if not (root/'config.json').exists():p.error('--data is required for a new run')
  c=v.config(root);print('Using saved immutable config; pass --data with identical settings for creation/check. --until-step may be changed safely.',flush=True)
 if a.stage=='status':status(root,c);return
 if a.stage=='live-report':
  import report_variable as rep;rep.live_report(root,c);return
 if a.stage=='report':
  import report_variable as rep;rep.report(root,c,a.partial);return
 if a.stage in ('all','prepare'):f.prepare(root,c)
 if a.stage=='prepare':return
 if a.stage=='all' and sorted(ids)!=list(range(1,8)):raise ValueError('All requires GPUs 1..7; individual train/evaluate stages support subsets.')
 with f.lock(root/'launcher.lock'):
  m=gpu_map(ids,a.allow_busy)
  if a.stage in ('all','classifiers'):
   roles={g:[] for g in ids};roles[ids[0]].append(('classifier','teacher'));roles[ids[1] if len(ids)>1 else ids[0]].append(('classifier','evaluator'));launch(root,ids,roles,m)
  if a.stage=='classifiers':return
  if a.stage in ('all','train'):
   if a.stage=='all' and c['lpips']:
    print('Preflight real LPIPS on CPU before long training',flush=True);env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2');subprocess.check_call([sys.executable,'-c','import torch,madeepsc as m; m.make_lpips(torch.device("cpu")); print("LPIPS ready")'],cwd=HERE,env=env)
   launch(root,ids,{g:[('train',None)] for g in ids},m,a.until_step)
   if a.stage=='train' or (a.until_step is not None and a.until_step<max(c['steps'],c['baseline_steps'])):
    import report_variable as rep;rep.live_report(root,c);return
  if a.stage in ('all','evaluate'):
   launch(root,ids,{g:[('evaluate',None)] for g in ids},m)
   import report_variable as rep;rep.report(root,c,a.partial or sorted(ids)!=list(range(1,8)))

if __name__=='__main__':main()
