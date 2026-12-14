"""Read-only release evaluation orchestration; 5 physical GPUs, UUID binding."""
from common import *
import argparse,subprocess,concurrent.futures,signal,fcntl,traceback,zipfile,shutil
from inventory import inventory
STOP=False;PROCS=set()

def gpu_map():
 s=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.used','--format=csv,noheader,nounits'],text=True);rows={}
 for line in s.strip().splitlines():
  i,u,n,m=[x.strip() for x in line.split(',')];rows[int(i)]={'uuid':u,'name':n,'memory_used_mib':int(m)}
 s=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True);busy={line.split(',')[0].strip() for line in s.strip().splitlines() if ',' in line}
 return rows,busy

def set_stop(*_):
 global STOP;STOP=True
 for p in list(PROCS):
  try:p.terminate()
  except ProcessLookupError:pass

def execute(job,g,mp,cmd,out):
 if STOP:return
 p=Path(out)/'logs'/f'gpu{g}_{job.replace("/","_")}.log';p.parent.mkdir(parents=True,exist_ok=True)
 env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=mp[g]['uuid'],CUDA_DEVICE_ORDER='PCI_BUS_ID',PYTHONUNBUFFERED='1',MPLBACKEND='Agg',OMP_NUM_THREADS='2')
 status(out,job.replace('/','_'),state='running',gpu=g,command=cmd,log=str(p))
 with p.open('a') as f:
  f.write('\n'+str(cmd)+'\n');f.flush();proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=env,cwd=str(HERE));PROCS.add(proc)
  try:rc=proc.wait()
  finally:PROCS.discard(proc)
 status(out,job.replace('/','_'),state='complete_process' if rc==0 else 'failed',gpu=g,returncode=rc,log=str(p));print(job,'GPU',g,'exit',rc,flush=True)

def pack(out,include_private=False):
 out=Path(out);dest=out/'review_metrics.zip';tmp=out/'review_metrics.tmp.zip'
 # No checkpoints, no full-size raw sample arrays or face photos in compact review.
 with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for p in sorted(out.rglob('*')):
   if not p.is_file() or p.suffix not in ('.csv','.json','.md','.txt','.log','.gz'):continue
   rel=p.relative_to(out);ps=rel.parts
   if any(x in ps for x in ('cache','new_training','cells','sample_review','qualitative_review','direct_qualitative_review')):continue
   if 'previews' in ps or p.stat().st_size>30*2**20:continue
   if p.suffix=='.gz' and p.name not in ('sample_metrics.csv.gz','all_sample_metrics.csv.gz'):continue
   z.write(p,rel)
 os.replace(tmp,dest);print('Compact review:',dest,round(dest.stat().st_size/2**20,2),'MiB')
 dest_fig=out/'review_figures.zip';tmp_fig=out/'review_figures.tmp.zip'
 with zipfile.ZipFile(tmp_fig,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for p in sorted((out/'figures').rglob('*.png')):
   if 'direct_qualitative_review' not in p.parts:z.write(p,p.relative_to(out))
 os.replace(tmp_fig,dest_fig);print('Numeric figure review:',dest_fig,round(dest_fig.stat().st_size/2**20,2),'MiB')
 if include_private:
  dest=out/'review_private_images.zip';tmp=out/'review_private_images.tmp.zip'
  with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
   for p in sorted(out.rglob('*')):
    if not p.is_file() or p.suffix not in ('.jpg','.png','.json'):continue
    rel=p.relative_to(out);ps=rel.parts
    if 'qualitative_review' in ps or 'direct_qualitative_review' in ps:z.write(p,rel)
  os.replace(tmp,dest);print('Private image review (not cleared for public release):',dest,round(dest.stat().st_size/2**20,2),'MiB')

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',default='~/sclee/JSAC');p.add_argument('--out',default='~/sclee/JSAC/runs/release_eval_v1');p.add_argument('--stage',choices=['audit','all','paper','diagnostics','report','status','pack'],default='all');p.add_argument('--gpus',default='0,1,3,4,5');p.add_argument('--digits-data');p.add_argument('--digits-mascn-root');p.add_argument('--digits-paper-root');p.add_argument('--celeba-data');p.add_argument('--celeba-paper-root');p.add_argument('--extra-root',action='append',default=[]);p.add_argument('--samples-per-group',type=int);p.add_argument('--paper-repeats',type=int,default=3);p.add_argument('--panel-n',type=int,default=16);p.add_argument('--usage-n',type=int,default=256);p.add_argument('--panel-repeats',type=int,default=1);p.add_argument('--workers',type=int,default=2);p.add_argument('--accept-relocated-data',action='store_true');p.add_argument('--trusted-pt',action='store_true');p.add_argument('--train-missing-classifier',action='store_true');p.add_argument('--skip-extreme',action='store_true');p.add_argument('--include-private-images',action='store_true');p.add_argument('--assignment-line',type=int);a=p.parse_args();root=Path(a.workspace).expanduser().resolve();out=Path(a.out).expanduser().resolve()
 if not root.is_dir():raise FileNotFoundError(root)
 if out==root or any(out.is_relative_to(root/s) for s in SOURCES) or any(out.is_relative_to(root/'runs'/n) for n in ('celeba_padc_direct_long_v2','celeba_padc_direct_v1','celeba_h200_reconstruction_first_v1','celeba_sionna_transfer_v1','celeba_sionna_autoencoder_v1','celeba_sionna_uncoded_v1')):raise ValueError('Choose a new output directory, not any trained run')
 out.mkdir(parents=True,exist_ok=True)
 if a.stage=='status':
  for f in sorted((out/'status').glob('*.json')):
   d=read(f);print(d['job'],d['state'],'GPU',d.get('gpu','-'),d.get('reason',''),d.get('returncode',''))
  for n in ('digits_paper','celeba_paper','digits_extreme'):
   print(n,'completed cells',len(list((out/n/'cells').glob('*.csv.gz'))),'complete marker',(out/n/'COMPLETE.json').exists())
  for j in DIRECT_JOBS:print(j,'diagnostic panels',len(list((out/'direct'/j/'sample_review').rglob('sample_metrics.csv'))),'verified usage cells',len(list((out/'direct'/j/'symbol_usage').rglob('counts.csv'))))
  print('Review ZIP:',(out/'review_metrics.zip').is_file());return
 if a.stage=='pack':pack(out,a.include_private_images);return
 if a.stage=='report':
  from report import report;report(root,out);pack(out,a.include_private_images);return
 lock=(out/'launcher.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if a.stage in ('audit','all','paper'):
  assets=inventory(root,out/'inventory',a.extra_root)
 else:assets={}
 if a.stage=='audit':return
 gpus=tuple(map(int,a.gpus.split(',')))
 if gpus!=ALLOWED_GPUS:raise ValueError('This package uses exactly physical GPU 0,1,3,4,5 (never 2,6,7).')
 if a.paper_repeats<1 or a.panel_n<1 or a.usage_n<1 or a.panel_repeats<1:raise ValueError('Invalid sample or repeat count')
 mp,busy=gpu_map();queues={g:[] for g in gpus};py=sys.executable
 def path(key):
  val=getattr(a,key)
  return Path(val).expanduser().resolve() if val else unique_path(assets.get(key,[]),key)
 def paper_cmd(dataset,extreme=False):
  name='digits_extreme' if extreme else dataset+'_paper';target=out/name
  try:
   data=path('digits_data' if dataset=='digits' else 'celeba_data');ck=path('digits_paper_root' if dataset=='digits' else 'celeba_paper_root');cmd=[py,'-u',str(HERE/'paper_eval.py'),'--data',str(data),'--paper-root',str(ck),'--out',str(target),'--workers',str(a.workers),'--repeats',str(a.paper_repeats)]
   if dataset=='digits':cmd+=['--digit-root',str(path('digits_mascn_root'))]
   if a.samples_per_group:cmd+=['--samples-per-group',str(a.samples_per_group)]
   if a.accept_relocated_data:cmd+=['--accept-relocated-data']
   if a.trusted_pt:cmd+=['--trusted-pt']
   if a.train_missing_classifier:cmd+=['--train-missing-classifier']
   if extreme:cmd+=['--extreme']
   return name,cmd
  except Exception as e:status(out,name,state='BLOCKED_ASSETS',reason=str(e));print(name,'BLOCKED:',e,flush=True);return None
 if a.stage in ('paper','all'):
  for g,ds in [(0,'digits'),(1,'celeba')]:
   q=paper_cmd(ds)
   if q:queues[g].append(q)
  if not a.skip_extreme:
   q=paper_cmd('digits',True)
   if q:queues[0].append(q)
 if a.stage in ('diagnostics','all'):
  for g,jobs in [(3,('q16_neural','q64_app')),(4,('q64_neural','q128_neural')),(5,('q256_neural','analog_joint'))]:
   for j in jobs:
    cmd=[py,'-u',str(HERE/'direct_audit.py'),'--workspace',str(root),'--out',str(out/'direct'/j),'--job',j,'--panel-n',str(a.panel_n),'--usage-n',str(a.usage_n),'--panel-repeats',str(a.panel_repeats)]
    if a.assignment_line is not None:cmd+=['--assignment-line',str(a.assignment_line)]
    queues[g].append(('direct/'+j,cmd))
 for g,qs in queues.items():
  if qs and (g not in mp or 'H200' not in mp[g]['name'] or mp[g]['uuid'] in busy or mp[g]['memory_used_mib']>1024):
   raise RuntimeError(f'GPU {g} missing, not H200, or occupied. Never kill another job. {mp.get(g)}')
 signal.signal(signal.SIGTERM,set_stop);signal.signal(signal.SIGINT,set_stop)
 for g,qs in queues.items():
  for j,cmd in qs:status(out,j.replace('/','_'),state='queued',gpu=g,command=cmd)
 def work(g,qs):
  for j,cmd in qs:
   if STOP:return
   execute(j,g,mp,cmd,out)
 with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
  fs=[ex.submit(work,g,qs) for g,qs in queues.items() if qs]
  for f in concurrent.futures.as_completed(fs):f.result()
 if STOP:return
 from report import report;report(root,out)
 # A completed process is not the same as full experimental evidence.
 checks={p.stem:read(p) for p in (out/'status').glob('*.json')};atomic_json(out/'RUN_STATUS.json',{'jobs':checks,'note':'Inspect each COMPLETE.json and missing.json; blocked jobs do not imply completed research. No uploads.'});pack(out,a.include_private_images)
if __name__=='__main__':main()
