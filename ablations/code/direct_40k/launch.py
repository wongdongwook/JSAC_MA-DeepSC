"""Launch six independent jobs on physical GPU UUIDs; no existing job is killed."""
import argparse,fcntl,os,signal,subprocess,sys,threading,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from joint_common import *
HERE=Path(__file__).resolve().parent
OUT='runs/celeba_padc_direct_v1'
children=set();lock=threading.Lock();stop=False

def signal_stop(*_):
    global stop;stop=True
    with lock:
        for p in children:
            if p.poll() is None:p.terminate()

def gpu_map(needed):
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader,nounits'],text=True).splitlines();mp={int(x.split(',')[0]):x.split(',')[1].strip() for x in rows if ',' in x}
    if not all(g in mp for g in needed):raise RuntimeError('Requested physical GPU indices unavailable')
    rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True).splitlines();busy=[(g,r) for g in needed for r in rows if ',' in r and r.split(',')[0].strip()==mp[g]]
    if busy:raise RuntimeError(f'GPU(s) occupied: {busy}. No existing processes were killed.')
    return mp

def run(root,gpu,mp,action,job=None,extra=()):
    if stop:return
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=mp[gpu],PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg');env.setdefault('OMP_NUM_THREADS','2');env.setdefault('MKL_NUM_THREADS','2')
    cmd=[sys.executable,'-u',str(HERE/'worker.py'),'--out',str(root),'--action',action]+(['--job',job] if job else [])+list(extra);pth=root/'logs'/f'gpu{gpu}_{action}_{job or "preflight"}.log';pth.parent.mkdir(exist_ok=True,parents=True)
    print('START GPU',gpu,action,job,pth,flush=True)
    with pth.open('a') as f:
        f.write('\n'+time.strftime('%F %T')+' '+str(cmd)+'\n');f.flush()
        with lock:
            if stop:return
            proc=subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,cwd=HERE);children.add(proc)
        try:rc=proc.wait()
        finally:
            with lock:children.discard(proc)
    if rc!=0 and not stop:raise RuntimeError(f'GPU {gpu} {action} {job} exited {rc}; see {pth}')
    print('END GPU',gpu,action,job,'rc',rc,flush=True)

def status(root):
    c=read(root/'config.json');print('Run:',root,'| steps:',c['steps'],'batch:',c['batch'],'| preflight:',(root/'PREFLIGHT.json').exists())
    for g,j in zip(GPUS,JOBS):
        p=root/j;d=read(p/'status.json') if (p/'status.json').is_file() else {};f=read(p/'FIT_COMPLETE.json') if (p/'FIT_COMPLETE.json').is_file() else {};step=d.get('step',0);speed=d.get('updates_per_second',0);state='complete' if f else d.get('state','pending/initializing');done=[q.parent.name for q in p.glob('test_*/EVAL_COMPLETE.json')];partial=[(q.name,len(list(q.glob('*/*.csv')))) for q in p.glob('test_*') if not (q/'EVAL_COMPLETE.json').is_file()];print(f'GPU {g} {j:16s} {step:6d}/{c["steps"]} {state:12s} selected={f.get("selected_step",d.get("selected_step","-"))} | {speed:.2f} it/s | warmup {d.get("warmup_step","-")} | test {done} partial {partial}',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default=OUT);p.add_argument('--gpus',default='2,3,4,5,6,7');p.add_argument('--stage',choices=['preflight','fit','all','evaluate','status','live-report','report'],default='all');p.add_argument('--until-step',type=int);p.add_argument('--test-n',type=int,default=256);p.add_argument('--test-repeats',type=int,default=1);p.add_argument('--dense',action='store_true');p.add_argument('--checkpoint',choices=['selected','latest','initial'],default='selected')
    for k in PATHS:p.add_argument('--'+k.replace('_','-'))
    for k,v in DEFAULTS.items():
        if k in ('version','gpu_cache'):continue
        p.add_argument('--'+k.replace('_','-'),type=type(v))
    p.add_argument('--gpu-cache',action='store_true');p.add_argument('--no-gpu-cache',action='store_true');a=p.parse_args();root=Path(a.out).expanduser().resolve();cp=root/'config.json'
    if a.stage=='status':status(root);return
    if a.stage in ('live-report','report'):
        from report import report
        report(root,a.stage=='live-report',a.test_n,a.test_repeats,a.dense,a.checkpoint);return
    if tuple(map(int,a.gpus.split(',')))!=GPUS:raise ValueError('Use exactly physical GPU 2,3,4,5,6,7. GPU 0/1 excluded.')
    if a.test_n<0 or a.test_repeats<1:raise ValueError('Invalid evaluation size')
    root.mkdir(parents=True,exist_ok=True);fl=(root/'launcher.lock').open('a');fcntl.flock(fl,fcntl.LOCK_EX|fcntl.LOCK_NB)
    overrides={k:getattr(a,k) for k in DEFAULTS if k not in ('version','gpu_cache') and getattr(a,k,None) is not None};overrides.update({k:str(Path(getattr(a,k)).expanduser().resolve()) for k in PATHS if getattr(a,k,None)})
    if a.gpu_cache and a.no_gpu_cache:raise ValueError('Conflicting cache flags')
    if a.gpu_cache:overrides['gpu_cache']=True
    if a.no_gpu_cache:overrides['gpu_cache']=False
    if cp.exists():
        c=read(cp);diff={k:(c.get(k),v) for k,v in overrides.items() if c.get(k)!=v}
        if diff:raise RuntimeError(f'Immutable fit config mismatch {diff}; choose new --out')
        if c['code_sha']!=code_hash(HERE):raise RuntimeError('Package code changed; choose new --out')
    else:c={**DEFAULTS,**{k:str(Path(v).resolve()) for k,v in PATHS.items()},**overrides,'code_sha':code_hash(HERE)}
    for k in PATHS:
        d=Path(c[k]);assert root!=d and d not in root.parents and root not in d.parents,'Output must be separate from all sources'
    if any(c[k]<1 for k in ('steps','batch','eval_batch','chunk','warmup_steps','warmup_batch','cal_n','val_per_group','edit_every')):raise ValueError('Invalid positive configuration')
    if any(c[k]<=0 for k in ('encoder_lr','decoder_lr','codebook_lr','neural_lr','warmup_lr','tau_start','tau_end')) or any(c[k]<0 for k in ('power_weight','bit_weight','edit_weight','high_psnr_tol','edit_tol')):raise ValueError('Invalid learning settings')
    if a.until_step is not None and (a.stage not in ('fit','all') or not 0<=a.until_step<=c['steps']):raise ValueError('Invalid --until-step')
    h=source_hashes(c)
    if cp.exists():assert c['source_hashes']==h,'Source hashes changed'
    else:c['source_hashes']=h;atomic_json(cp,c)
    atomic_csv(root/'rate_plan.csv',[{'units':u,'actual_cbr':rate(u),'channel_symbols_per_image':128*u,'modulation_points':M,'receiver':rx,'job':j,'coding':'none'} for j,(M,rx) in JOBS.items() for u in UNITS]);atomic_csv(root/'test_grid.csv',[{'units':u,'actual_cbr':rate(u),'snr_db':s} for u,s in grid(dense=a.dense)])
    signal.signal(signal.SIGINT,signal_stop);signal.signal(signal.SIGTERM,signal_stop)
    complete=lambda j:(root/j/'FIT_COMPLETE.json').is_file()
    if a.stage=='evaluate' and not all(complete(j) for j in JOBS):raise RuntimeError('All six fits must finish before --stage evaluate')
    mp=gpu_map((2,) if a.stage=='preflight' else GPUS)
    if a.stage=='preflight' or not (root/'PREFLIGHT.json').is_file():
        run(root,2,mp,'preflight');assert (root/'PREFLIGHT.json').is_file() and read(root/'PREFLIGHT.json')['passed']
        if stop or a.stage=='preflight':return
    ev=['--test-n',str(a.test_n),'--test-repeats',str(a.test_repeats),'--checkpoint',a.checkpoint]+(['--dense'] if a.dense else [])
    def task(g,j):
        if a.stage in ('fit','all') and not complete(j):run(root,g,mp,'fit',j,('--until-step',str(a.until_step)) if a.until_step is not None else ())
        if a.stage in ('all','evaluate') and complete(j) and not stop:run(root,g,mp,'evaluate',j,ev)
    with ThreadPoolExecutor(max_workers=6) as ex:
        fs=[ex.submit(task,g,j) for g,j in zip(GPUS,JOBS)]
        try:
            for f in as_completed(fs):f.result()
        except BaseException:signal_stop();raise
    if not stop:
        from report import report
        report(root,a.stage=='fit' or not all(complete(j) for j in JOBS),a.test_n,a.test_repeats,a.dense,a.checkpoint)
if __name__=='__main__':main()
