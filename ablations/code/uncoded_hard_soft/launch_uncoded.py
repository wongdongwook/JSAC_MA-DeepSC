"""Launch paired receiver-only experiments on physical H200 GPUs 3..7."""
import argparse,fcntl,os,signal,subprocess,sys,threading,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from integration_common import *
HERE=Path(__file__).resolve().parent
DEFAULTS={'version':VERSION,'policy':'fixed2','batch':16,'eval_batch':16,'symbol_chunk':1024,'max_steps':3000,'val_per_group':16,'val_repeats':1,'lr':1e-5,'edit_distill':2.,'min_gain':.02,'patience':2,'seed':20261208,'gpu_cache':True}
PATHS={'source_code':'CelebA_ReconstructionFirst_H200','source_run':'runs/celeba_h200_reconstruction_first_v1','phy_code':'MADeepSC_Sionna_H200','phy_run':'runs/celeba_sionna_transfer_v1'}
OUT='runs/celeba_sionna_uncoded_v1'
children=set();lock=threading.Lock();stop=False

def signal_stop(*_):
    global stop;stop=True
    with lock:
        for p in children:
            if p.poll() is None:p.terminate()

def gpu_map(needed):
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader,nounits'],text=True).splitlines();mp={int(x.split(',')[0]):x.split(',')[1].strip() for x in rows if ',' in x}
    if not all(g in mp for g in needed):raise RuntimeError('Physical GPU indices unavailable')
    rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True).splitlines();busy=[(g,r) for g in needed for r in rows if ',' in r and r.split(',')[0].strip()==mp[g]]
    if busy:raise RuntimeError(f'GPU(s) occupied: {busy}. Existing processes were not killed.')
    return mp

def run(root,gpu,mp,action,job=None,extra=()):
    if stop:return
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=mp[gpu],PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg');env.setdefault('OMP_NUM_THREADS','2');env.setdefault('MKL_NUM_THREADS','2')
    cmd=[sys.executable,'-u',str(HERE/'digital_worker.py'),'--out',str(root),'--action',action]+(['--job',job] if job else [])+list(extra)
    pth=root/'logs'/f'gpu{gpu}_{action}_{job or "preflight"}.log';pth.parent.mkdir(exist_ok=True)
    print('START GPU',gpu,action,job,'log',pth,flush=True)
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
    c=read_json(root/'config.json');print('Run:',root,'policy:',c['policy'],'max steps:',c['max_steps'],'| preflight:',(root/'PREFLIGHT.json').exists())
    for g,j in zip(GPUS,JOBS):
        p=root/j;d=read_json(p/'status.json') if (p/'status.json').is_file() else {};done=read_json(p/'FIT_COMPLETE.json') if (p/'FIT_COMPLETE.json').is_file() else {};step=d.get('step',0);sec=d.get('train_seconds',0);es=d.get('eval_seconds',0);speed=step/sec if sec else 0;eta=(c['max_steps']-step)/speed/3600 if speed and not done else 0
        tests=[q.parent.name for q in p.glob('test_*/EVAL_COMPLETE.json')];partial=[q.name for q in p.glob('test_*') if not (q/'EVAL_COMPLETE.json').exists()]
        print(f'GPU {g}: {j:22s} '+(f'{step}/{c["max_steps"]} selected={done.get("selected_step",d.get("selected_step","-"))} {d.get("state","pending")}' if j==FIT_JOB else 'frozen / no training')+f' | completed {tests} | partial '+str([(k,len(list((p/k).glob("*/*.csv")))) for k in partial]),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default=OUT);p.add_argument('--gpus',default='3,4,5,6,7');p.add_argument('--stage',choices=['preflight','fit','evaluate','all','status','live-report','report'],default='all')
    for k in PATHS:p.add_argument('--'+k.replace('_','-'))
    p.add_argument('--policy',choices=['fixed2'])
    for k in ('batch','eval_batch','symbol_chunk','max_steps','val_per_group','val_repeats','patience','seed'):p.add_argument('--'+k.replace('_','-'),type=int)
    p.add_argument('--lr',type=float);p.add_argument('--edit-distill',type=float);p.add_argument('--no-gpu-cache',action='store_true');p.add_argument('--until-step',type=int);p.add_argument('--test-n',type=int,default=256,help='0 = all source test images; separate report directory per n/repeats');p.add_argument('--test-repeats',type=int,default=1);a=p.parse_args();root=Path(a.out).expanduser().resolve();cp=root/'config.json'
    if a.stage=='status':status(root);return
    if a.stage in ('live-report','report'):
        from digital_report import report
        report(root,live=a.stage=='live-report',test_n=a.test_n,repeats=a.test_repeats);return
    if tuple(map(int,a.gpus.split(',')))!=GPUS:raise ValueError('Use exactly physical GPUs 3,4,5,6,7. GPU 0/1/2 excluded.')
    if a.test_n<0 or a.test_repeats<1:raise ValueError('Invalid test sample count/repeats')
    root.mkdir(parents=True,exist_ok=True);fl=(root/'launcher.lock').open('a');fcntl.flock(fl,fcntl.LOCK_EX|fcntl.LOCK_NB)
    override={k:getattr(a,k) for k in DEFAULTS if hasattr(a,k) and getattr(a,k) is not None}
    override.update({k:str(Path(getattr(a,k)).expanduser().resolve()) for k in PATHS if getattr(a,k)})
    if a.no_gpu_cache:override['gpu_cache']=False
    if cp.exists():
        c=read_json(cp);diff={k:(c.get(k),v) for k,v in override.items() if c.get(k)!=v}
        if diff:raise RuntimeError(f'Immutable fit config mismatch: {diff}; use new --out')
        if c['bridge_code_sha']!=code_hash(HERE):raise RuntimeError('Bridge code changed. Use new --out.')
    else:c={**DEFAULTS,**{k:str(Path(v).resolve()) for k,v in PATHS.items()},**override,'bridge_code_sha':code_hash(HERE)}
    for k in PATHS:
        d=Path(c[k]);assert root!=d and d not in root.parents and root not in d.parents,'Output must be separate from source directories'
    if any(c[k]<1 for k in ('batch','eval_batch','symbol_chunk','max_steps','val_per_group','val_repeats','patience')) or c['lr']<=0 or c['edit_distill']<0:raise ValueError('Invalid fit settings')
    if a.until_step is not None and (not 0<=a.until_step<=c['max_steps'] or a.stage not in ('fit','all')):raise ValueError('Invalid --until-step')
    _,_,_,_,hashes=sources(c)
    if cp.exists():assert hashes==c['source_hashes'],'Source hashes changed; preserve original files'
    else:c['source_hashes']=hashes;json_write(cp,c)
    csv_write(root/'rate_plan.csv',plan(c['policy']));csv_write(root/'evaluated_conditions.csv',conditions(c['policy']));csv_write(root/'validation_conditions.csv',conditions(c['policy'],panel=True))
    signal.signal(signal.SIGINT,signal_stop);signal.signal(signal.SIGTERM,signal_stop)
    if a.stage=='evaluate' and not (root/FIT_JOB/'FIT_COMPLETE.json').is_file():raise RuntimeError('GPU7 fit must be complete; resume --stage all or fit first.')
    mp=gpu_map((3,) if a.stage=='preflight' else (7,) if a.stage=='fit' and (root/'PREFLIGHT.json').is_file() else GPUS)
    if a.stage in ('preflight','fit','all'):
        if a.stage=='preflight' or not (root/'PREFLIGHT.json').is_file():
            run(root,3,mp,'preflight')
        assert (root/'PREFLIGHT.json').exists() and read_json(root/'PREFLIGHT.json')['passed']
        if a.stage=='preflight' or stop:return
    elif not (root/'PREFLIGHT.json').is_file():raise RuntimeError('Run preflight first')
    def task(g,j):
        if j==FIT_JOB and a.stage in ('fit','all') and not (root/j/'FIT_COMPLETE.json').is_file():run(root,g,mp,'fit',j,('--until-step',str(a.until_step)) if a.until_step is not None else ())
        if a.stage in ('evaluate','all') and not stop and (j!=FIT_JOB or (root/j/'FIT_COMPLETE.json').is_file()):run(root,g,mp,'evaluate',j,('--test-n',str(a.test_n),'--test-repeats',str(a.test_repeats)))
    with ThreadPoolExecutor(max_workers=5) as ex:
        fs=[ex.submit(task,g,j) for g,j in zip(GPUS,JOBS)]
        try:
            for f in as_completed(fs):f.result()
        except BaseException:signal_stop();raise
    if stop:return
    from digital_report import report
    report(root,live=a.stage=='fit' or not (root/FIT_JOB/'FIT_COMPLETE.json').is_file(),test_n=a.test_n,repeats=a.test_repeats)
if __name__=='__main__':main()
