"""Continue six completed jobs on physical GPUs 3..7; GPU3 queues the analog control."""
import argparse,fcntl,os,signal,subprocess,sys,threading,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from joint_common import *
from migrate import make_config,migrate
HERE=Path(__file__).resolve().parent
OUT='runs/celeba_padc_direct_long_v2'
PARENT='runs/celeba_padc_direct_v1'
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
    c=read(root/'config.json');print('Run:',root,'| continuation:',c['parent_steps'],'->',c['steps'],'batch:',c['batch'],'| preflight:',(root/'PREFLIGHT.json').exists())
    for g,js in GPU_JOBS.items():
        for idx,j in enumerate(js):
            p=root/j;d=read(p/'status.json') if (p/'status.json').is_file() else {};f=read(p/'FIT_COMPLETE.json') if (p/'FIT_COMPLETE.json').is_file() else {};step=d.get('step',0);speed=d.get('updates_per_second',0);state='complete' if f else d.get('state','pending/import');done=[q.parent.name for q in p.glob('test_*/EVAL_COMPLETE.json')];partial=[(q.name,len(list(q.glob('*/*.csv')))) for q in p.glob('test_*') if not (q/'EVAL_COMPLETE.json').is_file()];eta=(c['steps']-step)/max(speed,1e-9)/3600 if speed else 0
            print(f'GPU {g}'+(' queued' if idx else '       ')+f' {j:16s} {step:6d}/{c["steps"]} {state:16s} selected={f.get("selected_step",d.get("selected_step","-"))} | {speed:.2f} it/s | train ETA {eta:.2f}h | test {done} partial {partial}',flush=True)

def reports(root,a,live=False):
    from report import report,combined_report
    if live:report(root,True,a.test_n,a.test_repeats,not a.coarse,'selected');return
    for ck in (('latest','selected') if a.checkpoint=='both' else (a.checkpoint,)):
        report(root,False,a.test_n,a.test_repeats,not a.coarse,ck)
    if a.checkpoint=='both':combined_report(root,a.test_n,a.test_repeats,not a.coarse)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',default=OUT);p.add_argument('--parent',default=None);p.add_argument('--gpus',default='3,4,5,6,7');p.add_argument('--stage',choices=['preflight','fit','all','evaluate','status','live-report','report'],default='all');p.add_argument('--steps',type=int);p.add_argument('--until-step',type=int);p.add_argument('--test-n',type=int,default=0);p.add_argument('--test-repeats',type=int,default=3);p.add_argument('--coarse',action='store_true',help='Skip dense 0..3dB sweep; dense is default');p.add_argument('--checkpoint',choices=['both','latest','selected'],default='both');a=p.parse_args();root=Path(a.out).expanduser().resolve();cp=root/'config.json'
    if a.stage=='status':status(root);return
    if a.stage in ('live-report','report'):reports(root,a,a.stage=='live-report');return
    if tuple(map(int,a.gpus.split(',')))!=GPUS:raise ValueError('Use exactly physical GPUs 3,4,5,6,7. GPU 0/1/2 excluded.')
    if a.test_n<0 or a.test_repeats<1:raise ValueError('Invalid evaluation size')
    parent=Path(a.parent or (read(cp)['parent_run'] if cp.exists() else PARENT)).expanduser().resolve()
    if root==parent or root in parent.parents or parent in root.parents:raise ValueError('New run must be separate from parent')
    root.mkdir(parents=True,exist_ok=True);fl=(root/'launcher.lock').open('a');fcntl.flock(fl,fcntl.LOCK_EX|fcntl.LOCK_NB)
    # Shared lock protects the parent from concurrent modification by its original launcher.
    parent_lock=(parent/'launcher.lock').open('r');fcntl.flock(parent_lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
    if cp.exists():
        c=read(cp)
        if c['version']!=VERSION or c['code_sha']!=code_hash(HERE):raise RuntimeError('Package or version changed; use new output')
        if c['parent_run']!=str(parent) or (a.steps is not None and c['steps']!=a.steps):raise RuntimeError('Immutable continuation config mismatch')
    else:c=make_config(parent,root,a.steps if a.steps is not None else DEFAULTS['steps'])
    for k in PATHS:
        d=Path(c[k]);assert root!=d and d not in root.parents and root not in d.parents,'Output must be separate from all sources'
    if a.until_step is not None and (a.stage not in ('fit','all') or not c['parent_steps']<=a.until_step<=c['steps']):raise ValueError('Invalid --until-step (cumulative)')
    assert source_hashes(c)==c['source_hashes'],'Original data/code/PHY hashes changed'
    if not cp.exists():atomic_json(cp,c)
    migrate(root,c)
    atomic_csv(root/'rate_plan.csv',[{'units':u,'actual_cbr':rate(u),'channel_symbols_per_image':128*u,'modulation_points':M,'receiver':rx,'job':j,'coding':'none'} for j,(M,rx) in JOBS.items() for u in UNITS]);atomic_csv(root/'test_grid.csv',[{'units':u,'actual_cbr':rate(u),'snr_db':s} for u,s in grid(dense=not a.coarse)])
    signal.signal(signal.SIGINT,signal_stop);signal.signal(signal.SIGTERM,signal_stop)
    complete=lambda j:(root/j/'FIT_COMPLETE.json').is_file()
    if a.stage=='evaluate' and not all(complete(j) for j in JOBS):raise RuntimeError('All six continuations must finish before --stage evaluate')
    mp=gpu_map((3,) if a.stage=='preflight' else GPUS)
    if a.stage=='preflight' or not (root/'PREFLIGHT.json').is_file():
        run(root,3,mp,'preflight');assert (root/'PREFLIGHT.json').is_file() and read(root/'PREFLIGHT.json')['passed']
        if stop or a.stage=='preflight':return
    checkpoints=('latest','selected') if a.checkpoint=='both' else (a.checkpoint,)
    def fit_task(g,js):
        for j in js:
            if stop:return
            if not complete(j):run(root,g,mp,'fit',j,('--until-step',str(a.until_step)) if a.until_step is not None else ())
    def eval_task(g,js):
        for j in js:
            for ck in checkpoints:
                if stop:return
                ev=['--test-n',str(a.test_n),'--test-repeats',str(a.test_repeats),'--checkpoint',ck]+([] if a.coarse else ['--dense'])
                run(root,g,mp,'evaluate',j,ev)
    def parallel(fn):
        with ThreadPoolExecutor(max_workers=len(GPUS)) as ex:
            fs=[ex.submit(fn,g,js) for g,js in GPU_JOBS.items()]
            try:
                for f in as_completed(fs):f.result()
            except BaseException:signal_stop();raise
    # First complete all training, then evaluate; no test-set influence on selection.
    if a.stage in ('fit','all'):parallel(fit_task)
    if not stop and a.stage in ('all','evaluate') and all(complete(j) for j in JOBS):parallel(eval_task)
    if not stop:reports(root,a,a.stage=='fit' or not all(complete(j) for j in JOBS))
if __name__=='__main__':main()
