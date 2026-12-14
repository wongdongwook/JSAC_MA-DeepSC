"""Run a single paper-range CelebA MASCN, independent evaluator, and parallel SNR evaluation."""
from common import *
import argparse,subprocess,fcntl,signal,time
from concurrent.futures import ThreadPoolExecutor,as_completed
HERE=Path(__file__).resolve().parent
OUT='runs/celeba_paper_variable_v1'
PROCS=set();STOP=False

def gpu_map(ids):
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True).strip().splitlines();mp={int(a.strip()):b.strip() for a,b in (r.split(',') for r in rows)}
    if not set(ids)<=set(mp):raise ValueError(f'Invalid GPU selection {ids}; available {list(mp)}')
    running=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True).strip().splitlines();busy={r.split(',')[0].strip() for r in running if ',' in r};overlap=[i for i in ids if mp[i] in busy]
    if overlap:raise RuntimeError(f'GPU(s) already occupied: {overlap}. Select idle GPU indices; no existing jobs will be killed.')
    return mp

def shutdown(*_):
    global STOP;STOP=True
    for p in list(PROCS):
        if p.poll() is None:p.terminate()

def run(root,g,mp,job,snr=None):
    if STOP:return
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=mp[g];env['PYTHONUNBUFFERED']='1';env.setdefault('OMP_NUM_THREADS','4');env.setdefault('MKL_NUM_THREADS','4')
    log=root/'logs'/f'{job}{"_"+str(snr) if snr is not None else ""}_gpu{g}.log';log.parent.mkdir(exist_ok=True)
    cmd=[sys.executable,'-u',str(HERE/'worker.py'),'--out',str(root),'--job',job]+(['--snr',str(snr)] if snr is not None else [])
    print('START',job,snr,'GPU',g,log,flush=True)
    with log.open('a') as f:
        p=subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT);PROCS.add(p)
        try:rc=p.wait()
        finally:PROCS.discard(p)
    if rc and not STOP:raise RuntimeError(f'{job} failed (rc={rc}); see {log}')
    print('END',job,snr,'rc',rc,flush=True)

def show(root):
    root=Path(root)
    if not (root/'config.json').exists():print('No config yet:',root,'| check launcher log');return
    c=read(root/'config.json');print('Run:',root,'| epochs',c['epochs'],'batch',c['batch'],'| single variable MASCN')
    for j in ('prepare','preflight','mascn','classifier',*(f'eval_{s}' for s in c['eval_snrs'])):
        p=root/'status'/f'{j}.json';s=read(p) if p.exists() else {};step=s.get('step',0);n=s.get('total',0);sp=s.get('updates_per_second',0);eta=(n-step)/sp/3600 if sp and n>step else 0;print(f'{j:14} {s.get("state","pending"):12} {step}/{n} '+(f'{100*step/n:.1f}% ' if n else '')+f'G={s.get("g_updates","-")} '+(f'{sp:.2f} it/s ETA(train) {eta:.2f}h' if sp else ''),flush=True)
    print('ALL COMPLETE:',(root/'RUN_COMPLETE.json').exists())

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',default='.');p.add_argument('--data');p.add_argument('--out',default=OUT);p.add_argument('--gpus',default='0,1,2');p.add_argument('--stage',choices=('audit','prepare','all','train','evaluate','report','live-report','status'),default='all');p.add_argument('--epochs',type=int);p.add_argument('--classifier-epochs',type=int);p.add_argument('--eval-batch',type=int);p.add_argument('--classifier-batch',type=int);p.add_argument('--workers',type=int);p.add_argument('--repeats',type=int);p.add_argument('--checkpoint-every',type=int);p.add_argument('--monitor-every',type=int);p.add_argument('--seed',type=int);p.add_argument('--no-tf32',action='store_true');p.add_argument('--no-private-images',action='store_true');a=p.parse_args();ws=Path(a.workspace).expanduser().resolve();root=Path(a.out).expanduser().resolve()
    if a.stage=='status':show(root);return
    if a.stage=='live-report':from report import live;live(root);return
    if a.stage=='report':
        config(root);lock=(root/'launcher.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        from report import report
        report(root);return
    from data import locate,prepare
    if a.stage=='audit':
        path=Path(a.data or ws/'datasets/CelebA');print('CelebA:',locate(path));print('New run:',root);return
    root.mkdir(parents=True,exist_ok=True);lock=(root/'launcher.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);cp=root/'config.json'
    defaults={'epochs':20,'classifier_epochs':15,'eval_batch':16,'classifier_batch':64,'workers':8,'repeats':3,'checkpoint_every':1000,'monitor_every':5000,'seed':2026}
    if cp.exists():
        c=config(root)
        for k in defaults:
            if getattr(a,k) is not None and c[k]!=getattr(a,k):raise ValueError(f'Cannot change {k} in existing run')
        if a.data and str(Path(a.data).expanduser().resolve())!=c['data']:raise ValueError('Data path changed')
        if a.no_tf32 and c['tf32'] or a.no_private_images and c['private_images']:raise ValueError('Run settings changed')
    else:
        c={**{k:getattr(a,k) if getattr(a,k) is not None else v for k,v in defaults.items()},'version':VERSION,'code_sha':code_sha(),'data':str(Path(a.data or ws/'datasets/CelebA').expanduser().resolve()),'batch':16,'width':64,'blocks':3,'tf32':not a.no_tf32,'private_images':not a.no_private_images,'eval_snrs':list(SNRS),'pilot':False,'snr_convention':'physical Es/N0; real coordinate power 1; complex Es=2','rate_policy':'scalar batchwise uniform CR in [0.1,1], round(CR*49152) active complex symbols','loss':'paper Eqs 14-15, WGAN-GP 10, domain 1, cycle 10, pragmatic 1; pragmatic real D, target G','source_commit':'f68a443cfe0d892586a4f71d36ad15a535b020d9'}
        if min(c[k] for k in defaults if k not in ('workers','seed'))<1 or c['workers']<0:raise ValueError('Invalid settings')
        data=Path(c['data']);locate(data)
        if root==data or root in data.parents or data in root.parents:raise ValueError('Output must be separate from dataset')
        atomic_json(cp,c)
    if a.stage=='evaluate' and not all((root/p).exists() for p in ('checkpoints/COMPLETE.json','classifier/COMPLETE.json')):raise RuntimeError('Train both networks first')
    prepare(root,c)
    if a.stage=='prepare':return
    ids=tuple(int(x) for x in a.gpus.split(','));assert ids and len(ids)==len(set(ids))
    mp=gpu_map(ids)
    envdir=root/'environment';envdir.mkdir(exist_ok=True)
    (envdir/'nvidia-smi.txt').write_text(subprocess.check_output(['nvidia-smi'],text=True))
    (envdir/'pip-freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
    atomic_json(envdir/'runtime.json',{'python':sys.version,'torch':str(torch.__version__),'gpu_indices':list(ids),'gpu_uuid_map':{str(i):mp[i] for i in ids},'tf32':c['tf32']})
    signal.signal(signal.SIGTERM,shutdown);signal.signal(signal.SIGINT,shutdown)
    if not (root/'PREFLIGHT.json').exists():run(root,ids[0],mp,'preflight')
    if STOP:return
    assert read(root/'PREFLIGHT.json')['passed']
    def parallel(groups):
        def go(g,jobs):
            for job,snr in jobs:
                if STOP:return
                run(root,g,mp,job,snr)
        with ThreadPoolExecutor(max_workers=len(groups)) as ex:
            fs=[ex.submit(go,g,jobs) for g,jobs in groups.items()]
            try:
                for f in as_completed(fs):f.result()
            except BaseException:shutdown();raise
    if a.stage in ('train','all'):
        groups={}
        for g,j,marker in [(ids[0],'mascn','checkpoints/COMPLETE.json'),(ids[min(1,len(ids)-1)],'classifier','classifier/COMPLETE.json')]:
            if not (root/marker).exists():groups.setdefault(g,[]).append((j,None))
        if groups:parallel(groups)
        if STOP:return
    if a.stage in ('evaluate','all'):
        assert all((root/p).exists() for p in ('checkpoints/COMPLETE.json','classifier/COMPLETE.json'))
        groups={}
        for i,s in enumerate(c['eval_snrs']):
            if not (root/'evaluation'/f'snr_{s}'/'COMPLETE.json').exists():groups.setdefault(ids[i%len(ids)],[]).append(('evaluate',s))
        if groups:parallel(groups)
        if not STOP:from report import report;report(root)
    elif not STOP:from report import live;live(root)
if __name__=='__main__':main()
