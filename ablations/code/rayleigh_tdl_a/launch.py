"""Seven-GPU launcher. Physical GPU 0 is excluded; source run is read-only."""
from __future__ import annotations
import argparse,fcntl,os,signal,subprocess,sys,time,threading,zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from common import *

HERE=Path(__file__).resolve().parent
DEFAULTS={'version':'sionna-transfer-v1','batch':32,'eval_batch':32,'max_steps':10000,'lr':1e-5,'edit_distill':2.,'psnr_tol':.75,'ssim_tol':.03,'lpips_tol':.03,'edit_tol':5.,'patience':2,'val_per_group':16,'val_repeats':2,'test_n':2000,'test_repeats':1,'seed':20261,'gpu_cache':True,'force_adapt':False,'phy_steps':30000,'phy_batch':128,'phy_eval_blocks':2048,'phy_mods':[2,4,6],'phy_patience':3,'digital_image_mod':4,'digital_image_n':128}
DEFAULT_OUT='runs/celeba_sionna_transfer_v1'
DEFAULT_SOURCE='runs/celeba_h200_reconstruction_first_v1'
DEFAULT_CODE='CelebA_ReconstructionFirst_H200'
children=set();mutex=threading.Lock();stop=False

def stop_handler(*_):
    global stop;stop=True
    with mutex:
        for p in list(children):
            if p.poll() is None:p.terminate()

def gpu_mapping(needed):
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader,nounits'],text=True).splitlines(); mp={int(a.strip()):b.strip() for a,b in (x.split(',',1) for x in rows if x.strip())}
    assert all(i in mp for i in needed),'Missing physical GPUs'
    active=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
    busy=[(g,p.strip()) for row in active.splitlines() if ',' in row for u,p in [row.split(',',1)] for g in needed if u.strip()==mp[g]]
    if busy:raise RuntimeError(f'GPUs occupied: {busy}. No processes terminated.')
    return mp

def run(root,script,job,gpu,mp,extra=()):
    if stop:raise RuntimeError('Interrupted')
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=mp[gpu];env['PYTHONUNBUFFERED']='1';env['PYTHONDONTWRITEBYTECODE']='1';env['MPLBACKEND']='Agg';env.setdefault('OMP_NUM_THREADS','2');env.setdefault('MKL_NUM_THREADS','2')
    cmd=[sys.executable,'-u',str(HERE/script),'--out',str(root)]+(['--job',job] if job else [])+list(extra); log=root/'logs'/f'gpu{gpu}_{script[:-3]}_{job or "phy"}{"_eval" if extra else ""}.log';log.parent.mkdir(exist_ok=True)
    print('START physical GPU',gpu,script,job,'log',log,flush=True)
    with log.open('a') as f:
        f.write('\n'+time.strftime('%F %T')+' '+str(cmd)+'\n');f.flush();p=subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,cwd=HERE)
        with mutex:children.add(p)
        try:rc=p.wait()
        finally:
            with mutex:children.discard(p)
    if rc or stop:raise RuntimeError(f'{script} {job} failed/stopped (rc={rc}); inspect {log}')
    print('DONE',gpu,script,job,flush=True)

def parallel(tasks):
    with ThreadPoolExecutor(max_workers=len(tasks)) as ex:
        fs=[ex.submit(f) for f in tasks]
        try:
            for f in as_completed(fs):f.result()
        except BaseException:
            stop_handler();raise

def status(root):
    c=read_json(root/'config.json');print('Run:',root,'| source:',c['source_run'],'| max additional steps:',c['max_steps']);print('Real Sionna preflight:',(root/'PREFLIGHT.json').exists())
    for i,j in enumerate(JOBS,1):
        p=root/j;d=read_json(p/'status.json') if (p/'status.json').exists() else {};done=read_json(p/'ADAPT_COMPLETE.json') if (p/'ADAPT_COMPLETE.json').exists() else None;step=d.get('step',0);tt=d.get('train_seconds',0);eta=(c['max_steps']-step)*tt/max(step,1)/3600 if step else None;status='complete' if done else 'adapt/validation' if d else 'pending/preparing';print(f'GPU {i}: {j:28s} +{step:5d}/{c["max_steps"]} {status} selected={done["selected_step"] if done else d.get("best_step","-")} test={(p/"EVAL_COMPLETE.json").exists()} train={tt/3600:.2f}h eval={d.get("eval_seconds",0)/3600:.2f}h max-budget ETA={f"{eta:.2f}h" if eta is not None and not done else "n/a"}')
    for m in c['phy_mods']:
        p=root/'digital_phy'/f'm{m}';d=read_json(p/'status.json') if (p/'status.json').exists() else {};done=(p/'COMPLETE.json').exists();print('GPU 7 digital',2**m,'points',d.get('step',0),'/',c['phy_steps'],'complete',done)
    print('Digital image complete:',[j for j in MODELS if (root/'digital_image'/j/'COMPLETE.json').exists()])

def make_archive(root):
    z=root/'results_for_review.zip';tmp=root/'results_for_review.tmp.zip';ext={'.csv','.png','.json','.txt'}
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as f:
        for p in root.rglob('*'):
            if p.is_file() and p.suffix in ext and '.tmp' not in p.name and not p.name.startswith(('u00','u01','u02','u03','u04','u06','u09','u13','u17')):f.write(p,p.relative_to(root))
        # Keep representative preview PNGs, not every raw tensor / per-condition CSV.
        for p in root.rglob('*.png'):
            if 'previews' in p.parts and p.name.startswith('u') and p.name.split('_')[0] in ('u001','u008','u036','u172') and str(p.relative_to(root)) not in f.namelist():f.write(p,p.relative_to(root))
    tmp.replace(z);print('Review ZIP:',z,flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source-run');ap.add_argument('--source-code');ap.add_argument('--out',default=DEFAULT_OUT);ap.add_argument('--gpus',default='1,2,3,4,5,6,7');ap.add_argument('--stage',choices=['preflight','fit','all','adapt','evaluate','phy','digital-image','live-report','report','status'],default='all')
    for k in ('batch','eval_batch','max_steps','test_n','test_repeats','val_per_group','val_repeats','phy_steps','phy_batch','phy_eval_blocks','digital_image_mod','digital_image_n','patience'):
        ap.add_argument('--'+k.replace('_','-'),type=int)
    for k in ('lr','edit_distill','psnr_tol','ssim_tol','lpips_tol','edit_tol'):ap.add_argument('--'+k.replace('_','-'),type=float)
    ap.add_argument('--force-adapt',action='store_true');ap.add_argument('--no-gpu-cache',action='store_true');ap.add_argument('--phy-mods',help='comma-separated bits/symbol from 2,4,6');a=ap.parse_args();root=Path(a.out).expanduser().resolve();cp=root/'config.json'
    if a.stage=='status':status(root);return
    if a.stage in ('report','live-report'):
        from report import report
        report(root,a.stage=='live-report');make_archive(root);return
    assert [int(x) for x in a.gpus.split(',')]==list(range(1,8)),'Use physical GPU indices 1,2,3,4,5,6,7 (GPU 0 excluded).'
    root.mkdir(parents=True,exist_ok=True);lock=(root/'launcher.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    override={k:getattr(a,k) for k in DEFAULTS if hasattr(a,k) and getattr(a,k) is not None and k not in ('force_adapt','phy_mods')}
    if a.force_adapt:override['force_adapt']=True
    if a.no_gpu_cache:override['gpu_cache']=False
    if a.phy_mods:override['phy_mods']=[int(x) for x in a.phy_mods.split(',')]
    if a.source_run:override['source_run']=str(Path(a.source_run).expanduser().resolve())
    if a.source_code:override['source_code']=str(Path(a.source_code).expanduser().resolve())
    if cp.exists():
        c=read_json(cp);diff={k:(c.get(k),v) for k,v in override.items() if c.get(k)!=v}
        if diff:raise RuntimeError(f'Immutable run config differs: {diff}. Use a new --out.')
        if c['transfer_code_sha']!=package_hash(HERE):raise RuntimeError('Transfer package changed; use new output folder.')
    else:
        c={**DEFAULTS,'source_run':str(Path(DEFAULT_SOURCE).resolve()),'source_code':str(Path(DEFAULT_CODE).resolve()),**override,'transfer_code_sha':package_hash(HERE)}
    source=Path(c['source_run']);src_code=Path(c['source_code']);assert root!=source and source not in root.parents and root!=src_code and src_code not in root.parents,'Output must be separate from original run/code'
    if any(c[k]<=0 for k in ('batch','eval_batch','max_steps','test_repeats','val_per_group','val_repeats','phy_steps','phy_batch','phy_eval_blocks','digital_image_n','patience')) or c['test_n']<0 or c['lr']<=0:raise ValueError('Invalid budget')
    if not c['phy_mods'] or not set(c['phy_mods']).issubset({2,4,6}) or len(c['phy_mods'])!=len(set(c['phy_mods'])) or c['digital_image_mod'] not in c['phy_mods']:raise ValueError('Invalid PHY modulation settings')
    source_import(c) # verify before starting anything
    if not cp.exists():json_write(cp,c)
    signal.signal(signal.SIGINT,stop_handler);signal.signal(signal.SIGTERM,stop_handler)
    needed=([1] if a.stage=='preflight' else [7] if a.stage=='phy' else [1,2,3] if a.stage=='digital-image' else list(range(1,7)) if a.stage in ('adapt','evaluate') else list(range(1,8)))
    mp=gpu_mapping(needed)
    if a.stage=='preflight':run(root,'preflight.py',None,1,mp);return
    if a.stage in ('fit','all','adapt'):
        # Actual installed Sionna API, gradient and LDPC smoke checks before expensive work.
        run(root,'preflight.py',None,1,mp)
    elif not (root/'PREFLIGHT.json').exists():raise RuntimeError('Run --stage preflight first (GPU 1).')
    if a.stage in ('fit','all','adapt','evaluate'):
        tasks=[]
        for gpu,j in enumerate(JOBS,1):
            def f(gpu=gpu,j=j):
                if a.stage!='evaluate':run(root,'adapt.py',j,gpu,mp)
                if a.stage in ('all','evaluate'):
                    if not (root/j/'ADAPT_COMPLETE.json').exists():raise RuntimeError('Fit is not complete: '+j)
                    if not (root/j/'EVAL_COMPLETE.json').exists():run(root,'adapt.py',j,gpu,mp,('--evaluate-only',))
            tasks.append(f)
        if a.stage in ('fit','all'):tasks.append(lambda:run(root,'digital.py',None,7,mp))
        parallel(tasks)
    elif a.stage=='phy':run(root,'digital.py',None,7,mp)
    elif a.stage=='digital-image':
        if not (root/'digital_phy'/f'm{c["digital_image_mod"]}'/'COMPLETE.json').exists():raise RuntimeError('Complete digital PHY training first')
        parallel([lambda j=j,i=i:run(root,'digital_image.py',j,i,mp) for i,j in enumerate(MODELS,1)])
    from report import report
    report(root,a.stage not in ('all','evaluate','digital-image'));make_archive(root)

if __name__=='__main__':main()
