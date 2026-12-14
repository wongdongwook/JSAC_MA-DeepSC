#!/usr/bin/env python3
"""Launch physical GPU index 1--7 only, with one independent process per GPU.
No DDP, no killing other processes. NVIDIA UUID mapping avoids CUDA index ambiguity.
"""
import argparse,csv,os,signal,subprocess,sys,time
from pathlib import Path
from experiment import add_prepare_args,ARMS,config_from_args,json_read

HERE=Path(__file__).resolve().parent

def smi(*args):
    return subprocess.check_output(['nvidia-smi',*args],text=True).strip()

def physical_gpus():
    rows=csv.reader(smi('--query-gpu=index,uuid,name,memory.used','--format=csv,noheader,nounits').splitlines(),skipinitialspace=True)
    return {int(i):{'uuid':u,'name':n,'used_mib':int(m)} for i,u,n,m in rows}

def busy_uuids():
    raw=smi('--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits')
    out={}
    for row in csv.reader(raw.splitlines(),skipinitialspace=True):
        if not row:continue
        if len(row)!=2 or not row[0].startswith('GPU-') or not row[1].isdigit():
            raise RuntimeError('Could not safely parse GPU compute-process inventory: '+str(row))
        out.setdefault(row[0],[]).append(row[1])
    return out

def check_devices(ids):
    info=physical_gpus();active=busy_uuids();mask=os.environ.get('CUDA_VISIBLE_DEVICES')
    if mask is not None:
        allowed=set(mask.split(','))
        # Do not override scheduler/external GPU masks.
        for i in ids:
            if i not in info or not (str(i) in allowed or info[i]['uuid'] in allowed):
                raise RuntimeError(f'GPU {i} is outside inherited CUDA_VISIBLE_DEVICES={mask!r}; use an appropriately allocated shell.')
    for i in ids:
        if i not in info:raise RuntimeError(f'Physical GPU {i} not present in nvidia-smi')
        q=info[i];pids=active.get(q['uuid'],[])
        if pids:raise RuntimeError(f'GPU {i} already has compute PIDs {pids}. No process killed. Choose idle GPU indices with --gpus.')
        if 'H100' not in q['name'].upper():print(f'WARNING physical GPU {i}: {q["name"]}, not H100',flush=True)
        print(f'GPU {i}: {q["name"]}, {q["uuid"]}, {q["used_mib"]} MiB used -> {ARMS[i][0]}',flush=True)
    return info

def env_for(i,info):
    env=os.environ.copy();env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=info[i]['uuid'],PYTHONUNBUFFERED='1',MPLBACKEND='Agg',OMP_NUM_THREADS=env.get('OMP_NUM_THREADS','2'),MKL_NUM_THREADS=env.get('MKL_NUM_THREADS','2'),MADEEPSC_PHYSICAL_GPU=str(i));return env

def launch(args):
    ids=[int(x) for x in args.gpus.split(',') if x.strip()]
    if not ids or len(set(ids))!=len(ids) or any(i not in ARMS for i in ids):raise ValueError('--gpus must be distinct physical indices from 1 through 7. GPU 0 is forbidden.')
    if args.steps<0 or args.workers<0 or args.checkpoint_every<1:raise ValueError('Invalid steps/workers/checkpoint interval')
    root=Path(args.out).expanduser().resolve();root.mkdir(parents=True,exist_ok=True);logdir=root/'logs';logdir.mkdir(exist_ok=True)
    args.out=str(root);args.data=str(Path(args.data).expanduser().resolve())
    if not Path(args.data).is_dir():raise FileNotFoundError(args.data)
    children=[];stopping=False
    def stop(signum,frame):
        nonlocal stopping
        if stopping:return
        stopping=True;print('Stopping only subprocesses started by this launcher (checkpoint at next safe update).',flush=True)
        for p in children:
            if p.poll() is None:p.terminate()
    signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
    info=check_devices(ids)
    if args.skip_prepare:
        if not (root/'READY.json').is_file() or json_read(root/'config.json')!=config_from_args(args):raise ValueError('--skip-prepare requires matching READY and config.json')
    else:
        prepare=[sys.executable,'-u',str(HERE/'experiment.py'),'prepare','--data',args.data,'--out',str(root),'--cr',str(args.cr),'--seed',str(args.seed),'--warmup',str(args.warmup),'--ramp',str(args.ramp),'--batch',str(args.batch),'--samples-per-group',str(args.samples_per_group),'--classifier-epochs',str(args.classifier_epochs),'--classifier-batch',str(args.classifier_batch),'--workers',str(args.workers)]
        if args.evaluator_checkpoint:prepare+=['--evaluator-checkpoint',str(Path(args.evaluator_checkpoint).expanduser().resolve())]
        if args.lpips:prepare+=['--lpips']
        lp=logdir/'prepare.log';print(f'Preparing data and independent classifiers ONCE on GPU {ids[0]}. Log: {lp}',flush=True)
        with lp.open('a',buffering=1) as f:
            p=subprocess.Popen(prepare,stdout=f,stderr=subprocess.STDOUT,env=env_for(ids[0],info),cwd=HERE,start_new_session=True);children.append(p);rc=p.wait()
        if rc or stopping:raise SystemExit(rc or 130)
        print('Shared preparation complete.',flush=True)
    if args.prepare_only or stopping:return
    # Recheck after the shared classifier preparation before allocating all GPUs.
    info=check_devices(ids);jobs=[]
    for i in ids:
        if stopping:break
        name=ARMS[i][0];lp=logdir/f'{name}.log';cmd=[sys.executable,'-u',str(HERE/'experiment.py'),'train','--out',str(root),'--arm',str(i),'--steps',str(args.steps),'--workers',str(args.workers),'--checkpoint-every',str(args.checkpoint_every)]
        with lp.open('a',buffering=1) as f:
            p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=env_for(i,info),cwd=HERE,start_new_session=True)
        children.append(p);jobs.append((i,p,lp));print(f'Started GPU {i}, PID {p.pid}, {lp}',flush=True)
    codes={}
    while len(codes)<len(jobs):
        for i,p,lp in jobs:
            rc=p.poll()
            if rc is not None and i not in codes:codes[i]=rc;print(f'GPU {i} exited {rc}; {lp}',flush=True)
        if len(codes)<len(jobs):time.sleep(3)
    print('Exit codes:',codes,flush=True);raise SystemExit(130 if stopping else int(any(v!=0 for v in codes.values())))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);add_prepare_args(p);p.add_argument('--gpus',default='1,2,3,4,5,6,7');p.add_argument('--steps',type=int,default=15000);p.add_argument('--checkpoint-every',type=int,default=500);p.add_argument('--prepare-only',action='store_true');p.add_argument('--skip-prepare',action='store_true');launch(p.parse_args())
