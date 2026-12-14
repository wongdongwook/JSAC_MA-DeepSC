#!/usr/bin/env python3
"""7-GPU launcher. Existing experiment trees are never reused implicitly."""
import argparse,fcntl,hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed

HERE=Path(__file__).resolve().parent
DEFAULT_OUT='runs/celeba_h200_reconstruction_first_v1'
DEFAULTS=dict(version='reconstruction-first-v1.0',batch=64,pre_g=120000,gan_g=120000,fine_g=40000,n_critic=5,width=64,lr=1e-4,domain_weight=.1,adv_weight=.1,cycle_weight=5.,lpips_weight=2.,lpips_batch=16,same_domain_edit_weight=10.,task_cap=.05,task_grad_ratio=.1,task_ramp_g=20000,domain_ramp_g=20000,gate_psnr_drop=.75,gate_ssim_drop=.03,gate_lpips_rise=.03,repair_rec_multiplier=1.5,classifier_epochs=15,classifier_batch=64,split_seed=1234,seed=2026,eval_seed=7310,eval_batch=64,val_per_group=16,quick_per_group=4,preview_n=2,test_repeats=3,live_g=5000,sweep_g=20000,checkpoint_g=2000,log_g=500,prepare_workers=8,cpu_threads=2,gpu_cache=True,tf32=True,smoke=False)
MAIN=[['01_rec_seed1'],['02_rec_seed2'],['03_late_task_seed1'],['04_late_task_seed2'],['05_original_joint'],['06_jscc_perceptual','06_jscc_mse'],['07_mdan']]
BANK=[f'domain_{i}_{n}' for i,n in enumerate(('Black_Hair','Blond_Hair','Brown_Hair','Male','Female','Young','Old'))]
EVAL=[[a[0]] for a in MAIN[:5]]+[['06_jscc_mse','06_jscc_perceptual'],['separated']]
children=set();stop=False

def sig_handler(*_):
    global stop;stop=True
    for p in list(children):
        if p.poll() is None:p.terminate()

def code_sha():
    h=hashlib.sha256()
    for p in sorted(HERE.glob('*.py')):
        if p.name.startswith('test_'):continue
        h.update(p.name.encode());h.update(p.read_bytes())
    return h.hexdigest()

def save_json(p,d):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2));t.replace(p)

def get_gpus(gpus):
    if len(gpus)!=7 or set(gpus)!=set(range(1,8)):raise ValueError('This launcher requires exactly GPU 1,2,3,4,5,6,7; GPU 0 is excluded')
    txt=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader,nounits'],text=True);mapping={int(a.strip()):b.strip() for a,b in (l.split(',',1) for l in txt.splitlines() if l.strip())}
    if not all(g in mapping for g in gpus):raise RuntimeError('Missing requested physical GPU indices')
    used=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True).strip();busy=[]
    for line in used.splitlines():
        if ',' in line:
            uid,pid=(a.strip() for a in line.split(',',1));busy.extend((g,pid) for g in gpus if mapping[g]==uid)
    if busy:raise RuntimeError(f'GPUs occupied: {busy}. Existing processes are NOT terminated automatically.')
    return [mapping[g] for g in gpus]

def run(root,action,job=None,gpu=None,uid=None,until=None):
    if stop:raise RuntimeError('Interrupted')
    log=root/'logs'/f'{action}_{job or "data"}.log';log.parent.mkdir(exist_ok=True)
    cmd=[sys.executable,'-u',str(HERE/'rf_train.py'),'--out',str(root),'--action',action]
    if job:cmd+=['--job',job]
    if until is not None:cmd+=['--until-g',str(until)]
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=uid or '';env['PYTHONUNBUFFERED']='1';env.setdefault('OMP_NUM_THREADS','2');env.setdefault('MKL_NUM_THREADS','2');env.setdefault('MPLBACKEND','Agg')
    print('START',action,job,'physical GPU',gpu,'log',log,flush=True)
    with log.open('a') as f:
        f.write('\n'+time.strftime('%F %T')+' '+str(cmd)+'\n');f.flush();p=subprocess.Popen(cmd,env=env,cwd=HERE,stdout=f,stderr=subprocess.STDOUT);children.add(p)
        try:rc=p.wait()
        finally:children.discard(p)
    if rc!=0 or stop:raise RuntimeError(f'{action} {job}: exit {rc}; inspect {log}')
    print('DONE',action,job,flush=True)

def parallel(root,action,queues,gpus,uuids,until=None):
    def worker(i):
        for j in queues[i]:run(root,action,j,gpus[i],uuids[i],until)
    with ThreadPoolExecutor(max_workers=len(queues)) as ex:
        fs=[ex.submit(worker,i) for i in range(len(queues))]
        try:
            for f in as_completed(fs):f.result()
        except BaseException:
            sig_handler();raise

def status(root):
    cfg=json.loads((root/'config.json').read_text());print('Run:',root,'G budgets:',[cfg[k] for k in ('pre_g','gan_g','fine_g')],'batch',cfg['batch'])
    print('Data ready:',(root/'cache'/'READY.json').exists())
    for n in ('teacher','evaluator'):print(n,'complete:',(root/'classifiers'/n/'COMPLETE.json').exists())
    for j in [a for q in MAIN for a in q]+BANK:
        p=root/j/'status.json';complete=(root/j/'COMPLETE.json').exists()
        if not p.exists():print(j,'pending');continue
        s=json.loads(p.read_text());g=s['g_updates'];target=s['target_g'];tt=s['train_seconds'];et=s['eval_seconds'];d=s['d_updates'];speed=g/max(tt,1e-9)
        # Phase-specific changes make this a historical-rate extrapolation only.
        eta=(target-g)/max(speed,1e-9)/3600;ps=s.get('phase_stats',{}).get(s['phase'],{});phase_rate=ps.get('g_updates',0)/max(ps.get('seconds',0),1e-9);phase_end=cfg['pre_g'] if s['phase']=='reconstruction' else cfg['pre_g']+cfg['gan_g'] if s['phase']=='domain_adaptation' else target;phase_eta=f'{max(0,phase_end-g)/phase_rate/3600:.1f}h' if phase_rate else 'n/a';print(f'{j:28s} G {g:7d}/{target} ({100*g/target:5.1f}%) D {d:8d} {s["phase"]:18s} gate={s["task_gate"]} task-G={s["task_active_g"]} train={tt/3600:.2f}h eval={et/3600:.2f}h phase ETA~{phase_eta} historical whole-run ETA~{eta:.1f}h {"COMPLETE" if complete else ""}')
    print('Final evaluation:',[p.parent.name for p in root.glob('evaluation/*/COMPLETE.json')]);print('Report:',(root/'paper_figures.zip').exists())

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data');ap.add_argument('--out',default=DEFAULT_OUT);ap.add_argument('--gpus',default='1,2,3,4,5,6,7');ap.add_argument('--stage',choices=['all','prepare','classifiers','train','domain-bank','evaluate','report','live-report','status'],default='all');ap.add_argument('--until-g',type=int,help='Absolute G/optimizer updates per job; pause main training at this limit');
    for key in ('batch','pre_g','gan_g','fine_g','width','classifier_epochs','classifier_batch','eval_batch','val_per_group','quick_per_group','test_repeats','live_g','sweep_g','checkpoint_g','lpips_batch','prepare_workers','domain_ramp_g','task_ramp_g'):
        ap.add_argument('--'+key.replace('_','-'),type=int)
    for key in ('task_cap','task_grad_ratio','domain_weight','adv_weight','gate_psnr_drop','gate_ssim_drop','gate_lpips_rise','lr','lpips_weight'):
        ap.add_argument('--'+key.replace('_','-'),type=float)
    ap.add_argument('--no-gpu-cache',action='store_true');ap.add_argument('--no-tf32',action='store_true');args=ap.parse_args();root=Path(args.out).expanduser().resolve();p=root/'config.json'
    if args.stage in ('status','live-report','report'):
        if args.stage=='status':status(root)
        else:
            from rf_report import report
            report(root,args.stage=='live-report')
        return
    root.mkdir(parents=True,exist_ok=True)
    # Exclusive run-level lock protects launchers, never used by read-only reports/status.
    lock=(root/'launcher.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    override={k:getattr(args,k) for k in DEFAULTS if hasattr(args,k) and getattr(args,k) is not None}
    if args.data:override['data_dir']=str(Path(args.data).expanduser().resolve())
    if args.no_gpu_cache:override['gpu_cache']=False
    if args.no_tf32:override['tf32']=False
    if p.exists():
        cfg=json.loads(p.read_text());diff={k:(cfg.get(k),v) for k,v in override.items() if cfg.get(k)!=v}
        if diff:raise ValueError(f'Run settings are immutable; choose a new --out: {diff}')
        if cfg['code_sha']!=code_sha():raise RuntimeError('Code differs from saved run; use a new output folder')
    else:
        if 'data_dir' not in override:raise ValueError('--data is required for new run')
        cfg={**DEFAULTS,**override,'code_sha':code_sha()}
        if any(cfg[k]<=0 for k in ('batch','pre_g','gan_g','fine_g','live_g','sweep_g','checkpoint_g','test_repeats','eval_batch','val_per_group','quick_per_group','lpips_batch')):raise ValueError('All budgets and intervals must be positive')
        if cfg['batch']<2 or cfg['classifier_batch']<2:raise ValueError('Batch must be >=2')
        if any(cfg[k]<0 for k in ('task_cap','task_grad_ratio','domain_weight','adv_weight','gate_psnr_drop','gate_ssim_drop','gate_lpips_rise','lpips_weight')):raise ValueError('Loss weights and gate tolerances must be nonnegative')
        if cfg['lr']<=0 or cfg['width']<2 or cfg['task_ramp_g']<1 or cfg['domain_ramp_g']<1:raise ValueError('Invalid width, LR or ramp')
        save_json(p,cfg)
    signal.signal(signal.SIGTERM,sig_handler);signal.signal(signal.SIGINT,sig_handler)
    gpus=list(map(int,args.gpus.split(','))); uuids=None
    if args.stage!='prepare':uuids=get_gpus(gpus)
    if args.stage in ('all','prepare'):run(root,'prepare')
    if args.stage=='prepare':return
    if not (root/'cache'/'READY.json').exists():raise RuntimeError('Run --stage prepare first')
    if args.stage in ('all','classifiers'):parallel(root,'classifier',[['teacher'],['evaluator']],gpus,uuids)
    if args.stage=='classifiers':return
    if not all((root/'classifiers'/n/'COMPLETE.json').exists() for n in ('teacher','evaluator')):raise RuntimeError('Run --stage classifiers first')
    if args.stage in ('all','train'):parallel(root,'train',MAIN,gpus,uuids,args.until_g)
    if args.stage=='train' or (args.stage=='all' and args.until_g is not None and args.until_g<cfg['pre_g']+cfg['gan_g']+cfg['fine_g']):return
    if args.stage in ('all','domain-bank'):parallel(root,'train',[[j] for j in BANK],gpus,uuids)
    if args.stage=='domain-bank':return
    if args.stage in ('all','evaluate'):
        missing=[j for j in [a for q in MAIN for a in q]+BANK if not (root/j/'COMPLETE.json').exists()]
        if missing:raise RuntimeError(f'Incomplete models: {missing}')
        parallel(root,'evaluate',EVAL,gpus,uuids)
        from rf_report import report
        report(root)
if __name__=='__main__':main()
