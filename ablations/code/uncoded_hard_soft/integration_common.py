"""Read-only reuse of exact RF-v1 and Sionna-transfer-v1 packages and checkpoints."""
from __future__ import annotations
import hashlib,json,sys,os,math
from pathlib import Path

VERSION='uncoded-cliff-v1'
UNITS=(1,2,4,8,16,24,36,48,64,96,132,172)
SNRS=(-6.,-3.,*tuple(i/4 for i in range(13)),6.,10.,18.)
ANCHOR_UNITS=(3,9,33)
EVAL_UNITS=(1,2,3,4,8,9,16,33)
VAL_UNITS=(1,4,16)
COARSE_SNRS=(-6.,-3.,0.,1.,2.,3.,6.,10.,18.)
VAL_SNRS=(-6.,-3.,0.,1.5,3.,6.,18.)
MODELS=('05_original_joint','01_rec_seed1','03_late_task_seed1')
NAMES=dict(zip(MODELS,('Original-loss MASCN','Reconstruction-first','Late adaptive task')))
JOBS={j:(scheme,'01_rec_seed1') for j,scheme in [('qam_hard','qam'),('learned_hard','learned'),('qam_soft','qam'),('learned_soft','learned'),('learned_soft_rx','learned')]}
GPUS=(3,4,5,6,7)
FIT_JOB='learned_soft_rx'
def is_soft(job):return job in ('qam_soft','learned_soft','learned_soft_rx')
K,N,BITS=768,1536,4
DENOM=3*128*128

def read_json(p):return json.loads(Path(p).read_text())
def json_write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(d,indent=2,allow_nan=False));t.replace(p)
def csv_write(p,rows):
    import pandas as pd
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');pd.DataFrame(rows).to_csv(t,index=False);t.replace(p)
def save(p,obj):
    import torch
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');torch.save(obj,t);t.replace(p)
def file_hash(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
def code_hash(p):
    h=hashlib.sha256()
    for q in sorted(Path(p).glob('*.py')):
        if q.name.startswith('test_'):continue
        h.update(q.name.encode());h.update(q.read_bytes())
    return h.hexdigest()

def modulation(s,policy):
    if policy=='adaptive':return 2 if s<9 else 4 if s<12 else 6
    if policy in ('fixed2','fixed4','fixed6'):return int(policy[-1])
    raise ValueError(policy)
def rate_cost(u,m):
    if u not in EVAL_UNITS or m!=2:raise ValueError((u,m))
    payload=u*256*BITS;pad=(-payload)%m;sym=(payload+pad)//m
    assert sym%128==0 and sym//128<=172
    return dict(units=u,latent_cbr=u/384,payload_bits=payload,pad_bits=pad,transmitted_bits=payload+pad,transmitted_symbols=sym,actual_cbr=sym/DENOM,analog_matched_units=sym//128,modulation_bits=m,code_rate=1.,channel_coding='none',latent_units_seen_in_training=u in UNITS)
def plan(policy,snrs=SNRS):
    if policy!='fixed2':raise ValueError('Fixed QPSK only')
    rows=[]
    for s in snrs:
        for u in EVAL_UNITS:
            r=rate_cost(u,2);rows.append(dict(snr_db=s,budget_units=r['analog_matched_units'],budget_cbr=r['actual_cbr'],budget_symbols=r['transmitted_symbols'],feasible=True,unused_symbols=0,**r))
    return rows
def conditions(policy,snrs=None,panel=False):
    custom=snrs is not None
    if snrs is None:snrs=VAL_SNRS if panel else SNRS
    return [r for r in plan(policy,snrs) if (not panel or r['units'] in VAL_UNITS) and (panel or custom or r['units'] in ANCHOR_UNITS or r['snr_db'] in COARSE_SNRS)]

def sources(c,need_hash=True):
    code=Path(c['source_code']);phy_code=Path(c['phy_code']);run=Path(c['source_run']);prun=Path(c['phy_run'])
    if not all(p.is_dir() for p in (code,phy_code,run,prun)):raise FileNotFoundError('Missing RF or Sionna source directory/run; use --source-code --source-run --phy-code --phy-run.')
    pc=read_json(prun/'config.json');old=read_json(run/'config.json')
    if code_hash(phy_code)!=pc['transfer_code_sha']:raise RuntimeError('Prior Sionna source code hash mismatch. Restore exact original package.')
    if code_hash(code)!=old['code_sha']:raise RuntimeError('RF source code hash mismatch. Restore exact original package.')
    if Path(pc['source_run']).resolve()!=run.resolve():raise RuntimeError('PHY source run does not match requested RF run. Use original run paths.')
    if not (prun/'PREFLIGHT.json').is_file():raise RuntimeError('Missing prior actual Sionna preflight.')
    for m in (2,):
        p=prun/'digital_phy'/f'm{m}';d=read_json(p/'COMPLETE.json')
        if not (p/'final.pt').is_file() or (d['k'],d['n'],d['m'])!=(K,N,m):raise RuntimeError('Missing/incompatible PHY '+str(p))
    sys.path.insert(0,str(phy_code))
    from common import source_import
    root,old,T=source_import(c)
    hashes={}
    if need_hash:
        files=[run/j/'final.pt' for j in MODELS]+[run/'classifiers'/'evaluator'/'best.pt',run/'cache'/'READY.json']+[prun/'digital_phy'/f'm{m}'/'final.pt' for m in (2,)]
        hashes={str(p):file_hash(p) for p in files}
    return root,old,T,pc,hashes
