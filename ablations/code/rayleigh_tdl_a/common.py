from __future__ import annotations
import hashlib,json,os,sys,time
from pathlib import Path
import pandas as pd
import torch

MODELS=['05_original_joint','01_rec_seed1','03_late_task_seed1']
NAMES={'05_original_joint':'Original-loss MASCN','01_rec_seed1':'Reconstruction-first','03_late_task_seed1':'Late adaptive task'}
JOBS={f'{c}_{j}':(c,j) for c in ('flat','tdl') for j in MODELS}

def json_write(path,data):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(data,indent=2,allow_nan=False));t.replace(p)
def csv_write(path,rows):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');pd.DataFrame(rows).to_csv(t,index=False);t.replace(p)
def save(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');torch.save(obj,t);t.replace(p)
def read_json(p):return json.loads(Path(p).read_text())
def file_hash(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
def package_hash(p):
    h=hashlib.sha256()
    for q in sorted(Path(p).glob('*.py')):
        if q.name.startswith('test_'):continue
        h.update(q.name.encode());h.update(q.read_bytes())
    return h.hexdigest()
def source_import(config):
    src=Path(config['source_code']);root=Path(config['source_run']);assert (src/'rf_train.py').is_file()
    sys.path.insert(0,str(src))
    import rf_train as T
    import full_repro as r
    old=T.read_cfg(root)
    if old.get('code_sha')!=package_hash(src):raise RuntimeError('RF source hash differs from original run config. Use the exact source package used for training.')
    if old.get('smoke'):raise RuntimeError('Source is a synthetic smoke run.')
    if old.get('version')!='reconstruction-first-v1.0':raise RuntimeError('Unexpected source version')
    if not (root/'cache'/'READY.json').is_file():raise RuntimeError('Source cache not ready')
    manifest=read_json(root/'cache'/'READY.json')
    if manifest['config_id']!=r.digest(old):raise RuntimeError('Source cache config mismatch')
    for k in ('train','val','test'):
        if r.sha(root/'cache'/f'{k}_ids.txt')!=manifest['id_hashes'][k]:raise RuntimeError(f'ID manifest mismatch for {k}')
    for j in MODELS:
        p=root/j/'final.pt'
        if not p.is_file() or not (root/j/'COMPLETE.json').is_file():raise RuntimeError(f'Missing completed source model: {j}')
    for j in ('teacher','evaluator'):
        if not (root/'classifiers'/j/'best.pt').is_file():raise RuntimeError(f'Missing source {j}')
    return root,old,T
