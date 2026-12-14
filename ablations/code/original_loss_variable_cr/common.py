from pathlib import Path
import os,json,hashlib,random,csv,sys
import numpy as np
import torch
VERSION='celeba-variable-paper-v1'
CRS=tuple(round(i/10,1) for i in range(1,10))
SNRS=(3,10,18)
N=49152

def read(p):return json.loads(Path(p).read_text())
def atomic_json(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(obj,indent=2,allow_nan=False));os.replace(t,p)
def save(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');torch.save(obj,t);os.replace(t,p)
def load(p):return torch.load(p,map_location='cpu',weights_only=True)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def code_sha():
    h=hashlib.sha256()
    for p in sorted(Path(__file__).parent.glob('*.py')):
        h.update(p.name.encode());h.update(p.read_bytes())
    return h.hexdigest()
def verify(p,obj):
    p=Path(p)
    if p.exists():
        if read(p)!=obj:raise RuntimeError(f'Immutable manifest mismatch: {p}. Use a new output directory.')
    else:atomic_json(p,obj)
def seed_all(s):random.seed(s);np.random.seed(s%(2**32));torch.manual_seed(s);torch.cuda.manual_seed_all(s) if torch.cuda.is_available() else None
def rng_state():return {'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],'python':random.getstate()}
def restore_rng(s):
    torch.set_rng_state(s['torch']);random.setstate(s['python']);
    if torch.cuda.is_available() and s['cuda']:torch.cuda.set_rng_state_all(s['cuda'])
def append(p,row,fields=None):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(row));
        if f.tell()==0:w.writeheader()
        w.writerow(row)
def truncate(p,step,key='step'):
    p=Path(p)
    if not p.exists():return
    with p.open(newline='') as f:
        r=csv.DictReader(f);fields=r.fieldnames;rows=[x for x in r if int(x[key])<=step]
    t=p.with_name(p.name+'.tmp')
    with t.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    os.replace(t,p)
def atomic_frame(p,df):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');df.to_csv(t,index=False,compression='gzip' if p.suffix=='.gz' else None);os.replace(t,p)
def status(root,job,**kw):atomic_json(Path(root)/'status'/f'{job}.json',kw)
def config(root):
    c=read(Path(root)/'config.json')
    if c['code_sha']!=code_sha():raise RuntimeError('Source code changed since run creation. Use original code or new output.')
    return c
