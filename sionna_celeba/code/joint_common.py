"""Common run configuration, source integrity, and atomic files."""
import hashlib,json,os,random,sys
from pathlib import Path
import numpy as np
VERSION='padc-direct-mascn-long-v2'
PARENT_VERSION='padc-direct-mascn-v1'
PARENT_CODE_SHA='fedc6afd8d2ad5cf1b2d430dfe1b4bade3794357be6b52e48d7aae2ede07ac16'
GPUS=(3,4,5,6,7)
JOBS={'analog_joint':(0,'analog'),'q16_neural':(16,'neural'),'q64_neural':(64,'neural'),'q128_neural':(128,'neural'),'q256_neural':(256,'neural'),'q64_app':(64,'app')}
# GPU3 runs Q16 then the matched-budget analog control, never concurrently.
GPU_JOBS={3:('q16_neural','analog_joint'),4:('q64_neural',),5:('q128_neural',),6:('q256_neural',),7:('q64_app',)}
UNITS=(1,2,4,8,16,24,36,48,64,96,132,172)
SNRS=(-6.,-3.,0.,3.,6.,10.,18.,27.)
CAL_SNRS=(-6.,0.,3.,10.,18.,27.)
VAL_UNITS=(1,16,132)
VAL_SNRS=(-6.,-3.,0.,3.,10.,18.,27.)
SOURCE_MODEL='01_rec_seed1'
PATHS={'source_code':'CelebA_ReconstructionFirst_H200','source_run':'runs/celeba_h200_reconstruction_first_v1','phy_code':'MADeepSC_Sionna_H200','phy_run':'runs/celeba_sionna_transfer_v1'}
DEFAULTS={'version':VERSION,'steps':120000,'batch':16,'eval_batch':16,'chunk':4096,'warmup_steps':3000,'warmup_batch':2048,'cal_n':32,'val_per_group':8,'seed':20261208,'encoder_lr':7e-6,'decoder_lr':1.5e-5,'codebook_lr':3e-5,'neural_lr':1e-5,'warmup_lr':5e-4,'power_weight':.05,'bit_weight':.001,'edit_weight':1.,'edit_every':4,'tau_start':.45,'tau_end':.09,'high_psnr_tol':.5,'edit_tol':5.,'gpu_cache':True}
# Hashes from the user's completed digital-autoencoder experiment manifest.
EXPECTED={'source_run/01_rec_seed1/final.pt':'41e6979d2c07a2cfd20b61e50d44a3100d2e5dfa39d8f14de44224b90b792443','source_run/classifiers/evaluator/best.pt':'9287803936660b6be9af45e459ef22f976ea7260761c209a1e40b1c9a29151d8','source_run/cache/READY.json':'c6f696585b784a01d34ebc460d894fe1e3cd35b972c3859da56db670534bc83e','phy_run/digital_phy/m4/final.pt':'c715860f8e8d0513f630fd0694d4e4ee7811ac859fee2ebe34667ff24cd4bf42','phy_run/digital_phy/m6/final.pt':'afcdf49eb70b47e83603f9bfe8d3860868725af14bf086d1fa228bcd58c21df9'}
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def code_hash(p):
    h=hashlib.sha256()
    for f in sorted(Path(p).glob('*.py')):h.update(f.name.encode());h.update(sha(f).encode())
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def atomic_json(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(obj,indent=2,allow_nan=False));os.replace(t,p)
def atomic_csv(p,obj):
    import pandas as pd
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');(obj if isinstance(obj,pd.DataFrame) else pd.DataFrame(obj)).to_csv(t,index=False);os.replace(t,p)
def save(p,obj):
    import torch
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');torch.save(obj,t);os.replace(t,p)
def load(p):
    import torch
    return torch.load(p,map_location='cpu',weights_only=True)
def source_hashes(c):
    files={}
    for k,v in EXPECTED.items():
        root,rel=k.split('/',1);p=Path(c[root])/rel
        if not p.is_file():raise FileNotFoundError(p)
        h=sha(p)
        if h!=v:raise RuntimeError(f'Source checkpoint/cache differs from original manifest: {p}. Do not substitute weights silently.')
        files[k]=h
    for k in ('source_code','phy_code'):
        for p in sorted(Path(c[k]).glob('*.py')):files[k+'/'+p.name]=sha(p)
    for k in ('source_run','phy_run'):files[k+'/config.json']=sha(Path(c[k])/'config.json')
    for m in (4,6):
        p=Path(c['phy_run'])/'digital_phy'/f'm{m}'/'COMPLETE.json';a=read(p)
        if a['trained_steps']!=30000 or a['m']!=m:raise RuntimeError('Expected completed original PHY: '+str(p))
        files['phy_run/'+str(p.relative_to(c['phy_run']))]=sha(p)
    return files
def seed_all(s):
    import torch
    s=int(s);random.seed(s);np.random.seed(s%(2**32));torch.manual_seed(s)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(s)
    from phy_channels import seed_phy
    seed_phy(s)
def grid(val=False,dense=False):
    pairs={(u,s) for u in (VAL_UNITS if val else UNITS) for s in (VAL_SNRS if val else SNRS)}
    if dense and not val:pairs.update((u,i/4) for u in VAL_UNITS for i in range(13))
    return sorted(pairs)
def key(u,s):return f'u{u:03d}_snr{float(s):+06.2f}'
def rate(u):return u/384.
def source_setup(c,dev):
    sys.path[:0]=[c['source_code'],c['phy_code']]
    import rf_train as T
    from phy_channels import setup_sionna
    ver=setup_sionna(dev);old=read(Path(c['source_run'])/'config.json');T.setup(dev,old)
    if ver!='2.2.0':raise RuntimeError(f'Expected Sionna 2.2.0 used for previous runs; got {ver}')
    return T,old,ver
