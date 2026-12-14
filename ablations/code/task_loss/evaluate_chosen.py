"""After validation-based selection, evaluate ONE declared arm/checkpoint on untouched test.
Run with one explicitly allocated GPU. Do not use final test to choose arms or norm modes.
"""
import argparse, json
from dataclasses import replace
from pathlib import Path
import torch
import pandas as pd
import experiment as e
import full_repro as r
import monitor as v

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);p.add_argument('--arm',type=int,required=True,choices=tuple(e.ARMS));p.add_argument('--step',type=int,required=True);p.add_argument('--norm',choices=('input_stats','running_stats'),default='input_stats');p.add_argument('--workers',type=int,default=2);p.add_argument('--confirm-heldout',action='store_true');a=p.parse_args()
    if not a.confirm_heldout:raise ValueError('Declare arm, step and norm using validation before adding --confirm-heldout.')
    dev=e.device_from_env();root=Path(a.out).resolve();c,old,data,nets,info=e.load_prepared(root,a.workers,dev);s=e.settings(c);name=e.ARMS[a.arm][0];path=root/name/'snapshots'/f'g_{a.step:07d}.pt';ck=r.load(path)
    if ck['signature']!={'config':c,'data':info,'gpu_arm':a.arm,'arm':e.ARMS[a.arm]} or ck['step']!=a.step:raise ValueError('Wrong snapshot signature')
    g=r.build(old,'mascn',s.cr)['g'];g.load_state_dict(ck['g']);g.to(dev).eval().requires_grad_(False);del ck
    groups=r.face_balanced(data.te,replace(old,samples_per_group=None,sample_seed=old.sample_seed));ix=[int(i) for k in range(7) for i in groups[k]];x,y=v.cache_samples(data.te,ix,old,dev,s.val_batch)
    lp=r.m.make_lpips(dev) if c['lpips'] else None
    rows,_=v.validate_model(g,'mascn',nets['evaluator'],x,y,s,dev,a.step,name,snrs=(3,10,18),lpips_model=lp);df=pd.DataFrame(rows);df=df[df['norm']==a.norm].copy()
    out=root/'heldout_test'/f'{name}_step{a.step:07d}_{a.norm}';out.mkdir(parents=True,exist_ok=True)
    r.atomic_csv(df,out/'test.csv');r.m.atomic_json({'checkpoint_sha256':e.sha(path),'arm':name,'step':a.step,'norm':a.norm,'sample_ids':[data.te.records[i][0] for i in ix],'snrs':[3,10,18],'noise_draws':1,'note':'Single chosen CR model; not a full Fig. 6 sweep'},out/'manifest.json');print(df.to_string(index=False));print('Saved:',out)

if __name__=='__main__':main()
