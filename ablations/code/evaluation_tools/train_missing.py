"""Optional explicit retraining using the actual Colab training modules.
Never launched automatically by release evaluation. Always creates a separate training run.
"""
from common import *
import argparse
sys.path.insert(0,str(HERE/'legacy'))
import full_repro as r
import madeepsc as m

def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['digits','celeba'],required=True);p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--digit-root');p.add_argument('--methods',nargs='+',choices=r.METHODS,default=list(r.METHODS));p.add_argument('--crs',nargs='+',type=float,default=list(CRS));p.add_argument('--digit-mascn',action='store_true');p.add_argument('--epochs',type=int);p.add_argument('--workers',type=int,default=2);a=p.parse_args();out=Path(a.out).expanduser().resolve();out.mkdir(parents=True,exist_ok=True);dev=r.device_get();assert dev.type=='cuda';data=str(Path(a.data).expanduser().resolve())
 if a.dataset=='digits':
  dr=Path(a.digit_root).expanduser().resolve() if a.digit_root else out/'mascn_repo_full_seed2026_id0_label1_off_bs128'
  if a.digit_mascn:
   if a.digit_root:raise ValueError('For new digit MASCN training omit --digit-root: do not overwrite parent')
   cfg=m.Config(data_dir=data,output_dir=str(out),run_name=dr.name,crs=tuple(a.crs),epochs=a.epochs or 100,batch_size=128,eval_batch_size=128,conv_dim=64,seed=2026,workers=a.workers,cache_local=False);m.train_all(cfg,dev)
  c=r.Config(dataset='digits',data_dir=data,digit_run_root=str(dr),output_dir=str(out/'paper'),train_crs=tuple(a.crs),eval_crs=tuple(a.crs),train_methods=tuple(x for x in a.methods if x!='MASCN'),epochs=a.epochs or 20,cycle_epochs=a.epochs or 20,batch_size=128,eval_batch_size=128,workers=a.workers,cycle_conv=12,digit_mdan_conv=64,jscc_width=256,noise_mode='repo_iid',lpips=False)
 else:c=r.Config(dataset='celeba',data_dir=data,output_dir=str(out/'paper'),train_crs=tuple(a.crs),eval_crs=tuple(a.crs),train_methods=tuple(a.methods),epochs=a.epochs or 20,cycle_epochs=a.epochs or 20,face_cache=str(out/'cache'),batch_size=16,eval_batch_size=16,workers=a.workers,face_conv=64,cycle_conv=16,jscc_width=256,noise_mode='repo_iid')
 r.run_train(c,dev);print('New paper root:',c.root)
if __name__=='__main__':main()
