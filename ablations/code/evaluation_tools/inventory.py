"""Read-only asset discovery. Do not load pickle files, recurse into raw image folders or copy weights."""
import argparse,csv,os,subprocess,sys
from pathlib import Path
from common import *

def inventory(workspace,out,extra=()):
 workspace=Path(workspace).resolve();out=Path(out).resolve(); out.mkdir(parents=True,exist_ok=True)
 roots=[workspace,*[Path(p).expanduser().resolve() for p in extra]]
 files=[];digit_data=[];face_data=[];digit_runs=[];paper_runs={'digits':[],'celeba':[]};seen=set()
 for root in roots:
  if not root.is_dir():continue
  for dp,ds,fs in os.walk(root,followlinks=False):
   p=Path(dp)
   ds[:]=[d for d in ds if not d.startswith('.') and d not in ('__pycache__','node_modules','img_align_celeba','images','site-packages') and not (p/d).resolve().is_relative_to(out)]
   if p.is_relative_to(HERE) or p.is_relative_to(out):ds[:]=[];continue
   if p in seen:continue
   seen.add(p);names=set(fs)
   if all(f'{x}_{sp}.pt' in names for x in ('MNIST','MNISTM','SYN','USPS') for sp in ('train','test')):digit_data.append(str(p))
   # Find alternate spelling through the source loader later; report attribute root.
   if 'list_attr_celeba.txt' in names:face_data.append(str(p.parent if p.name=='Anno' else p))
   if 'last_requested_config.json' in names:
    try:
     c=read(p/'last_requested_config.json')['config']
     if 'conv_dim' in c and 'rate_mode' in c and (p/'checkpoints').exists():digit_runs.append(str(p))
    except Exception:pass
   if 'train_config.json' in names:
    try:
     c=read(p/'train_config.json'); dsname=c.get('dataset');
     if dsname in paper_runs and c.get('version')=='2.0.0':paper_runs[dsname].append(str(p))
    except Exception:pass
   for f in fs:
    q=p/f
    if q.suffix.lower() in ('.pt','.pth','.ckpt','.safetensors','.csv','.png','.jpg','.json','.ipynb','.py','.zip','.npz','.yaml','.yml','.txt') and (q.suffix.lower() not in ('.jpg','.png') or 'datasets' not in q.parts):
     try:s=q.stat();files.append({'path':str(q),'bytes':s.st_size,'mtime_ns':s.st_mtime_ns,'suffix':q.suffix})
     except OSError:continue
 def weight_rows():return [x for x in files if x['suffix'] in ('.pt','.pth','.ckpt','.safetensors')]
 for name,rows in [('experiment_inventory.csv',files),('server_weights.csv',weight_rows())]:
  with (out/name).open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=['path','bytes','mtime_ns','suffix']);w.writeheader();w.writerows(rows)
 assets={'workspace':str(workspace),'extra_roots':[str(x) for x in roots[1:]],'digits_data':sorted(set(digit_data)),'celeba_data':sorted(set(face_data)),'digits_mascn_root':sorted(set(digit_runs)),'digits_paper_root':sorted(set(paper_runs['digits'])),'celeba_paper_root':sorted(set(paper_runs['celeba'])),'server_sources':{s:(workspace/s).is_dir() for s in SOURCES},'direct_run_exists':(workspace/DIRECT_DIR/'config.json').is_file(),'files_count':len(files),'weights_count':len(weight_rows()),'low_cbr_digits_candidates':[x['path'] for x in files if 'digit' in x['path'].lower() and any(k in x['path'].lower() for k in ('extreme','low_cbr','lowrate','low_rate'))]}
 atomic_json(out/'assets.json',assets)
 print(json.dumps(assets,indent=2));return assets

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--workspace',default='~/sclee/JSAC');p.add_argument('--out',required=True);p.add_argument('--extra-root',action='append',default=[]);a=p.parse_args();inventory(Path(a.workspace).expanduser(),a.out,a.extra_root)
