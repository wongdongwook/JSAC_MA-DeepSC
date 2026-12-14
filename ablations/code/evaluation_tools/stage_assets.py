"""Private source and weight provenance staging. No publish or network actions."""
from common import *
import argparse,csv,shutil,subprocess

def main():
 p=argparse.ArgumentParser();p.add_argument('--workspace',default='~/sclee/JSAC');p.add_argument('--eval-out',required=True);p.add_argument('--out',required=True);p.add_argument('--copy-weights',action='store_true',help='Copy existing weight files to local private staging only; can consume many GB');a=p.parse_args();root=Path(a.workspace).expanduser().resolve();eo=Path(a.eval_out).expanduser().resolve();out=Path(a.out).expanduser().resolve();out.mkdir(parents=True,exist_ok=True)
 if out==root or any(out.is_relative_to(root/s) for s in SOURCES) or out.is_relative_to(root/'runs'):raise ValueError('Use dedicated private staging directory outside source folders and runs')
 rows=[];missing=[];srcdest=out/'server_sources';srcdest.mkdir(exist_ok=True)
 for name in SOURCES:
  src=root/name
  if not src.is_dir():missing.append(name);continue
  for f in src.rglob('*'):
   if not f.is_file() or f.is_symlink() or f.suffix not in ('.py','.sh','.md','.txt','.yaml','.yml','.toml','.json','.ipynb','.cfg','.ini','.cff'):continue
   rel=f.relative_to(src)
   if any(x.startswith('.') or x in ('runs','cache','data','datasets','checkpoints','logs','__pycache__') for x in rel.parts):continue
   if f.stat().st_size>20*2**20:continue
   d=srcdest/name/rel;d.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,d);rows.append({'source':str(f),'local_copy':str(d.relative_to(out)),'sha256':sha(f),'bytes':f.stat().st_size})
 atomic_json(out/'source_manifest.json',{'files':rows,'missing_source_dirs':missing,'private_review_only':True,'warning':'Review all source and notebook contents for secrets, license, user paths and output metadata before publication.'})
 files={}
 def add(p,role):
  p=Path(p);files.setdefault(str(p),[]).append(role)
 # Exact weight choices from evaluation manifests, not glob-based ranking by latest mtime.
 for ds in ('digits_paper','celeba_paper','digits_extreme'):
  p=eo/ds/'manifest.json'
  if p.exists():
   for x in read(p)['checkpoints']:add(x['path'],ds)
 for j in DIRECT_JOBS:
  for f in ('initial.pt','selected.pt','latest.pt','milestone_040000.pt','milestone_080000.pt','milestone_120000.pt'):
   add(root/DIRECT_DIR/j/f,'direct_'+j)
 # Include reconstruction-first source checkpoints (all existing model files, not just a guessed name).
 for base in [root/'runs/celeba_h200_reconstruction_first_v1',root/'runs/celeba_sionna_transfer_v1']:
  if base.exists():
   for f in base.rglob('*.pt'):
    if f.name in ('shared_validation.pt',) or 'cache' in f.parts:continue
    if f.name in ('latest.pt','final.pt','selected.pt','best.pt','initial.pt','final_gen.pt') or 'classifiers' in f.parts:add(f,'source_dependency')
 records=[]
 for i,(path,roles) in enumerate(sorted(files.items())):
  p=Path(path);ok=p.is_file();h=sha(p) if ok else None;rec={'path':path,'roles':roles,'exists':ok,'sha256':h,'bytes':p.stat().st_size if ok else None,'hub_url':None,'license_status':'AUTHOR_APPROVAL_REQUIRED','public':False}
  if ok and a.copy_weights:
   dest=out/'private_weights'/f'{i:04d}_{p.parent.name}'/p.name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest);assert sha(dest)==h;rec['local_copy']=str(dest.relative_to(out))
  records.append(rec)
 atomic_json(out/'checkpoint_manifest.json',records)
 try:(out/'requirements-lock.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
 except Exception as e:print(e)
 try:(out/'nvidia-smi.txt').write_text(subprocess.check_output(['nvidia-smi','-q'],text=True))
 except Exception as e:print(e)
 for ds in ('digits_paper','celeba_paper'):
  for n in ('dataset_split.json','manifest.json','model_parameters.csv','clean_classifier_accuracy.csv','missing.json','COMPLETE.json'):
   f=eo/ds/n
   if f.is_file():d=out/'manifests'/ds/n;d.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,d)
 print('PRIVATE staging:',out,'source files:',len(rows),'checkpoint entries:',len(records),'missing',sum(not r['exists'] for r in records),'No upload performed.')
if __name__=='__main__':main()
