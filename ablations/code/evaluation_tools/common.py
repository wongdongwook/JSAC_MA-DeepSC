"""Release-preparation helpers. No uploads or modifications of parent experiments."""
from pathlib import Path
import hashlib,json,os,tempfile,sys,time
HERE=Path(__file__).resolve().parent
METHODS=('MASCN','MDAN + DeepJSCC-V','CycleGAN + DeepJSCC-V','DeepJSCC-V (no DA)','DeepJSCC-V (Retrained; native reference)')
CRS=tuple(i/10 for i in range(1,10)); SNRS=(3,10,18)
ALLOWED_GPUS=(0,1,3,4,5)
DIRECT_JOBS=('analog_joint','q16_neural','q64_neural','q128_neural','q256_neural','q64_app')
DIRECT_DIR='runs/celeba_padc_direct_long_v2'; DIRECT_CODE='MADeepSC_PADC_Direct_Long_H200'
SOURCES=('MADeepSC_H100_7Ablations','CelebA_FullRate_7GPU','CelebA_VariableRate_H200','CelebA_ReconstructionFirst_H200','MADeepSC_Sionna_H200','MADeepSC_Sionna_Autoencoder_H200','MADeepSC_Sionna_Uncoded_H200','MADeepSC_Sionna_SoftCliff_H200','MADeepSC_PADC_Direct_H200',DIRECT_CODE)

def read(p):return json.loads(Path(p).read_text())
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,default=str).encode()).hexdigest()
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def atomic_json(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(x,indent=2,ensure_ascii=False,default=str));os.replace(q,p)
def atomic_csv(p,df):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp');df.to_csv(q,index=False,compression='gzip' if p.suffix=='.gz' else None);os.replace(q,p)
def unique_path(items,what):
 items=sorted(set(map(lambda x:str(Path(x).resolve()),items)))
 if len(items)!=1:raise RuntimeError(f'{what}: expected one verified candidate, found {len(items)}: {items}. Set explicit command-line path.')
 return Path(items[0])
def slug(s):return ''.join(c if c.isalnum() or c in '-_' else '_' for c in str(s))
def verify_immutable(p,sig):
 p=Path(p)
 if p.exists() and read(p)!=sig:raise RuntimeError(f'Existing result manifest differs: {p}. Choose a new --out directory; never mix experiments.')
 if not p.exists():atomic_json(p,sig)
def status(out,job,**d):atomic_json(Path(out)/'status'/f'{job}.json',{'job':job,'timestamp':time.time(),**d})
def safe_rel(p,root):
 try:return str(Path(p).resolve().relative_to(Path(root).resolve()))
 except ValueError:return str(p)
