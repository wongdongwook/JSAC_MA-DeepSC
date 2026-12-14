"""Experiment geometry and dependency plan; source paths are explicit."""
from common import *
import itertools
VERSION='fourdigits-variable-paper-v2'
DOMAINS=('MNIST','MNISTM','SYN','USPS')
CRS=(.2,.7,.1,.3,.4,.5,.6,.8,.9)
PAPER_KS=tuple(round(3072*r/10) for r in range(1,11))
KS=tuple(sorted(set((8,16,32,64,128,192,288,384,512,768,1056,1376)+PAPER_KS)))
PAPER_JOB="mascn_variable"
SNRS=(-6,-3,0,3,6,10,18,27)
ANCHORS=(-6,0,3,10,18,27)
ARMS={'analog_joint':(0,'analog'),'q4_neural':(4,'neural'),'q8_neural':(8,'neural'),'q16_neural':(16,'neural'),'q64_neural':(64,'neural'),'q128_neural':(128,'neural'),'q256_neural':(256,'neural'),'q64_app':(64,'app')}
BASES=['mdan',*[f'cycle_{a}_{b}' for a,b in itertools.combinations(range(4),2)],*[f'jscc_{d}' for d in DOMAINS]]
CLFS=[f'classifier_{d}' for d in DOMAINS]
MAS=lambda cr:f'mascn_cr_{cr:.3f}'
DEFAULTS=dict(recipe='paper20',paper_epochs=20,baseline_epochs=20,classifier_epochs=25,base_steps=40000,joint_steps=80000,paper_batch=128,batch=64,eval_batch=128,test_n=0,repeats=3,dense_n=256,val_n=32,panel_n=4,phy_warmup=3000,seed=2026,task_weight=.02,edit_every=1,lpips_weight=.1,bit_weight=.001,power_weight=.05,chunk=4096,trusted_pt=False,gpu_cache=True,tf32_extension=True,pilot=False)

def jobs(c):
 # Priority is topological AND dynamic: workers take ready jobs; no barriers between unrelated tasks.
 j={PAPER_JOB:[],**{x:[] for x in CLFS},'variable_base':[PAPER_JOB,*CLFS]}
 j.update({f'fit_{a}':['variable_base'] for a in ARMS})
 j.update({x:[] for x in BASES})
 j.update({f'eval_paper_{cr:.3f}':[PAPER_JOB,*BASES,*CLFS] for cr in CRS})
 j['eval_prefix_ood']=[PAPER_JOB,*BASES,*CLFS]
 j.update({f'eval_{a}':[f'fit_{a}'] for a in ARMS})
 j['eval_analog_frozen']=['variable_base'];j['eval_q64_cross_app']=['fit_q64_neural']
 j['clean_eval']=CLFS.copy();j['latency']=[f'fit_{a}' for a in ARMS]
 return j

def grid(dense=False):
 if not dense:return [(k,float(s)) for k in KS for s in SNRS]
 return [(k,i/4) for k in (8,128,1056) for i in range(13)]

def ckpath(root,job):
 p=Path(root)
 if job==PAPER_JOB:return p/'paper_mascn'/'checkpoints'/'variable_cr'
 if job in BASES:return p/'paper_baselines'/'checkpoints'/job
 if job.startswith('fit_'):return p/'extension'/job[4:]
 if job=='variable_base':return p/'extension'/job
 if job.startswith('eval_') or job in ('clean_eval','latency'):return p/'evaluation'/job
 return p/'jobs'/job

def code_sha():return digest({str(p.relative_to(HERE)):sha(p) for p in sorted(HERE.rglob('*.py')) if '__pycache__' not in p.parts})
