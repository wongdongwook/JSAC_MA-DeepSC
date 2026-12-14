"""One preprocessing pass, original collate exactly; shared mmap cache and optional GPU-resident loaders."""
from settings import *
import numpy as np,torch
from torch.utils.data import Dataset,Subset,ConcatDataset
sys.path.insert(0,str(HERE/'legacy'))
import madeepsc as m
import full_repro as r
import accuracy_eval as ae
from dataclasses import asdict

class BaselineConfig(r.Config):
 @property
 def root(self):return Path(self.output_dir)

def configs(root,c):
 root=Path(root);pc=m.Config(data_dir=c['data'],output_dir=str(root),run_name='paper_mascn',crs=CRS,epochs=c['paper_epochs'],batch_size=c['paper_batch'],eval_batch_size=c['eval_batch'],conv_dim=64,seed=c['seed'],rate_mode='paper_cbr',amp='off',identity_weight=0.,label_weight=1.,recipe=c['recipe'],cache_local=False,workers=0,trusted_pt=c['trusted_pt'],checkpoint_steps=500,log_steps=100,max_steps_per_epoch=5 if c['pilot'] else None)
 bc=BaselineConfig(dataset='digits',data_dir=c['data'],output_dir=str(root/'paper_baselines'),digit_run_root=str(pc.root),profile='pilot' if c['pilot'] else 'full',epochs=c['baseline_epochs'],cycle_epochs=c['baseline_epochs'],digit_classifier_epochs=c['classifier_epochs'],batch_size=c['paper_batch'],eval_batch_size=c['eval_batch'],workers=0,cycle_conv=12,digit_mdan_conv=64,jscc_width=c.get("jscc_width",256),noise_mode='paper_iid',trusted_pt=c['trusted_pt'],seed=c['seed'],checkpoint_steps=500,max_steps=5 if c['pilot'] else None)
 ec=ae.EvalConfig(classifier_epochs=c['classifier_epochs'],profile=bc.profile,workers=0,repeats=c['repeats'],samples_per_source=c['test_n'] or None,batch_size=c['eval_batch'])
 return pc,bc,ec

def prepare(root,c):
 root=Path(root);pc,bc,ec=configs(root,c);p=root/'data';p.mkdir(exist_ok=True);raw=Path(c['data']); manifest={'sha256':{},'info':{}}
 previous=Path(c['reuse_from']) if c.get('reuse_from') else None
 if previous is not None:
  import shutil
  old=read(previous/'data'/'manifest.json')
  expected={f'{d}_{s}.pt':sha(raw/f'{d}_{s}.pt') for d in DOMAINS for s in ('train','test')}
  assert old['sha256']==expected,'Archived run raw data hashes differ; cannot reuse'
  for f in (previous/'data').iterdir():
   if f.suffix in ('.npy','.json') and not (p/f.name).exists():
    if f.suffix=='.npy':
     try:os.link(f,p/f.name)
     except OSError:shutil.copy2(f,p/f.name)
    else:shutil.copy2(f,p/f.name)
  old_clf=previous/'paper_mascn'/'accuracy_eval'/'classifiers';new_clf=pc.root/'accuracy_eval'/'classifiers'
  if old_clf.is_dir() and not new_clf.exists():
   shutil.copytree(old_clf,new_clf,ignore=shutil.ignore_patterns('*.tmp','*.tmp.pt'))
  atomic_json(root/'reuse_manifest.json',{'source':str(previous),'raw_data_sha256':expected,'classifier_checkpoint_policy':'copied; original classifier loader validates signature before resume','mascn_or_jscc_reused':False})
 for split in ('train','test'):
  infos=[]
  for d,name in enumerate(DOMAINS):
   f=raw/f'{name}_{split}.pt';key=f'{name}_{split}';h=sha(f);manifest['sha256'][f.name]=h
   marker=p/f'{key}.json';xp=p/f'{key}_x.npy';yp=p/f'{key}_y.npy'
   if marker.exists() and xp.exists() and yp.exists():
    record=read(marker);assert record['sha256']==h,'Source dataset changed';info=record['info']
    assert list(np.load(xp,mmap_mode='r').shape)==[info['used'],3,32,32] and len(np.load(yp,mmap_mode='r'))==info['used']
   else:
    ds=m.DomainData(f,d,pc,split);info=ds.info
    tmp=p/f'{key}_x.tmp.npy';a=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float32,shape=(len(ds),3,32,32))
    dl=m.make_loader(ds,pc,torch.device('cpu'),batch_size=512);offset=0
    for x,y,dm in dl:a[offset:offset+len(x)]=x.numpy();offset+=len(x)
    assert offset==len(ds);a.flush();del a;os.replace(tmp,xp);np.save(yp,ds.local_labels().numpy().astype(np.int64));atomic_json(marker,{'sha256':h,'info':info});del ds
   infos.append(info)
  manifest['info'][split]=infos
 verify_immutable(p/'manifest.json',manifest)
 for dest,contents in [(pc.root/'last_requested_config.json',{'config':asdict(pc),'source_commit':m.SOURCE_COMMIT,'version':m.VERSION}),(pc.root/'train_data_manifest.json',manifest['info']['train']),(bc.root/'train_config.json',bc.identity()),(bc.root/'data_manifest.json',manifest['info'])]:
  # dataclass tuples become lists in JSON; canonicalize before immutable comparison.
  verify_immutable(dest,json.loads(json.dumps(contents)))
 print('PREPARED',[(s,[v['used'] for v in manifest['info'][s]]) for s in ('train','test')],flush=True)
 return manifest

class Domain(Dataset):
 def __init__(self,root,split,i,info):
  self.split=split;self.domain=i;self.info=info;self.x=np.load(root/f'{DOMAINS[i]}_{split}_x.npy',mmap_mode='c');self.labels=torch.from_numpy(np.load(root/f'{DOMAINS[i]}_{split}_y.npy',mmap_mode='c')).long()
 def __len__(self):return len(self.labels)
 def local_labels(self):return self.labels
 def __getitem__(self,i):return torch.from_numpy(self.x[i]),int(self.labels[i]),self.domain,'m11'

class Bank:
 def __init__(self,root,c,dev):
  self.root=Path(root)/'data';self.man=read(self.root/'manifest.json');self.dev=dev;self.gpu_cache=c['gpu_cache'];self.ds={s:[Domain(self.root,s,i,info) for i,info in enumerate(self.man['info'][s])] for s in ('train','test')};self.tensors={};self.offsets={s:np.cumsum([0,*[len(d) for d in self.ds[s]]]) for s in self.ds}
 def materialize(self,s):
  if s not in self.tensors:
   d=self.dev if self.gpu_cache else torch.device('cpu');n=int(self.offsets[s][-1]);x=torch.empty(n,3,32,32,dtype=torch.float32,device=d);y=torch.empty(n,dtype=torch.long,device=d);dm=torch.empty_like(y)
   for i,ds in enumerate(self.ds[s]):
    a,b=self.offsets[s][i:i+2];x[a:b].copy_(torch.from_numpy(ds.x));y[a:b].copy_(ds.labels);dm[a:b]=i
   self.tensors[s]=(x,y,dm)
  return self.tensors[s]
 def resolve(self,ds):
  if isinstance(ds,Domain):return ds.split,np.arange(len(ds),dtype=np.int64)+self.offsets[ds.split][ds.domain]
  if isinstance(ds,Subset):s,ix=self.resolve(ds.dataset);return s,ix[np.asarray(ds.indices,dtype=np.int64)]
  if isinstance(ds,ConcatDataset):
   z=[self.resolve(d) for d in ds.datasets];assert len({s for s,_ in z})==1;return z[0][0],np.concatenate([i for _,i in z])
  raise TypeError(type(ds))
 def get(self,s,ix):
  a=self.materialize(s);idx=torch.as_tensor(ix,dtype=torch.long,device=a[0].device);return tuple(t[idx].to(self.dev,non_blocking=True) for t in a)
 def loader(self,ds,batch,indices=None,drop=False):
  s,ix=self.resolve(ds);ix=ix if indices is None else ix[np.asarray(indices,dtype=np.int64)];n=len(ix)//batch if drop else (len(ix)+batch-1)//batch;outer=self
  class Loader:
   def __len__(self):return n
   def __iter__(self):
    for i in range(n):yield outer.get(s,ix[i*batch:(i+1)*batch])
  return Loader()
 def install(self):
  m.load_domains=lambda cfg,split:self.ds[split]
  m.make_loader=lambda ds,cfg,device,*,batch_size=None,sampler=None,drop_last=False:self.loader(ds,batch_size or cfg.batch_size,sampler,drop_last)
  r.loader=lambda ds,c,device,batch=None,indices=None:self.loader(ds,batch or c.batch_size,indices)
 def train_val(self,ec):
  # Same stratified split as independent classifier. Source paper pretraining used all train data.
  tr=[];va=[]
  for i,d in enumerate(self.ds['train']):
   a,b=ae.split_indices(d,ec.classifier_seed+i*1009,ec.validation_fraction);tr.append(a+self.offsets['train'][i]);va.append(b+self.offsets['train'][i])
  return tr,va
 def samples(self,split,n,seed):
  ds=self.ds[split];n=n or min(map(len,ds));assert n<=min(map(len,ds))
  return [np.random.default_rng(seed+i*1009).permutation(len(d))[:n] for i,d in enumerate(ds)]
