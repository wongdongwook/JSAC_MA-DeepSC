"""Build an immutable uint8 cache and explicit disjoint train/validation/test splits."""
import hashlib,json,os,random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import full_repro as r
import madeepsc as m

ATTRS=r.ATTRS

def prepare(cfg,root):
    root=Path(root); dest=root/'cache'; dest.mkdir(parents=True,exist_ok=True)
    marker=dest/'READY.json'; cfgid=r.digest(cfg)
    if marker.exists():
        old=json.loads(marker.read_text()); assert old['config_id']==cfgid,'Cache config mismatch'
        for name in ('train','val','test'):
            a=np.load(dest/f'{name}_x.npy',mmap_mode='r'); y=np.load(dest/f'{name}_y.npy'); assert len(a)==len(y)==old['sizes'][name]
        return old
    images,attr=r.find_celeba(cfg['data_dir'],str(dest/'extracted'))
    lines=attr.read_text().splitlines(); header=lines[1].split(); cols=[header.index(a) for a in ATTRS]
    rec=[]
    for line in lines[2:]:
        if not line.strip():continue
        a=line.split(); assert len(a)==len(header)+1 and all(a[1+i] in ('-1','1') for i in cols)
        rec.append((a[0],[int(a[1+i]=='1') for i in cols]))
    assert len(rec)==int(lines[0])==202599 and len(set(x[0] for x in rec))==len(rec)
    random.Random(cfg['split_seed']).shuffle(rec)
    te=rec[:2000]; va=rec[2000:4000]; tr=rec[4000:]
    sizes={}; ids={}
    def read(a):
        with Image.open(images/a[0]) as im:
            im=im.convert('RGB'); w,h=im.size; assert min(w,h)>=178
            l,t=(w-178)//2,(h-178)//2
            return np.array(im.crop((l,t,l+178,t+178)).resize((128,128),Image.Resampling.BILINEAR),dtype=np.uint8).transpose(2,0,1)
    for name,records in [('train',tr),('val',va),('test',te)]:
        p=dest/f'{name}_x.npy'; tmp=dest/f'{name}_x.partial.npy'
        arr=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.uint8,shape=(len(records),3,128,128))
        with ThreadPoolExecutor(max_workers=cfg['prepare_workers']) as ex:
            for a in range(0,len(records),512):
                b=min(a+512,len(records)); arr[a:b]=np.stack(list(ex.map(read,records[a:b])))
                if a%8192==0: print('Cache',name,b,'/',len(records),flush=True)
        arr.flush(); del arr; os.replace(tmp,p)
        np.save(dest/f'{name}_y.npy',np.asarray([q[1] for q in records],dtype=np.uint8))
        (dest/f'{name}_ids.txt').write_text('\n'.join(q[0] for q in records)+'\n')
        ids[name]=r.sha(dest/f'{name}_ids.txt');sizes[name]=len(records)
    out={'config_id':cfgid,'sizes':sizes,'id_hashes':ids,'attr_sha256':r.sha(attr),'split_note':'first 2000 test, next 2000 val, remaining train; no overlap','preprocessing':'center crop 178, bilinear resize 128 RGB uint8'}
    m.atomic_json(out,marker);return out

class Cache:
    def __init__(self,root,device,gpu_cache=True):
        self.root=Path(root)/'cache'; self.dev=device; self.x={};self.y={};self.gpu={}
        for k in ('train','val','test'):
            a=np.load(self.root/f'{k}_x.npy',mmap_mode='r'); self.x[k]=a
            self.y[k]=torch.from_numpy(np.load(self.root/f'{k}_y.npy')).float().to(device)
            if device.type=='cuda' and gpu_cache and torch.cuda.mem_get_info(device)[0]>a.nbytes+28*2**30:
                self.gpu[k]=torch.empty(a.shape,dtype=torch.uint8,device=device)
                for i in range(0,len(a),1024):self.gpu[k][i:i+1024].copy_(torch.from_numpy(np.array(a[i:i+1024],copy=True)))
        print('GPU cached:',list(self.gpu),flush=True)
    def pool(self,split='train',domain=None):
        if domain is None:return np.arange(len(self.x[split]))
        col,bit=((0,1),(1,1),(2,1),(3,1),(3,0),(4,1),(4,0))[domain]
        return torch.where(self.y[split][:,col]==bit)[0].cpu().numpy()
    def get(self,split,ids,augment=False):
        i=torch.as_tensor(ids,device=self.dev,dtype=torch.long)
        x=self.gpu[split][i] if split in self.gpu else torch.from_numpy(np.array(self.x[split][np.asarray(ids,dtype=np.int64)],copy=True)).to(self.dev)
        x=x.float()/127.5-1
        if augment:
            flip=torch.rand(len(x),device=self.dev)<.5
            x=torch.where(flip[:,None,None,None],x.flip(-1),x)
        return x,self.y[split][i]
    def balanced(self,split,n_per,seed):
        rng=np.random.default_rng(seed); pools=[rng.permutation(self.pool(split,i)) for i in range(7)]
        n=min(min(map(len,pools)),len(self.x[split])//7,n_per or len(self.x[split]))
        while n:
            used=set(); groups={}
            for k in sorted(range(7),key=lambda k:len(pools[k])):
                a=[int(i) for i in pools[k] if int(i) not in used][:n]
                if len(a)<n:break
                groups[k]=a;used.update(a)
            if len(groups)==7:return np.asarray([i for k in range(7) for i in groups[k]])
            n-=1
        raise ValueError('Cannot construct balanced disjoint sample')
