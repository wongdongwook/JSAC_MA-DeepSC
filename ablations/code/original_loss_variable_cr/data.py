"""Read original CelebA JPEGs or ZIP. Build an immutable uint8 RGB cache.
No download and no changes to original datasets or earlier experiment folders.
"""
from common import *
from PIL import Image
from torch.utils.data import Dataset,DataLoader
from concurrent.futures import ThreadPoolExecutor
import zipfile,io,shutil
from models import ATTRS


def locate(root):
    root=Path(root).resolve();a=list(root.rglob('list_attr_celeba.txt'))
    if len(a)!=1:raise RuntimeError(f'Expected one attribute file under {root}, found {a}. Set --data to the specific CelebA directory.')
    dirs=sorted({x.parent for x in root.rglob('000001.jpg')});z=list(root.rglob('img_align_celeba.zip'))
    if len(dirs)==1:return a[0],dirs[0],False
    if not dirs and len(z)==1:return a[0],z[0],True
    raise RuntimeError(f'Ambiguous/missing image files: {dirs}, {z}')

def parse(a):
    lines=a.read_text().strip().splitlines();header=lines[1].split();ii=[header.index(t) for t in ATTRS];names=[];labels=[]
    for line in lines[2:]:
        w=line.split();assert len(w)==len(header)+1 and all(w[j+1] in ('-1','1') for j in ii)
        if Path(w[0]).name!=w[0] or not w[0].endswith('.jpg'):raise ValueError('Unexpected image filename')
        names.append(w[0]);labels.append([int(w[j+1]=='1') for j in ii])
    if len(names)!=int(lines[0]) or len(set(names))!=len(names):raise ValueError('Bad attribute manifest')
    return names,np.asarray(labels,dtype=np.uint8)

def crop(b):
    with Image.open(io.BytesIO(b)) as im:
        im=im.convert('RGB');w,h=im.size
        if min(w,h)<178:raise ValueError('Image smaller than required crop')
        l=(w-178)//2;t=(h-178)//2
        return np.asarray(im.crop((l,t,l+178,t+178)).resize((128,128),Image.Resampling.BILINEAR),dtype=np.uint8).transpose(2,0,1)

def prepare(root,c):
    p=Path(root)/'cache';p.mkdir(parents=True,exist_ok=True);a,source,iszip=locate(c['data']);names,lab=parse(a)
    if len(names)!=202599 and not c['pilot']:raise RuntimeError(f'Expected 202599 original CelebA images, got {len(names)}')
    if c['pilot'] and len(names)<32:raise ValueError('Pilot needs at least 32 images')
    order=list(range(len(names)));random.Random(1234).shuffle(order);nt=8 if c['pilot'] else 2000
    train=order[nt:];test=order[:nt];nv=min(2000,max(4,len(train)//10));cv=train[-nv:];ct=train[:-nv];monitor=train[:min(16,len(train))]
    # Balanced seven source populations, mutually exclusive assignment for evaluation.
    keys=((0,1),(1,1),(2,1),(3,1),(3,0),(4,1),(4,0));groups=('Black_Hair','Blond_Hair','Brown_Hair','Male','Female','Young','Old')
    pools=[list(np.random.default_rng(20261126+i).permutation([j for j in test if lab[j,col]==v])) for i,(col,v) in enumerate(keys)]
    group_map={};n=min([len(test)//7]+[len(z) for z in pools]);
    while n>0:
        used=set();group_map={}
        for g in sorted(range(7),key=lambda i:len(pools[i])):
            chosen=[int(j) for j in pools[g] if j not in used][:n];used.update(chosen);group_map[groups[g]]=chosen
        if all(len(x)==n for x in group_map.values()):break
        n-=1
    if not n:group_map={}
    if not group_map and not c['pilot']:raise RuntimeError('Cannot build balanced seven-group test subset')
    split={'names':names,'train':train,'test':test,'classifier_train':ct,'classifier_val':cv,'monitor_train':monitor,'balanced_groups':group_map,'split_seed':1234}
    assert not set(train)&set(test) and not set(ct)&set(cv)
    stat=source.stat();sig={'attribute_sha256':sha(a),'source':str(source),'is_zip':iszip,'source_size':stat.st_size,'source_mtime_ns':stat.st_mtime_ns,'n':len(names),'shape':[len(names),3,128,128],'crop':178,'resize':128,'resample':'PIL bilinear','split_seed':1234}
    # For extracted data, bind cache to image file sizes and mtimes, and verify all names.
    if not iszip:
        h=hashlib.sha256()
        for name in names:
            s=(source/name).stat();h.update(f'{name}:{s.st_size}:{s.st_mtime_ns}\n'.encode())
        sig['image_stat_sha256']=h.hexdigest()
    else:sig['source_zip_sha256']=sha(source)
    if (p/'READY.json').exists():
        ready=read(p/'READY.json');assert ready['source_signature']==sig and ready['split_sha256']==sha(p/'split.json') and ready['labels_sha256']==sha(p/'labels.npy') and (p/'images.npy').stat().st_size==ready['image_cache_bytes'];status(root,'prepare',state='complete',step=len(names),total=len(names));return ready
    need=len(names)*3*128*128
    if shutil.disk_usage(p).free<need+2**30:raise RuntimeError('Need about 10 GB free for uint8 cache plus 1 GB margin')
    dest=p/'images.part.npy';mem=np.lib.format.open_memmap(dest,mode='w+',dtype=np.uint8,shape=tuple(sig['shape']));digest=hashlib.sha256()
    def get_dir(name):return (source/name).read_bytes()
    with ThreadPoolExecutor(max_workers=c['workers'] or 1) as ex:
        zz=zipfile.ZipFile(source) if iszip else None
        try:
            if zz:
                paths={}
                for x in zz.infolist():
                    if x.filename.lower().endswith('.jpg'):
                        name=Path(x.filename).name
                        if name in paths:raise RuntimeError('Duplicate JPEG in archive')
                        paths[name]=x.filename
            for start in range(0,len(names),256):
                batch=names[start:start+256];raw=list(ex.map(get_dir,batch)) if not zz else [zz.read(paths[n]) for n in batch]
                for b in raw:digest.update(hashlib.sha256(b).digest())
                mem[start:start+len(batch)]=np.stack(list(ex.map(crop,raw)))
                if start%4096==0:print('PREPARE',start,'/',len(names),flush=True);status(root,'prepare',state='running',step=start,total=len(names))
        finally:
            if zz:zz.close()
    mem.flush();del mem;os.replace(dest,p/'images.npy');np.save(p/'labels.npy',lab);atomic_json(p/'split.json',split)
    ready={'source_signature':sig,'jpeg_content_sha256':digest.hexdigest(),'split_sha256':sha(p/'split.json'),'labels_sha256':sha(p/'labels.npy'),'image_cache_bytes':(p/'images.npy').stat().st_size,'train':len(train),'test':len(test),'classifier_train':len(ct),'classifier_val':len(cv),'balanced_per_group':n if group_map else 0};atomic_json(p/'READY.json',ready);status(root,'prepare',state='complete',step=len(names),total=len(names));return ready

class Faces(Dataset):
    def __init__(self,root,ids,epoch=0,augment=False,seed=2026):
        self.p=Path(root)/'cache';self.ids=list(map(int,ids));self.epoch=epoch;self.augment=augment;self.seed=seed;self.images=None;self.labels=None
    def __len__(self):return len(self.ids)
    def __getitem__(self,i):
        if self.images is None:self.images=np.load(self.p/'images.npy',mmap_mode='r');self.labels=np.load(self.p/'labels.npy',mmap_mode='r')
        j=self.ids[i];x=np.array(self.images[j],copy=True)
        if self.augment and random.Random(self.seed+self.epoch*1000003+j).random()<.5:x=x[:,:,::-1].copy()
        return torch.from_numpy(x),torch.from_numpy(np.array(self.labels[j],copy=True)).float(),j

def batches(root,c,ids,bs,epoch=0,augment=False,shuffle=False,skip=0,drop=False):
    ids=list(ids)
    if shuffle:ids=list(np.random.default_rng(c['seed']+epoch).permutation(ids))
    if drop:ids=ids[:len(ids)//bs*bs]
    ids=ids[skip*bs:];ds=Faces(root,ids,epoch,augment,c['seed'])
    return DataLoader(ds,batch_size=bs,shuffle=False,drop_last=False,num_workers=c['workers'],pin_memory=torch.cuda.is_available(),generator=torch.Generator().manual_seed(c['seed']+epoch+555),**({'prefetch_factor':2} if c['workers'] else {}))
def move(b,dev):return b[0].to(dev,non_blocking=True).float()/127.5-1,b[1].to(dev,non_blocking=True),b[2]
