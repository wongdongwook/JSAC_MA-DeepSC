"""Independent evaluation of previously trained JSAC MA-DeepSC MASCN.
Paper: doi:10.1109/JSAC.2025.3559127, Sec. VI-B, Fig. 4/5.
The original digit evaluation notebook omits classifier implementation/weights.
This file does not train, alter, or overwrite any MASCN checkpoint.
"""
from __future__ import annotations
import hashlib, json, math, os, gc, csv
from dataclasses import dataclass, asdict, replace
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Subset
from tqdm.auto import tqdm
import madeepsc as m

VERSION='accuracy-v1.1'
DOMAINS=m.DOMAINS
PAPER_ORDER=('MNIST','USPS','MNISTM','SYN')
@dataclass
class EvalConfig:
    crs: tuple = tuple(round(i/10,1) for i in range(1,10))
    snrs: tuple = (3,10,18)
    samples_per_source: int|None = None  # min(available test-domain counts)
    repeats: int = 3                    # same examples, independent AWGN draws
    sample_seed: int = 20261126
    noise_seed: int = 7310
    classifier_seed: int = 8127
    classifier_epochs: int = 25
    classifier_batch: int = 256
    classifier_lr: float = 0.001
    validation_fraction: float = 0.10
    classifier_weight_decay: float = 1e-4
    batch_size: int = 128
    workers: int = 2
    profile: str = 'full'
    make_grids: bool = True
    def validate(self):
        assert len(self.crs)>0 and len(set(self.crs))==len(self.crs) and all(0<c<=1 for c in self.crs)
        assert len(self.snrs)>0 and len(set(self.snrs))==len(self.snrs)
        assert self.repeats>=1 and self.classifier_epochs>=1 and self.classifier_batch>=2 and self.batch_size>=1
        assert 0<self.validation_fraction<.5 and (self.samples_per_source is None or self.samples_per_source>=1)
        assert self.profile in ('full','pilot')

def digest(x): return hashlib.sha256(json.dumps(x,sort_keys=True,default=str).encode()).hexdigest()[:16]
def stat(p):
    s=Path(p).stat(); return {'path':str(p),'size':s.st_size,'mtime_ns':s.st_mtime_ns}
def frame_save(frame,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix('.tmp'); frame.to_csv(tmp,index=False); os.replace(tmp,path)
def npz_save(path,**kw):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix('.tmp');
    with tmp.open('wb') as f: np.savez_compressed(f,**kw)
    os.replace(tmp,path)

def make_cfg(data_dir,run_root,workers=2,trusted_pt=False):
    """Use recorded configuration, not guessed architecture or rate."""
    run_root=Path(run_root); meta=run_root/'last_requested_config.json'
    if not meta.is_file(): raise FileNotFoundError(f'Expected completed run metadata: {meta}')
    recorded=json.loads(meta.read_text())['config']; keys=set(m.Config.__dataclass_fields__)
    kwargs={k:v for k,v in recorded.items() if k in keys}
    for k in ('crs','snrs','grid_crs'):
        if k in kwargs: kwargs[k]=tuple(kwargs[k])
    kwargs.update(data_dir=str(data_dir),output_dir=str(run_root.parent),run_name=run_root.name,workers=workers,trusted_pt=trusted_pt,eval_partial=False,train_limit_per_domain=None,test_limit_per_domain=None)
    if recorded.get('train_limit_per_domain') is not None or recorded.get('max_steps_per_epoch') is not None:
        raise ValueError('The selected MASCN run is a limited pilot, not the completed full run.')
    cfg=m.Config(**kwargs); cfg.validate(); return cfg

def check_pair(cfg,cr,device):
    """Final G and corresponding D must come from exactly the same step/signature."""
    folder=m.model_dir(cfg,cr); pg=folder/'final_gen.pt'; pd=folder/'latest.pt'
    if not (pg.is_file() and pd.is_file()): raise FileNotFoundError(f'Missing final G or latest training state: {folder}')
    g,meta=m.load_generator(cfg,cr,device)
    kg=torch.load(pg,map_location='cpu',weights_only=True)
    kd=torch.load(pd,map_location='cpu',weights_only=True)
    if any(kg[k]!=kd[k] for k in ('signature','epoch','step')) or kd.get('offset',-1)!=0:
        raise ValueError(f'G/D checkpoint mismatch or incomplete training: {folder}')
    if 'd' not in kd: raise KeyError(f'No discriminator state in {pd}')
    if kg['signature'].get('source_commit')!=m.SOURCE_COMMIT: raise ValueError('Unexpected source commit')
    if set(kg['g'])!=set(kd['g']) or any(not torch.equal(v,kd['g'][k]) for k,v in kg['g'].items()):
        raise ValueError(f'Final and latest generator weights differ: {folder}')
    d=m.Discriminator(conv_dim=cfg.conv_dim).to(device); d.load_state_dict(kd['d']); d.eval().requires_grad_(False)
    g.eval().requires_grad_(False)
    meta.update(discriminator=stat(pd),signature=kg['signature'])
    del kg,kd
    return g,d,meta

def verify_train_manifest(signature,train):
    # Original dataset manifests include exact sizes and timestamp; refuse obvious dataset swaps.
    old=signature['datasets']
    for a,b in zip(old,[d.info for d in train]):
        for k in ('name','shape','dtype','used','file_size','minimum','maximum','scale'):
            if a[k]!=b[k]: raise ValueError(f'Train dataset mismatch {a["name"]} {k}: {a[k]} vs {b[k]}')
        if a['mtime_ns']!=b['mtime_ns']:
            raise ValueError(f'Train dataset timestamp changed for {a["name"]}; verify same data before proceeding.')

def loader(ds,cfg,ec,device,batch_size,indices=None):
    return m.make_loader(ds,replace(cfg,workers=ec.workers),device,batch_size=batch_size,sampler=indices,drop_last=False)

class DigitClassifier(nn.Module):
    """New independent 10-class CNN, NOT an asserted author classifier."""
    def __init__(self):
        super().__init__(); layers=[]; cin=3
        for cout in (32,64,128):
            for _ in range(2):
                layers += [nn.Conv2d(cin,cout,3,padding=1,bias=False),nn.BatchNorm2d(cout),nn.ReLU(inplace=True)]; cin=cout
            layers += [nn.MaxPool2d(2)]
        self.features=nn.Sequential(*layers)
        self.head=nn.Sequential(nn.Flatten(),nn.Linear(128*4*4,256),nn.ReLU(inplace=True),nn.Dropout(.25),nn.Linear(256,10))
    def forward(self,x): return self.head(self.features(x))

def split_indices(ds,seed,fraction):
    labels=ds.local_labels().numpy(); rng=np.random.default_rng(seed); train=[]; val=[]
    for c in range(10):
        ii=np.flatnonzero(labels==c); ii=rng.permutation(ii)
        if len(ii)<2: raise ValueError(f'Need at least two real train images per class: {ds.info["name"]}, label {c}')
        n=max(1,min(len(ii)-1,round(len(ii)*fraction))); val.extend(ii[:n]); train.extend(ii[n:])
    return rng.permutation(train).astype(np.int64),rng.permutation(val).astype(np.int64)

@torch.inference_mode()
def classifier_score(net,dl,device):
    net.eval(); n=correct=0; total_loss=0.
    for x,y,_ in dl:
        x=x.to(device,non_blocking=True); y=y.to(device,non_blocking=True); logits=net(x)
        total_loss+=F.cross_entropy(logits,y,reduction='sum').item(); correct+=(logits.argmax(1)==y).sum().item(); n+=len(y)
    return dict(n=n,correct=correct,accuracy_pct=100*correct/n,loss=total_loss/n)

def train_classifiers(cfg,ec,train,device,only=None):
    # Separate directory and immutable signature; neither test nor translated images enter training/model selection.
    sig=dict(version=VERSION,architecture='DigitCNN-32-64-128',seed=ec.classifier_seed,epochs=ec.classifier_epochs,batch=ec.classifier_batch,lr=ec.classifier_lr,wd=ec.classifier_weight_decay,val_fraction=ec.validation_fraction,profile=ec.profile,train=[d.info for d in train])
    root=cfg.root/'accuracy_eval'/'classifiers'/digest(sig); root.mkdir(parents=True,exist_ok=True)
    # All parallel classifier workers have identical immutable signature. Unique temporary file.
    mf=root/'manifest.json'
    if mf.exists():
        if json.loads(mf.read_text())!=sig:raise ValueError('Classifier bank manifest mismatch')
    else:
        tmp=root/f'manifest.{os.getpid()}.tmp';tmp.write_text(json.dumps(sig,indent=2));os.replace(tmp,mf)
    nets=[]; metas=[]
    for j,ds in enumerate(train):
        if only is not None and j not in only:continue
        name=DOMAINS[j]; p=root/name; p.mkdir(exist_ok=True); final=p/'best.pt'; last=p/'latest.pt'
        seed=ec.classifier_seed+j*1009; tr,va=split_indices(ds,seed,ec.validation_fraction)
        if ec.profile=='pilot': tr=tr[:min(2048,len(tr))]; va=va[:min(512,len(va))]
        npz_save(p/'train_val_indices.npz',train=tr,val=va)
        m.seed_all(seed); net=DigitClassifier().to(device)
        opt=torch.optim.AdamW(net.parameters(),lr=ec.classifier_lr,weight_decay=ec.classifier_weight_decay)
        schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=ec.classifier_epochs,eta_min=ec.classifier_lr*.02)
        start=0; best=-1.; best_loss=float('inf'); history=[]
        if last.exists():
            ck=torch.load(last,map_location='cpu',weights_only=True)
            if ck['signature']!=sig: raise ValueError(f'Classifier signature mismatch: {last}')
            net.load_state_dict(ck['net']); opt.load_state_dict(ck['opt']); schedule.load_state_dict(ck['scheduler']); start=ck['epoch']; best=ck['best']; best_loss=ck['best_loss']; history=ck['history']; del ck
        val_dl=loader(ds,cfg,ec,device,ec.classifier_batch,va.tolist())
        for epoch in range(start,ec.classifier_epochs):
            m.seed_all(seed+epoch+1); net.train(); order=np.random.default_rng(seed+epoch+1).permutation(tr)
            dl=loader(ds,cfg,ec,device,ec.classifier_batch,order.tolist()); loss_sum=0.; correct=n=0
            for x,y,_ in tqdm(dl,desc=f'Independent {name} {epoch+1}/{ec.classifier_epochs}',leave=False):
                x=x.to(device,non_blocking=True); y=y.to(device,non_blocking=True)
                opt.zero_grad(set_to_none=True); z=net(x); loss=F.cross_entropy(z,y)
                if not torch.isfinite(loss): raise FloatingPointError(f'Classifier loss not finite: {name}')
                loss.backward(); opt.step(); loss_sum+=loss.item()*len(y); correct+=(z.argmax(1)==y).sum().item(); n+=len(y)
            score=classifier_score(net,val_dl,device); schedule.step(); history.append(dict(epoch=epoch+1,train_loss=loss_sum/n,train_accuracy_pct=100*correct/n,val_loss=score['loss'],val_accuracy_pct=score['accuracy_pct']))
            if score['accuracy_pct']>best or (score['accuracy_pct']==best and score['loss']<best_loss):
                best=score['accuracy_pct']; best_loss=score['loss']; m.atomic_save(dict(net=net.state_dict(),signature=sig,domain=name,epoch=epoch+1,val=score),final)
            m.atomic_save(dict(net=net.state_dict(),opt=opt.state_dict(),scheduler=schedule.state_dict(),signature=sig,epoch=epoch+1,best=best,best_loss=best_loss,history=history),last)
            m.atomic_json({'step':epoch+1,'total':ec.classifier_epochs},p/'progress.json');frame_save(pd.DataFrame(history),p/'train_log.csv'); print(f'{name}: epoch {epoch+1}, val {score["accuracy_pct"]:.2f}%, best {best:.2f}%')
        if not final.exists(): raise FileNotFoundError(final)
        ck=torch.load(final,map_location='cpu',weights_only=True)
        if ck['signature']!=sig or ck['domain']!=name: raise ValueError('Wrong classifier checkpoint')
        net.load_state_dict(ck['net']); net.eval().requires_grad_(False); nets.append(net)
        metas.append(dict(domain=name,best_epoch=ck['epoch'],val=ck['val'],checkpoint=stat(final)))
        del ck,opt,schedule
    return nets,metas

def sample_indices(test,ec):
    n=min(len(d) for d in test) if ec.samples_per_source is None else ec.samples_per_source
    if n>min(len(d) for d in test): raise ValueError('Cannot sample this many without replacement from all domains.')
    return [np.random.default_rng(ec.sample_seed+j*1009).permutation(len(d))[:n].astype(np.int64) for j,d in enumerate(test)]

@torch.inference_mode()
def clean_controls(cfg,ec,test,nets,idx,device,out):
    # Full clean test for native classifier quality, balanced clean for direct target-domain transfer baseline.
    native=[]; direct=[]
    for s,ds in enumerate(test):
        sc=classifier_score(nets[s],loader(ds,cfg,ec,device,ec.batch_size),device); native.append(dict(domain=DOMAINS[s],**sc))
        for t in range(4):
            sc=classifier_score(nets[t],loader(ds,cfg,ec,device,ec.batch_size,idx[s].tolist()),device)
            direct.append(dict(source=DOMAINS[s],target=DOMAINS[t],**sc))
    native=pd.DataFrame(native); direct=pd.DataFrame(direct); frame_save(native,out/'clean_native_full_test.csv'); frame_save(direct,out/'clean_direct_transfer_balanced.csv')
    return native,direct

def pair_path(out,cr,snr,s,t,rep): return out/'predictions'/f'cr_{cr:.3f}'/f'snr_{snr:g}'/f'{DOMAINS[s]}_to_{DOMAINS[t]}_r{rep}.npz'

def read_pair(path,indices,labels):
    with np.load(path,allow_pickle=False) as f: data={k:f[k] for k in ('ids','labels','independent','d_digit','d_domain','d_clean_digit','d_clean_domain')}
    if not np.array_equal(data['ids'],indices) or not np.array_equal(data['labels'],labels): raise ValueError(f'Invalid cached prediction ordering: {path}')
    for k,a in data.items():
        if a.shape!=indices.shape: raise ValueError(f'Invalid cached array {k}: {path}')
        if k in ('independent','d_digit','d_clean_digit') and not np.all((a>=0)&(a<10)): raise ValueError(f'Invalid label: {path}')
        if k in ('d_domain','d_clean_domain') and not np.all((a>=0)&(a<4)): raise ValueError(f'Invalid domain label: {path}')
    return data

@torch.inference_mode()
def predict_pair(cfg,ec,g,d,net,ds,indices,cr,snr,s,t,rep,device,path):
    # Noise draws reproducible by source/target/repeat/SNR, same seed at each CR (shape may differ).
    m.seed_all(ec.noise_seed+s*1009+t*10007+rep*100003+int(round(snr*100)))
    result={k:[] for k in ('labels','independent','d_digit','d_domain','d_clean_digit','d_clean_domain')}
    for x,y,dm in loader(ds,cfg,ec,device,ec.batch_size,indices.tolist()):
        assert (dm==s).all(); x=x.to(device,non_blocking=True)
        dst=torch.full((len(x),),t,device=device,dtype=torch.long); sn=torch.full((len(x),1),float(snr),device=device)
        fake=g(x,'AWGN',sn,dst); _,dc,dl=d(fake); _,cc,cl=d(x)
        logits=net(fake)
        if not all(torch.isfinite(v).all().item() for v in (fake,logits,dc,dl,cc,cl)): raise FloatingPointError(f'Nonfinite predictions: {path}')
        for k,v in [('labels',y),('independent',logits.argmax(1)),('d_digit',dl.argmax(1)),('d_domain',dc.argmax(1)),('d_clean_digit',cl.argmax(1)),('d_clean_domain',cc.argmax(1))]: result[k].append(v.cpu().numpy().astype(np.int16))
    arrays={k:np.concatenate(v) for k,v in result.items()}; expected=ds.local_labels()[indices].numpy()
    if not np.array_equal(arrays['labels'],expected): raise AssertionError('Test sample order/label mismatch')
    npz_save(path,ids=indices,**arrays); return arrays

def counts(data,t,s):
    y=data['labels']; n=len(y)
    return dict(n=n,independent_correct=int(np.sum(data['independent']==y)),d_digit_correct=int(np.sum(data['d_digit']==y)),d_domain_correct=int(np.sum(data['d_domain']==t)),d_clean_digit_correct=int(np.sum(data['d_clean_digit']==y)),d_clean_domain_correct=int(np.sum(data['d_clean_domain']==s)))

@torch.inference_mode()
def grid(cfg,ec,g,nets,test,cr,device,out):
    import matplotlib.pyplot as plt
    if not ec.make_grids or cr not in (.2,.7): return
    snr=3
    if snr not in ec.snrs: return
    for s,ds in enumerate(test):
        labels=ds.local_labels().numpy(); inds=[]
        for k in range(10):
            eligible=np.flatnonzero(labels==k)
            if len(eligible): inds.append(int(np.random.default_rng(ec.sample_seed+s*1009+k).choice(eligible)))
        x,y,_=m.collate([ds[i] for i in inds]); x=x.to(device); n=len(x)
        fig,ax=plt.subplots(n,5,figsize=(8,max(2,n*1.28)),squeeze=False)
        for t in range(-1,4):
            if t==-1: img=x; pred=nets[s](x).argmax(1)
            else:
                m.seed_all(ec.noise_seed+100+s*1009+t*10007)
                img=g(x,'AWGN',torch.full((n,1),float(snr),device=device),torch.full((n,),t,device=device,dtype=torch.long)); pred=nets[t](img).argmax(1)
            for k in range(n):
                a=ax[k,t+1]; a.imshow(((img[k].permute(1,2,0).cpu().numpy()+1)/2).clip(0,1)); a.set_xticks([]); a.set_yticks([])
                a.set_title(('Input ' if t==-1 else '')+f'GT {int(y[k])} | pred {int(pred[k])}',fontsize=8,color='black' if pred[k].item()==y[k].item() else 'crimson')
                if k==0: a.set_xlabel('Input '+DOMAINS[s] if t==-1 else DOMAINS[t],fontsize=10); a.xaxis.set_label_position('top'); a.xaxis.labelpad=22
        fig.suptitle(f'{DOMAINS[s]} to all domains | repository CR={cr:.1f}, SNR=3 dB',fontsize=12,y=.995); fig.tight_layout(rect=(0,0,1,.96)); p=out/'grids'/f'{DOMAINS[s]}_CR{cr:.1f}_SNR3.png'; p.parent.mkdir(exist_ok=True); fig.savefig(p,dpi=160,bbox_inches='tight'); plt.close(fig)
        m.atomic_json({'source':DOMAINS[s],'cr':cr,'snr_db':snr,'source_ids':inds},p.with_suffix('.json'))

def aggregate(rows,out,ec,paper):
    raw=pd.DataFrame(rows); frame_save(raw,out/'accuracy_pair_repeats.csv')
    metrics=['independent','d_digit','d_domain','d_clean_digit','d_clean_domain']
    countcols=['n']+[f'{k}_correct' for k in metrics]
    pair=raw.copy()
    for k in metrics: pair[k+'_pct']=100*pair[k+'_correct']/pair.n
    frame_save(pair,out/'accuracy_by_source_target_repeat.csv')
    grouping=['cr','snr_db','target','complex_uses_per_source_value']
    subset_frames=[]
    for name,sub in [('all_balanced',raw),('cross_only',raw[raw.source!=raw.target]),('same_only',raw[raw.source==raw.target])]:
        q=sub.groupby(grouping+['repeat'],as_index=False)[countcols].sum(); q['protocol']=name
        for k in metrics: q[k+'_pct']=100*q[k+'_correct']/q.n
        subset_frames.append(q)
    rep=pd.concat(subset_frames,ignore_index=True); frame_save(rep,out/'accuracy_target_repeats.csv')
    cols={k+'_mean_pct':(k+'_pct','mean') for k in metrics}; cols.update({k+'_noise_sd_pp':(k+'_pct','std') for k in metrics})
    summary=rep.groupby(grouping+['protocol'],as_index=False).agg(**cols,repeat_count=('repeat','nunique'),unique_samples_per_target=('n','first'))
    for k in metrics: summary[k+'_noise_sd_pp']=summary[k+'_noise_sd_pp'].fillna(0.) if ec.repeats>1 else summary[k+'_noise_sd_pp']
    first=rep[rep.repeat==0][grouping+['protocol','independent_pct','d_digit_pct']].rename(columns={'independent_pct':'independent_repeat0_pct','d_digit_pct':'d_digit_repeat0_pct'})
    summary=summary.merge(first,on=grouping+['protocol'],validate='one_to_one')
    summary=summary.merge(paper[['target','snr_db','cr','paper_fig4_approx_pct']],on=['target','snr_db','cr'],how='left',validate='many_to_one')
    for k in ['independent','d_digit']: summary[k+'_minus_paper_pp']=summary[k+'_mean_pct']-summary.paper_fig4_approx_pct
    # Paper comparison is meaningful as approximate reference only; cross and same are sensitivity protocols.
    frame_save(summary,out/'accuracy_target_summary.csv'); frame_save(summary[summary.protocol=='all_balanced'],out/'fig4_comparison.csv')
    return pair,rep,summary

def plots(pair,rep,summary,ec,out):
    import matplotlib.pyplot as plt
    figdir=out/'figures'; figdir.mkdir(exist_ok=True)
    for protocol in ('all_balanced','cross_only','same_only'):
        dd=summary[summary.protocol==protocol]; fig,ax=plt.subplots(4,len(ec.snrs),figsize=(4.5*len(ec.snrs),11),sharex=True,squeeze=False)
        for r,dom in enumerate(PAPER_ORDER):
            for c,snr in enumerate(ec.snrs):
                a=ax[r,c]; q=dd[(dd.target==dom)&(dd.snr_db==snr)].sort_values('cr'); x=q.cr.to_numpy(float)
                for k,lbl,sty in [('independent','Independent CNN','o-'),('d_digit','Joint D digit head','s--')]:
                    y=q[k+'_mean_pct'].to_numpy(float); sd=q[k+'_noise_sd_pp'].to_numpy(float)
                    a.plot(x,y,sty,label=lbl,ms=4); a.fill_between(x,y-sd,y+sd,alpha=.13) if ec.repeats>1 else None
                if protocol=='all_balanced': a.plot(x,q.paper_fig4_approx_pct,'k:',label='Paper Fig. 4 (approx.)',lw=1.6)
                a.set_ylim(0,101); a.set_title(f'{dom} | {snr} dB'); a.grid(alpha=.25); a.set_xticks(ec.crs)
                if c==0: a.set_ylabel('Digit accuracy (%)')
                if r==3: a.set_xlabel('Repository nominal CR')
        handles,labels=ax[0,0].get_legend_handles_labels(); fig.legend(handles,labels,loc='upper center',ncol=3,frameon=False); fig.tight_layout(rect=(0,0,1,.95)); fig.savefig(figdir/f'fig4_{protocol}.png',dpi=180); plt.close(fig)
    dd=summary[summary.protocol=='all_balanced'];
    for key in ('independent','d_digit'):
        fig,ax=plt.subplots(1,len(ec.snrs),figsize=(4.8*len(ec.snrs),4),squeeze=False)
        for j,snr in enumerate(ec.snrs):
            a=ax[0,j]
            for dom in PAPER_ORDER:
                q=dd[(dd.target==dom)&(dd.snr_db==snr)].sort_values('cr'); a.plot(q.complex_uses_per_source_value,q[key+'_mean_pct'],'o-',label=dom,ms=4)
            a.set_title(f'{snr} dB'); a.set_xlabel('Complex channel uses / RGB source value'); a.set_ylim(0,101); a.grid(alpha=.25)
        ax[0,0].set_ylabel('Digit accuracy (%)'); ax[0,-1].legend(); fig.tight_layout(); fig.savefig(figdir/f'CBR_{key}.png',dpi=180); plt.close(fig)
    # 4x4 source/target accuracy matrices at each CR/SNR; target is column, source is row.
    for cr in ec.crs:
        for snr in ec.snrs:
            q=pair[(pair.cr==cr)&(pair.snr_db==snr)].groupby(['source','target'])[['independent_pct','d_digit_pct','d_domain_pct']].mean().reset_index()
            fig,ax=plt.subplots(1,3,figsize=(12,4),squeeze=False)
            for a,k,title in zip(ax[0],['independent_pct','d_digit_pct','d_domain_pct'],['Independent digit','Joint D digit','Joint D domain']):
                arr=q.pivot(index='source',columns='target',values=k).reindex(index=DOMAINS,columns=DOMAINS).to_numpy(); a.imshow(arr,vmin=0,vmax=100,cmap='viridis')
                for i in range(4):
                    for j in range(4): a.text(j,i,f'{arr[i,j]:.1f}',ha='center',va='center',color='white' if arr[i,j]<55 else 'black',fontsize=9)
                a.set_xticks(range(4),DOMAINS,rotation=35,ha='right'); a.set_yticks(range(4),DOMAINS); a.set_title(title); a.set_xlabel('Target')
            ax[0,0].set_ylabel('Source'); fig.suptitle(f'CR={cr:.1f}, SNR={snr} dB | accuracy (%)'); fig.tight_layout(); fig.savefig(figdir/f'matrix_CR{cr:.1f}_SNR{snr:g}.png',dpi=140); plt.close(fig)

def confusion(out,ec,idx,test):
    import matplotlib.pyplot as plt
    detail=[]
    for cr in ec.crs:
        for snr in ec.snrs:
            for t in range(4):
                for method in ('independent','d_digit'):
                    cm=np.zeros((10,10),dtype=np.int64)
                    for s in range(4):
                        # Single draw only to avoid treating repeated noisy views as additional examples.
                        f=read_pair(pair_path(out,cr,snr,s,t,0),idx[s],test[s].local_labels()[idx[s]].numpy()); np.add.at(cm,(f['labels'],f[method]),1)
                    for y in range(10):
                        for z in range(10): detail.append(dict(cr=cr,snr_db=snr,target=DOMAINS[t],method=method,true_label=y,predicted_label=z,count=int(cm[y,z])))
                    if cr in (.2,.7) and snr==3 and method=='independent':
                        a=cm/np.maximum(cm.sum(1,keepdims=True),1); fig,ax=plt.subplots(figsize=(5,4.5)); ax.imshow(a,vmin=0,vmax=1,cmap='Blues'); ax.set_xticks(range(10)); ax.set_yticks(range(10)); ax.set_xlabel('Predicted'); ax.set_ylabel('True'); ax.set_title(f'{DOMAINS[t]} CR {cr:.1f} | 3 dB')
                        for i in range(10):
                            for j in range(10):
                                if a[i,j]>=.01: ax.text(j,i,f'{100*a[i,j]:.0f}',ha='center',va='center',fontsize=8,color='white' if a[i,j]>.55 else 'black')
                        fig.tight_layout(); fig.savefig(out/'figures'/f'confusion_{DOMAINS[t]}_CR{cr:.1f}_SNR3.png',dpi=160); plt.close(fig)
    frame_save(pd.DataFrame(detail),out/'confusion_counts_repeat0.csv')

def run(cfg,ec,device,paper_path):
    ec.validate(); cfg.validate(); assert all(c in cfg.crs for c in ec.crs), 'CR not in original completed run'
    if device.type=='cuda': torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    # Preflight full sweep before training any classifiers. Never alter the generator.
    test=m.load_domains(cfg,'test'); train=m.load_domains(cfg,'train'); ckmeta=[]
    for cr in ec.crs:
        g,d,meta=check_pair(cfg,cr,device); verify_train_manifest(meta['signature'],train); ckmeta.append(meta); del g,d
    print('All requested final generator / discriminator pairs and train datasets verified.')
    nets,clmeta=train_classifiers(cfg,ec,train,device); del train; gc.collect()
    idx=sample_indices(test,ec); n=len(idx[0]); print(f'Balanced evaluation: {n} per source, {4*n} per target, {3*n} cross-only; {ec.repeats} noise draws.')
    paper=pd.read_csv(paper_path); assert len(paper)==108 and not paper.duplicated(['cr','snr_db','target']).any()
    manifest=dict(version=VERSION,eval_config=asdict(ec),source_commit=m.SOURCE_COMMIT,checkpoints=ckmeta,classifiers=clmeta,test=[ds.info for ds in test],sample_ids_sha256=[hashlib.sha256(i.tobytes()).hexdigest() for i in idx],paper_csv_sha256=hashlib.sha256(Path(paper_path).read_bytes()).hexdigest(),torch=str(torch.__version__),cuda=torch.version.cuda,device=str(device),independent_classifier='new independent CNN; train only on real native train split; best validation accuracy; no generated or test data used in fitting',joint_d='original discriminator digit/domain head, co-trained with each generator, diagnostic only',protocols='all_balanced=all 4 equal-sized test sources per target; cross_only=exclude target source; same_only=diagonal; paper does not state whether diagonal included',paper_reference='approximate raster digitization of MASCN blue curves in Fig. 4, not original raw data',noise='repository AWGN; repeated channel draws on same examples, no pooled independent n',nominal_cr='repository bottleneck feature ratio; separate complex-use equivalent; not paper physical r',training='existing GitHub-faithful 100-epoch checkpoints; not paper 20-epoch schedule or lambda_rec=10')
    out=cfg.root/'accuracy_eval'/ec.profile/digest(manifest); out.mkdir(parents=True,exist_ok=True); m.atomic_json(manifest,out/'manifest.json'); frame_save(paper,out/'paper_fig4_mascn_approx.csv')
    for s in range(4): npz_save(out/'samples'/f'{DOMAINS[s]}.npz',ids=idx[s],labels=test[s].local_labels()[idx[s]].numpy())
    native,direct=clean_controls(cfg,ec,test,nets,idx,device,out); print('Clean native test (independent classifiers):\n',native.to_string(index=False))
    if (native.accuracy_pct<90).any(): print('WARNING: some clean native classifiers score below 90%; treat generated-image accuracy with caution. Do not tune using test labels.')
    rows=[]
    for cr in ec.crs:
        g,d,_=check_pair(cfg,cr,device); rate=m.rate_info(cr,cfg.conv_dim,cfg.rate_mode)
        for snr in ec.snrs:
            for rep in range(ec.repeats):
                for s in range(4):
                    for t in range(4):
                        p=pair_path(out,cr,snr,s,t,rep); expected=test[s].local_labels()[idx[s]].numpy()
                        data=read_pair(p,idx[s],expected) if p.exists() else predict_pair(cfg,ec,g,d,nets[t],test[s],idx[s],cr,snr,s,t,rep,device,p)
                        rows.append(dict(**rate,snr_db=snr,repeat=rep,source=DOMAINS[s],target=DOMAINS[t],**counts(data,t,s)))
                frame_save(pd.DataFrame(rows),out/'accuracy_pair_progress.csv')
                print(f'CR {cr:.1f} / SNR {snr} / repeat {rep+1}/{ec.repeats}: all 16 pairs complete ({len(rows)} rows)')
        grid(cfg,ec,g,nets,test,cr,device,out); del g,d; gc.collect()
        if device.type=='cuda': torch.cuda.empty_cache()
    expected=len(ec.crs)*len(ec.snrs)*ec.repeats*16
    if len(rows)!=expected or any(r['n']!=n for r in rows): raise AssertionError('Incomplete balanced evaluation')
    pair,rep,summary=aggregate(rows,out,ec,paper); plots(pair,rep,summary,ec,out); confusion(out,ec,idx,test)
    # Explicitly separate paper approximation from measured evaluation. Use percentage points.
    q=summary[summary.protocol=='all_balanced']; report=q.groupby('target').agg(independent_mae_pp=('independent_minus_paper_pp',lambda x:np.abs(x).mean()),d_mae_pp=('d_digit_minus_paper_pp',lambda x:np.abs(x).mean()),independent_min_pct=('independent_mean_pct','min'),independent_max_pct=('independent_mean_pct','max')).reset_index(); frame_save(report,out/'paper_gap_summary.csv')
    m.atomic_json(dict(expected_pair_rows=expected,completed_pair_rows=len(rows),samples_per_source=n,repeats=ec.repeats),out/'COMPLETE.json')
    print('Saved results:',out); return out
