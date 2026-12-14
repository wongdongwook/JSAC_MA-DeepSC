"""Balanced, per-source/target evaluation. Identity-only full-reference quality.
Cell-atomic aggregates plus per-image prediction/identity arrays and fixed-ID image panels.
"""
from settings import *
from data import m,r,ae
import torch,numpy as np,pandas as pd,math
from link import seed_phy
from contextlib import nullcontext
from paper_reference_eval import prefix_probe

def save_npz(p,**kw):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp.npz');np.savez_compressed(tmp,**kw);os.replace(tmp,p)

def load_clfs(root,pc,ec,bank,dev):
 roots=list((pc.root/'accuracy_eval'/'classifiers').glob('*/manifest.json'));valid=[]
 for f in roots:
  q=read(f)
  if q['epochs']==ec.classifier_epochs and q['profile']==ec.profile and q['train']==bank.man['info']['train'] and all((f.parent/d/'best.pt').exists() and (f.parent/d/'latest.pt').exists() for d in DOMAINS):valid.append(f.parent)
 folder=unique_path(valid,'classifier bank');nets=[];paths=[]
 for d in DOMAINS:
  p=folder/d/'best.pt';ck=r.load(p);last=r.load(folder/d/'latest.pt');assert last['epoch']==ec.classifier_epochs and ck['domain']==d and ck['signature']==read(folder/'manifest.json');net=ae.DigitClassifier().to(dev);net.load_state_dict(ck['net'],strict=True);nets.append(net.eval().requires_grad_(False));paths.append(str(p))
 return nets,paths

def fold_seed(rep,s,t,b):return 7310+rep*1000003+s*10007+(t+1)*1009+b*17

@torch.inference_mode()
def condition(bank,nets,lp,split,ids,methods,call,k,snr,repeats,bs,out=None,key=None,panel_n=0,extra=None):
 # ids are LOCAL per-domain indices. For each method run same source IDs/noise seed.
 rows=[];raw={};panels={};usage=[];conf=[];extra=extra or {};nall=0
 for name in methods:
  for s in range(4):
   ix=np.asarray(ids[s]);assert len(ix)>0
   for t in range(4):
    if name=='DeepJSCC-V (Retrained)' and s!=t:continue
    values=[];counts=None;power_sum=0.;power_n=0;biterr=nbits=zero_n=zero_count=0;domsum=labdsum=0;nd=0;sum_symbols=0;confusion=np.zeros((10,10),dtype=np.int64)
    for rep in range(repeats):
     for b,lo in enumerate(range(0,len(ix),bs)):
      local=ix[lo:lo+bs];x,y,d=bank.get(split,local+bank.offsets[split][s]);goal=torch.full_like(d,t);seed=fold_seed(rep,s,t,b);m.seed_all(seed)
      pred,meta=call(name,x,y,d,goal,s,t,k,snr,seed);assert pred.shape==x.shape and torch.isfinite(pred).all()
      label=nets[t](pred).argmax(1);good=label==y;quality=m.metrics_batch(x,pred,lp) if s==t else torch.full((len(x),4),float('nan'),device=x.device)
      v=torch.cat((y[:,None].float(),label[:,None].float(),good[:,None].float(),quality),1).cpu().numpy();values.append(v)
      yy=v[:,0].astype(int);pp=v[:,1].astype(int);confusion+=np.bincount(10*yy+pp,minlength=100).reshape(10,10)
      if meta:
       if meta.get('idx') is not None:
        idx=meta['idx'];q=int(meta['M']);assert idx.numel()==len(x)*k and int(idx.min())>=0 and int(idx.max())<q
        z=torch.bincount(idx.reshape(-1),minlength=q).cpu().numpy();counts=z if counts is None else counts+z;sum_symbols+=idx.numel()
       if meta.get('tx_energy') is not None:power_sum+=float(meta['tx_energy'].sum());power_n+=len(x)
       if meta.get('zero_prefix') is not None:zero_count+=int(meta['zero_prefix'].sum());zero_n+=len(x)
       if meta.get('bit_errors') is not None:biterr+=int(meta['bit_errors']);nbits+=int(meta['n_bits'])
       if meta.get('d_domain_correct') is not None:domsum+=int(meta['d_domain_correct'].sum());labdsum+=int(meta['d_label_correct'].sum());nd+=len(x)
      if out is not None and panel_n and rep==0 and lo<panel_n:
       n=min(panel_n-lo,len(x));tag=f'{slug(name)}__{s}__{t}';im=((pred[:n].cpu().clamp(-1,1)+1)*127.5).round().byte().numpy();panels[tag]=np.concatenate((panels[tag],im),0) if tag in panels else im
       if t==s and name==methods[0]:
        a=((x[:n].cpu()+1)*127.5).round().clamp(0,255).byte().numpy();tag=f'input__{s}';panels[tag]=np.concatenate((panels[tag],a),0) if tag in panels else a
    v=np.concatenate(values,0);assert len(v)==len(ix)*repeats;native=name=='DeepJSCC-V (Retrained)';row={**extra,'method':name,'symbols':int(meta.get('symbols',k)) if meta and meta.get('symbols',k) is not None else k,'snr_db':snr,'source':DOMAINS[s],'source_index':s,'target':DOMAINS[t],'target_index':t,'protocol':'native_target_reference' if native else 'requested_domain','paper_primary':not(name in ('CycleGAN (DA)','DeepJSCC-V (no DA)') and s==t),'n_images':len(ix),'n_draws':len(v),'noise_repeats':repeats,'accuracy_pct':100*float(v[:,2].mean()),'psnr_db':np.nan,'ssim':np.nan,'lpips':np.nan,'mse':np.nan,'tx_energy':power_sum/power_n if power_n else np.nan,'zero_prefix_fraction':zero_count/zero_n if zero_n else np.nan,'payload_ber':biterr/nbits if nbits else np.nan,'n_label_bits':nbits,'d_domain_accuracy_pct':100*domsum/nd if nd else np.nan,'d_label_accuracy_pct':100*labdsum/nd if nd else np.nan}
    if row['symbols'] is not None:row['actual_cbr']=row['symbols']/3072
    rows.append(row)
    if s==t:
     rows.append({**row,'target':'Identity','target_index':-1,'protocol':'identity','paper_primary':True,**dict(zip(('psnr_db','ssim','lpips','mse'),v[:,3:].mean(0)))})
    if counts is not None:
     assert sum(counts)==sum_symbols==len(v)*k
     for j,n in enumerate(counts):usage.append({**extra,'method':name,'symbols':k,'snr_db':snr,'source':DOMAINS[s],'target':DOMAINS[t],'index':j,'count':int(n),'expected_total':sum_symbols,'M':len(counts)})
    if out is not None:
     raw[f'{slug(name)}__{s}__{t}']=v.reshape(repeats,len(ix),7);conf.append({**extra,'method':name,'source':DOMAINS[s],'target':DOMAINS[t],'symbols':k,'snr_db':snr,'counts':confusion.tolist()})
 if out is not None:
  out=Path(out);out.mkdir(parents=True,exist_ok=True)
  save_npz(out/f'{key}_samples.npz',**raw,**{f'ids__{i}':np.asarray(v) for i,v in enumerate(ids)})
  if panels:save_npz(out/f'{key}_panels.npz',**panels)
  if usage:atomic_csv(out/f'{key}_usage.csv.gz',pd.DataFrame(usage))
  atomic_json(out/f'{key}_confusion.json',conf);atomic_csv(out/f'{key}.csv',pd.DataFrame(rows))
 return pd.DataFrame(rows)

def aggregate(df):
 # Each target's source populations weighted equally; native reference is not cross-domain transfer.
 cols=[c for c in ('experiment','checkpoint','trained_steps','grid','method','cr','actual_cbr','symbols','snr_db','target','protocol') if c in df]
 v=df[df.paper_primary].copy();met=[c for c in ('accuracy_pct','psnr_db','ssim','lpips','mse','tx_energy','zero_prefix_fraction','payload_ber','d_domain_accuracy_pct','d_label_accuracy_pct') if c in v];agg={k:(k,'mean') for k in met};agg.update(n_images=('n_images','sum'),n_draws=('n_draws','sum'),noise_repeats=('noise_repeats','min'))
 return v.groupby(cols,dropna=False,as_index=False).agg(**agg)

def validation_summary(df):
 a=aggregate(df);i=a[a.target=='Identity'];e=a[a.target!='Identity'];return {'psnr_db':float(i.psnr_db.mean()),'ssim':float(i.ssim.mean()),'lpips':float(i.lpips.mean()),'accuracy_pct':float(e.accuracy_pct.mean()),'identity_accuracy_pct':float(i.accuracy_pct.mean()),'high_psnr':float(i[i.snr_db>=10].psnr_db.mean())}
