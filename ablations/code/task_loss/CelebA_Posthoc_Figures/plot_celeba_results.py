#!/usr/bin/env python3
"""Read-only, fixed-CR post-hoc figures for the seven CelebA loss ablations.
Saved mode works without torch/GPU. Infer mode requires original compatible states.
No training, no downloaded weights, no invented CR points, no checkpoint writes.
"""
from pathlib import Path
import argparse, contextlib, importlib, json, re, sys, math, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

NAMES=['Original joint','Very weak joint','No task','Weak domain','Frozen constant','Frozen curriculum','Joint curriculum']
TARGETS=['Blond Hair','Black Hair','Gender','Age'] # paper Fig. 6 panel order
ATTRS=['Black_Hair','Blond_Hair','Brown_Hair','Male','Young']
COLORS=['#2367ab','#d97824','#38864c','#a14e9b','#b84b49','#168d91','#50545d']
MARKERS=['o','s','^','D','v','P','X']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})

def key(s): return re.sub(r'[^a-z0-9]','',str(s).lower())
def savefig(fig,path):
    fig.savefig(path.with_suffix('.png'),dpi=200,bbox_inches='tight');fig.savefig(path.with_suffix('.pdf'),bbox_inches='tight');plt.close(fig)
def read_json(p): return json.loads(p.read_text()) if p.is_file() else {}
def folders(root):
    out={}
    for i in range(1,8):
        q=sorted(x for x in root.glob(f'{i:02d}_*') if x.is_dir())
        if len(q)!=1: raise RuntimeError(f'Expected exactly one {i:02d}_* experiment in {root}; found {q}')
        out[i]=q[0]
    return out

def target_name(v):
    return {'blackhair':'Black Hair','black':'Black Hair','blondhair':'Blond Hair','blondehair':'Blond Hair','blond':'Blond Hair','blonde':'Blond Hair','gender':'Gender','male':'Gender','sex':'Gender','age':'Age','young':'Age','identity':'Identity','reconstruction':'Identity','cycle':'Cycle','all':'Overall','mean':'Overall','overall':'Overall','macro':'Overall','average':'Overall'}.get(key(v))
def snr_value(s):
    if pd.isna(s): return np.nan
    if 'noawgn' in key(s) or 'noisefree' in key(s) or 'direct' in key(s): return np.nan
    match=re.fullmatch(r'\s*(-?\d+(?:\.\d+)?)\s*(?:db)?\s*',str(s),flags=re.I)
    return float(match[1]) if match else np.nan

def find_col(df, aliases):
    cols={key(c):c for c in df.columns}
    return next((cols[key(a)] for a in aliases if key(a) in cols),None)

def percent(series,col):
    q=pd.to_numeric(series,errors='coerce'); k=key(col)
    if 'pct' not in k and 'percent' not in k and '%' not in str(col):
        if q.notna().any() and q.dropna().between(0,1).all():
            print(f'  interpreting {col} as proportion (0–1)')
            q=q*100
    return q.where(q.between(0,100))

ACC=['target_accuracy_pct','target_acc_pct','accuracy_pct','target_accuracy','target_acc','acc_pct','accuracy','acc','target_mean_pct','target_mean','target_acc_mean','mean_target_acc','target_acc_mean_pct','mean_target_accuracy_pct','target_accuracy_mean','target_accuracy_mean_pct','target_macro_pct','target_macro_acc_pct']
CHG=['changed_only_pct','changed_accuracy_pct','changed_acc_pct','changed_only_accuracy_pct','changed_only_acc','changed_acc','changed_only_accuracy','changed_mean_pct','changed_mean','changed_acc_mean_pct','mean_changed_accuracy_pct','changed_macro_pct']
NORM=['norm','normalization','norm_mode','normalization_mode']
STEP=['step','global_step','d_step','d_steps','iteration','iter','train_step']

def read_saved_csv(path,run_id,norm):
    df=pd.read_csv(path); st=find_col(df,STEP); sn=find_col(df,['snr','snr_db','snrdb']); nm=find_col(df,NORM); tg=find_col(df,['target','attribute','task','attr','target_attribute']); ac=find_col(df,ACC); ch=find_col(df,CHG)
    if st is None or sn is None or ac is None: return None
    z=df.copy(); z['step']=pd.to_numeric(df[st],errors='coerce'); z['snr_db']=df[sn].map(snr_value)
    if nm is not None: z=z[z[nm].map(key)==key(norm)]
    # No norm column: preserve source's existing mode, label it explicitly in manifest.
    if z.empty: return None
    z['target']=z[tg].map(target_name) if tg else 'Overall'; z['accuracy_pct']=percent(z[ac],ac)
    z['changed_pct']=percent(z[ch],ch) if ch else np.nan
    for out,aliases in [('psnr_db',['psnr_db','identity_psnr_db','identity_psnr','psnr']),('ssim',['ssim','identity_ssim']),('lpips',['lpips','identity_lpips']),('n',['n','num_samples','count']),('changed_n',['changed_n','num_changed']),('preserve_pct',['preserve_pct','preserve_accuracy_pct','preservation_pct'])]:
        col=find_col(df,aliases); z[out]=pd.to_numeric(z[col],errors='coerce') if col else np.nan
    z=z[z.target.notna() & z.step.notna() & z.snr_db.notna()];z['arm']=run_id;z['source_csv']=str(path);z['normalization']=norm if nm else 'not_recorded'
    return z[['arm','step','snr_db','target','accuracy_pct','changed_pct','psnr_db','ssim','lpips','n','changed_n','preserve_pct','source_csv','normalization']] if len(z) else None

def saved_tables(arms,out,norm):
    rows=[]; choices=[]
    for i,p in arms.items():
        options=[]
        for f in sorted(p.rglob('*.csv')):
            if any(x in f.name.lower() for x in ('loss','gradient','clean','teacher','test')): continue
            try: z=read_saved_csv(f,i,norm)
            except Exception as e: print('Skipping CSV',f.name, type(e).__name__);continue
            if z is not None:
                nattr=z[z.target.isin(TARGETS)&z.accuracy_pct.notna()].target.nunique(); score=(nattr,int(z.step.max()),len(z)); options.append((score,f,z))
        if not options:
            print(f'WARNING: no supported saved accuracy CSV in {p}');continue
        options.sort(key=lambda a:(a[0],str(a[1])),reverse=True);_,f,z=options[0];rows.append(z);choices.append({'arm':i,'csv':str(f),'columns':list(pd.read_csv(f,nrows=0).columns),'normalization':z.normalization.iloc[0]}); print(f'{i:02d}: saved data from {f.name}, rows={len(z)}')
    (out/'saved_sources.json').write_text(json.dumps(choices,indent=2))
    if not rows:return pd.DataFrame()
    df=pd.concat(rows,ignore_index=True); df.to_csv(out/'saved_validation_normalized.csv',index=False);return df

def common_step(df,requested):
    sets=[set(q.step.dropna().astype(int)) for _,q in df.groupby('arm')];common=set.intersection(*sets) if sets else set()
    if requested is not None:
        if requested not in common: raise RuntimeError(f'Step {requested} missing in at least one available arm; common steps={sorted(common)}')
        return requested
    if not common:raise RuntimeError('No common saved evaluation step across arms.')
    return max(common)

def plot_accuracy(df,out,cr,tag):
    # Input has one row per arm, target, SNR (mean over repeats when applicable).
    q=df[df.target.isin(TARGETS)].copy()
    targets=TARGETS if len(q) else ['Overall']; q=q if len(q) else df[df.target=='Overall']
    if not len(q):return
    snrs=sorted(q.snr_db.unique()); nrow=len(targets); fig,ax=plt.subplots(nrow,len(snrs),figsize=(4.1*len(snrs),2.65*nrow),squeeze=False,sharey=True)
    for r,t in enumerate(targets):
        for j,s in enumerate(snrs):
            a=ax[r,j];z=q[(q.target==t)&(q.snr_db==s)]
            for i in range(1,8):
                z1=z[z.arm==i]
                if len(z1) and pd.notna(z1.accuracy_pct.iloc[0]):
                    sd=z1.get('noise_sd_pp',pd.Series([np.nan])).iloc[0];a.bar(i,z1.accuracy_pct.iloc[0],color=COLORS[i-1],width=.73,yerr=float(sd) if pd.notna(sd) else None,capsize=2)
            a.set_title(f'{t} | {s:g} dB');a.set_xticks(range(1,8),[f'{i:02d}' for i in range(1,8)]);a.set_ylim(0,104);a.grid(axis='y',alpha=.22);a.set_axisbelow(True)
            if j==0:a.set_ylabel('Accuracy (%)')
            if r==nrow-1:a.set_xlabel('Ablation ID')
    from matplotlib.patches import Patch
    fig.legend([Patch(color=c) for c in COLORS],[f'{i:02d} {n}' for i,n in enumerate(NAMES,1)],loc='upper center',bbox_to_anchor=(.5,.965),ncol=4,frameon=False,fontsize=9)
    fig.suptitle(f'CelebA attribute classification | CR={cr:g} | {tag}',y=.997,fontweight='bold');fig.tight_layout(rect=(0,0,1,.91 if nrow>1 else .78));savefig(fig,out/'Fig6_style_accuracy_by_arm')
    fig,axes=plt.subplots(2 if len(targets)>1 else 1,2 if len(targets)>1 else 1,figsize=(10,7) if len(targets)>1 else (7,4),squeeze=False)
    for a,t in zip(axes.flat,targets):
        for i in range(1,8):
            z=q[(q.target==t)&(q.arm==i)].sort_values('snr_db');a.plot(z.snr_db,z.accuracy_pct,marker=MARKERS[i-1],color=COLORS[i-1],label=f'{i:02d} {NAMES[i-1]}',lw=1.6,ms=5)
        a.set(title=t,xlabel='SNR (dB)',ylabel='Accuracy (%)',ylim=(0,104),xticks=snrs);a.grid(alpha=.22)
    handles,labels=axes.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=4,fontsize=8,frameon=False,bbox_to_anchor=(.5,.96));fig.suptitle(f'SNR–Accuracy | CR={cr:g} | {tag}',y=.995,fontweight='bold');fig.tight_layout(rect=(0,0,1,.88));savefig(fig,out/'SNR_accuracy')
    if q.changed_pct.notna().any():
        z=df.copy();z['accuracy_pct']=z.changed_pct;z['noise_sd_pp']=np.nan
        sub=out/'changed_only';sub.mkdir(exist_ok=True);z['changed_pct']=np.nan;plot_accuracy(z,sub,cr,tag+' / changed only')

def plot_history(df,out,cr):
    targs=TARGETS if df.target.isin(TARGETS).any() else ['Overall'];snrs=sorted(df.snr_db.unique());
    for snr in snrs:
        for metric,title in [('accuracy_pct','Target accuracy (%)'),('changed_pct','Changed-only accuracy (%)')]:
            d=df[(df.snr_db==snr)&df.target.isin(targs)]
            if not d[metric].notna().any():continue
            fig,axs=plt.subplots(2 if len(targs)>1 else 1,2 if len(targs)>1 else 1,figsize=(10,7) if len(targs)>1 else (7,4),squeeze=False)
            for a,t in zip(axs.flat,targs):
                for i in range(1,8):
                    z=d[(d.target==t)&(d.arm==i)].groupby('step',as_index=False)[metric].mean();a.plot(z.step,z[metric],color=COLORS[i-1],marker=MARKERS[i-1],ms=3,lw=1.4,label=f'{i:02d} {NAMES[i-1]}')
                a.set(title=t,xlabel='Discriminator steps',ylabel=title,ylim=(0,104));a.grid(alpha=.2)
            h,l=axs.flat[0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',ncol=4,fontsize=8,frameon=False,bbox_to_anchor=(.5,.96));fig.suptitle(f'{title} | CR={cr:g}, SNR={snr:g} dB',y=.995);fig.tight_layout(rect=(0,0,1,.88));savefig(fig,out/f'learning_{metric}_snr{snr:g}')

def preview_montage(arms,out,step):
    items=[]
    for i,p in arms.items():
        hits=[]
        for f in p.rglob('*.png'):
            if not any(x in str(f.relative_to(p)).lower() for x in ('preview','grid','qualitative','sample')):continue
            nums=re.findall(r'\d+',f.stem)
            if nums and step in [int(n) for n in nums]:hits.append(f)
        if hits:
            f=sorted(hits,key=lambda q:('input_stats' not in str(q).lower(),len(str(q)),str(q)))[0];items.append((i,f))
    if not items: print('No step-matched saved PNG previews found; infer mode generates new ones.');return
    fig,axs=plt.subplots(len(items),1,figsize=(13,max(3,2.8*len(items))),squeeze=False)
    for a,(i,f) in zip(axs.flat,items):
        with Image.open(f) as im:a.imshow(im.convert('RGB'))
        a.axis('off');a.set_title(f'{i:02d} {NAMES[i-1]} | {f.name}',loc='left',fontsize=10)
    fig.suptitle(f'Saved previews at step {step} (verify same source IDs in original panels)',fontsize=12);fig.tight_layout();savefig(fig,out/'saved_preview_montage');(out/'saved_previews.json').write_text(json.dumps([{'arm':i,'file':str(f)} for i,f in items],indent=2))

def saved_mode(args,arms,out):
    out.mkdir(parents=True,exist_ok=True);df=saved_tables(arms,out,args.norm)
    if df.empty:
        print('No matching saved CSV. Run --mode inspect, or --mode infer with checkpoint paths.');return
    missing=sorted(set(arms)-set(df.arm.unique()))
    if missing: print('WARNING: saved figures are partial; missing arms:',missing)
    st=common_step(df,args.step);q=df[df.step==st].copy();q=q.groupby(['arm','snr_db','target'],as_index=False)[['accuracy_pct','changed_pct','psnr_db','ssim','lpips','n','changed_n','preserve_pct']].mean();q.to_csv(out/'final_saved_summary.csv',index=False)
    plot_accuracy(q,out,args.cr,f'saved validation, step {st}');plot_history(df,out,args.cr);preview_montage(arms,out,st);plot_identity(q,out,args.cr)
    print('Saved report:',out,'common step',st)

# ------------------- optional fresh inference (no training) -------------------
def tload(path,trust=False):
    import torch
    try:return torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    except Exception:
        try:return torch.load(path,map_location='cpu',weights_only=True)
        except Exception:
            if not trust:raise RuntimeError(f'Safe loading failed for {path}; use --trusted-pt only for your own known local checkpoints.')
            return torch.load(path,map_location='cpu',weights_only=False)

def states(obj,depth=0,loc='root'):
    import torch
    if not isinstance(obj,dict) or depth>5:return
    ten={k:v for k,v in obj.items() if isinstance(k,str) and isinstance(v,torch.Tensor)}
    if len(ten)>=5:yield loc,ten
    for k,v in obj.items():
        if isinstance(v,dict) and not str(k).lower() in ('opts','optimizers','optimizer','optimizer_g','optimizer_d','rng','state'):
            yield from states(v,depth+1,loc+'.'+str(k))

def state_views(sd):
    # Select G/evaluator subtree only when key prefixes prove membership; strict loading required.
    queue=[sd];seen=set()
    while queue:
        q=queue.pop(0); ident=tuple(q.keys())
        if ident in seen:continue
        seen.add(ident);yield q
        for pre in ('module.','_orig_mod.','models.','model.','net.','backbone.','g.','G.','gen.','generator.','netG.','evaluator.','classifier.','resnet.'):
            z={k[len(pre):]:v for k,v in q.items() if k.startswith(pre)}
            if len(z)>=5:queue.append(z)

def get_step(obj,path):
    if isinstance(obj,dict):
        for k in ('step','global_step','d_step','d_steps','iteration','iter'):
            v=obj.get(k)
            if isinstance(v,(int,float)) and int(v)==v:return int(v)
        for k in ('meta','metadata','training','progress'):
            v=obj.get(k)
            if isinstance(v,dict):
                s=get_step(v,path)
                if s is not None:return s
    m=re.search(r'(?:step|iter)[_-]?(\d+)',path.stem,re.I);return int(m[1]) if m else None

def ck_path(p,override=None):
    if override:
        q=p/override
        if not q.is_file():raise FileNotFoundError(q)
        return q
    for name in ('latest.pt','checkpoint_latest.pt','last.pt','final.pt','final_generator.pt','generator_final.pt','checkpoint_final.pt','last.pth','latest.pth','final.pth'):
        matches=sorted(p.rglob(name))
        if len(matches)==1:return matches[0]
        if len(matches)>1:raise RuntimeError(f'Multiple {name} in {p}; specify --checkpoint-name relative path')
    hits=[f for f in p.rglob('*') if f.suffix in ('.pt','.pth') and 'best' not in f.name.lower() and re.search(r'(?:step|iter)[_-]?\d+',f.stem,re.I)]
    if hits:return max(hits,key=lambda f:int(re.search(r'(?:step|iter)[_-]?(\d+)',f.stem,re.I)[1]))
    raise FileNotFoundError(f'No unambiguous latest checkpoint in {p}; use --checkpoint-name.')

def evaluator_path(root,override):
    if override:return Path(override)
    base=root/'classifiers'; fs=[p for p in base.rglob('*') if p.is_file() and p.suffix in ('.pt','.pth') and 'eval' in str(p.relative_to(base)).lower() and 'teacher' not in str(p.relative_to(base)).lower()]
    for token in ('best','final','latest','last'):
        q=[p for p in fs if token in p.name.lower()]
        if len(q)==1:return q[0]
        if len(q)>1:raise RuntimeError(f'Multiple evaluator candidates: {q}; set --evaluator')
    if len(fs)==1:return fs[0]
    raise RuntimeError(f'Cannot select independent evaluator; candidates {fs}. Set --evaluator to its checkpoint, NOT the teacher.')

def load_g(path,cr,noise,trust):
    import torch
    from torch import nn
    from face_model import Generator
    obj=tload(path,trust);step=get_step(obj,path);errors=[]
    for loc,s in states(obj):
        for sd in state_views(s):
            if 'encoder.layers.0.weight' not in sd or not any(k.startswith('decoder.layers.') for k in sd):continue
            try:
                width=int(sd['encoder.layers.0.weight'].shape[0]); repeat=2*sum(bool(re.fullmatch(r'encoder\.layers\.\d+\.main\.0\.weight',k)) for k in sd)
                g=Generator(conv_dim=width,repeat_num=repeat,CR=cr,noise_mode=noise)
                # Some servers train InstanceNorm with no running buffers; match exact stored schema.
                for name,l in g.named_modules():
                    if isinstance(l,nn.InstanceNorm2d) and name+'.running_mean' not in sd:
                        l.track_running_stats=False;l.running_mean=None;l.running_var=None;l.num_batches_tracked=None
                g.load_state_dict(sd,strict=True);print('Generator loaded strictly:',path,loc,'width',width,'resblocks',repeat,'step',step);return g,step
            except Exception as e:errors.append(f'{loc}: {str(e)[:500]}')
    raise RuntimeError(f'Generator architecture/state mismatch: {path}. Not loading partial weights.\n'+ '\n'.join(errors[:4])+'\nProvide the original server model loader via --adapter if different.')

def load_evaluator(path,trust):
    import torch
    from torchvision import models
    obj=tload(path,trust);errs=[]
    for loc,s in states(obj):
        for sd in state_views(s):
            if 'conv1.weight' not in sd or 'fc.weight' not in sd or sd['fc.weight'].shape[0]!=5:continue
            for ctor in (models.resnet18,models.resnet34,models.resnet50):
                net=ctor(weights=None,num_classes=5)
                try:net.load_state_dict(sd,strict=True);print('Independent evaluator loaded strictly:',path,ctor.__name__,loc);return net
                except Exception as e:errs.append(str(e)[:150])
    raise RuntimeError(f'Independent evaluator is not a matching standard 5-output ResNet: {path}. Use the original loader with --adapter. No random classifier used.')

def val_tensors(path,trust,mode):
    import torch
    obj=tload(path,trust);pairs=[]
    def walk(o,depth=0):
        if depth>4:return
        if isinstance(o,dict):
            vals=[v for v in o.values() if isinstance(v,torch.Tensor)]
            xs=[x for x in vals if x.ndim==4 and (x.shape[1]==3 or x.shape[-1]==3)];ys=[y for y in vals if y.ndim==2 and y.shape[1]==5]
            pairs.extend((x,y) for x in xs for y in ys if len(x)==len(y))
            for v in o.values():
                if isinstance(v,(dict,list,tuple)):walk(v,depth+1)
        elif isinstance(o,(tuple,list)):
            xs=[x for x in o if isinstance(x,torch.Tensor) and x.ndim==4 and (x.shape[1]==3 or x.shape[-1]==3)];ys=[y for y in o if isinstance(y,torch.Tensor) and y.ndim==2 and y.shape[1]==5];pairs.extend((x,y) for x in xs for y in ys if len(x)==len(y))
    walk(obj)
    if len(pairs)!=1:raise RuntimeError(f'Expected one image/5-label tensor pair in {path}, found {len(pairs)}. Use --adapter for custom shared_validation schema.')
    x,y=pairs[0];x=x.permute(0,3,1,2) if x.shape[1]!=3 else x
    if x.dtype==torch.uint8:x=x.float()/127.5-1
    else:
        x=x.float();
        if mode=='01':x=x*2-1
        if x.min()>=0 and mode=='m11':raise ValueError('Float validation images contain no negatives. Check whether they are [0,1]; use --val-range 01 if so.')
    if x.min() < -1.001 or x.max()>1.001 or x.shape[-2:]!=(128,128):raise ValueError(f'Unexpected validation image range/shape {x.min()} {x.max()} {x.shape}')
    y=y.float();u=set(y.unique().tolist())
    if u<= {-1.,1.} and -1. in u:y=(y+1)/2
    elif not u<={0.,1.}:raise ValueError(f'Unexpected label values {u}')
    return x.contiguous(),y.contiguous()

def mode_norm(g,mode):
    from torch import nn
    g.eval()
    if mode=='input_stats':
        for l in g.modules():
            if isinstance(l,nn.InstanceNorm2d):l.track_running_stats=False;l.running_mean=None;l.running_var=None
    return g

def face_target(y,t):
    z=y.clone(); col={'Black Hair':0,'Blond Hair':1,'Gender':3,'Age':4}[t]
    if col<2:z[:,:3]=0;z[:,col]=1
    else:z[:,col]=1-y[:,col]
    return z,col

def ssim(x,y):
    import torch
    import torch.nn.functional as F
    w=torch.arange(11,device=x.device,dtype=torch.float32)-5;w=torch.exp(-w.square()/(2*1.5**2));w=w/w.sum();win=(w[:,None]*w[None,:]).expand(3,1,11,11).contiguous()
    a,b=(x.float()+1)/2,(y.float()+1)/2; filt=lambda z:F.conv2d(z,win,groups=3)
    mx,my=filt(a),filt(b);vx=(filt(a*a)-mx*mx).clamp_min(0);vy=(filt(b*b)-my*my).clamp_min(0);co=filt(a*b)-mx*my
    return (((2*mx*my+.01**2)*(2*co+.03**2))/((mx*mx+my*my+.01**2)*(vx+vy+.03**2))).flatten(1).mean(1)

def infer_mode(args,arms,out):
    import torch,gc
    out.mkdir(parents=True,exist_ok=True); device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; select available GPU or --device cpu')
    adapter=importlib.import_module(args.adapter) if args.adapter else None
    pval=Path(args.validation) if args.validation else args.run/'shared_validation.pt'; pe=evaluator_path(args.run,args.evaluator)
    x,y=adapter.load_validation(pval,args) if adapter else val_tensors(pval,args.trusted_pt,args.val_range)
    assert len(x)==len(y) and len(x)>0 and y.shape[1]==5
    x,y=x.cpu(),y.cpu();net=(adapter.load_evaluator(pe,args) if adapter else load_evaluator(pe,args.trusted_pt)).to(device).eval().requires_grad_(False)
    def classify(z):
        if adapter and hasattr(adapter,'classify'):return adapter.classify(net,z)
        if args.classifier_input=='imagenet':
            z=(z+1)/2;mean=z.new_tensor([.485,.456,.406])[None,:,None,None];sd=z.new_tensor([.229,.224,.225])[None,:,None,None];z=(z-mean)/sd
        a=net(z);assert a.ndim==2 and a.shape[1]==5;return a
    with torch.inference_mode():
        pred=torch.cat([(classify(b.to(device))>0).cpu() for b in x.split(args.batch)])
    clean=pd.DataFrame({'attribute':ATTRS,'n':len(y),'positive_n':y.sum(0).numpy(),'accuracy_pct':100*(pred==y.bool()).float().mean(0).numpy()});clean.to_csv(out/'clean_evaluator.csv',index=False);print(clean.to_string(index=False))
    lp=None
    if args.lpips:
        import lpips
        lp=lpips.LPIPS(net='alex',version='0.1',verbose=False).to(device).eval().requires_grad_(False)
    ck_info=[]; rows=[]; previews={}; image_ids=list(range(min(args.examples,len(x))))
    with torch.inference_mode():
        for i,p in arms.items():
            path=ck_path(p,args.checkpoint_name);g,step=adapter.load_generator(path,args) if adapter else load_g(path,args.cr,args.noise_mode,args.trusted_pt)
            if args.step is not None and step!=args.step:raise ValueError(f'{p.name}: checkpoint step {step} != requested {args.step}')
            if ck_info and step!=ck_info[0]['step']:raise ValueError(f'Checkpoint steps differ: {step} vs {ck_info[0]["step"]}. Evaluate matching budgets only.')
            if step is None:print('WARNING: checkpoint step metadata unavailable; verify matching training budgets.')
            ck_info.append(dict(arm=i,path=str(path),step=step,size=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns))
            g=mode_norm(g.to(device).requires_grad_(False),args.norm)
            for snr in args.snrs:
                for repeat in range(args.repeats):
                    for t in TARGETS+['Identity']:
                        correct=changed_correct=changed_n=preserve=preserve_n=0;psnr_sum=ssim_sum=lp_sum=0.;n=0
                        for b,(xx,yy) in enumerate(zip(x.split(args.batch),y.split(args.batch))):
                            xx,yy=xx.to(device),yy.to(device);goal,col=face_target(yy,t) if t!='Identity' else (yy,None);sn=torch.full((len(xx),1),float(snr),device=device)
                            seed=args.seed+repeat*1000003+int(snr*100)*17+(['Identity']+TARGETS).index(t)*1009+b*7919
                            torch.manual_seed(seed)
                            im=adapter.generate(g,xx,sn,goal,args) if adapter else g(xx,sn,goal)
                            if im.shape!=xx.shape or not torch.isfinite(im).all():raise RuntimeError(f'Invalid output {i} {t} {snr}')
                            if float(im.min()) < -1.01 or float(im.max())>1.01:raise RuntimeError('Generator output not in expected [-1,1] range')
                            ok=(classify(im)>0)==goal.bool();n+=len(xx)
                            if col is not None:
                                ch=goal[:,col]!=yy[:,col];correct+=int(ok[:,col].sum());changed_n+=int(ch.sum());changed_correct+=int((ok[:,col]&ch).sum());other=[k for k in range(5) if k not in ([0,1,2] if col<2 else [col])];preserve+=int(ok[:,other].sum());preserve_n+=len(xx)*len(other)
                            else:
                                mse=((xx-im)/2).square().flatten(1).mean(1);psnr_sum+=float((-10*torch.log10(mse.clamp_min(1e-12))).sum());ssim_sum+=float(ssim(xx,im).sum());
                                if lp is not None:lp_sum+=float(lp(xx.float(),im.float()).sum())
                            if repeat==0 and b==0:previews[(i,snr,t)]=im[:len(image_ids)].cpu()
                        rows.append(dict(arm=i,step=step,cr=args.cr,snr_db=snr,repeat=repeat,target=t,n=n,correct=correct if col is not None else None,changed_n=changed_n,changed_correct=changed_correct if col is not None else None,accuracy_pct=100*correct/n if col is not None else np.nan,changed_pct=100*changed_correct/changed_n if changed_n else np.nan,preserve_pct=100*preserve/preserve_n if preserve_n else np.nan,psnr_db=psnr_sum/n if t=='Identity' else np.nan,ssim=ssim_sum/n if t=='Identity' else np.nan,lpips=lp_sum/n if t=='Identity' and lp is not None else np.nan))
                print(f'{i:02d} | CR {args.cr:g}, SNR {snr:g} dB complete',flush=True)
            pd.DataFrame(rows).to_csv(out/'inference_raw_progress.csv',index=False);del g;gc.collect()
            if device.type=='cuda':torch.cuda.empty_cache()
    df=pd.DataFrame(rows);df.to_csv(out/'inference_raw.csv',index=False)
    summary=df.groupby(['arm','cr','snr_db','target'],as_index=False).agg(accuracy_pct=('accuracy_pct','mean'),noise_sd_pp=('accuracy_pct','std'),changed_pct=('changed_pct','mean'),preserve_pct=('preserve_pct','mean'),psnr_db=('psnr_db','mean'),ssim=('ssim','mean'),lpips=('lpips','mean'),n=('n','first'),changed_n=('changed_n','first'),repeats=('repeat','nunique'));summary.to_csv(out/'inference_summary.csv',index=False)
    plot_accuracy(summary,out,args.cr,'fixed shared validation; noise mean')
    for snr in args.snrs:
        for k in image_ids:
            fig,axs=plt.subplots(7,6,figsize=(10,11),squeeze=False)
            for i in range(1,8):
                for j,t in enumerate(['Input','Black Hair','Blond Hair','Gender','Age','Identity']):
                    a=axs[i-1,j];im=x[k] if j==0 else previews[(i,snr,t)][k];a.imshow(((im.permute(1,2,0)+1)/2).clamp(0,1).numpy());a.set_xticks([]);a.set_yticks([])
                    if i==1:a.set_title(t,fontsize=9)
                    if j==0:a.set_ylabel(f'{i:02d}\n{NAMES[i-1]}',fontsize=8)
            fig.suptitle(f'CelebA | CR={args.cr:g}, SNR={snr:g} dB | shared sample index {k}',fontsize=12);fig.tight_layout(rect=(0,0,1,.97));savefig(fig,out/f'Fig7_style_sample{k:02d}_snr{snr:g}')
    plot_identity(summary,out,args.cr)
    (out/'manifest.json').write_text(json.dumps({'checkpoint_files':ck_info,'validation':str(pval),'evaluator':str(pe),'samples':len(x),'sample_indices_for_grids':image_ids,'cr':args.cr,'snrs':args.snrs,'repeats':args.repeats,'norm':args.norm,'noise_mode':args.noise_mode,'classifier_input':args.classifier_input,'val_range':args.val_range,'seed':args.seed,'batch':args.batch,'adapter':args.adapter,'note':'Fixed validation (used for training monitoring), not an untouched final test. Same IDs across arms and conditions; repeats are AWGN draws, not independent training seeds. No CR sweep.'},indent=2));print('New evaluation saved:',out)

def plot_identity(summary,out,cr):
    identity=summary[summary.target=='Identity']
    for metric,label in [('psnr_db','PSNR (dB)'),('ssim','SSIM'),('lpips','LPIPS')]:
        if not identity[metric].notna().any():continue
        fig,a=plt.subplots(figsize=(7,4))
        for i in range(1,8):
            z=identity[identity.arm==i].sort_values('snr_db');a.plot(z.snr_db,z[metric],color=COLORS[i-1],marker=MARKERS[i-1],label=f'{i:02d} {NAMES[i-1]}')
        a.set(xlabel='SNR (dB)',ylabel=label,title=f'Identity reconstruction | CR={cr:g}');a.grid(alpha=.2);a.legend(ncol=2,fontsize=8);fig.tight_layout();savefig(fig,out/f'SNR_{metric}')


def inspect_run(root,arms):
    print('Root:',root,'\nConfig:',read_json(root/'config.json'))
    for i,p in arms.items():
        print('\n',p.name)
        for f in sorted(p.rglob('*')):
            if f.is_file() and (f.suffix in ('.csv','.pt','.pth','.json') or ('preview' in str(f).lower() and f.suffix=='.png')):
                print(' ',f.relative_to(p))
                if f.suffix=='.csv':
                    try: print('   columns:',list(pd.read_csv(f,nrows=0).columns))
                    except Exception:pass
    print('\nClassifiers:',[str(p.relative_to(root)) for p in (root/'classifiers').rglob('*') if p.is_file() and p.suffix in ('.pt','.pth')]);print('Validation cache:',(root/'shared_validation.pt').exists())

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,default=Path('runs/celeba_h200_bs64'));p.add_argument('--out',type=Path);p.add_argument('--mode',choices=['saved','infer','both','inspect'],default='saved');p.add_argument('--cr',type=float,default=.7);p.add_argument('--norm',choices=['input_stats','running_stats'],default='input_stats');p.add_argument('--snrs',type=float,nargs='+',default=[3,10,18]);p.add_argument('--step',type=int);p.add_argument('--device',default='cuda:0');p.add_argument('--batch',type=int,default=32);p.add_argument('--repeats',type=int,default=3);p.add_argument('--examples',type=int,default=3);p.add_argument('--seed',type=int,default=7310);p.add_argument('--checkpoint-name');p.add_argument('--evaluator');p.add_argument('--validation');p.add_argument('--adapter',help='module implementing load_validation, load_evaluator, load_generator, generate; optional classify');p.add_argument('--noise-mode',choices=['repo_iid','paper_iid'],default='repo_iid');p.add_argument('--classifier-input',choices=['raw','imagenet'],default='raw');p.add_argument('--val-range',choices=['m11','01'],default='m11');p.add_argument('--trusted-pt',action='store_true');p.add_argument('--lpips',action='store_true');args=p.parse_args();args.run=args.run.resolve();assert 0<args.cr<=1 and args.batch>=args.examples>=1 and args.repeats>=1 and len(set(args.snrs))==len(args.snrs)
    arms=folders(args.run);root=args.out or args.run/'paper_figures';root.mkdir(parents=True,exist_ok=True)
    if args.mode=='inspect':inspect_run(args.run,arms);return
    if args.mode in ('saved','both'):saved_mode(args,arms,root/'saved')
    if args.mode in ('infer','both'):infer_mode(args,arms,root/'inference')

if __name__=='__main__':main()
