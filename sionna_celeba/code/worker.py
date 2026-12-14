"""Joint finite-alphabet training, train-only calibration, paired evaluation."""
import argparse,copy,math,signal,time,shutil
from collections import defaultdict
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch.nn import functional as F
from joint_common import *
from direct_link import Direct,initial_phy,as_complex,bit_labels
STOP=False
def onstop(*_):
    global STOP;STOP=True
    print('Stop requested; next safe checkpoint',flush=True)

def setup(c,job,dev):
    T,old,ver=source_setup(c,dev);src=Path(c['source_run']);M,receiver=JOBS[job]
    seed_all(c['seed']);native,g=T.load_model(src,old,SOURCE_MODEL,dev)
    assert g==280000 and g==T.total_budget(old,T.JOBS[SOURCE_MODEL][0]),f'Unexpected source G budget {g}'
    native.eval().requires_grad_(False);p,rx=initial_phy(c,M,dev) if M else (None,None)
    net=Direct(copy.deepcopy(native),M,receiver,p,rx,c['chunk'],dev).to(dev)
    from rf_data import Cache
    data=Cache(src,dev,c['gpu_cache']);clf=T.load_classifier(src,'evaluator',dev).eval().requires_grad_(False);lp=T.lpips_model(dev,old).eval().requires_grad_(False)
    ec={**old,'eval_batch':c['eval_batch'],'preview_n':2}
    sig={'config':c,'job':job,'sionna':ver,'source_g':int(g)}
    return net,native,data,clf,lp,ec,old,sig

def sample_conditions(c,step):
    rng=np.random.default_rng(c['seed']+step*12737);r=rng.random();s=float(rng.uniform(-6,0) if r<.35 else rng.uniform(0,3) if r<.65 else rng.uniform(3,27))
    low=rng.random()<.5;u=int(rng.choice(UNITS[:5] if low else UNITS[5:]));return u,s

def scale_at(cal,u,s):
    return float(np.interp(float(s),CAL_SNRS,cal[str(int(u))]))

@torch.no_grad()
def calibration(net,data,c):
    # Train data only, fixed IDs and deterministic mixture of identity/edit targets.
    # Equal expected complex symbol energy, no per-image power scaling.
    if not net.M:return {str(u):[1.]*len(CAL_SNRS) for u in UNITS}
    net.eval();pool=data.pool();rng=np.random.default_rng(c['seed']+928);ids=rng.choice(pool,min(c['cal_n'],len(pool)),replace=False);out={}
    for u in UNITS:
        values=[]
        for sn in CAL_SNRS:
            power=0.;count=0
            for lo in range(0,len(ids),c['eval_batch']):
                x,y=data.get('train',ids[lo:lo+c['eval_batch']],False);us=torch.full((len(x),),u,device=x.device,dtype=torch.long);s=torch.full((len(x),),sn,device=x.device)
                for target in (None,y.roll(1,0)):
                    a,*_=net.encode(x,us,s,target);q,_=net.tx(a);power+=float(q.square().sum());count+=len(q)
            if not (power>0 and count>0):raise RuntimeError('Degenerate calibration')
            values.append(float((power/count)**-.5))
        out[str(u)]=values
    return out

def warmup(net,c,p,sig):
    if net.M not in (128,256) or net.receiver!='neural':return True
    f=p/'warmup.pt';history=[];step=0;opt=torch.optim.Adam(net.rx.parameters(),lr=c['warmup_lr']);pts=net.points().detach();labels=bit_labels(net.M,net.dev)
    if f.is_file():
        ck=load(f);assert ck['signature']==sig;net.rx.load_state_dict(ck['rx']);opt.load_state_dict(ck['optimizer']);step=ck['step'];history=ck['history']
    while step<c['warmup_steps'] and not STOP:
        seed_all(c['seed']+35147+step);n=c['warmup_batch'];ix=torch.randint(net.M,(n,),device=net.dev);s=torch.empty(n,1,device=net.dev).uniform_(-6,27);no=10**(-s/10);z=as_complex(pts[ix])[:,None];y=net.awgn(z,no);v=torch.cat((torch.view_as_real(y).reshape(n,2),no.log10()),1);logits=net.rx(v);loss=F.binary_cross_entropy_with_logits(logits,labels[ix]);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.rx.parameters(),1.,error_if_nonfinite=True);opt.step();step+=1
        if step%100==0 or step==1:history.append({'step':step,'bce':float(loss.detach())});print(p.name,'warmup',history[-1],flush=True)
        if step%250==0 or step==c['warmup_steps'] or STOP:
            save(f,{'signature':sig,'rx':net.rx.state_dict(),'optimizer':opt.state_dict(),'step':step,'history':history});atomic_csv(p/'warmup.csv',history);atomic_json(p/'status.json',{'state':'warmup','warmup_step':step,'step':0,'target':c['steps']})
    return step==c['warmup_steps']

def preview(path,imgs,ids,title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    from rf_models import TARGETS
    cols=['Input']+list(TARGETS)+['Identity'];arr=((torch.stack(imgs,1)+1)*127.5).clamp(0,255).byte().numpy()
    fig,axs=plt.subplots(len(arr),len(cols),figsize=(2*len(cols),1.8*len(arr)),squeeze=False)
    for i in range(len(arr)):
        for j in range(len(cols)):
            axs[i,j].imshow(arr[i,j].transpose(1,2,0));axs[i,j].axis('off')
            if i==0:axs[i,j].set_title(cols[j],fontsize=8)
    fig.suptitle(title,fontsize=10);fig.tight_layout();t=path.with_name(path.stem+'.tmp.jpg');fig.savefig(t,dpi=110);plt.close(fig);t.replace(path)
    q=path.with_suffix('.npz');t=q.with_name(q.stem+'.tmp.npz');np.savez_compressed(t,images=arr,ids=np.asarray(ids),columns=np.asarray(cols));t.replace(q)

@torch.no_grad()
def eval_cell(net,data,clf,lp,ec,ids,repeats,split,u,s,cal,mode,step,pv=None):
    import rf_eval as E,rf_models as M
    from phy_channels import seed_phy
    stats=defaultdict(lambda:defaultdict(float));imgs={};targets=list(M.TARGETS)+['Identity'];nprev=min(len(ids),2);sc=scale_at(cal,u,s)
    def cb(x,y,tg,t,uu,ss):
        seed_phy(torch.initial_seed());target=None if t==len(M.TARGETS) else tg
        out,m=net(x,uu,ss,target,scale=sc,noise=mode!='ideal',receiver_override='app' if mode=='cross_app' else None,ideal=mode=='ideal')
        z=stats[t];z['power_sum']+=float(m['power'])*m['n_symbols'];z['n_symbols']+=m['n_symbols'];z['bce_sum']+=float(m['bce'])*m['n_bits'];z['n_bits']+=m['n_bits'];z['errors']+=float(m['bit_errors'])
        if pv is not None and t not in imgs:
            if 'input' not in imgs:imgs['input']=x[:nprev].detach().cpu()
            imgs[t]=out[:nprev].detach().float().clamp(-1,1).cpu()
        return out
    rows=E.evaluate(cb,data,clf,lp,ec,split,(u,),(s,),ids,repeats,mode,step,None,edit=True);df=pd.DataFrame(rows)
    assert len(df)==len(targets),('Unexpected evaluator targets',df.target.tolist())
    df['actual_cbr']=rate(u);df['cbr']=rate(u);df['transmitted_symbols_per_image']=u*128 if mode!='ideal' else np.nan;df['mode']=mode;df['M']=net.M;df['receiver']='app' if mode=='cross_app' else net.receiver;df['scale']=sc;df['channel_coding']='none';df['rate_note']='virtual budget; no channel' if mode=='ideal' else 'complex channel uses / 49152'
    for i,row in df.iterrows():
        t=targets.index(row.target);z=stats[t];assert int(z['n_symbols'])==int(row.n_draws)*u*128,(row.n_draws,z)
        df.loc[i,'tx_energy']=z['power_sum']/z['n_symbols'];df.loc[i,'n_bits']=z['n_bits']
        if z['n_bits']:
            df.loc[i,'bit_bce']=z['bce_sum']/z['n_bits'];df.loc[i,'payload_ber']=z['errors']/z['n_bits'];df.loc[i,'n_bit_errors']=z['errors']
    if pv is not None and len(imgs)==len(targets)+1:preview(pv,[imgs['input']]+[imgs[k] for k in range(len(targets))],ids[:nprev],f'{mode} | CBR {rate(u):.5f} | Es/N0 {s} dB | {step} updates')
    return df

def eval_grid(net,data,clf,lp,ec,ids,repeats,split,cal,mode,step,p,cells):
    p=Path(p);p.mkdir(parents=True,exist_ok=True);net.eval();dfs=[]
    for u,s in cells:
        if STOP:raise InterruptedError('Evaluation paused, retained completed cells')
        k=key(u,s);f=p/f'{k}.csv'
        if f.is_file():q=pd.read_csv(f)
        else:
            pv=p/'previews'/f'{k}.jpg' if u in VAL_UNITS and s in (-6.,0.,3.,18.) else None
            q=eval_cell(net,data,clf,lp,ec,ids,repeats,split,u,s,cal,mode,step,pv);atomic_csv(f,q)
        dfs.append(q);print(split,mode,k,flush=True)
    return pd.concat(dfs,ignore_index=True)

def summarize(df):
    x=df[df.target=='Identity'];e=df[df.target!='Identity'];hi=x[x.snr_db>=10];lo=x[x.snr_db<=3]
    row={'psnr_db':float(x.psnr_db.mean()),'ssim':float(x.ssim.mean()),'lpips':float(x.lpips.mean()),'low_psnr':float(lo.psnr_db.mean()),'high_psnr':float(hi.psnr_db.mean()),'accuracy':float(e.accuracy_pct.mean()),'changed_only':float(e.changed_only_pct.mean()),'power':float(x.tx_energy.mean())}
    assert all(math.isfinite(v) for v in row.values()),row
    row['score']=row['psnr_db']+10*row['ssim']-10*row['lpips'];return row

def fit(root,c,job,dev,until=None):
    net,teacher,data,clf,lp,ec,old,sig=setup(c,job,dev)
    import rf_models as M
    p=root/job;p.mkdir(parents=True,exist_ok=True)
    if (p/'FIT_COMPLETE.json').is_file():print('Already fit',job);return
    latest=p/'latest.pt';selected=p/'selected.pt';initial=p/'initial.pt'
    if not latest.is_file() and not initial.is_file() and not warmup(net,c,p,sig):return
    opt=torch.optim.Adam(net.trainable_groups(c));step=0;history=[];losses=[];elapsed=0.;cal=None
    ids=np.asarray(data.balanced('val',c['val_per_group'],old['eval_seed']));assert len(ids)>0
    vm={'signature':sig,'ids':ids.tolist(),'conditions':grid(val=True),'identity_conditioning':'no-edit, no GT attrs','selection':'validation only; step 0 eligible'}
    if (p/'validation_manifest.json').is_file():assert read(p/'validation_manifest.json')=={**vm,'conditions':[list(x) for x in vm['conditions']]}
    else:atomic_json(p/'validation_manifest.json',vm)
    if latest.is_file():
        ck=load(latest);assert ck['signature']==sig;net.restore(ck['model']);opt.load_state_dict(ck['optimizer']);step=ck['step'];history=ck['history'];losses=ck['losses'];elapsed=ck['elapsed'];cal=ck['calibration'];del ck
    elif initial.is_file():
        ck=load(initial);assert ck['signature']==sig;net.restore(ck['model']);cal=ck['calibration'];del ck
    else:
        cal=calibration(net,data,c);save(initial,{'signature':sig,'step':0,'model':net.export(),'calibration':cal})
    def persist(state):
        save(latest,{'signature':sig,'step':step,'model':net.export(),'optimizer':opt.state_dict(),'calibration':cal,'history':history,'losses':losses,'elapsed':elapsed})
        if history:atomic_csv(p/'history.csv',history)
        if losses:atomic_csv(p/'train_loss.csv',losses)
        atomic_json(p/'status.json',{'state':state,'step':step,'target':c['steps'],'selected_step':read(p/'selection.json')['step'] if (p/'selection.json').is_file() else None,'updates_per_second':step/max(elapsed,1e-9),'elapsed_training_seconds':elapsed})
    def validate():
        nonlocal cal
        cal=calibration(net,data,c);persist('validating')
        atomic_json(p/f'calibration_{step:06d}.json',{'train_only':True,'snr_anchors':list(CAL_SNRS),'scale':cal})
        if net.M:
            pp=net.points().detach().cpu().numpy();atomic_csv(p/f'constellation_{step:06d}.csv',pd.DataFrame({'index':np.arange(net.M),'I':pp[:,0],'Q':pp[:,1]}))
        q=eval_grid(net,data,clf,lp,ec,ids,1,'val',cal,'joint',step,p/'validation'/f'step{step:06d}',grid(val=True));atomic_csv(p/f'val_{step:06d}.csv',q);r={'step':step,**summarize(q)}
        zero=history[0] if history else r;r['safe']=bool(r['high_psnr']>=zero['high_psnr']-c['high_psnr_tol'] and r['changed_only']>=zero['changed_only']-c['edit_tol'])
        # Keep validation-based selection separate from fixed-budget last checkpoint.
        best=load(selected) if selected.is_file() else None
        if best is None or (r['safe'] and r['score']>best['score']):
            save(selected,{'signature':sig,'step':step,'model':net.export(),'calibration':cal,'score':r['score']});atomic_json(p/'selection.json',r)
        elif best['step']==step:atomic_json(p/'selection.json',r)
        del best
        history[:]=[h for h in history if h['step']!=step]+[r];persist('training')
        if step in (80000,120000) or step==c['steps']:
            save(p/f'milestone_{step:06d}.pt',{'signature':sig,'step':step,'model':net.export(),'calibration':cal,'score':r['score']})
        print('VALIDATION',job,r,flush=True)
    milestones={0,250,500,1000,2000,5000,10000,20000,30000,40000,c['steps']};milestones.update(range(50000,c['steps']+1,10000))
    if step in milestones and not any(h['step']==step for h in history):validate()
    limit=min(c['steps'],until if until is not None else c['steps']);pool=data.pool();assert len(pool)>=c['batch']
    while step<limit and not STOP:
        tick=time.monotonic();seed_all(c['seed']+step*1009);rng=np.random.default_rng(c['seed']+step*100003);ix=rng.choice(pool,c['batch'],replace=False);x,y=data.get('train',ix,True);u,s=sample_conditions(c,step);uu=torch.full((len(x),),u,device=dev,dtype=torch.long);ss=torch.full((len(x),),s,device=dev);tau=c['tau_start']*(c['tau_end']/c['tau_start'])**min(1.,step/max(1,c.get('parent_steps',c['steps'])-1));scale=scale_at(cal,u,s)
        net.train();net.link.base.train();opt.zero_grad(set_to_none=True)
        pred,meta=net(x,uu,ss,None,scale=scale,tau=tau,st=True);rec,_=M.loss_rec(pred,x,uu,ss,lp,min(4,len(x)),old['lpips_weight']);power=(meta['power']-1).square();loss=rec+c['power_weight']*power+c['bit_weight']*meta['bce'];loss.backward();editloss=0.
        # Accumulate an edit-distillation gradient on the same optimizer update, not a second update.
        if (step+1)%c['edit_every']==0:
            goal=y[torch.randperm(len(y),device=dev)]
            with torch.no_grad():target=teacher(x,uu,ss,goal,noise=False)
            edit,em=net(x,uu,ss,goal,scale=scale,tau=tau,st=True);n=min(4,len(x));ed=F.l1_loss(edit,target)+lp(edit[:n],target[:n]).mean();extra=c['edit_weight']*ed+c['power_weight']*(em['power']-1).square()+c['bit_weight']*em['bce'];extra.backward();editloss=float(ed.detach())
            if not torch.isfinite(extra):raise FloatingPointError('Nonfinite edit loss')
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite reconstruction loss')
        grad={g['name']:math.sqrt(sum(float(v.grad.detach().float().square().sum()) for v in g['params'] if v.grad is not None)) for g in opt.param_groups} if step==0 or (step+1)%100==0 else {}
        norm=torch.nn.utils.clip_grad_norm_([v for g in opt.param_groups for v in g['params']],1.,error_if_nonfinite=True);opt.step();step+=1;elapsed+=time.monotonic()-tick
        if step==1 or step%100==0:
            row={'step':step,'loss':float(loss.detach()),'rec':float(rec.detach()),'edit_distill':editloss,'tx_energy':float(meta['power'].detach()),'bit_bce':float(meta['bce'].detach()),'snr_db':s,'units':u,'actual_cbr':rate(u),'tau':tau,'gradient_norm':float(norm),**{k+'_grad':v for k,v in grad.items()}};losses.append(row);print(job,row,flush=True)
        if step in milestones:validate()
        elif step%250==0 or STOP:persist('training')
    persist('finished' if step==c['steps'] else 'paused')
    if step==c['steps'] and not STOP:
        ck=load(selected);assert ck['signature']==sig;atomic_json(p/'FIT_COMPLETE.json',{'trained_steps':step,'selected_step':ck['step'],'score':ck['score'],'source_g':280000,'continuation_from':c.get('parent_steps',0)});print('FIT COMPLETE',job,flush=True)

def same_state(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(same_state(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return isinstance(b,type(a)) and len(a)==len(b) and all(same_state(x,y) for x,y in zip(a,b))
    return a==b

def evaluate(root,c,job,dev,test_n,repeats,dense,checkpoint_name):
    net,teacher,data,clf,lp,ec,old,sig=setup(c,job,dev);p=root/job;done=read(p/'FIT_COMPLETE.json');ck=load(p/(checkpoint_name+'.pt'));assert ck['signature']==sig
    if checkpoint_name=='selected':assert ck['step']==done['selected_step']
    n=len(data.x['test']);n=n if test_n==0 else min(n,test_n);ids=np.sort(np.random.default_rng(old['eval_seed']+555).permutation(len(data.x['test']))[:n]);name=test_key(n,repeats,dense,checkpoint_name);out=p/name;out.mkdir(exist_ok=True)
    modes=['joint']+(['cross_app'] if job=='q64_neural' else [])+(['analog_frozen'] if job=='analog_joint' else [])
    cells=grid(dense=dense);manifest={'signature':sig,'ids':ids.tolist(),'repeats':repeats,'conditions':[list(x) for x in cells],'checkpoint':checkpoint_name,'checkpoint_sha':sha(p/(checkpoint_name+'.pt')),'step':ck['step'],'modes':modes}
    if (out/'manifest.json').is_file():assert read(out/'manifest.json')==manifest,'Test manifest mismatch'
    else:atomic_json(out/'manifest.json',manifest)
    if (out/'EVAL_COMPLETE.json').is_file():print('Already evaluated',job,name);return
    # The all-stage evaluates latest first. If selected is identical, reuse only after
    # checking the full state, calibration, original manifest and completion marker.
    if checkpoint_name=='selected':
        other=p/test_key(n,repeats,dense,'latest');latest_ck=load(p/'latest.pt')
        if (other/'EVAL_COMPLETE.json').is_file() and latest_ck['step']==ck['step'] and same_state(latest_ck['model'],ck['model']) and same_state(latest_ck['calibration'],ck['calibration']):
            expected={**manifest,'checkpoint':'latest','checkpoint_sha':sha(p/'latest.pt')}
            if read(other/'manifest.json')==expected and (other/'metrics.csv').is_file():
                for mode in modes:shutil.copytree(other/mode,out/mode,dirs_exist_ok=True)
                shutil.copy2(other/'metrics.csv',out/'metrics.csv');atomic_json(out/'EVAL_COMPLETE.json',read(other/'EVAL_COMPLETE.json'));print('Reuse identical latest checkpoint',job,flush=True);return
        del latest_ck
    frames=[];net.restore(ck['model'])
    for mode in modes:
        if mode=='analog_frozen':
            net.link.base.load_state_dict(teacher.state_dict(),strict=True);cal={str(u):[1.]*len(CAL_SNRS) for u in UNITS};st=0
        else:cal=ck['calibration'];st=ck['step']
        # Frozen analog is independent of the trained checkpoint. Reuse only if
        # the completed latest manifest has matching source, IDs and conditions.
        other=p/test_key(n,repeats,dense,'latest')
        if mode=='analog_frozen' and checkpoint_name=='selected' and (other/'EVAL_COMPLETE.json').is_file():
            om=read(other/'manifest.json')
            if all(om[k]==manifest[k] for k in ('signature','ids','repeats','conditions','modes')):
                shutil.copytree(other/mode,out/mode,dirs_exist_ok=True)
        q=eval_grid(net,data,clf,lp,ec,ids,repeats,'test',cal,mode,st,out/mode,cells);q['job']=job;q['series']=job if mode=='joint' else mode;frames.append(q)
    atomic_csv(out/'metrics.csv',pd.concat(frames,ignore_index=True));atomic_json(out/'EVAL_COMPLETE.json',{'n_images':n,'repeats':repeats,'conditions':len(cells),'modes':modes,'step':ck['step']})

def test_key(n,r,dense,ck):return f'test_n{n:04d}_r{r}_{ck}'+('_dense' if dense else '')

def preflight(root,c,dev):
    # Fail closed: actual source parity and every gradient path must pass on the server.
    checks=[]
    for job in JOBS:
        net,teacher,data,clf,lp,ec,old,sig=setup(c,job,dev);ck=load(root/job/'latest.pt') if c.get('parent_steps') else None
        if ck is not None:
            assert ck['signature']==sig and ck['step']>=c['parent_steps'];net.restore(ck['model']);opt=torch.optim.Adam(net.trainable_groups(c));opt.load_state_dict(ck['optimizer']);del opt,ck
        x,y=data.get('val',np.arange(2),False);u=torch.full((len(x),),4,device=dev,dtype=torch.long);s=torch.full((len(x),),0.,device=dev);net.eval()
        if job=='analog_joint':
            state=copy.deepcopy(net.export());net.link.base.load_state_dict(teacher.state_dict(),strict=True)
            with torch.no_grad():pred,meta=net(x,u,s,None,noise=False);ref=teacher(x,u,s,None,noise=False);diff=float((pred-ref).abs().max());assert diff<2e-4,f'Native noiseless parity failed: {diff}';assert abs(float(meta['power'])-1)<1e-3,'Native unit-power conversion failed'
            net.restore(state);del state
        else:diff=None
        net.train();net.zero_grad(set_to_none=True);out,meta=net(x,u,s,None,st=True,tau=.45);loss=(out-x).square().mean();loss.backward();groups=net.trainable_groups(c);norms={g['name']:math.sqrt(sum(float(v.grad.detach().float().square().sum()) for v in g['params'] if v.grad is not None)) for g in groups}
        assert all(math.isfinite(v) and v>0 for v in norms.values()),(job,norms);assert meta['n_symbols']==len(x)*4*128 and torch.isfinite(out).all()
        assert all(v.grad is None for v in teacher.parameters())
        # A noiseless finite-alphabet transport sends exact members of the alphabet.
        if net.M:
            with torch.no_grad():
                a,*_=net.encode(x,u,s,None);q,idx=net.tx(a);assert torch.allclose(q,net.points()[idx],atol=1e-6);assert abs(float(net.points().square().sum(1).mean())-1.)<1e-5
        if job in ('analog_joint','q64_neural'):
            from rf_models import loss_rec
            with torch.no_grad():
                rr,_=loss_rec(out.detach(),x,u,s,lp,min(2,len(x)),old['lpips_weight']);assert torch.isfinite(rr)
            # One actual evaluator cell checks target callback protocol before six jobs start.
            net.eval();one=eval_cell(net,data,clf,lp,ec,np.arange(2),1,'val',4,0.,{str(k):[1.]*len(CAL_SNRS) for k in UNITS},'joint',0);assert len(one)>0
        checks.append({'job':job,'native_diff':diff,'image_loss_only_gradients':norms,'n_symbols':int(meta['n_symbols'])});print('PREFLIGHT PASS',checks[-1],flush=True)
        del net,teacher,data,clf,lp,out,meta,groups;torch.cuda.empty_cache()
    atomic_json(root/'PREFLIGHT.json',{'passed':True,'checks':checks,'torch':torch.__version__,'gpu':torch.cuda.get_device_name(dev),'sionna':'2.2.0'})

def main():
    a=argparse.ArgumentParser();a.add_argument('--out',required=True);a.add_argument('--job',choices=JOBS);a.add_argument('--action',choices=['fit','evaluate','preflight'],required=True);a.add_argument('--until-step',type=int);a.add_argument('--test-n',type=int,default=256);a.add_argument('--test-repeats',type=int,default=1);a.add_argument('--dense',action='store_true');a.add_argument('--checkpoint',choices=['selected','latest','initial'],default='selected');args=a.parse_args();root=Path(args.out);c=read(root/'config.json');signal.signal(signal.SIGINT,onstop);signal.signal(signal.SIGTERM,onstop);assert torch.cuda.is_available(),'GPU required';dev=torch.device('cuda:0')
    try:
        if args.action=='preflight':preflight(root,c,dev)
        elif args.action=='fit':fit(root,c,args.job,dev,args.until_step)
        else:evaluate(root,c,args.job,dev,args.test_n,args.test_repeats,args.dense,args.checkpoint)
    except InterruptedError:
        if not STOP:raise
if __name__=='__main__':main()
