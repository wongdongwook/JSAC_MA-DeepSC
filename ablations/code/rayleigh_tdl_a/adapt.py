"""Sionna AWGN equivalence, zero-shot fading, minimal RX adaptation, independent test.
No source checkpoint or dataset file is written by this module.
"""
from __future__ import annotations
import argparse,copy,math,signal,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch.nn import functional as F
from common import *
from phy_channels import Adapted,setup_sionna,seed_phy,pack,unpack

STOP=False
def onstop(*_):
    global STOP;STOP=True

def step_seed(seed,step):
    v=int(seed+step*12737)%(2**32);torch.manual_seed(v);seed_phy(v+17)

def attr(kind,tg,t):return tg if kind=='original' or t!=4 else None

@torch.no_grad()
def sanity(net,native,data,cfg,out):
    x,y=data.get('val',np.arange(4));b=len(x);dev=x.device;u=torch.tensor([1,8,36,172],device=dev)[:b];s=torch.tensor([-6.,0.,10.,18.],device=dev)[:b]
    a=native(x,u,s,y,noise=False);v=net(x,u,s,y,noise=False,force_mode='awgn');delta=float((a-v).abs().max());assert delta<2e-4,f'No-noise checkpoint wiring mismatch {delta}'
    z=torch.randn(64,48,32,32,device=dev);uu=torch.full((64,),172,device=dev);ss=torch.full((64,),3.,device=dev);p,mask=pack(z,uu); y2=net.phy.awgn(p,2*10**(-ss[:,None,None]/10));real_noise=torch.view_as_real((y2-p)*mask);ratio=float(real_noise.square().sum()/(mask.sum()*256*10**(-.3)))
    es=float((p.abs().square()*mask).sum()/(mask.sum()*128));assert abs(es-2)<1e-4 and .97<ratio<1.03,(es,ratio)
    d={'no_noise_max_abs_diff':delta,'complex_symbol_power':es,'real_noise_variance_ratio':ratio,'native_snr_db':3,'physical_symbols_at_max':172*128,'note':'Sionna AWGN noise variance checked statistically, not bitwise matched noise.'};json_write(out/'phy_sanity.json',d);print('Sanity:',d,flush=True)


def frame(rows):return pd.DataFrame(rows)
def brief(df):
    q=df[df.target=='Identity'];a=df[df.target!='Identity']
    return {**{k:float(q[k].mean()) for k in ('psnr_db','ssim','lpips')},'edit_accuracy':float(a.accuracy_pct.mean()),'changed_only':float(a.changed_only_pct.mean())}

def match(ref,cur,c):
    # Quality guard applies to each of 4 strata, plus lowest-rate/lowest-SNR anchor.
    key=['units','snr_db','target']; a=ref.merge(cur,on=key,suffixes=('_ref','_cur'),validate='one_to_one')
    if len(a)!=len(ref) or len(a)!=len(cur):raise ValueError('Unmatched validation grids')
    q=a[a.target=='Identity']; e=a[a.target!='Identity'];checks=[]
    for tag,sel in [('low_low',(q.units<=24)&(q.snr_db<=3)),('low_high',(q.units<=24)&(q.snr_db>3)),('high_low',(q.units>24)&(q.snr_db<=3)),('high_high',(q.units>24)&(q.snr_db>3)),('extreme',(q.units==1)&(q.snr_db==-6))]:
        z=q[sel]; assert len(z)>0
        d={k:float((z[k+'_cur']-z[k+'_ref']).mean()) for k in ('psnr_db','ssim','lpips')}
        ok=d['psnr_db']>=-c['psnr_tol'] and d['ssim']>=-c['ssim_tol'] and d['lpips']<=c['lpips_tol'];checks.append(dict(group=tag,**d,ok=bool(ok)))
    da=float((e.accuracy_pct_cur-e.accuracy_pct_ref).mean()); good=all(d['ok'] for d in checks) and da>=-c['edit_tol'];return bool(good),dict(quality=checks,edit_accuracy_delta=da)

def score(df,zero):
    # Predeclared quality-first scalar: +1 dB or +.04 SSIM or -.04 LPIPS all count ~1;
    # edit loss beyond 5 pp is penalized, never used to dominate restoration gains.
    b=brief(df); a=brief(zero)
    return (b['psnr_db']-a['psnr_db'])+(b['ssim']-a['ssim'])*25-(b['lpips']-a['lpips'])*25-max(0.,a['edit_accuracy']-b['edit_accuracy']-5)*.2


def eval_val(net,native,kind,mode,data,clf,lp,ec,ids,step,label,out,full=True):
    import rf_models as M,rf_eval as E
    us=M.UNITS if full else (1,8,36,172);snrs=M.SNRS if full else (-6,3,18)
    def cb(x,y,tg,t,u,s):
        target=attr(kind,tg,t); seed_phy(torch.initial_seed())
        if mode=='native':return native(x,u,s,target)
        return net(x,u,s,target,adapter=(mode!='zero'),force_mode='awgn' if mode=='awgn' else None)
    rows=E.evaluate(cb,data,clf,lp,ec,'val',us,snrs,ids,ec['adapt_val_repeats'],label,step,out,edit=True)
    return frame(rows)


def evaluate_saved(net,native,kind,data,clf,lp,ec,config,job,out,best_step):
    import rf_models as M,rf_eval as E
    n=len(data.x['test']);n_req=config['test_n'];ids=np.arange(n) if n_req==0 or n_req>=n else np.random.default_rng(ec['eval_seed']+551).permutation(n)[:n_req];ids=np.sort(ids)
    allrows=[];modes=('native','awgn','zero','adapted')
    for mode in modes:
        od=out/'test'/mode;od.mkdir(parents=True,exist_ok=True)
        # zero-shot uses ORIGINAL decoder, not the adapted decoder.
        current=net.transferable(); saved={k:{kk:vv.detach().clone() for kk,vv in v.items()} for k,v in current.items()}
        if mode in ('zero','awgn'):net.base.decoder.load_state_dict(native.decoder.state_dict(),strict=True)
        def cb(x,y,tg,t,u,s):
            target=attr(kind,tg,t);seed_phy(torch.initial_seed())
            if mode=='native':return native(x,u,s,target)
            return net(x,u,s,target,adapter=mode=='adapted',force_mode='awgn' if mode=='awgn' else None)
        for u in M.UNITS:
            for s in M.SNRS:
                p=od/f'u{u:03d}_snr{s:+d}.csv'
                if p.exists():q=pd.read_csv(p)
                else:
                    q=frame(E.evaluate(cb,data,clf,lp,ec,'test',(u,),(s,),ids,config['test_repeats'],mode,best_step if mode=='adapted' else 0,od/'previews',edit=True));csv_write(p,q)
                q['variant']=mode;q['job']=job;q['source_model']=NAMES[JOBS[job][1]];q['channel']=JOBS[job][0] if mode in ('zero','adapted') else mode;allrows.append(q)
                if STOP:return
        net.restore(saved)
        csv_write(od/'metrics.csv',pd.concat([q for q in allrows if q.variant.iloc[0]==mode],ignore_index=True))
    csv_write(out/'test_metrics.csv',pd.concat(allrows,ignore_index=True));json_write(out/'EVAL_COMPLETE.json',{'test_n':len(ids),'test_repeats':config['test_repeats'],'modes':list(modes),'selected_step':best_step,'note':'fixed independent test subset, selected on validation only; no full system overhead'});print('Final test complete',job,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--job',required=True,choices=JOBS);p.add_argument('--evaluate-only',action='store_true');args=p.parse_args();root=Path(args.out);cfg=read_json(root/'config.json');out=root/args.job;out.mkdir(exist_ok=True);src,old,T=source_import(cfg)
    import rf_models as M,rf_eval as E
    from rf_data import Cache
    signal.signal(signal.SIGTERM,onstop);signal.signal(signal.SIGINT,onstop)
    dev=torch.device('cuda:0');assert torch.cuda.is_available();ver=setup_sionna(dev);T.setup(dev,old)
    channel,job=JOBS[args.job];kind=T.JOBS[job][0];src_ck=src/job/'final.pt';sig={'config':cfg,'job':args.job,'source_sha256':file_hash(src_ck),'evaluator_sha256':file_hash(src/'classifiers'/'evaluator'/'best.pt'),'sionna':ver}
    # load_model validates the original configuration digest and exact state_dict.
    native,source_g=T.load_model(src,old,job,dev);base,_=T.load_model(src,old,job,dev);native.eval();net=Adapted(base,channel,dev).to(dev).eval()
    data=Cache(src,dev,cfg['gpu_cache']);clf=T.load_classifier(src,'evaluator',dev);lp=T.lpips_model(dev,old).eval().requires_grad_(False)
    ec={**old,'eval_batch':cfg['eval_batch'],'preview_n':2,'adapt_val_repeats':cfg['val_repeats']}; ids=data.balanced('val',cfg['val_per_group'],old['eval_seed']);json_write(out/'source.json',{'job':job,'source_g':source_g,'checkpoint':str(src_ck),'sha256':sig['source_sha256'],'validation_ids':ids.tolist(),'sionna':ver,'source_completion':read_json(src/job/'COMPLETE.json')})
    if args.evaluate_only:
        ck=torch.load(out/'selected.pt',map_location='cpu',weights_only=True);assert ck['signature']==sig;net.restore(ck['model']);evaluate_saved(net,native,kind,data,clf,lp,ec,cfg,args.job,out,ck['step']);return
    if (out/'ADAPT_COMPLETE.json').exists():print('Adaptation already complete',flush=True);return
    sanity(net,native,data,old,out)
    refpath=out/'native_awgn_val.csv';awpath=out/'sionna_awgn_val.csv';zpath=out/'zero_val.csv'
    # The original AWGN and Sionna AWGN use independent draws; verify on identical sample IDs.
    for mode,path in [('native',refpath),('awgn',awpath),('zero',zpath)]:
        if not path.exists():
            df=eval_val(net,native,kind,mode,data,clf,lp,ec,ids,0,mode,out/'previews'/mode);csv_write(path,df)
            print(mode,brief(df),flush=True)
    ref=pd.read_csv(refpath);aw=pd.read_csv(awpath);zero=pd.read_csv(zpath)
    good_aw,awdelta=match(ref,aw,{**cfg,'psnr_tol':.5,'ssim_tol':.025,'lpips_tol':.03,'edit_tol':5.});json_write(out/'awgn_equivalence.json',{'passed_sample_metric_tolerance':good_aw,'differences':awdelta,'note':'statistical validation, finite sample noise; native and Sionna use independent RNGs'})
    if not good_aw:raise RuntimeError('AWGN parity exceeds validation tolerance; inspect phy_sanity.json and awgn_equivalence.json before fine-tuning. No training started.')
    passed,detail=match(aw,zero,cfg);json_write(out/'zero_shot_gate.json',{'passed':passed,'checks':detail})
    # For deterministic restart, seed each update from step; same sampler for all three arms.
    net.select_trainable(3); params=[p for p in net.parameters() if p.requires_grad];opt=torch.optim.Adam(params,lr=cfg['lr']);net.select_trainable(1)
    latest=out/'latest.pt';selected=out/'selected.pt';step=0;best=0.;best_step=0;history=[];losses=[];last_full=0;stale=0;gate=passed;train_seconds=0.;eval_seconds=0.
    if latest.exists():
        ck=torch.load(latest,map_location='cpu',weights_only=True);assert ck['signature']==sig,'Resume signature mismatch';net.restore(ck['model']);opt.load_state_dict(ck['optimizer']);step=ck['step'];best=ck['best'];best_step=ck['best_step'];history=ck['history'];losses=ck['losses'];last_full=ck['last_full'];stale=ck['stale'];gate=ck['gate'];train_seconds=ck['train_seconds'];eval_seconds=ck['eval_seconds'];del ck
    else:
        save(selected,{'signature':sig,'model':net.transferable(),'step':0,'score':0.,'selection':'zero shot'});history=[{'step':0,'full':True,'score':0.,'gate':passed,**brief(zero)}]
    def checkpoint():
        save(latest,{'signature':sig,'model':net.transferable(),'optimizer':opt.state_dict(),'step':step,'best':best,'best_step':best_step,'history':history,'losses':losses,'last_full':last_full,'stale':stale,'gate':gate,'train_seconds':train_seconds,'eval_seconds':eval_seconds})
        csv_write(out/'history.csv',history);csv_write(out/'train_loss.csv',losses);json_write(out/'status.json',{'step':step,'max_steps':cfg['max_steps'],'best_step':best_step,'gate':gate,'train_seconds':train_seconds,'eval_seconds':eval_seconds,'source_g':source_g,'trainable':sum(p.numel() for p in net.parameters() if p.requires_grad)})
    pool=data.pool();val_steps=set([500,1000,2000,5000,10000,cfg['max_steps']]);full_steps=set([2000,5000,10000,cfg['max_steps']]);val_steps={s for s in val_steps if s<=cfg['max_steps']}
    if step==0:checkpoint()
    if cfg['force_adapt'] and step==0:gate=False
    while step<cfg['max_steps'] and not gate and not STOP and stale<cfg['patience']:
        tick=time.monotonic(); stage=1 if step<2000 else 2 if step<5000 else 3
        net.select_trainable(stage);lr=cfg['lr']*(1 if stage==1 else .5 if stage==2 else .25)
        for g in opt.param_groups:g['lr']=lr
        step_seed(cfg['seed'],step);rng=np.random.default_rng(cfg['seed']+step*12737);ix=rng.choice(pool,cfg['batch'],replace=False);x,y=data.get('train',ix,True);u,s=M.sample_conditions(len(x),dev)
        goal=y[torch.randperm(len(y),device=dev)];identity=y if kind=='original' else None
        opt.zero_grad(set_to_none=True)
        # Strong direct reconstruction even for the old original-loss model.
        pred=net(x,u,s,identity);rec,raw=M.loss_rec(pred,x,u,s,lp,min(8,len(x)),old['lpips_weight'])
        # Keep learned editing behavior using an immutable clean-channel teacher at same rate.
        # No claim that the teacher output is paired ground truth.
        with torch.no_grad():target=native(x,u,s,goal,noise=False)
        edit=net(x,u,s,goal);edl=F.l1_loss(edit,target);edp=lp(edit[:min(4,len(x))],target[:min(4,len(x))]).mean();loss=rec+cfg['edit_distill']*(edl+edp)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite adaptation loss; previous checkpoint retained')
        loss.backward();torch.nn.utils.clip_grad_norm_(params,1.);opt.step();step+=1;train_seconds+=time.monotonic()-tick
        if step%50==0 or step==1:losses.append({'step':step,'loss':float(loss.detach()),'rec':float(rec.detach()),'edit_distill':float((edl+edp).detach()),'stage':stage,'lr':lr});print(args.job,step,'loss',losses[-1],flush=True)
        if step in val_steps:
            full=step in full_steps;start=time.monotonic();df=eval_val(net,native,kind,'adapted',data,clf,lp,ec,ids,step,f'adapted_{step}',out/'previews'/f'step{step:06d}',full);eval_seconds+=time.monotonic()-start;csv_write(out/f'val_{step:06d}.csv',df)
            if full:
                gate,detail=match(aw,df,cfg);sc=score(df,zero);last_full=step
                # Zero-shot is always an eligible candidate; don't return a worse adaptation.
                safe,zero_detail=match(zero,df,{**cfg,'psnr_tol':.25,'ssim_tol':.015,'lpips_tol':.02})
                if sc>best+1e-6 and safe:
                    best=sc;best_step=step;stale=0;save(selected,{'signature':sig,'model':net.transferable(),'step':step,'score':sc,'selection':'validation quality-first'})
                else:stale+=1
                # If current meets target but was not selected, select it only when it is no worse than zero-shot.
                if gate and best_step!=step:
                    gate=False
                json_write(out/f'gate_{step:06d}.json',{'passed':gate,'checks':detail,'score':sc,'zero_shot_guard':zero_detail,'zero_shot_guard_passed':safe})
            else:sc=None
            history.append({'step':step,'full':full,'score':sc,'gate':gate,**brief(df)});print('VALIDATION',history[-1],flush=True)
            E.curves(df.to_dict('records'),out/'live_figures',f'{"full" if full else "quick"}_latest')
            checkpoint()
        elif step%250==0 or STOP:checkpoint()
    checkpoint()
    if STOP:return
    # Only select validation best; final test cannot change this decision.
    ck=torch.load(selected,map_location='cpu',weights_only=True);assert ck['signature']==sig;net.restore(ck['model']);json_write(out/'ADAPT_COMPLETE.json',{'selected_step':int(ck['step']),'trained_steps':step,'source_g':source_g,'gate_passed':gate,'early_stop':bool(step<cfg['max_steps']),'selection_score':float(ck['score'])});print('Selected',args.job,ck['step'],flush=True)

if __name__=='__main__':main()
