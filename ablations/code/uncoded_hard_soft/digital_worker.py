"""Fit/evaluate receiver-only digital bridge on exact source splits. Uncoded soft demapper output in receiver training."""
from __future__ import annotations
import argparse,copy,math,signal,time
from pathlib import Path
from collections import defaultdict
import numpy as np,pandas as pd,torch
from torch.nn import functional as F
from integration_common import *
from digital_bridge import Bridge,setup_links,seed_every,attr,brief,select_score,soft_dequantize,to_bits,from_bits

STOP=False
def onstop(*_):
    global STOP;STOP=True
    print('Stop requested; saving at safe boundary.',flush=True)

def preview(path,ims,ids,title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    columns=['Input','Black hair','Blond hair','Gender','Age','Identity']
    a=torch.stack(ims,1);arr=((a+1)*127.5).clamp(0,255).byte().numpy()
    p=path.with_suffix('.npz');tmp=p.with_name(p.stem+'.tmp.npz');np.savez_compressed(tmp,images=arr,ids=np.asarray(ids),columns=np.asarray(columns));tmp.replace(p)
    fig,axs=plt.subplots(len(arr),len(columns),figsize=(9,1.65*len(arr)),squeeze=False)
    for i in range(len(arr)):
        for j in range(len(columns)):
            axs[i,j].imshow(arr[i,j].transpose(1,2,0));axs[i,j].axis('off')
            if i==0:axs[i,j].set_title(columns[j],fontsize=8)
    fig.suptitle(title,fontsize=9);fig.tight_layout();p=path.with_suffix('.jpg');tmp=p.with_name(p.stem+'.tmp.jpg');fig.savefig(tmp,dpi=115);plt.close(fig);tmp.replace(p)

def cond_key(c):return f'u{c["units"]:03d}_m{c["modulation_bits"]}_snr{float(c["snr_db"]):+06.2f}'

def eval_one(net,native,kind,scheme,mode,data,clf,lp,ec,split,ids,repeats,condition,step,preview_path=None):
    import rf_eval as E,rf_models as M
    from phy_channels import seed_phy
    u=condition['units'];sn=condition['snr_db'];stats=defaultdict(lambda:defaultdict(int));imgs={};prev_ids=np.asarray(ids)[:ec['preview_n']]
    def callback(x,y,tg,t,uu,ss):
        seed_phy(torch.initial_seed());target=attr(kind,y,tg,t)
        if mode=='analog_matched':
            out=native(x,torch.full_like(uu,condition['analog_matched_units']),ss,target)
        else:
            out,d=net(x,uu,ss,target,'quant_only' if mode=='quant_only' else scheme,adapter=mode=='adapted',return_stats=True)
            for k,v in d.items():stats[t][k]+=v
        if preview_path is not None and t not in imgs:
            if 'input' not in imgs:imgs['input']=x[:ec['preview_n']].detach().cpu()
            imgs[t]=out[:ec['preview_n']].detach().float().clamp(-1,1).cpu()
        return out
    rows=E.evaluate(callback,data,clf,lp,ec,split,(u,),(sn,),ids,repeats,mode,step,None,edit=True)
    df=pd.DataFrame(rows);targets=list(M.TARGETS)+['Identity'];df['variant']=mode;df['phy_scheme']=scheme if mode in ('zero','adapted') else 'reference';df['latent_cbr']=condition['latent_cbr'];df['actual_cbr']=condition['actual_cbr'];df['cbr']=condition['actual_cbr'];df['budget_cbr']=condition['budget_cbr'];df['analog_matched_units']=condition['analog_matched_units'];df['analog_units_seen_in_training']=condition['analog_matched_units'] in UNITS;df['latent_units_seen_in_training']=condition['latent_units_seen_in_training']
    for k in ('modulation_bits','code_rate','pad_bits','transmitted_symbols','payload_bits','transmitted_bits','unused_symbols'):df[k]=condition[k] if mode in ('zero','adapted') else np.nan
    if mode=='analog_matched':df['transmitted_symbols']=condition['transmitted_symbols']
    df['rate_axis_note']='associated digital symbol budget; no transmission' if mode=='quant_only' else 'actual complex data symbols / 49152'
    for i,row in df.iterrows():
        t=targets.index(row.target);d=stats[t];pb=d.get('payload_bits',0);ni=d.get('n_images',0);nv=d.get('n_values',0)
        if mode!='analog_matched':
            assert ni==row.n_draws and pb==ni*condition['payload_bits']
            df.loc[i,'clip_fraction']=d['clipped_values']/nv
        if mode in ('zero','adapted'):
            assert d['transmitted_symbols']==ni*condition['transmitted_symbols']
            for k,v in dict(payload_ber=d['bit_errors']/pb,symbol_error_rate=d['symbol_errors']/d['transmitted_symbols'],bit_bce=d['bce_sum']/pb,image_bit_error_fraction=d['image_errors']/ni,n_payload_bits=pb,n_transmitted_symbols=d['transmitted_symbols'],n_bit_errors=d['bit_errors'],n_symbol_errors=d['symbol_errors'],n_image_errors=d['image_errors']).items():df.loc[i,k]=v
        if d.get('n_conf_symbols',0):
            df.loc[i,'mean_bit_abs_llr']=d['soft_abs_llr_sum']/pb
            df.loc[i,'mean_symbol_confidence']=d['soft_conf_sum']/d['n_conf_symbols']
    if preview_path is not None and len(imgs)==6:preview(preview_path,[imgs['input']]+[imgs[i] for i in range(5)],prev_ids,f'{scheme} {mode} | step {step} | budget CBR {condition["actual_cbr"]:.5f} | Es/N0 {sn} dB')
    return df

def eval_grid(net,native,kind,scheme,mode,data,clf,lp,ec,split,ids,repeats,conds,step,out,save_parts=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);dfs=[]
    # Bound previews to first and last feasible point at five SNRs, never all conditions.
    pv=set()
    for s in (-6,0,1.5,3,18):
        q=[c for c in conds if c['snr_db']==s]
        if q:pv.update(cond_key(c) for c in q if c['units'] in ANCHOR_UNITS)
    for c in conds:
        if STOP:raise InterruptedError('Evaluation paused; existing per-condition files retained.')
        k=cond_key(c);p=out/f'{k}.csv'
        if save_parts and p.exists():df=pd.read_csv(p)
        else:
            df=eval_one(net,native,kind,scheme,mode,data,clf,lp,ec,split,ids,repeats,c,step,out/'previews'/k if k in pv else None)
            if save_parts:csv_write(p,df)
        dfs.append(df);print(split,mode,k,flush=True)
    return pd.concat(dfs,ignore_index=True)

def setup(c,job,dev):
    src,old,T,pc,hashes=sources(c);assert hashes==c['source_hashes'],'Source files changed since run creation'
    from phy_channels import setup_sionna
    ver=setup_sionna(dev);T.setup(dev,old);torch.backends.cudnn.benchmark=False
    links=setup_links(c,pc,dev,ver);scheme,model=JOBS[job];native,g=T.load_model(src,old,model,dev)
    seed_every(c['seed']+123);net=Bridge(copy.deepcopy(native),links,c['policy'],c['symbol_chunk'],soft=is_soft(job)).to(dev).eval()
    assert g==T.total_budget(old,T.JOBS[model][0]),'Incomplete source G budget'
    from rf_data import Cache
    data=Cache(src,dev,c['gpu_cache'] and job==FIT_JOB);clf=T.load_classifier(src,'evaluator',dev);lp=T.lpips_model(dev,old).eval().requires_grad_(False)
    ec={**old,'eval_batch':c['eval_batch'],'preview_n':2};kind=T.JOBS[model][0]
    sig={'config':c,'job':job,'sionna':ver,'source_g':g}
    return net,native,kind,scheme,model,data,clf,lp,ec,sig,old

def sample_condition(c,step):
    rng=np.random.default_rng(c['seed']+step*12737);q=rng.random()
    s=float(rng.uniform(-6,0) if q<.5 else rng.uniform(0,3) if q<.85 else rng.uniform(3,18));allc=conditions(c['policy'],(s,));low=rng.random()<.6
    a=[p for p in allc if p['units'] in UNITS and (p['units']<=4)==low] or [p for p in allc if p['units'] in UNITS]
    return a[int(rng.integers(len(a)))]

def fit(root,c,job,dev,until):
    assert job==FIT_JOB,'Only GPU7 receiver is fitted'
    net,native,kind,scheme,model,data,clf,lp,ec,sig,old=setup(c,job,dev);p=root/job;p.mkdir(parents=True,exist_ok=True)
    import rf_models as M
    if (p/'FIT_COMPLETE.json').exists():print('Already fit',job);return
    ids=data.balanced('val',c['val_per_group'],old['eval_seed']);conds=conditions(c['policy'],panel=True);ec['preview_n']=min(2,len(ids));json_write(p/'source.json',{'signature':sig,'model':model,'scheme':scheme,'validation_ids':ids.tolist(),'validation_conditions':conds,'identity_conditioning':'GT source attrs (original)' if kind=='original' else 'no-edit (no GT attrs)','note':'Source and PHY checkpoints are read-only. No PHY/encoder/discriminator training.'})
    latest=p/'latest.pt';selected=p/'selected.pt';zpath=p/'zero_val.csv';step=0;best_step=0;best=0.;stale=0;hist=[];losses=[];train_sec=0.;eval_sec=0.
    net.select_trainable(3);params=[x for x in net.parameters() if x.requires_grad];opt=torch.optim.Adam(params,lr=c['lr']);net.select_trainable(1)
    if latest.exists():
        ck=torch.load(latest,map_location='cpu',weights_only=True);assert ck['signature']==sig;net.restore(ck['model']);opt.load_state_dict(ck['optimizer']);step=ck['step'];best_step=ck['best_step'];best=ck['best'];stale=ck['stale'];hist=ck['history'];losses=ck['losses'];train_sec=ck['train_seconds'];eval_sec=ck['eval_seconds'];del ck
        sc=torch.load(selected,map_location='cpu',weights_only=True);assert sc['signature']==sig
        if sc['step']>best_step:
            # A crash between atomic selected/latest writes: recover selected metadata.
            best_step=sc['step'];best=sc['score'];stale=0
        elif sc['step']!=best_step:raise RuntimeError('Inconsistent selected checkpoint')
    if not zpath.exists():
        if step:raise RuntimeError('Missing zero-shot validation on resume')
        tick=time.monotonic();zero=eval_grid(net,native,kind,scheme,'zero',data,clf,lp,ec,'val',ids,c['val_repeats'],conds,0,p/'validation'/'step000000',True);eval_sec+=time.monotonic()-tick;csv_write(zpath,zero)
    else:zero=pd.read_csv(zpath)
    if not latest.exists():
        save(selected,{'signature':sig,'model':net.transferable(),'step':0,'score':0.});hist=[{'step':0,'score':0.,'safe':True,**brief(zero)}]
    def checkpoint(state):
        save(latest,{'signature':sig,'model':net.transferable(),'optimizer':opt.state_dict(),'step':step,'best_step':best_step,'best':best,'stale':stale,'history':hist,'losses':losses,'train_seconds':train_sec,'eval_seconds':eval_sec});csv_write(p/'history.csv',hist);csv_write(p/'train_loss.csv',losses);json_write(p/'status.json',{'step':step,'target':c['max_steps'],'selected_step':best_step,'state':state,'train_seconds':train_sec,'eval_seconds':eval_sec,'trainable':sum(x.numel() for x in net.parameters() if x.requires_grad)})
    checkpoint('training');pool=data.pool();checks={250,500,1000,1500,2000,3000,c['max_steps']};limit=min(c['max_steps'],until if until is not None else c['max_steps']);reason='max_budget'
    def validate_current():
        nonlocal best,best_step,stale,eval_sec
        checkpoint('validating');tick=time.monotonic();q=eval_grid(net,native,kind,scheme,'adapted',data,clf,lp,ec,'val',ids,c['val_repeats'],conds,step,p/'validation'/f'step{step:06d}',True);eval_sec+=time.monotonic()-tick;csv_write(p/f'val_{step:06d}.csv',q);safe,score,delta=select_score(zero,q)
        improved=safe and math.isfinite(score) and (score>best+c['min_gain'] or best_step==step)
        if improved:best=score;best_step=step;stale=0;save(selected,{'signature':sig,'model':net.transferable(),'step':step,'score':score})
        elif step>=2000:stale+=1
        hist.append({'step':step,'score':score,'safe':safe,**brief(q)});json_write(p/f'gate_{step:06d}.json',{'step':step,'safe':safe,'score':score,'delta':delta,'selected_step':best_step});checkpoint('training');print('VALIDATION',job,hist[-1],flush=True)
    # Complete interrupted milestone validation before any new update.
    if step in checks and step>0 and not any(h['step']==step for h in hist):validate_current()
    if step>=2000 and stale>=c['patience']:reason='validation_patience'
    while step<limit and not STOP and reason!='validation_patience':
        stage=1 if step<500 else 2 if step<1500 else 3;net.select_trainable(stage)
        for gr in opt.param_groups:gr['lr']=c['lr']*(1 if stage==1 else .5 if stage==2 else .25)
        tick=time.monotonic();seed_every(c['seed']+step*1009);rng=np.random.default_rng(c['seed']+step*100003);ix=rng.choice(pool,c['batch'],replace=False);x,y=data.get('train',ix,True);cond=sample_condition(c,step);u=torch.full((len(x),),cond['units'],device=dev,dtype=torch.long);s=torch.full((len(x),),float(cond['snr_db']),device=dev);goal=y[torch.randperm(len(y),device=dev)]
        opt.zero_grad(set_to_none=True);pred,stats=net(x,u,s,y if kind=='original' else None,scheme,True,True);rec,raw=M.loss_rec(pred,x,u,s,lp,min(4,len(x)),old['lpips_weight'])
        with torch.no_grad():target=native(x,u,s,goal,noise=False)
        edit=net(x,u,s,goal,scheme,True);n=min(4,len(x));distill=F.l1_loss(edit,target)+lp(edit[:n],target[:n]).mean();loss=rec+c['edit_distill']*distill
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite image adaptation loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(params,1.);opt.step();step+=1;train_sec+=time.monotonic()-tick
        if step==1 or step%25==0:
            row={'step':step,'stage':stage,'loss':float(loss.detach()),'rec':float(rec.detach()),'edit_distill':float(distill.detach()),'train_units':cond['units'],'actual_cbr':cond['actual_cbr'],'snr_db':cond['snr_db'],'m':cond['modulation_bits'],'payload_ber':stats['bit_errors']/stats['payload_bits'],'lr':opt.param_groups[0]['lr']};losses.append(row);print(job,row,flush=True)
        if step in checks:
            validate_current()
            if step>=2000 and stale>=c['patience']:reason='validation_patience';break
        elif step%100==0 or STOP:checkpoint('training')
    checkpoint('paused' if STOP or (step< c['max_steps'] and reason!='validation_patience') else 'finished')
    if STOP or (step<c['max_steps'] and reason!='validation_patience'):return
    ck=torch.load(selected,map_location='cpu',weights_only=True);assert ck['signature']==sig
    json_write(p/'FIT_COMPLETE.json',{'trained_steps':step,'selected_step':ck['step'],'score':ck['score'],'reason':reason,'source_g':sig['source_g'],'selection':'validation only; step 0 eligible','note':'No full encoder/PHY retraining. Gate is digital zero-shot non-degradation, not matching analog AWGN.'})

def evaluate(root,c,job,dev,n_req,repeats):
    net,native,kind,scheme,model,data,clf,lp,ec,sig,old=setup(c,job,dev);p=root/job;p.mkdir(parents=True,exist_ok=True)
    ck=None;selected_step=0
    if job==FIT_JOB:
        done=read_json(p/'FIT_COMPLETE.json');ck=torch.load(p/'selected.pt',map_location='cpu',weights_only=True);assert ck['signature']==sig and ck['step']==done['selected_step'];selected_step=ck['step']
    n=len(data.x['test']);n_req=n if n_req==0 else min(n,n_req);ids=np.sort(np.random.default_rng(old['eval_seed']+555).permutation(n)[:n_req]);out=p/f'test_n{len(ids):04d}_r{repeats}';out.mkdir(exist_ok=True);conds=conditions(c['policy']);modes=['adapted'] if job==FIT_JOB else ['zero'];modes+=['quant_only','analog_matched'] if job=='qam_hard' else []
    manifest={'signature':sig,'ids':ids.tolist(),'repeats':repeats,'selected_sha256':file_hash(p/'selected.pt') if ck is not None else None,'selected_step':selected_step,'modes':modes,'conditions':conds,'note':'Fixed QPSK, equal actual complex symbol count; common test IDs and seeded noise across methods. No channel coding. BER/SER are hard-sign diagnostics, not hard reconstruction.'}
    if (out/'manifest.json').exists() and read_json(out/'manifest.json')!=manifest:raise RuntimeError('Evaluation manifest mismatch; do not mix tests')
    json_write(out/'manifest.json',manifest)
    if (out/'EVAL_COMPLETE.json').exists():print('Already evaluated',job,out);return
    frames=[]
    if ck is not None:net.restore(ck['model'])
    for mode in modes:
        od=out/mode;q=eval_grid(net,native,kind,scheme,mode,data,clf,lp,ec,'test',ids,repeats,conds,selected_step if mode=='adapted' else 0,od,True);q['source_model']=NAMES[model];q['job']=job;q['series']=job if mode in ('zero','adapted') else mode;q['demapper_output']=('soft' if is_soft(job) else 'hard') if mode in ('zero','adapted') else 'not_applicable';q['channel_coding']='none' if mode in ('zero','adapted') else 'not_applicable';frames.append(q)
    csv_write(out/'metrics.csv',pd.concat(frames,ignore_index=True));json_write(out/'EVAL_COMPLETE.json',{'n_test':len(ids),'repeats':repeats,'modes':modes,'selected_step':selected_step,'conditions':len(conds)})

def preflight(root,c,dev):
    src,old,T,pc,hashes=sources(c);assert hashes==c['source_hashes'];from phy_channels import setup_sionna,pack,unpack
    ver=setup_sionna(dev);T.setup(dev,old);links=setup_links(c,pc,dev,ver)
    checks=[];link=links[2];seed_every(81);b=torch.randint(0,2,(32,1024),device=dev).float()
    with torch.no_grad():
        for scheme in ('learned','qam'):
            for sn in (0.,27.):
                seed_every(91);s=torch.full((len(b),),sn,device=dev);ll=link.llr(b,s,scheme=='learned');assert ll.shape==b.shape and torch.isfinite(ll).all()
                ber=float(((ll>0)!=b.bool()).float().mean());assert sn!=27 or ber<.01,'High SNR uncoded PHY failed'
                clean=link.llr(b,torch.full_like(s,27.),scheme=='learned',noise=False);assert torch.equal(clean>0,b.bool()),'No-noise mapping/LLR sign mismatch'
                checks.append(dict(scheme=scheme,snr_db=sn,ber=ber,bce=float(F.binary_cross_entropy_with_logits(ll,b))))
        link.points();allbits=torch.tensor([[0.,0.,0.,1.,1.,0.,1.,1.]],device=dev)
        powers={name:float(mapper(allbits).abs().square().mean()) for name,mapper in [('learned',link.mapper),('qam',link.qmap)]}
        assert all(abs(power-1.)<1e-4 for power in powers.values()),'Mapped constellation mean power mismatch'
    vals=torch.arange(-7,8,device=dev).float().repeat(2).reshape(1,-1)*.5;bits=to_bits(vals);softval,_=soft_dequantize(50*(2*bits-1));assert torch.allclose(softval,vals,atol=1e-5)
    native,g=T.load_model(src,old,'01_rec_seed1',dev);model=Bridge(copy.deepcopy(native),links,c['policy'],c['symbol_chunk'],soft=True).to(dev).eval();x=torch.rand(2,3,128,128,device=dev)*2-1;u=torch.tensor([1,4],device=dev);s=torch.tensor([0.,18.],device=dev)
    with torch.no_grad():z,cond=model.net.encode(x,u,s,None);sym,mask=pack(z,u);im=model.net.decode(unpack(sym,mask,z.dtype),cond);ref=native(x,u,s,None,noise=False);diff=float((im-ref).abs().max());assert diff<2e-4
    model.select_trainable(1);v,stats=model(x,u,s,None,'learned',True,True);v.square().mean().backward();assert all(p.grad is None for p in model.net.base.encoder.parameters()) and all(p.grad is None for link in links.values() for p in link.parameters());assert any(p.grad is not None for p in model.net.phy.adapter.parameters());assert torch.isfinite(v).all()
    expected=sum(rate_cost(int(a),2)['transmitted_symbols'] for a in u.tolist());assert stats['transmitted_symbols']==expected
    json_write(root/'PREFLIGHT.json',{'sionna':ver,'torch':torch.__version__,'gpu':torch.cuda.get_device_name(dev),'uncoded_phy_checks':checks,'uniform_constellation_power':powers,'source_no_noise_diff':diff,'physical_symbol_count':expected,'passed':True});print('Real Sionna uncoded PHY preflight PASS',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--job',choices=JOBS);p.add_argument('--action',choices=['fit','evaluate','preflight'],required=True);p.add_argument('--test-n',type=int,default=256);p.add_argument('--test-repeats',type=int,default=1);p.add_argument('--until-step',type=int);a=p.parse_args();root=Path(a.out);c=read_json(root/'config.json');signal.signal(signal.SIGINT,onstop);signal.signal(signal.SIGTERM,onstop);assert torch.cuda.is_available(),'CUDA required';dev=torch.device('cuda:0')
    if a.action=='preflight':preflight(root,c,dev)
    elif a.action=='fit':fit(root,c,a.job,dev,a.until_step)
    else:evaluate(root,c,a.job,dev,a.test_n,a.test_repeats)
if __name__=='__main__':main()
