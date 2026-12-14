"""Long reconstruction-first training, gated late task loss, checkpoints and live evaluation."""
import argparse,contextlib,fcntl,json,math,os,signal,time,sys
from pathlib import Path
from collections import defaultdict
import numpy as np,pandas as pd,torch
from torch import nn
from torch.nn import functional as F
import full_repro as r
import madeepsc as util
import rf_models as M
from rf_data import Cache,prepare
import rf_eval as E

VERSION='reconstruction-first-v1.0'
MAIN_JOBS={'01_rec_seed1':('rec',1),'02_rec_seed2':('rec',2),'03_late_task_seed1':('late',1),'04_late_task_seed2':('late',2),'05_original_joint':('original',1),'06_jscc_mse':('codec_mse',1),'06_jscc_perceptual':('codec_rec',1),'07_mdan':('mdan',1)}
DOMAINS={f'domain_{i}_{n}':('domain',i) for i,n in enumerate(M.GROUPS)}
JOBS={**MAIN_JOBS,**DOMAINS}
STOP=False

def stop_handler(*_):
    global STOP;STOP=True;print('Stop requested; will save at end of current update.',flush=True)

def setup(device,cfg):
    torch.set_num_threads(max(1,cfg['cpu_threads']))
    if device.type=='cuda':
        torch.backends.cuda.matmul.allow_tf32=cfg['tf32'];torch.backends.cudnn.allow_tf32=cfg['tf32'];torch.backends.cudnn.benchmark=True

def atomic_csv(rows,path):r.atomic_csv(pd.DataFrame(rows),path)
def read_cfg(root):return json.loads((Path(root)/'config.json').read_text())
def cp_load(p):return torch.load(p,map_location='cpu',weights_only=True)
def opt(params,lr):return torch.optim.Adam(params,lr=lr,betas=(.5,.999))
def change_lr(o,lr):
    for p in o.param_groups:p['lr']=lr

def load_classifier(root,name,dev):
    p=Path(root)/'classifiers'/name/'best.pt'; ck=cp_load(p); assert ck['config_id']==r.digest(read_cfg(root))
    n=r.FaceClassifier().to(dev);n.load_state_dict(ck['model']);return n.eval().requires_grad_(False)

def lpips_model(dev,cfg):
    if cfg.get('smoke',False):
        class Proxy(nn.Module):
            def forward(self,x,y):return M.mse_per(x,y)[:,None,None,None]
        return Proxy().to(dev)
    return r.m.make_lpips(dev)

def lock(p):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);f=p.open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);return f

def classifier_train(root,cfg,name,dev):
    p=Path(root)/'classifiers'/name;p.mkdir(parents=True,exist_ok=True)
    with lock(p/'run.lock'):
        if (p/'COMPLETE.json').is_file():print(name,'already complete');return
        data=Cache(root,dev,cfg['gpu_cache']); seed=7123 if name=='teacher' else 9017;util.seed_all(seed)
        net=r.FaceClassifier().to(dev);o=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-4)
        sig=r.digest(cfg); epoch=0;hist=[];best=-1.;batch=cfg['classifier_batch'];latest=p/'latest.pt'
        if latest.exists():
            ck=cp_load(latest);assert ck['config_id']==sig;net.load_state_dict(ck['model']);o.load_state_dict(ck['opt']);epoch=ck['epoch'];hist=ck['history'];best=ck['best'];del ck
        for e in range(epoch,cfg['classifier_epochs']):
            net.train();ids=np.random.default_rng(seed+e).permutation(data.pool());avg=[]
            for i in range(0,len(ids),batch):
                ix=ids[i:i+batch];torch.manual_seed(seed+e*1000003+i);x,y=data.get('train',ix,True);loss=F.binary_cross_entropy_with_logits(net(x),y);r.update(o,loss);avg.append(float(loss.detach()))
                if i%(batch*500)==0:print(name,'epoch',e+1,'images',i,'loss',avg[-1],flush=True)
                if STOP:break
            if STOP:return # epoch resume, last completed checkpoint retained
            net.eval();ps=[];ys=[]
            with torch.inference_mode():
                for i in range(0,len(data.x['val']),batch):
                    x,y=data.get('val',np.arange(i,min(i+batch,len(data.x['val']))));ps.append((net(x)>0).cpu());ys.append(y.cpu().bool())
            pred=torch.cat(ps);y=torch.cat(ys);acc=(pred==y).float().mean(0);tpr=(pred&y).sum(0)/y.sum(0).clamp_min(1);tnr=((~pred)&(~y)).sum(0)/(~y).sum(0).clamp_min(1);score=float(((tpr+tnr)/2).mean());row={'epoch':e+1,'train_bce':float(np.mean(avg)),'balanced_accuracy':score,**{f'accuracy_{a}':float(v) for a,v in zip(r.ATTRS,acc)},**{f'tpr_{a}':float(v) for a,v in zip(r.ATTRS,tpr)},**{f'tnr_{a}':float(v) for a,v in zip(r.ATTRS,tnr)}};hist.append(row)
            if score>best:best=score;util.atomic_save({'config_id':sig,'model':net.state_dict(),'epoch':e+1,'score':score},p/'best.pt')
            util.atomic_save({'config_id':sig,'model':net.state_dict(),'opt':o.state_dict(),'epoch':e+1,'history':hist,'best':best},latest);atomic_csv(hist,p/'validation.csv');print(name,row,flush=True)
        util.atomic_json({'epochs':cfg['classifier_epochs'],'best_balanced_accuracy':best},p/'COMPLETE.json')

def total_budget(cfg,kind):
    if kind=='mdan':return cfg['gan_g']+cfg['fine_g']
    return cfg['pre_g']+cfg['gan_g']+cfg['fine_g']

def phase(cfg,kind,g):
    if kind in ('codec_mse','codec_rec','domain'):return 'codec'
    if kind in ('original','mdan'):return 'joint'
    if g<cfg['pre_g']:return 'reconstruction'
    if g<cfg['pre_g']+cfg['gan_g']:return 'domain_adaptation'
    return 'late_finetune'

def schedule(cfg,kind,g,gate,eligible):
    p=phase(cfg,kind,g); total=total_budget(cfg,kind)
    if p=='reconstruction':return p,cfg['lr'],0.,0.,1.,0.
    if p=='codec':return p,cfg['lr']*(1-.9*max(0.,(g-total*.6)/(total*.4))),0.,0.,1.,0.
    if p=='joint':return p,cfg['lr']*(1-.9*max(0.,(g-total*.6)/(total*.4))),1.,1.,1.,1. if kind=='original' else 0.
    if p=='domain_adaptation':
        f=min(1.,(g-cfg['pre_g']+1)/max(1,cfg['domain_ramp_g']));return p,cfg['lr']*.5,cfg['domain_weight']*f,cfg['adv_weight']*f,1.,0.
    f=(g-cfg['pre_g']-cfg['gan_g'])/max(1,cfg['fine_g']);lr=cfg['lr']*.2*(1-.8*f)
    cap=cfg['task_cap']*min(1.,(eligible+1)/max(1,cfg['task_ramp_g'])) if kind=='late' and gate else 0.
    return p,lr,cfg['domain_weight'],cfg['adv_weight'],1. if gate else cfg['repair_rec_multiplier'],cap

def train_job(root,cfg,job,dev,until_g=None):
    kind,tag=JOBS[job];seed=cfg['seed']+(tag if kind!='domain' else 101+tag);p=Path(root)/job;p.mkdir(parents=True,exist_ok=True)
    sig={'config':r.digest(cfg),'job':job,'version':VERSION};budget=total_budget(cfg,kind);target_g=min(budget,until_g if until_g is not None else budget)
    with lock(p/'run.lock'):
        if (p/'COMPLETE.json').is_file():print(job,'already complete');return
        data=Cache(root,dev,cfg['gpu_cache']); pool=data.pool('train',tag if kind=='domain' else None);assert len(pool)>cfg['batch'];lp=lpips_model(dev,cfg);clf=load_classifier(root,'evaluator',dev);teacher=load_classifier(root,'teacher',dev) if kind=='late' else None
        util.seed_all(seed);g=(M.mdan(cfg['width']) if kind=='mdan' else M.VariableCodec(cfg['width'])).to(dev);d=M.Critic(cfg['width']).to(dev) if kind in ('rec','late','original','mdan') else None
        go=opt(g.parameters(),cfg['lr']);do=opt(d.parameters(),cfg['lr']) if d is not None else None
        gstep=dstep=loop=eligible=0;ref={};gate=False;history=[];losses=[];gatehist=[];elapsed_train=elapsed_eval=0.;phase_stats={};last=p/'latest.pt';window=defaultdict(list)
        if last.exists():
            ck=cp_load(last);assert ck['signature']==sig,'Checkpoint mismatch';g.load_state_dict(ck['g']);go.load_state_dict(ck['go']);
            if d is not None:d.load_state_dict(ck['d']);do.load_state_dict(ck['do'])
            gstep,dstep,loop,eligible=map(int,(ck['gstep'],ck['dstep'],ck['loop'],ck['eligible']));ref=ck['reference'];gate=ck['gate'];history=ck['history'];losses=ck['losses'];gatehist=ck['gatehist'];elapsed_train=ck['train_seconds'];elapsed_eval=ck['eval_seconds'];phase_stats=ck.get('phase_stats',{});del ck
            print(job,'resume',gstep,dstep,flush=True)
        assert gstep<=target_g,'Requested stop before saved step'
        def flush():
            if window:
                losses.append({'g_updates':gstep,'d_updates':dstep,'phase':phase(cfg,kind,max(gstep-1,0)),**{k:float(np.mean(v)) for k,v in window.items()}});window.clear()
        def save():
            flush();util.atomic_save({'signature':sig,'g':g.state_dict(),'d':None if d is None else d.state_dict(),'go':go.state_dict(),'do':None if do is None else do.state_dict(),'gstep':gstep,'dstep':dstep,'loop':loop,'eligible':eligible,'reference':ref,'gate':gate,'history':history,'losses':losses,'gatehist':gatehist,'train_seconds':elapsed_train,'eval_seconds':elapsed_eval,'phase_stats':phase_stats},last)
            if losses:atomic_csv(losses,p/'train_loss.csv')
            if history:atomic_csv(history,p/'validation.csv')
            if gatehist:util.atomic_json(gatehist,p/'gate_history.json')
            util.atomic_json({'job':job,'kind':kind,'g_updates':gstep,'d_updates':dstep,'target_g':budget,'phase':phase(cfg,kind,gstep),'task_gate':gate,'task_active_g':eligible,'train_seconds':elapsed_train,'eval_seconds':elapsed_eval,'phase_stats':phase_stats,'complete':gstep==budget,'updated':time.time()},p/'status.json')
        def transmit(x,u,s,target=None):return g(x,target) if kind=='mdan' else g(x,u,s,target)
        def callback(x,y,goal,t,u,s):
            if kind=='mdan':return g(x,goal)
            # Original-loss arm has no explicit identity training. For identity evaluation use the original-domain label, as in paper.
            if kind=='original':return g(x,u,s,goal)
            if t==4 or kind.startswith('codec') or kind=='domain':return g(x,u,s,None)
            return g(x,u,s,goal)
        def monitor(full=False):
            nonlocal ref,gate,elapsed_eval
            start=time.monotonic();g.eval();units=M.UNITS if full else (1,8,36,172);snrs=M.SNRS if full else (-6,3,18);ids=E.eval_ids(data,'val',cfg,full)
            is_codec=kind.startswith('codec') or kind=='domain';is_pre=kind in ('rec','late') and gstep<=cfg['pre_g']; edit=not is_codec and not is_pre
            if kind=='domain':
                # Domain codecs must be validated on their native distributions, not all faces.
                ids=np.intersect1d(ids,data.pool('val',tag));
                if len(ids)==0:ids=data.pool('val',tag)[:cfg['val_per_group']]
            if kind=='mdan':units=(172,);snrs=(18,)
            rows=E.evaluate(callback,data,clf,lp,cfg,'val',units,snrs,ids,1,job,gstep,p/'previews'/f'g{gstep:07d}',edit=edit)
            for a in rows:a['sweep']='full' if full else 'quick'
            history.extend(rows)
            if kind in ('rec','late') and full:
                now=E.quality_reference(rows)
                if gstep==cfg['pre_g']:
                    ref=now;util.atomic_save({'signature':sig,'g':g.state_dict(),'gstep':gstep,'reference':ref},p/'reconstruction_pretrain.pt')
                if gstep>=cfg['pre_g']:
                    gate,detail=E.check_gate(ref,now,cfg)
                    # At the late-finetune boundary additionally require the matched-budget
                    # generic perceptual JSCC validation reference. Never use test results.
                    bdetail={}; baseline_ref={}
                    if gstep>=cfg['pre_g']+cfg['gan_g']:
                        bp=Path(root)/'06_jscc_perceptual'/'validation.csv'
                        if bp.exists():
                            bd=pd.read_csv(bp);bd=bd[(bd.g_updates==cfg['pre_g'])&(bd.sweep=='full')]
                            if len(bd):baseline_ref=E.quality_reference(bd.to_dict('records'))
                        bgate,bdetail=E.check_gate(baseline_ref,now,cfg);gate=gate and bgate
                    gatehist.append({'g_updates':gstep,'passed':gate,'reference':ref,'current':now,'checks':detail,'generic_pretrain_reference':baseline_ref,'generic_checks':bdetail});print(job,'reconstruction gate',gate,'at',gstep,flush=True)
                    if gstep==cfg['pre_g']+cfg['gan_g']:util.atomic_save({'signature':sig,'g':g.state_dict(),'gstep':gstep,'reference':ref,'gate':gate},p/'before_task_finetune.pt')
            # Full and quick validation use different sample IDs: never mix them in a learning curve.
            E.curves(rows,p/'live_figures','full_latest' if full else 'quick_latest');E.learning([v for v in history if v.get('sweep')=='full'],p/'live_figures')
            elapsed_eval+=time.monotonic()-start;g.train();save();print(job,'validation saved',gstep,'G',dstep,'D','full' if full else 'quick',flush=True)
        # Evaluate initial weights for primary runs only (not useful for domain bank).
        if not history and kind in ('rec','late','original','codec_mse','codec_rec'):monitor(False)
        # Each loop either pretraining/codec G update, or D update with every nth G update.
        while gstep<target_g:
            t0=time.monotonic();pname,lr,cls_w,adv_w,rec_mult,task_cap=schedule(cfg,kind,gstep,gate,eligible)
            change_lr(go,lr)
            if do is not None:change_lr(do,lr)
            # Paired seeds for rec/late arms; per-step deterministic batch order and channel RNG.
            batch=cfg['batch'];ix=np.random.default_rng(seed*1000003+loop).choice(pool,batch,replace=False);torch.manual_seed(seed*1000003+loop);x,y=data.get('train',ix,True);u,s=M.sample_conditions(batch,dev)
            vals={};g.train();is_direct=pname in ('reconstruction','codec');did_g=False
            if is_direct:
                out=g(x,u,s,None)
                if kind in ('codec_mse','domain'):loss=M.mse_per(out,x).mean();vals={'direct_mse':float(loss.detach()),'direct_weighted':float(loss.detach())}
                else:loss,vals=M.loss_rec(out,x,u,s,lp,cfg['lpips_batch'],cfg['lpips_weight'])
                r.update(go,loss);gstep+=1;did_g=True;vals['g_total']=float(loss.detach())
            else:
                goal=y[torch.randperm(batch,device=dev)]
                # WGAN-GP D update; domain head trained on real labels, optional original-like pragmatic head.
                with torch.no_grad():fake=transmit(x,u,s,goal)
                d.train();real=d(x);ff=d(fake);dadv=ff[0].mean()-real[0].mean();dcls=M.bce_per(real[1],y).mean()*5;dprg=M.bce_per(real[2],y).mean() if kind=='original' else dadv.new_zeros(());gp=util.gradient_penalty(x,fake,d)
                dl=dadv+cls_w*dcls+10*gp+(dprg if kind=='original' else 0.);r.update(do,dl);dstep+=1;vals={'d_total':float(dl.detach()),'d_adv':float(dadv.detach()),'d_cls':float(dcls.detach()),'gp':float(gp.detach())}
                if dstep%cfg['n_critic']==0:
                    d.requires_grad_(False)
                    try:
                        fake=transmit(x,u,s,goal);ff=d(fake);adv=-ff[0].mean();dom=M.bce_per(ff[1],goal).mean()*5
                        cyc=transmit(fake,u,s,y);cycle=F.l1_loss(cyc,x)
                        rec=adv.new_zeros(());prg=adv.new_zeros(())
                        if kind in ('rec','late'):
                            # Identity reconstruction is label-blind, no second channel pass required.
                            ident=g(x,u,s,None);rec,rr=M.loss_rec(ident,x,u,s,lp,cfg['lpips_batch'],cfg['lpips_weight'],rec_mult);vals.update(rr)
                            # Also train identity-conditioned editing with source target vector; not used in identity metrics.
                            if cfg['same_domain_edit_weight']>0:
                                same=g(x,u,s,y);rec=rec+cfg['same_domain_edit_weight']*M.mse_per(same,x).mean()
                            if task_cap>0:
                                w=M.task_weight(u,s,task_cap);prg=(w*M.bce_per(teacher(fake),goal)).mean()
                                # Auxiliary gradient cap, measured at the final decoder convolution.
                                # It is a local proxy, not a full-network gradient guarantee.
                                last_weight=next(m.weight for m in reversed(list(g.decoder.modules())) if isinstance(m,nn.Conv2d))
                                rg=torch.autograd.grad(rec,last_weight,retain_graph=True)[0].detach().float().norm()
                                pg=torch.autograd.grad(prg,last_weight,retain_graph=True)[0].detach().float().norm()
                                scale=min(1.,float(cfg['task_grad_ratio']*rg/(pg+1e-12)))
                                prg=prg*scale;eligible+=int(bool((w>0).any()))
                                vals.update(task_weight_mean=float(w.mean()),task_gradient_scale=scale,rec_grad_norm_last=float(rg),task_grad_norm_last=float(pg))
                            loss=rec+adv_w*adv+cls_w*dom+cfg['cycle_weight']*cycle+prg
                        else:
                            if kind=='original':prg=M.bce_per(ff[2],goal).mean()
                            loss=adv+dom+10*cycle+prg
                        r.update(go,loss);gstep+=1;did_g=True;vals.update({'g_total':float(loss.detach()),'g_adv':float(adv.detach()),'g_domain':float(dom.detach()),'g_cycle':float(cycle.detach()),'g_task_weighted':float(prg.detach()),'domain_weight':cls_w,'adv_weight':adv_w,'task_cap':task_cap,'rec_multiplier':rec_mult,'lr':lr})
                    finally:d.requires_grad_(True)
            loop+=1;dt=time.monotonic()-t0;elapsed_train+=dt
            st=phase_stats.setdefault(pname,{'seconds':0.,'g_updates':0,'d_updates':0});st['seconds']+=dt;st['g_updates']+=int(did_g);st['d_updates']+=int(not is_direct)
            for k,v in vals.items():window[k].append(v)
            if did_g:
                special={cfg['pre_g'],cfg['pre_g']+cfg['gan_g'],budget,target_g}
                full=(gstep in special or gstep%cfg['sweep_g']==0)
                quick=(gstep in (100,500,1000,2500,5000) or gstep%cfg['live_g']==0)
                if full or quick:monitor(full)
                elif gstep%cfg['checkpoint_g']==0:save()
                if gstep%cfg['log_g']==0:
                    flush();print(f'{job} | {pname} | G {gstep}/{budget} D {dstep} | train {elapsed_train/3600:.2f}h | val {elapsed_eval/3600:.2f}h | task cap {task_cap:.5f} | gate {gate}',flush=True)
            if STOP:save();return
        save()
        if gstep==budget:
            util.atomic_save({'signature':sig,'g':g.state_dict(),'gstep':gstep,'dstep':dstep,'gate':gate,'eligible':eligible},p/'final.pt');util.atomic_json({'g_updates':gstep,'d_updates':dstep,'task_active_g':eligible,'gate':gate},p/'COMPLETE.json')
        else:print(job,'paused at',gstep,'of',budget,flush=True)

def load_model(root,cfg,job,dev,final=True):
    kind,_=JOBS[job];g=(M.mdan(cfg['width']) if kind=='mdan' else M.VariableCodec(cfg['width'])).to(dev)
    p=Path(root)/job/('final.pt' if final else 'latest.pt');ck=cp_load(p);assert ck['signature']=={'config':r.digest(cfg),'job':job,'version':VERSION};g.load_state_dict(ck['g']);return g.eval().requires_grad_(False),int(ck['gstep'])

def bank_run(bank,x,u,s,groups):
    out=torch.empty_like(x)
    for k in groups.unique().tolist():
        sel=groups==k;out[sel]=bank[k](x[sel],u[sel],s[sel],None)
    return out

def native_group(y):
    # Deterministic source-bank choice for identity: first positive hair, else gender.
    hair=y[:,:3].bool();return torch.where(hair.any(1),hair.float().argmax(1),torch.where(y[:,3]>0,3,4))

def final_eval(root,cfg,job,dev):
    out=Path(root)/'evaluation'/job;out.mkdir(parents=True,exist_ok=True)
    with lock(out/'run.lock'):
        if (out/'COMPLETE.json').exists():return
        cache=Cache(root,dev,False);clf=load_classifier(root,'evaluator',dev);lp=lpips_model(dev,cfg);ids=np.arange(len(cache.x['test']));bal=cache.balanced('test',None,cfg['eval_seed']);jobs=[]
        if job=='separated':
            mdan,ms=load_model(root,cfg,'07_mdan',dev);codec,cs=load_model(root,cfg,'06_jscc_mse',dev)
            def generic(x,y,tg,t,u,s):return codec(mdan(x,tg),u,s,None)
            jobs.append(('MDAN+GenericFrozenJSCC',generic,cs,False,True))
            if all((Path(root)/k/'final.pt').is_file() for k in DOMAINS):
                bank=[load_model(root,cfg,k,dev)[0] for k in DOMAINS]
                def groups(y,tg,t):return native_group(y) if t==4 else r.face_codec_groups(tg,t)
                def md(x,y,tg,t,u,s):return bank_run(bank,mdan(x,tg),u,s,groups(y,tg,t))
                def no(x,y,tg,t,u,s):return bank_run(bank,x,u,s,groups(y,tg,t))
                def ret(x,y,tg,t,u,s):return bank_run(bank,x,u,s,groups(y,y,t))
                jobs.extend([('MDAN+DomainFrozenJSCC',md,cs,False,True),('DomainJSCC_NoDA',no,cs,False,True),('DomainJSCC_RetrainedNative',ret,cs,True,True)])
            else:raise RuntimeError('Domain bank incomplete: run --stage domain-bank before evaluation. No missing baselines will be fabricated.')
        else:
            kind,_=JOBS[job];g,gs=load_model(root,cfg,job,dev)
            def cb(x,y,tg,t,u,s):return g(x,u,s,tg if kind=='original' or (kind in ('rec','late') and t!=4) else None)
            jobs.append((job,cb,gs,False,True))
        for name,cb,gs,native,edit in jobs:
            sub=out/name;sub.mkdir(exist_ok=True);path=sub/'metrics.csv'
            if path.exists():continue
            # Resume final evaluation condition by condition; never mark partially evaluated rows complete.
            allrows=[]
            for u in M.UNITS:
              for s in M.SNRS:
                cp=sub/f'u{u:03d}_snr{s:+d}.csv'
                if cp.exists():rows=pd.read_csv(cp).to_dict('records')
                else:
                    rows=E.evaluate(cb,cache,clf,lp,cfg,'test',(u,),(s,),ids,cfg['test_repeats'],name,gs,sub/'previews',edit=edit,balanced_ids=bal,native_reference=native);atomic_csv(rows,cp)
                allrows.extend(rows);print('Final',name,u,s,flush=True)
                if STOP:return
            atomic_csv(allrows,path)
        util.atomic_json({'jobs':[v[0] for v in jobs],'rates':list(M.UNITS),'snrs':list(M.SNRS),'repeats':cfg['test_repeats'],'test_n':len(ids),'balanced_n':len(bal)},out/'COMPLETE.json')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--action',choices=['prepare','classifier','train','evaluate'],required=True);ap.add_argument('--job');ap.add_argument('--until-g',type=int);args=ap.parse_args();root=Path(args.out);cfg=read_cfg(root);signal.signal(signal.SIGTERM,stop_handler);signal.signal(signal.SIGINT,stop_handler)
    if args.action=='prepare':
        with lock(root/'prepare.lock'):
            prepare(cfg,root);lpips_model(torch.device('cpu'),cfg);print('Dataset and LPIPS ready',flush=True)
        return
    if not torch.cuda.is_available():raise RuntimeError('A CUDA GPU is required; check CUDA_VISIBLE_DEVICES')
    dev=torch.device('cuda:0');setup(dev,cfg);print('Device:',torch.cuda.get_device_name(dev),'job',args.job,flush=True)
    if args.action=='classifier':classifier_train(root,cfg,args.job,dev)
    elif args.action=='train':train_job(root,cfg,args.job,dev,args.until_g)
    else:final_eval(root,cfg,args.job,dev)
if __name__=='__main__':main()
