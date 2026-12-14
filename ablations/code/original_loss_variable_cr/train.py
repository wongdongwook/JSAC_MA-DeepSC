from common import *
from models import *
from data import batches,move
from evaluate import make_lpips,monitor
import time,signal
STOP=False
def stop(*_):
    global STOP;STOP=True

def setup_signals():signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
def configure(c):
    torch.backends.cuda.matmul.allow_tf32=c['tf32'];torch.backends.cudnn.allow_tf32=c['tf32'];torch.backends.cudnn.benchmark=False

def train_gan(root,c,dev,lp=None,until=None):
    root=Path(root);p=root/'checkpoints';p.mkdir(parents=True,exist_ok=True);ready=read(root/'cache/READY.json');sp=read(root/'cache/split.json');ids=sp['train'];steps=len(ids)//c['batch'];total=steps*c['epochs'];assert steps>0
    sig={'config':c,'data':ready,'steps_per_epoch':steps,'total_d_updates':total,'n_critic':5};verify(p/'manifest.json',sig)
    if (p/'COMPLETE.json').exists():
        d=read(p/'COMPLETE.json');assert d['d_updates']==total and sha(p/'final_gen.pt')==d['generator_sha256'] and sha(p/'final_disc.pt')==d['discriminator_sha256'];status(root,'mascn',state='complete',step=total,total=total);return
    seed_all(c['seed']);configure(c);g=VariableMASCN(c['width'],c['blocks']).to(dev);d=PragmaticD(c['width']).to(dev);go=torch.optim.Adam(g.parameters(),lr=1e-4,betas=(.5,.999));do=torch.optim.Adam(d.parameters(),lr=1e-4,betas=(.5,.999));step=0
    lp=lp if lp is not None else make_lpips(dev);lp.eval()
    if (p/'latest.pt').exists():
        ck=load(p/'latest.pt');assert ck['signature']==sig;g.load_state_dict(ck['g']);d.load_state_dict(ck['d']);go.load_state_dict(ck['go']);do.load_state_dict(ck['do']);step=ck['step'];restore_rng(ck['rng']);del ck
    else:save(p/'initial_gen.pt',{'model':g.state_dict(),'step':0,'signature':sig})
    ratefile=p/'rate_sampling.csv';lossfile=p/'train_log.csv';truncate(ratefile,step);truncate(lossfile,step);start=time.monotonic();startstep=step
    fields=['step','g_updates','epoch','lr','d','d_adv','d_cls','d_prg','d_gp','g','g_adv','g_cls','g_rec','g_prg']
    def persist(state):
        save(p/'latest.pt',{'g':g.state_dict(),'d':d.state_dict(),'go':go.state_dict(),'do':do.state_dict(),'step':step,'signature':sig,'rng':rng_state()});status(root,'mascn',state=state,step=step,total=total,g_updates=step//5,updates_per_second=(step-startstep)/max(time.monotonic()-start,1e-6))
    limit=min(total,until if until is not None else total)
    while step<limit:
        epoch,skip=divmod(step,steps)
        for b in batches(root,c,ids,c['batch'],epoch,True,True,skip,True):
            if step>=limit:break
            # 10 epochs fixed, then decay linearly to zero after 20 epochs.
            frac=min(1.,max(0.,(step-steps*(c['epochs']/2))/(steps*(c['epochs']/2))))
            lr=1e-4*(1-frac)
            for opt in (go,do):
                for group in opt.param_groups:group['lr']=lr
            x,y,_=move(b,dev);cr=.1+.9*float(torch.rand(()));snr=27*float(torch.rand(()));k=round(cr*N);step+=1
            r=gan_step(g,d,go,do,x,y,torch.full((len(x),1),snr,device=dev),k,step)
            append(ratefile,{'step':step,'requested_cr':cr,'actual_cr':k/N,'complex_symbols':k,'snr_db':snr,'batch_n':len(x)})
            append(lossfile,{'step':step,'g_updates':step//5,'epoch':(step-1)//steps+1,'lr':lr,**r},fields)
            if step%100==0 or step%steps==0 or step==limit:status(root,'mascn',state='running',step=step,total=total,g_updates=step//5,updates_per_second=(step-startstep)/max(time.monotonic()-start,1e-6));print('MASCN',step,'/',total,'G',step//5,'loss',r,flush=True)
            if step%c['checkpoint_every']==0 or step%steps==0 or step==limit or STOP:persist('running')
            if step%c['monitor_every']==0 or step==total:
                if step%c['checkpoint_every'] and step%steps and step!=limit:persist('running')
                # Monitor is deterministic and cannot advance the training RNG.
                rng=rng_state();monitor(root,c,g,dev,step,lp);restore_rng(rng)
            if STOP:persist('paused');return
    if step<total:persist('paused');return
    # Fixed paper-budget model, not selected by test performance.
    persist('trained');save(p/'final_gen.pt',{'model':g.state_dict(),'step':step,'signature':sig});save(p/'final_disc.pt',{'model':d.state_dict(),'step':step,'signature':sig})
    atomic_json(p/'COMPLETE.json',{'d_updates':step,'g_updates':step//5,'epochs':c['epochs'],'generator_sha256':sha(p/'final_gen.pt'),'discriminator_sha256':sha(p/'final_disc.pt')});status(root,'mascn',state='complete',step=step,total=total,g_updates=step//5)

@torch.inference_mode()
def classifier_score(net,root,c,ids,dev):
    net.eval();tp=torch.zeros(5,device=dev);tn=tp.clone();pos=tp.clone();neg=tp.clone()
    for b in batches(root,c,ids,c['classifier_batch']):
        x,y,_=move(b,dev);p=net(x)>0;z=y.bool();tp+=(p&z).sum(0);tn+=(~p&~z).sum(0);pos+=z.sum(0);neg+=(~z).sum(0)
    ba=(tp/pos.clamp_min(1)+tn/neg.clamp_min(1))/((pos>0).float()+(neg>0).float()).clamp_min(1)
    return float(ba.mean()),ba.cpu().tolist()

def train_classifier(root,c,dev):
    root=Path(root);p=root/'classifier';p.mkdir(parents=True,exist_ok=True);sp=read(root/'cache/split.json');ids=sp['classifier_train'];vi=sp['classifier_val'];steps=len(ids)//c['classifier_batch'];assert steps>0;total=steps*c['classifier_epochs'];sig={'config':c,'split_sha256':sha(root/'cache/split.json'),'train_n':len(ids),'val_n':len(vi),'architecture':'resnet18 random init','selection':'highest validation macro balanced accuracy','steps':total};verify(p/'manifest.json',sig)
    if (p/'COMPLETE.json').exists():
        assert sha(p/'best.pt')==read(p/'COMPLETE.json')['best_sha256'];status(root,'classifier',state='complete',step=total,total=total);return
    seed_all(c['seed']+911);configure(c);net=Evaluator().to(dev);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=1e-4);step=0;best=-1.;best_step=0;best_model=None
    if (p/'latest.pt').exists():
        ck=load(p/'latest.pt');assert ck['signature']==sig;net.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);step=ck['step'];best=ck['best'];best_step=ck['best_step'];best_model=ck['best_model'];restore_rng(ck['rng']);del ck
    truncate(p/'train_log.csv',step);truncate(p/'validation.csv',step)
    def persist(state):
        save(p/'latest.pt',{'model':net.state_dict(),'optimizer':opt.state_dict(),'step':step,'best':best,'best_step':best_step,'best_model':best_model,'signature':sig,'rng':rng_state()});status(root,'classifier',state=state,step=step,total=total,best_score=best)
    while step<total:
        epoch,skip=divmod(step,steps);net.train()
        for b in batches(root,c,ids,c['classifier_batch'],epoch,True,True,skip,True):
            x,y,_=move(b,dev);loss=F.binary_cross_entropy_with_logits(net(x),y);assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();opt.step();step+=1
            append(p/'train_log.csv',{'step':step,'epoch':epoch+1,'bce':float(loss.detach())})
            if step%steps==0:
                v,ba=classifier_score(net,root,c,vi,dev);append(p/'validation.csv',{'step':step,'epoch':epoch+1,'balanced_acc':v,**dict(zip(ATTRS,ba))});print('CLASSIFIER',epoch+1,'/',c['classifier_epochs'],v,flush=True)
                if v>best:
                    best,best_step=v,step;best_model={k:t.detach().cpu().clone() for k,t in net.state_dict().items()}
                net.train()
            if step%100==0:status(root,'classifier',state='running',step=step,total=total,best_score=best)
            if step%c['checkpoint_every']==0 or step%steps==0 or STOP:persist('running')
            if STOP:persist('paused');return
    persist('complete');assert best_model is not None;save(p/'best.pt',{'model':best_model,'step':best_step,'score':best,'signature':sig});atomic_json(p/'COMPLETE.json',{'best_step':best_step,'best_score':best,'best_sha256':sha(p/'best.pt'),'steps':step});status(root,'classifier',state='complete',step=total,total=total,best_score=best)
