"""Shared variable-rate base and independent matched-budget direct-constellation fine-tuning."""
from settings import *
from data import m,r,ae,configs,Bank
from link import Direct,seed_phy,norm_points,labels
from evaluate import condition,validation_summary,load_clfs
import copy,math,torch,numpy as np,pandas as pd
from torch.nn import functional as F
from torch import nn

def make_source(pc,dev):
 g,d,meta=ae.check_pair(pc,1.,dev);return g,d,meta

def new_link(pc,dev,arm,c):
 g=m.Generator(conv_dim=64,CR=1.,rate_mode='paper_cbr').to(dev);M,rx=ARMS.get(arm,(0,'analog'));return Direct(g,M,rx,c['chunk']).to(dev)

def ckload(p):return torch.load(p,map_location='cpu',weights_only=True)
def load_ext(root,c,pc,dev,arm,choice='latest'):
 net=new_link(pc,dev,arm,c);path=Path(root)/'extension'/arm/f'{choice}.pt';ck=ckload(path);assert ck['signature']['arm']==arm and ck['signature']['config']==c;net.load_state_dict(ck['model'],strict=True);return net.eval(),ck,path

def batch_ids(tr,n,rng):
 # Uniform per-domain presentations; sample with replacement (recorded strategy).
 ns=[n//4+int(i<n%4) for i in range(4)];return rng.permutation(np.concatenate([rng.choice(t,k,replace=True) for t,k in zip(tr,ns)]))

def val_ids(bank,va,c):
 return [np.random.default_rng(6041+i).permutation(v-bank.offsets['train'][i])[:min(len(v),c['val_n'])] for i,v in enumerate(va)]

@torch.no_grad()
def calibrate(net,bank,tr):
 if not net.M:return
 net.eval();ix=np.concatenate([np.random.default_rng(1512+i).permutation(v)[:16] for i,v in enumerate(tr)]);x,y,d=bank.get('train',ix);targets=[d,(d+1)%4];grid=torch.ones_like(net.scale_grid)
 for j,s in enumerate(ANCHORS):
  snr=torch.full((len(x),1),float(s),device=x.device);zs=[net.encode(x,snr,t) for t in targets]
  for i,k in enumerate(KS):
   powers=[]
   for z in zs:
    q,_=net.map(z,k);powers.append(q.square().sum(-1).mean())
   grid[i,j]=torch.stack(powers).mean().clamp_min(1e-8).rsqrt()
 net.scale_grid.copy_(grid)


def warmup(net,p,c,sig,dev):
 if net.rx!='neural':return
 # Fixed identical QAM initialization for Q64 Neural and APP; only demapper is trained here.
 if (p/'warmup_complete.pt').exists():
  ck=ckload(p/'warmup_complete.pt');assert ck['signature']==sig;net.demapper.load_state_dict(ck['demapper']);return
 opt=torch.optim.Adam(net.demapper.parameters(),lr=1e-3);start=0;history=[];f=p/'warmup_latest.pt'
 if f.exists():
  q=ckload(f);assert q['signature']==sig;net.demapper.load_state_dict(q['demapper']);opt.load_state_dict(q['opt']);start=q['step'];history=q['history']
 for step in range(start,c['phy_warmup']):
  m.seed_all(c['seed']+step*37);seed_phy(c['seed']+step*37);i=torch.randint(net.M,(2048 if not c['pilot'] else 32,),device=dev);pts=net.points().detach();snr=float(np.random.default_rng(c['seed']+step).uniform(-6,27));no=torch.tensor(10**(-snr/10),device=dev);y=net.awgn(torch.view_as_complex(pts[i].contiguous()),no);z=torch.view_as_real(y);_,llr=net.neural(z,no,pts);loss=F.binary_cross_entropy_with_logits(llr,net.bits[i]);opt.zero_grad(set_to_none=True);loss.backward();opt.step()
  if (step+1)%250==0 or step+1==c['phy_warmup']:
   history.append({'step':step+1,'bce':float(loss.detach()),'ber':float(((llr.detach()>0)!=net.bits[i].bool()).float().mean())});m.atomic_save({'signature':sig,'demapper':net.demapper.state_dict(),'opt':opt.state_dict(),'step':step+1,'history':history},f);atomic_csv(p/'warmup.csv',pd.DataFrame(history))
 m.atomic_save({'signature':sig,'demapper':net.demapper.state_dict(),'steps':c['phy_warmup']},p/'warmup_complete.pt')


def model_call(net,critic=None,override=None):
 def call(name,x,y,d,t,s,t_idx,k,snr,seed):
  seed_phy(seed);pred,meta=net(x,k,snr,t,noise=True,rx_override=override);meta['M']=net.M
  if critic is not None:
   _,dom,lab=critic(pred);meta['d_domain_correct']=dom.argmax(1)==t;meta['d_label_correct']=lab.argmax(1)==y
  return pred,meta
 return call


def fit(root,c,pc,ec,bank,dev,arm):
 root=Path(root);p=root/'extension'/arm;p.mkdir(parents=True,exist_ok=True);base=arm=='variable_base';target=c['base_steps'] if base else c['joint_steps'];g,critic,source_meta=make_source(pc,dev);critic.requires_grad_(False);teacher=Direct(copy.deepcopy(g),0,'analog',c['chunk']).to(dev).eval().requires_grad_(False);del g
 net=new_link(pc,dev,arm,c);source=root/'paper_mascn'/'checkpoints'/'variable_cr'/'final_gen.pt' if base else root/'extension'/'variable_base'/'latest.pt';src=ckload(source)
 if base:net.g.load_state_dict(src['g'],strict=True)
 else:
  assert src['step']==c['base_steps'] and src['signature']['config']==c
  net.g.load_state_dict({k[2:]:v for k,v in src['model'].items() if k.startswith('g.')},strict=True)
 del src
 nets,paths=load_clfs(root,pc,ec,bank,dev);lp=m.make_lpips(dev);tr,va=bank.train_val(ec);vix=val_ids(bank,va,c);sig={'config':c,'arm':arm,'source_sha256':sha(source),'critic_sha256':sha(root/'paper_mascn'/'checkpoints'/'variable_cr'/'latest.pt'),'classifier_sha256':[sha(x) for x in paths],'validation_ids':[v.tolist() for v in vix],'calibration_ids':[np.random.default_rng(1512+i).permutation(v)[:16].tolist() for i,v in enumerate(tr)]};verify_immutable(p/'manifest.json',sig)
 if (p/'FIT_COMPLETE.json').exists():return
 warmup(net,p,c,sig,dev);opt=torch.optim.Adam(net.groups());step=0;history=[];logs=[];best=-float('inf');selected=0;initial=None;start_time=time.time()
 if (p/'latest.pt').exists():
  ck=ckload(p/'latest.pt');assert ck['signature']==sig;net.load_state_dict(ck['model'],strict=True);opt.load_state_dict(ck['optimizer']);step=ck['step'];history=ck['history'];logs=ck['logs'];best=ck['best'];selected=ck['selected'];initial=ck['initial'];del ck
 def persist():
  m.atomic_save({'signature':sig,'step':step,'model':net.state_dict(),'optimizer':opt.state_dict(),'history':history,'logs':logs,'best':best,'selected':selected,'initial':initial},p/'latest.pt');atomic_csv(p/'train_loss.csv',pd.DataFrame(logs));atomic_csv(p/'history.csv',pd.DataFrame(history));atomic_json(p/'progress.json',{'step':step,'total':target,'selected_step':selected,'phase':'joint','elapsed_since_start':time.time()-start_time})
 def validate():
  nonlocal best,selected,initial,history
  net.eval();calibrate(net,bank,tr);frames=[]
  vk=(8,128,1056,2765,3072) if not c['pilot'] else (8,128);vs=(-6,0,3,10,18,27) if not c['pilot'] else (-6,18)
  for k in vk:
   for snr in vs:frames.append(condition(bank,nets,lp,'train',vix,[arm],model_call(net,critic),k,snr,1,c['eval_batch'],extra={'actual_cbr':k/3072,'checkpoint':'validation'}))
  df=pd.concat(frames,ignore_index=True);summary=validation_summary(df)
  if initial is None:initial=summary.copy()
  score=summary['psnr_db']+10*summary['ssim']-10*summary['lpips'];safe=summary['accuracy_pct']>=initial['accuracy_pct']-5 and summary['high_psnr']>=initial['high_psnr']-.5
  record={'step':step,**summary,'score':score,'safe':bool(safe)};history=[v for v in history if v['step']!=step]+[record];atomic_csv(p/f'val_{step:06d}.csv',df)
  if net.M:
   q=net.points().detach().cpu().numpy();atomic_csv(p/f'constellation_{step:06d}.csv',pd.DataFrame({'index':np.arange(len(q)),'I':q[:,0],'Q':q[:,1]}));atomic_json(p/f'calibration_{step:06d}.json',{'anchors':ANCHORS,'symbols':KS,'scale':net.scale_grid.cpu().tolist(),'train_only':True})
  snap={'signature':sig,'step':step,'model':net.state_dict(),'validation':record}
  if step==0:m.atomic_save(snap,p/'initial.pt')
  if safe and score>best:best=score;selected=step;m.atomic_save(snap,p/'selected.pt')
  if step in (10000,20000,40000,80000,120000,target):m.atomic_save(snap,p/f'milestone_{step:06d}.pt')
  atomic_json(p/'selection.json',{'step':selected,'score':best,'initial':initial,'criterion':'max PSNR+10 SSIM-10 LPIPS, accuracy>=initial-5pp, high SNR PSNR>=initial-.5dB'});persist();print(arm,'VALIDATION',record,flush=True)
 if not history:validate()
 milestones={1000,5000,10000,20000,40000,60000,80000,100000,120000,target}
 while step<target:
  net.train_fixed_bn();rng=np.random.default_rng(c['seed']+step*17);ix=batch_ids(tr,c['batch'],rng);x,y,d=bank.get('train',ix);k=int(rng.choice(KS[:5] if rng.random()<.5 else KS[5:]));u=rng.random();lo,hi=(-6,0) if u<.35 else (0,3) if u<.65 else (3,27);s=float(rng.uniform(lo,hi));tau=.45*(.09/.45)**min(1,step/max(1,min(target,40000)-1));m.seed_all(c['seed']+step*37);seed_phy(c['seed']+step*37)
  opt.zero_grad(set_to_none=True);p1,meta=net(x,k,s,d,st=True,tau=tau);loss=F.mse_loss((p1+1)/2,(x+1)/2)+.25*F.l1_loss(p1,x)+c['lpips_weight']*lp(p1,x).mean();rec=float(loss.detach());power=(meta['tx_energy'].mean()-1).square();loss=loss+c['power_weight']*power+c['bit_weight']*meta['bce'];loss.backward();edit_loss=0.;task_loss=0.;w=c['task_weight']*max(0,min(1,(step/target-.75)/.25))
  if step%c['edit_every']==0:
   t=(d+torch.as_tensor(rng.integers(1,4,len(d)),device=dev))%4
   with torch.no_grad():ref=teacher.clean_teacher(x,s,t)
   p2,me=net(x,k,s,t,st=True,tau=tau);edit=F.l1_loss(p2,ref)+c['lpips_weight']*lp(p2,ref).mean();el=edit+c['power_weight']*(me['tx_energy'].mean()-1).square()+c['bit_weight']*me['bce']
   if w:
    _,dom,lab=critic(p2);task=F.cross_entropy(dom,t)+F.cross_entropy(lab,y);el=el+w*task;task_loss=float(task.detach())
   edit_loss=float(edit.detach());el.backward()
  norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.);assert torch.isfinite(norm),'Nonfinite gradient';opt.step();step+=1
  if step%100==0 or step==target:logs.append({'step':step,'identity_loss':rec,'edit_loss':edit_loss,'task_loss':task_loss,'task_weight':w,'tau':tau,'symbols':k,'snr_db':s,'grad_norm':float(norm),'tx_energy':float(meta['tx_energy'].detach().mean()),'zero_prefix_fraction':float(meta['zero_prefix'].float().mean())});atomic_json(p/'progress.json',{'step':step,'total':target,'selected_step':selected,'phase':'joint'});print(arm,logs[-1],flush=True)
  if step in milestones:validate()
  elif step%250==0:persist()
 persist();atomic_json(p/'FIT_COMPLETE.json',{'trained_steps':step,'selected_step':selected,'common_base_steps':0 if base else c['base_steps'],'source_sha256':sig['source_sha256'],'status':'complete'});print('FIT COMPLETE',arm,step,flush=True)
