from common import *
from models import *
from data import batches,move
from PIL import Image,ImageDraw
import pandas as pd


def make_lpips(dev):
    import lpips
    return lpips.LPIPS(net='alex',version='0.1',verbose=False).to(dev).eval().requires_grad_(False)

def metrics(x,y,lp):
    x=x.float().clamp(-1,1);y=y.float().clamp(-1,1);a=(x+1)/2;b=(y+1)/2
    mse=(a-b).square().flatten(1).mean(1);psnr=-10*mse.clamp_min(1e-12).log10()
    z=torch.arange(11,device=x.device,dtype=torch.float32)-5;w=torch.exp(-z.square()/(2*1.5**2));w=w/w.sum();win=(w[:,None]*w[None,:]).expand(3,1,11,11).contiguous()
    filt=lambda v:F.conv2d(v,win,groups=3)
    mx,my=filt(a),filt(b);vx=(filt(a*a)-mx*mx).clamp_min(0);vy=(filt(b*b)-my*my).clamp_min(0);cov=filt(a*b)-mx*my
    ss=(((2*mx*my+.01**2)*(2*cov+.03**2))/((mx.square()+my.square()+.01**2)*(vx+vy+.03**2))).flatten(1).mean(1)
    return torch.stack((psnr,ss,lp(x,y).reshape(len(x),-1).mean(1),mse),1)

def panel(path,x,ys,ids,subtitle):
    # Rows are same inputs, columns are input and five requests. Private output.
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);n=len(x);w=128;head=54;side=66
    out=Image.new('RGB',(side+6*w,head+n*w),'white');dr=ImageDraw.Draw(out);dr.text((6,4),subtitle,fill='black')
    for j,label in enumerate(('Input',*TARGETS)):dr.text((side+j*w+4,32),label,fill='black')
    for j,arr in enumerate((x,*ys)):
        a=((arr.detach().cpu().clamp(-1,1)+1)*127.5).round().to(torch.uint8).permute(0,2,3,1).numpy()
        for i,im in enumerate(a):out.paste(Image.fromarray(im),(side+j*w,head+i*w))
    for i,v in enumerate(ids):dr.text((3,head+i*w+4),str(v),fill='black')
    temp=path.with_name(path.stem+'.tmp.png');out.save(temp);os.replace(temp,path)

def predict(g,clf,x,y,cr,snr,t,seed):
    target,col=target_labels(y,t);sv=torch.full((len(x),1),float(snr),device=x.device);k=round(cr*N)
    gen=torch.Generator(device=x.device).manual_seed(seed)
    im,info=g(x,sv,target,k,True,gen);p=clf(im)>0 if clf is not None else None
    return im,info,p,target,col

def task_metrics(p,y,goal,t,col):
    ok=p==goal.bool()
    if t==0:return ok.all(1).float(),ok.float().mean(1),torch.zeros(len(y),device=y.device,dtype=torch.bool),torch.full((len(y),),float('nan'),device=y.device)
    changed=(y[:,col]!=goal[:,col]);other=[j for j in range(5) if j not in ([0,1,2] if t in (1,2) else [col])]
    return ok[:,col].float(),ok.float().mean(1),changed,ok[:,other].float().mean(1)

@torch.inference_mode()
def monitor(root,c,g,dev,step,lp):
    # All monitor inputs are from GAN train, not held-out test; no selection.
    ids=read(Path(root)/'cache/split.json')['monitor_train'];d=Path(root)/'train_monitor';g.eval();clf=None
    f=Path(root)/'classifier/best.pt'
    if (Path(root)/'classifier/COMPLETE.json').exists():
        clf=Evaluator().to(dev);clf.load_state_dict(load(f)['model']);clf.eval()
    for cr in (.2,.7):
        for snr in (3,10,18):
            rows=[];imgs=[];xx=[];allids=[]
            for bno,b in enumerate(batches(root,c,ids,c['eval_batch'])):
                x,y,ix=move(b,dev);outs=[]
                for t in range(5):
                    im,info,p,goal,col=predict(g,clf,x,y,cr,snr,t,715+bno*17+t*1009)
                    outs.append(im.cpu())
                    a=metrics(x,im,lp).cpu().numpy() if t==0 else None
                    acc=task_metrics(p,y,goal,t,col)[0].cpu().numpy() if p is not None else None
                    for i,j in enumerate(ix.tolist()):rows.append({'step':step,'cr':cr,'snr_db':snr,'target':TARGETS[t],'id':j,'psnr_db':float(a[i,0]) if a is not None else np.nan,'ssim':float(a[i,1]) if a is not None else np.nan,'lpips':float(a[i,2]) if a is not None else np.nan,'accuracy_pct':100*float(acc[i]) if acc is not None else np.nan,'classifier_ready':clf is not None})
                if snr==3:xx.append(x.cpu());imgs.append(outs);allids+=ix.tolist()
            atomic_frame(d/f'step_{step:07d}'/f'cr{cr:.1f}_snr{snr}.csv',pd.DataFrame(rows))
            if snr==3 and c['private_images']:
                panel(d/f'step_{step:07d}'/f'cr{cr:.1f}_snr{snr}.png',torch.cat(xx)[:8],[torch.cat([z[t] for z in imgs])[:8] for t in range(5)],allids[:8],f'Train monitor D step {step}; CR {cr}; Es/N0 {snr} dB')
    g.train()

@torch.inference_mode()
def clean_eval(root,c,clf,dev):
    split=read(Path(root)/'cache/split.json');rows=[]
    for b in batches(root,c,split['test'],c['eval_batch']):
        x,y,ix=move(b,dev);p=clf(x)>0
        for j,k in enumerate(ix.tolist()):rows.append({'id':k,**{a+'_truth':int(y[j,i]) for i,a in enumerate(ATTRS)},**{a+'_correct':int(p[j,i]==y[j,i].bool()) for i,a in enumerate(ATTRS)}})
    atomic_frame(Path(root)/'evaluation/clean_classifier.csv',pd.DataFrame(rows))

@torch.inference_mode()
def evaluate_snr(root,c,dev,snr,lp=None):
    root=Path(root);split=read(root/'cache/split.json');ready=read(root/'cache/READY.json');ids=split['test'];gm={i:g for g,ix in split['balanced_groups'].items() for i in ix}
    gpath=root/'checkpoints/final_gen.pt';cp=root/'classifier/best.pt';done=read(root/'checkpoints/COMPLETE.json')
    if sha(gpath)!=done['generator_sha256'] or sha(cp)!=read(root/'classifier/COMPLETE.json')['best_sha256']:raise RuntimeError('Checkpoint checksum mismatch')
    g=VariableMASCN(c['width'],c['blocks']).to(dev).eval();g.load_state_dict(load(gpath)['model']);clf=Evaluator().to(dev).eval();clf.load_state_dict(load(cp)['model']);lp=lp if lp is not None else make_lpips(dev)
    out=root/'evaluation'/f'snr_{snr}';out.mkdir(parents=True,exist_ok=True);crs=[.2] if c['pilot'] else list(CRS)
    sig={'config':c,'generator_sha256':sha(gpath),'classifier_sha256':sha(cp),'split_sha256':ready['split_sha256'],'snr_db':snr,'requested_crs':crs,'repeats':c['repeats'],'test_ids':ids,'balanced_groups':split['balanced_groups'],'identity_metric_reference':'source image only','noise_seed':7310,'selected_policy':'fixed final paper budget'}
    verify(out/'manifest.json',sig)
    if snr==c['eval_snrs'][0]:clean_eval(root,c,clf,dev)
    for j,cr in enumerate(crs,1):
        key=f'cr_{cr:.1f}';p=out/f'{key}.csv.gz';k=round(cr*N)
        if p.exists():
            frame=pd.read_csv(p);assert len(frame)==len(ids)*c['repeats']*5 and frame['k'].eq(k).all()
            if not c['private_images'] or snr!=3 or cr not in (.2,.7) or (out/f'{key}_panel.png').exists():
                status(root,f'eval_{snr}',state='running',step=j,total=len(crs));continue
        rows=[];px=[];py=[];pi=[]
        for bno,b in enumerate(batches(root,c,ids,c['eval_batch'])):
            x,y,ix=move(b,dev);names=ix.tolist();n=len(x)
            for rep in range(c['repeats']):
                outs=[]
                for t in range(5):
                    seed=7310+rep*1000003+t*1009+bno*17
                    im,info,pred,goal,col=predict(g,clf,x,y,cr,snr,t,seed);acc,attr,chg,pres=task_metrics(pred,y,goal,t,col)
                    a=metrics(x,im,lp).cpu().numpy() if t==0 else np.full((n,4),np.nan)
                    frame=pd.DataFrame({'requested_cr':cr,'actual_cr':k/N,'k':k,'snr_db':snr,'target':TARGETS[t],'id':names,'balanced_source':[gm.get(i,'not_balanced') for i in names],'repeat':rep,'accuracy_pct':acc.cpu().numpy()*100,'all_attribute_mean_pct':attr.cpu().numpy()*100,'changed':chg.cpu().numpy(),'changed_only_pct':np.where(chg.cpu().numpy(),acc.cpu().numpy()*100,np.nan),'preserve_pct':pres.cpu().numpy()*100,'psnr_db':a[:,0],'ssim':a[:,1],'lpips':a[:,2],'mse':a[:,3],'tx_es':info['tx_es'].cpu().numpy(),'noise_power_complex':info['noise_power_complex'].cpu().numpy(),'zero_energy':info['zero_energy'].cpu().numpy()})
                    for h,name in enumerate(ATTRS):
                        frame[name+'_goal']=goal[:,h].cpu().numpy().astype(int);frame[name+'_pred']=pred[:,h].cpu().numpy().astype(int)
                    rows.append(frame)
                    if rep==0 and snr==3 and cr in (.2,.7) and c['private_images'] and len(pi)<8:outs.append(im.cpu())
                if outs and len(pi)<8:
                    take=min(8-len(pi),n);px.append(x[:take].cpu());py.append([a[:take] for a in outs]);pi+=names[:take]
        frame=pd.concat(rows,ignore_index=True);assert len(frame)==len(ids)*c['repeats']*5;assert not frame.duplicated(['id','repeat','target']).any();atomic_frame(p,frame)
        if pi:panel(out/f'{key}_panel.png',torch.cat(px),[torch.cat([z[t] for z in py]) for t in range(5)],pi,f'FINAL; CR {cr}; Es/N0 {snr} dB')
        status(root,f'eval_{snr}',state='running',step=j,total=len(crs));print('EVAL COMPLETE CELL',cr,snr,len(frame),flush=True)
    atomic_json(out/'COMPLETE.json',{'cells':len(crs),'test_n':len(ids),'repeats':c['repeats'],'checkpoint_sha256':sha(gpath)});status(root,f'eval_{snr}',state='complete',step=len(crs),total=len(crs))
