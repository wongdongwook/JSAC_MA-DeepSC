"""Tutorial-inspired trainable constellation + neural demapper.
Uncoded BCE training, optional 5G LDPC at inference, Es/N0 axis.
Independent PHY training; no semantic/image data used.
"""
from __future__ import annotations
import argparse,math,signal,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from torch.nn import functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import *
from phy_channels import setup_sionna,seed_phy

STOP=False
N=1536;K=768
EVAL_SNRS=(-6,-3,0,3,6,9,12,15,18,21,24,27)
def onstop(*_):
    global STOP;STOP=True

class LearnedLink(nn.Module):
    def __init__(self,m,dev):
        super().__init__()
        from sionna.phy.mapping import Constellation,Mapper,Demapper
        from sionna.phy.channel import AWGN
        from sionna.phy.fec.ldpc import LDPC5GEncoder,LDPC5GDecoder
        self.m=m;self.dev=dev;self.qam=Constellation('qam',m,device=str(dev));p=self.qam.points.detach()
        self.points_r=nn.Parameter(p.real.clone());self.points_i=nn.Parameter(p.imag.clone())
        self.constellation=Constellation('custom',m,points=p,normalize=True,center=True,device=str(dev))
        self.mapper=Mapper(constellation=self.constellation,device=str(dev));self.qmap=Mapper(constellation=self.qam,device=str(dev));self.qdemap=Demapper('app',constellation=self.qam,device=str(dev));self.awgn=AWGN(device=str(dev))
        self.nn_rx=nn.Sequential(nn.Linear(3,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,m)).to(dev)
        self.enc=LDPC5GEncoder(K,N,num_bits_per_symbol=m,device=str(dev));self.dec=LDPC5GDecoder(self.enc,hard_out=True,num_iter=20,device=str(dev))
    def points(self):
        self.constellation.points=torch.complex(self.points_r,self.points_i);return self.constellation.points
    def weights(self):return {'r':self.points_r.detach().clone(),'i':self.points_i.detach().clone(),'rx':self.nn_rx.state_dict()}
    def restore(self,weights):
        with torch.no_grad():self.points_r.copy_(weights['r']);self.points_i.copy_(weights['i'])
        self.nn_rx.load_state_dict(weights['rx']);self.points()
    def llr(self,c,s,learned=True):
        no=10**(-s.float().reshape(-1,1)/10); # unit complex Es (unlike native analog Es=2)
        if learned:
            self.points();x=self.mapper(c);y=self.awgn(x,no);z=torch.stack((y.real,y.imag,no.log10().expand_as(y.real)),dim=-1);return self.nn_rx(z).reshape_as(c)
        x=self.qmap(c);y=self.awgn(x,no);return self.qdemap(y,no).reshape_as(c)
    def coded(self,b,s,learned=True):return self.dec(self.llr(self.enc(b),s,learned))

@torch.inference_mode()
def measure(net,snrs,blocks,batch,coded,seed):
    rows=[];d=net.dev
    for s in snrs:
      for name in ('learned','qam_app'):
        # Repeat bits and AWGN seed for both methods; keep codeword denominators explicit.
        err=blk=bits=seen=0;loss=0.
        for start in range(0,blocks,batch):
            b=min(batch,blocks-start);torch.manual_seed(seed+int(s+20)*100003+start);seed_phy(seed+int(s+20)*100003+start+9)
            inp=torch.randint(0,2,(b,K if coded else N),device=d).float();ss=torch.full((b,),float(s),device=d)
            if coded:pred=net.coded(inp,ss,name=='learned')>0.5
            else:
                llr=net.llr(inp,ss,name=='learned');pred=llr>0;loss+=float(F.binary_cross_entropy_with_logits(llr,inp,reduction='sum'))
            e=pred!=inp.bool();err+=int(e.sum());blk+=int(e.any(1).sum());bits+=inp.numel();seen+=b
        rows.append({'m':net.m,'scheme':name,'esno_db':s,'ebno_db_if_rate_half':s-10*math.log10(net.m*.5),'coded':coded,'code_rate':.5 if coded else 1.,'n_bits':bits,'n_blocks':seen,'bit_errors':err,'block_errors':blk,'ber':err/bits,'bler':blk/seen,'bce':None if coded else loss/bits})
    return pd.DataFrame(rows)

def figure(df,folder,stem):
    folder=Path(folder);fig,ax=plt.subplots(1,2,figsize=(11,4));
    for a,met,num in zip(ax,('ber','bler'),('n_bits','n_blocks')):
        for (m,name),q in df.groupby(['m','scheme']):
            # For zero errors, display 1/N plotting floor and preserve zero in CSV.
            q=q.sort_values('esno_db');y=np.maximum(q[met],1/q[num]);a.semilogy(q.esno_db,y,'o-',label=f'{2**m}-QAM {name}');a.set(xlabel='Es/N0 (dB)',ylabel=met.upper());a.grid(True,alpha=.25)
    ax[1].legend(fontsize=7);fig.suptitle(stem+' | zero errors plotted at 1/N');fig.tight_layout();fig.savefig(folder/f'{stem}.png',dpi=130);plt.close(fig)

def constellation(net,path):
    p=net.points().detach().cpu().numpy();fig,ax=plt.subplots(figsize=(4,4));ax.scatter(p.real,p.imag,s=15);ax.set(xlabel='I',ylabel='Q',title=f'Learned {2**net.m}-point constellation');ax.axis('equal');ax.grid(alpha=.3);fig.tight_layout();fig.savefig(path,dpi=140);plt.close(fig)


def train_mod(m,root,cfg,dev,ver):
    out=root/'digital_phy'/f'm{m}';out.mkdir(parents=True,exist_ok=True);sig={'config':cfg,'modulation_bits':m,'sionna':ver,'n':N,'k':K};torch.manual_seed(cfg['seed']+m);seed_phy(cfg['seed']+m);net=LearnedLink(m,dev);params=[net.points_r,net.points_i,*net.nn_rx.parameters()];opt=torch.optim.Adam(params,lr=1e-3);last=out/'latest.pt';bestp=out/'selected.pt';step=0;best=float('inf');hist=[];losses=[];stale=0;seconds=0.
    if (out/'COMPLETE.json').exists():return
    if last.exists():
        ck=torch.load(last,map_location='cpu',weights_only=True);assert ck['signature']==sig;net.restore(ck['model']);opt.load_state_dict(ck['optimizer']);step=ck['step'];best=ck['best'];hist=ck['history'];losses=ck['losses'];stale=ck['stale'];seconds=ck['seconds'];del ck
    # A strong baseline is fixed QAM with analytical APP demapping, not only the learned link.
    def checkpoint():
        save(last,{'signature':sig,'model':net.weights(),'optimizer':opt.state_dict(),'step':step,'best':best,'history':hist,'losses':losses,'stale':stale,'seconds':seconds});csv_write(out/'history.csv',hist);csv_write(out/'loss.csv',losses);json_write(out/'status.json',{'step':step,'target':cfg['phy_steps'],'train_seconds':seconds,'best_bce':best if math.isfinite(best) else None})
    checks={100,500,1000,2000,5000,10000,20000,30000,cfg['phy_steps']}
    while step<cfg['phy_steps'] and stale<cfg['phy_patience'] and not STOP:
        t=time.monotonic();torch.manual_seed(cfg['seed']+step*1009+m);seed_phy(cfg['seed']+step*1009+m+11);b=cfg['phy_batch'];bits=torch.randint(0,2,(b,N),device=dev).float();low=torch.rand(b,device=dev)<.5;s=torch.where(low,torch.rand(b,device=dev)*9-6,torch.rand(b,device=dev)*24+3)
        opt.zero_grad(set_to_none=True);llr=net.llr(bits,s);loss=F.binary_cross_entropy_with_logits(llr,bits);loss.backward();opt.step();step+=1;seconds+=time.monotonic()-t
        if step==1 or step%100==0:losses.append({'step':step,'train_bce':float(loss.detach())});print('digital',m,step,'BCE',losses[-1]['train_bce'],flush=True)
        if step in checks:
            q=measure(net,EVAL_SNRS,256,min(cfg['phy_batch'],128),False,8181);bc=float(q[q.scheme=='learned'].bce.mean());hist.append({'step':step,'validation_bce':bc});csv_write(out/f'uncoded_val_{step:06d}.csv',q);figure(q,out,'uncoded_latest');constellation(net,out/'constellation_latest.png')
            if bc<best-1e-5:best=bc;stale=0;save(bestp,{'signature':sig,'model':net.weights(),'step':step,'bce':bc})
            elif step>=10000:stale+=1
            checkpoint()
        elif step%250==0 or STOP:checkpoint()
    if STOP:checkpoint();return
    # A tiny max_steps test still gets a validation because max steps is in checks.
    ck=torch.load(bestp,map_location='cpu',weights_only=True);assert ck['signature']==sig;net.restore(ck['model']);sel=int(ck['step']);save(out/'final.pt',{'signature':sig,'model':net.weights(),'step':sel,'training_steps':step})
    for coded in (False,True):
        q=measure(net,EVAL_SNRS,cfg['phy_eval_blocks'],min(cfg['phy_batch'],128),coded,19373);stem='ldpc_test' if coded else 'uncoded_test';csv_write(out/f'{stem}.csv',q);figure(q,out,stem)
    constellation(net,out/'constellation.png');checkpoint();json_write(out/'COMPLETE.json',{'trained_steps':step,'selected_step':sel,'m':m,'k':K,'n':N,'test_blocks_per_snr':cfg['phy_eval_blocks'],'note':'Random-bit tutorial-inspired independent PHY. Uncoded BCE train; LDPC evaluation only.'})


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();root=Path(a.out);cfg=read_json(root/'config.json');signal.signal(signal.SIGTERM,onstop);signal.signal(signal.SIGINT,onstop);dev=torch.device('cuda:0');assert torch.cuda.is_available();ver=setup_sionna(dev);torch.set_num_threads(2)
    for m in cfg['phy_mods']:
        if STOP:return
        train_mod(m,root,cfg,dev,ver)
    for coded in ('uncoded','ldpc'):
        q=pd.concat([pd.read_csv(root/'digital_phy'/f'm{m}'/f'{coded}_test.csv') for m in cfg['phy_mods']],ignore_index=True);csv_write(root/'digital_phy'/f'{coded}_all.csv',q);figure(q,root/'digital_phy',f'{coded}_all')
if __name__=='__main__':main()
