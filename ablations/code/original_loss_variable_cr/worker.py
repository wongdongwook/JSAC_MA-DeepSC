from common import *
from models import *
from data import batches,move
from train import train_gan,train_classifier,setup_signals,configure
from evaluate import make_lpips,evaluate_snr,metrics
import argparse

def preflight(root,c,dev):
    seed_all(c['seed']);g=VariableMASCN(c['width'],c['blocks']).to(dev);d=PragmaticD(c['width']).to(dev);go=torch.optim.Adam(g.parameters(),lr=1e-4,betas=(.5,.999));do=torch.optim.Adam(d.parameters(),lr=1e-4,betas=(.5,.999))
    x,y,_=move(next(iter(batches(root,c,read(Path(root)/'cache/split.json')['train'][:2],2))),dev);sv=torch.full((len(x),1),3.,device=dev);lp=make_lpips(dev);checks=[]
    g.eval()
    with torch.no_grad():
        for k in (round(.1*N),round(.9*N),N):
            o,i=g(x,sv,y,k,True);assert o.shape==x.shape and i['k']==k and torch.isfinite(o).all();assert torch.allclose(i['tx_es'][~i['zero_energy']],torch.full_like(i['tx_es'][~i['zero_energy']],2.),atol=1e-4);checks.append({'k':k,'actual_cr':k/N,'tx_es':float(i['tx_es'].mean())})
        assert torch.isfinite(metrics(x,o,lp)).all();assert Evaluator().to(dev).eval()(x).shape==(len(x),5)
    g.train();loss=gan_step(g,d,go,do,x,y,sv,round(.2*N),5);assert all(np.isfinite(x) for x in loss.values());atomic_json(Path(root)/'PREFLIGHT.json',{'passed':True,'gpu':torch.cuda.get_device_name(0),'torch':str(torch.__version__),'checks':checks,'loss_probe':loss,'lpips':'alex v0.1 actual pretrained'});status(root,'preflight',state='complete',step=1,total=1)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--job',choices=('preflight','mascn','classifier','evaluate'),required=True);p.add_argument('--snr',type=int);a=p.parse_args();root=Path(a.out);c=config(root)
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable in selected worker')
    dev=torch.device('cuda:0');configure(c);setup_signals()
    if a.job=='preflight':status(root,'preflight',state='running',step=0,total=1);preflight(root,c,dev)
    elif a.job=='mascn':train_gan(root,c,dev)
    elif a.job=='classifier':train_classifier(root,c,dev)
    else:evaluate_snr(root,c,dev,a.snr)
if __name__=='__main__':main()
