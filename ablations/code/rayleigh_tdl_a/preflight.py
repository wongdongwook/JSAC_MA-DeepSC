"""Run with real Sionna on one free H200 before launch. Fail closed."""
import argparse,math
from pathlib import Path
import torch
from common import *
from phy_channels import *
from digital import LearnedLink,K,N
from adapt import sanity

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();root=Path(a.out);cfg=read_json(root/'config.json');src,old,T=source_import(cfg);from rf_data import Cache
    dev=torch.device('cuda:0');assert torch.cuda.is_available();ver=setup_sionna(dev);T.setup(dev,old);data=Cache(src,dev,False);x,y=data.get('val',range(4));u=torch.tensor([1,8,36,172],device=dev);s=torch.tensor([-6.,0.,10.,18.],device=dev)
    for job in MODELS:
        native,gs=T.load_model(src,old,job,dev);assert gs==T.total_budget(old,T.JOBS[job][0]);print('Verified source',job,gs,flush=True)
        if job==MODELS[0]:
            for mode in ('flat','tdl'):
                base,_=T.load_model(src,old,job,dev);net=Adapted(base,mode,dev).eval();sanity(net,native,data,old,root);net.select_trainable(1);pred=net(x,u,s,y);loss=(pred-x).square().mean();loss.backward();assert torch.isfinite(pred).all() and any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in net.phy.adapter.parameters());assert all(p.grad is None for p in net.base.encoder.parameters());print(mode,'forward/backward PASS',flush=True);del net,base,pred,loss
        del native
    for m in cfg['phy_mods']:
        link=LearnedLink(m,dev);bits=torch.randint(0,2,(8,N),device=dev).float();snr=torch.zeros(8,device=dev);llr=link.llr(bits,snr);loss=torch.nn.functional.binary_cross_entropy_with_logits(llr,bits);loss.backward();assert link.points_r.grad is not None and torch.isfinite(link.points_r.grad).all() and link.points_r.grad.abs().sum()>0; b=torch.randint(0,2,(4,K),device=dev).float(); enc=link.enc(b);got=link.dec(20*(2*enc-1));assert torch.equal(b,got.float());print('mod',m,'learned mapper gradient and ideal LLR LDPC PASS',flush=True);del link
    lp=T.lpips_model(dev,old);assert torch.isfinite(lp(x,x)).all();json_write(root/'PREFLIGHT.json',{'passed':True,'sionna':ver,'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(dev),'source':str(src)});print('REAL SIONNA PREFLIGHT PASS',flush=True)
if __name__=='__main__':main()
