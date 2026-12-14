"""Single-image inference from exported generator or extension weights."""
import argparse,torch,numpy as np
from PIL import Image
from settings import *
from data import m
from link import Direct,seed_phy

def main():
 p=argparse.ArgumentParser();p.add_argument('--weights',required=True);p.add_argument('--image',required=True);p.add_argument('--target',choices=DOMAINS,required=True);p.add_argument('--snr',type=float,default=3);p.add_argument('--symbols',type=int,default=128);p.add_argument('--seed',type=int,default=7310);p.add_argument('--output',required=True);a=p.parse_args();dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu');ck=torch.load(a.weights,map_location='cpu',weights_only=True);m.seed_all(a.seed)
 im=np.array(Image.open(a.image).convert('RGB'),copy=True);x=torch.from_numpy(im).permute(2,0,1).float()/127.5-1;x,_,_=m.collate([(x,0,0,'m11')]);x=x.to(dev);t=torch.tensor([DOMAINS.index(a.target)],device=dev)
 with torch.inference_mode():
  if ck['kind']=='g':
   s=ck['signature'];g=m.Generator(conv_dim=s['conv_dim'],CR=s['cr'],rate_mode=s['rate_mode']).to(dev).eval();g.load_state_dict(ck['state_dict']);y=g(x,'AWGN',torch.tensor([[a.snr]],device=dev),t,k=a.symbols);print('Paper variable CR',a.symbols/3072,'physical SNR',a.snr)
  elif ck['kind']=='model':
   s=ck['signature'];M,rx=ARMS.get(s['arm'],(0,'analog'));net=Direct(m.Generator(CR=1.,rate_mode='paper_cbr').to(dev),M,rx,s['config']['chunk']).to(dev).eval();net.load_state_dict(ck['state_dict']);assert a.symbols in KS;seed_phy(a.seed);y,meta=net(x,a.symbols,a.snr,t);print('Physical Es/N0',a.snr,'Actual CBR',a.symbols/3072,'symbols',meta['n_symbols'])
  else:raise ValueError('Use paper generator.pt or an extension initial/selected/latest.pt inference export.')
 out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(((y[0].cpu().permute(1,2,0).clamp(-1,1)+1)*127.5).round().byte().numpy()).save(out)
if __name__=='__main__':main()
