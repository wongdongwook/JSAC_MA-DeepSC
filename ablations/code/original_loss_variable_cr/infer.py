"""Minimal inference with released generator weights, user-supplied image and requested five attributes."""
import argparse
from common import *
from models import *
from data import crop
from PIL import Image

def main():
    p=argparse.ArgumentParser();p.add_argument('--weights',required=True);p.add_argument('--image',required=True);p.add_argument('--attrs',required=True,help='comma-separated Black_Hair,Blond_Hair,Brown_Hair,Male,Young (0/1)');p.add_argument('--cr',type=float,required=True);p.add_argument('--snr',type=float,required=True);p.add_argument('--out',required=True);p.add_argument('--seed',type=int,default=7310);a=p.parse_args();assert .1<=a.cr<=1 and 0<=a.snr<=27
    ck=load(a.weights);meta=ck['architecture'];assert meta['kind']=='generator';dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu');g=VariableMASCN(meta['width'],meta['blocks']).to(dev).eval();g.load_state_dict(ck['model']);attrs=[int(x) for x in a.attrs.split(',')];assert len(attrs)==5 and set(attrs)<=set((0,1));x=torch.from_numpy(crop(Path(a.image).read_bytes()).copy()).to(dev).float()[None]/127.5-1;y=torch.tensor(attrs,device=dev,dtype=torch.float32)[None];k=round(a.cr*N)
    with torch.inference_mode():o,i=g(x,torch.tensor([[a.snr]],device=dev),y,k,True,torch.Generator(device=dev).manual_seed(a.seed))
    im=((o[0].cpu().clamp(-1,1)+1)*127.5).round().byte().permute(1,2,0).numpy();Image.fromarray(im).save(a.out);print('Actual CR',i['actual_cr'],'complex symbols',i['k'],'Es',float(i['tx_es'].mean()))
if __name__=='__main__':main()
