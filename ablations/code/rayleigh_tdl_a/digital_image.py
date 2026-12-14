"""Optional digital semantic image experiment: scalar quantization + frozen PHY.
No hard-decision LDPC gradient, no image fine-tuning in this script.
Actual channel-symbol count includes LDPC parity and final-block padding.
"""
import argparse,math
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch.nn import functional as F
from common import *
from phy_channels import Adapted,pack,unpack,setup_sionna,seed_phy
from digital import LearnedLink,K,N

BITS=4;CLIP=3.5

def to_bits(v):
    code=(v.div(CLIP/7).round().clamp(-7,7).long()+8)
    shifts=torch.arange(BITS-1,-1,-1,device=v.device)
    return ((code[...,None]>>shifts)&1).float().flatten(1)
def from_bits(bits):
    shifts=torch.arange(BITS-1,-1,-1,device=bits.device)
    code=(bits.reshape(len(bits),-1,BITS).long()*(2**shifts)).sum(-1)
    return (code-8).clamp(-7,7).float()*(CLIP/7)
def cost(u,m):
    payload=u*256*BITS; blocks=math.ceil(payload/K);sym=blocks*N//m
    return {'nominal_analog_cbr':u/384,'payload_bits':payload,'pad_bits':blocks*K-payload,'ldpc_blocks':blocks,'coded_bits':blocks*N,'transmitted_symbols':sym,'actual_digital_cbr':sym/(3*128*128)}

@torch.inference_mode()
def run(root,job):
    c=read_json(root/'config.json');src,old,T=source_import(c);import rf_models as M,rf_eval as E
    from rf_data import Cache
    dev=torch.device('cuda:0');ver=setup_sionna(dev);T.setup(dev,old)
    m=c['digital_image_mod'];p=root/'digital_phy'/f'm{m}'/'final.pt';ck=torch.load(p,map_location='cpu',weights_only=True);assert ck['signature']['config']==c and ck['signature']['sionna']==ver and ck['signature']['modulation_bits']==m
    link=LearnedLink(m,dev);link.restore(ck['model']);del ck; link.eval()
    base,gs=T.load_model(src,old,job,dev);model=Adapted(base,'awgn',dev).eval();kind=T.JOBS[job][0];cache=Cache(src,dev,False);clf=T.load_classifier(src,'evaluator',dev);lp=T.lpips_model(dev,old).eval();out=root/'digital_image'/job;out.mkdir(parents=True,exist_ok=True);ec={**old,'eval_batch':min(c['eval_batch'],8),'preview_n':2};ids=np.sort(np.random.default_rng(old['eval_seed']+555).permutation(len(cache.x['test']))[:c['digital_image_n']]);allrows=[]
    for u0 in (1,8,36,172):
      for sn in M.SNRS:
        for mode in ('quantization_only','learned_ldpc','qam_ldpc'):
            fp=out/f'{mode}_u{u0:03d}_s{sn:+d}.csv'
            if fp.exists():allrows.append(pd.read_csv(fp));continue
            def cb(x,y,tg,t,u,s):
                seed_phy(torch.initial_seed());target=tg if kind=='original' or t!=4 else None;z,cond=model.encode(x,u,s,target);sym,mask=pack(z,u)
                raw=torch.view_as_real(sym[:,:u0]).reshape(len(x),-1);b=to_bits(raw)
                if mode!='quantization_only':
                    nblocks=math.ceil(b.shape[1]/K);bc=F.pad(b,(0,nblocks*K-b.shape[1])).reshape(-1,K);ss=s.repeat_interleave(nblocks);pieces=[]
                    for i in range(0,len(bc),128):pieces.append((link.coded(bc[i:i+128],ss[i:i+128],mode=='learned_ldpc')>.5).float())
                    rx=torch.cat(pieces).reshape(len(x),-1)[:,:b.shape[1]]
                else:rx=b
                zreal=from_bits(rx).reshape(len(x),u0,128,2);received=torch.zeros_like(sym);received[:,:u0]=torch.view_as_complex(zreal.contiguous());return model.decode(unpack(received,mask,z.dtype),cond)
            q=pd.DataFrame(E.evaluate(cb,cache,clf,lp,ec,'test',(u0,),(sn,),ids,1,mode,gs,out/'previews'/mode,edit=True));q['source_model']=NAMES[job];q['mode']=mode;q['bits_per_real']=BITS;q['modulation_bits']=m
            for k,v in cost(u0,m).items():q[k]=v if mode!='quantization_only' or k in ('nominal_analog_cbr','payload_bits') else np.nan
            csv_write(fp,q);allrows.append(q);print(job,mode,u0,sn,flush=True)
    csv_write(out/'metrics.csv',pd.concat(allrows,ignore_index=True));json_write(out/'COMPLETE.json',{'n_test':len(ids),'note':'Zero-shot digital bridge, frozen source codec, 4-bit scalar quantization, LDPC rate 1/2; plotted cost includes padding and parity; quantization-only has no PHY cost. SNR is Es/N0, no CRC/packet loss mechanism.'})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--job',choices=MODELS,required=True);a=p.parse_args();run(Path(a.out))
