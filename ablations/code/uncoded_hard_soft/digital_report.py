"""Compact reports for fixed-QPSK paired cliff study; no raw tensors in ZIP."""
import zipfile
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw
from integration_common import *

LABELS={'qam_hard':'QAM / Hard','learned_hard':'Learned / Hard','qam_soft':'QAM / Soft','learned_soft':'Learned / Soft','learned_soft_rx':'Learned / Soft + RX fit','analog_matched':'Analog (equal symbols)','quant_only':'Quantization only (no channel)'}
METRICS={'psnr_db':'Identity PSNR (dB)','ssim':'Identity SSIM','lpips':'Identity LPIPS','changed_only_pct':'Changed-only accuracy (%)','accuracy_pct':'Target accuracy (%)','preserve_pct':'Non-target preservation (%)','payload_ber':'Hard-sign payload BER','symbol_error_rate':'Hard-sign symbol error rate','bit_bce':'Bit BCE (nats)','image_bit_error_fraction':'Image payload error fraction'}

def savefig(fig,p):
    fig.tight_layout();fig.savefig(p,dpi=125,bbox_inches='tight');plt.close(fig)

def plot(df,p):
    for met,label in METRICS.items():
        if met not in df:continue
        q=df[df.target=='Identity'] if met in ('psnr_db','ssim','lpips','payload_ber','symbol_error_rate','image_bit_error_fraction','bit_bce') else df[df.target!='Identity']
        q=q.dropna(subset=[met]);q=q.groupby(['units','snr_db','series'],as_index=False)[met].mean()
        if q.empty:continue
        fig,axs=plt.subplots(1,3,figsize=(15,4),sharey=True)
        for ax,u in zip(axs,ANCHOR_UNITS):
            for series,v in q[q.units==u].groupby('series'):
                v=v.sort_values('snr_db');y=v[met].values
                if met in ('payload_ber','symbol_error_rate','image_bit_error_fraction'):y=np.maximum(y,1e-8);ax.set_yscale('log');ax.set_ylim(1e-8,1.1)
                ax.plot(v.snr_db,y,'.-',label=LABELS[series])
            ax.set(xlabel='Es/N0 (dB)',ylabel=label,title=f'Actual CBR {rate_cost(u,2)["actual_cbr"]:.5f}');ax.grid(alpha=.25);ax.axvspan(0,3,color='grey',alpha=.08)
        handles,labels=next((ax.get_legend_handles_labels() for ax in axs if ax.lines),([],[]));axs[-1].legend(handles,labels,fontsize=7);fig.suptitle('Fixed QPSK / uncoded (no LDPC)'+(' | zeros shown at 1e-8' if met in ('payload_ber','symbol_error_rate','image_bit_error_fraction') else ''));savefig(fig,p/f'snr_{met}.png')
        if met in ('psnr_db','ssim','lpips','changed_only_pct'):
            fig,axs=plt.subplots(2,3,figsize=(12,7),sharey=True)
            for ax,s in zip(axs.flat,(-6,-3,0,1,2,3)):
                for series,v in q[q.snr_db==s].groupby('series'):
                    v=v.sort_values('units');ax.plot([rate_cost(int(u),2)['actual_cbr'] for u in v.units],v[met],'.-',label=LABELS[series])
                ax.set(xscale='log',xlabel='Actual CBR',ylabel=label,title=f'{s} dB');ax.grid(alpha=.25)
            handles,labels=next((ax.get_legend_handles_labels() for ax in axs.flat if ax.lines),([],[]));axs.flat[-1].legend(handles,labels,fontsize=6);savefig(fig,p/f'cbr_{met}.png')

def cliffs(df,p):
    # Compare adjacent measured steps, never interpolate/claim a threshold beyond sampled data.
    q=df[df.target=='Identity'].copy();rows=[]
    for (u,series),v in q.groupby(['units','series']):
        v=v.sort_values('snr_db');w=v[v.snr_db.between(0,3)];a=w[w.snr_db==0];b=w[w.snr_db==3]
        if a.empty or b.empty:continue
        row={'units':int(u),'actual_cbr':rate_cost(int(u),2)['actual_cbr'],'series':series,'psnr_0db':float(a.psnr_db.iloc[0]),'psnr_3db':float(b.psnr_db.iloc[0]),'psnr_drop_3_to_0_db':float(b.psnr_db.iloc[0]-a.psnr_db.iloc[0]),'lpips_rise_3_to_0':float(a.lpips.iloc[0]-b.lpips.iloc[0]),'ssim_drop_3_to_0':float(b.ssim.iloc[0]-a.ssim.iloc[0]),'n_snr_points_0_to_3':len(w)}
        if len(w)>1:
            slope=np.diff(w.psnr_db)/np.diff(w.snr_db);row['max_adjacent_psnr_slope_db_per_db']=float(slope.max());row['slope_snr_step_min']=float(np.diff(w.snr_db).min());row['slope_snr_step_max']=float(np.diff(w.snr_db).max())
            if len(w)==13:
                idx=int(np.argmax(slope));row['steepest_snr_low']=float(w.snr_db.iloc[idx]);row['steepest_snr_high']=float(w.snr_db.iloc[idx+1])
        if 'payload_ber' in v:
            z=v[v.payload_ber.notna()];passrows=z[z.payload_ber<=.01];row['first_sampled_snr_ber_le_0p01']=float(passrows.snr_db.min()) if len(passrows) else np.nan
        rows.append(row)
    if rows:csv_write(p/'cliff_summary.csv',rows)
    key=['units','snr_db','target'];pairs=[]
    for base,new in [('qam_hard','learned_hard'),('qam_hard','qam_soft'),('learned_hard','learned_soft'),('qam_soft','learned_soft'),('learned_soft','learned_soft_rx')]:
        a=df[df.series==base];b=df[df.series==new];z=a.merge(b,on=key,suffixes=('_base','_new'),validate='one_to_one')
        if z.empty:continue
        d=z[key].copy();d['base']=base;d['new']=new
        for m in METRICS:
            if m+'_base' in z and m+'_new' in z:d['delta_'+m]=z[m+'_new']-z[m+'_base']
        pairs.append(d)
    if pairs:csv_write(p/'paired_deltas.csv',pd.concat(pairs,ignore_index=True))

def report(root,live=True,test_n=256,repeats=1):
    root=Path(root);key=f'test_n{(test_n or 2000):04d}_r{repeats}';p=root/('live_report' if live else f'paper_figures/{key}');p.mkdir(parents=True,exist_ok=True)
    files=[root/n for n in ('config.json','PREFLIGHT.json','rate_plan.csv','evaluated_conditions.csv','validation_conditions.csv') if (root/n).exists()];frames=[];complete=[];manifests=[]
    d=root/FIT_JOB
    for n in ('source.json','status.json','FIT_COMPLETE.json','history.csv','train_loss.csv','zero_val.csv'):
        if (d/n).is_file():files.append(d/n)
    files.extend(d.glob('gate_*.json'));files.extend(d.glob('val_*.csv'))
    if (d/'history.csv').is_file():
        h=pd.read_csv(d/'history.csv');fig,axs=plt.subplots(2,3,figsize=(12,7))
        for ax,m in zip(axs.flat,('psnr_db','ssim','lpips','edit_accuracy','changed_only','score')):ax.plot(h.step,h[m],'o-');ax.set(xlabel='Receiver updates',ylabel=m);ax.grid(alpha=.2)
        savefig(fig,p/'learning.png')
    if not live:
        for j in JOBS:
            t=root/j/key
            if not (t/'EVAL_COMPLETE.json').is_file():continue
            m=read_json(t/'manifest.json');manifests.append((m['ids'],m['repeats'],m['conditions']))
            q=pd.read_csv(t/'metrics.csv');frames.append(q);complete.append(j);files.extend(t/n for n in ('manifest.json','metrics.csv','EVAL_COMPLETE.json'))
        if manifests:assert all(v==manifests[0] for v in manifests),'Mismatched evaluation manifests'
        if frames:
            df=pd.concat(frames,ignore_index=True);csv_write(p/'all_metrics.csv',df);plot(df,p);cliffs(df,p)
            # Bounded actual comparison previews; only representative montages in archive.
            for sn in (-6,0,1.5,3,18):
                for u in ANCHOR_UNITS:
                    k=f'u{u:03d}_m2_snr{float(sn):+06.2f}';entries=[];ids=None;cols=None
                    for j,mode,label in [(j,'adapted' if j==FIT_JOB else 'zero',LABELS[j]) for j in JOBS]+[('qam_hard',k0,LABELS[k0]) for k0 in ('analog_matched','quant_only')]:
                        m=root/j/key/mode/'previews'/f'{k}.npz'
                        if not m.is_file():continue
                        with np.load(m,allow_pickle=False) as a:
                            if ids is None:ids=a['ids'].copy();cols=a['columns'].copy()
                            assert np.array_equal(ids,a['ids']) and np.array_equal(cols,a['columns']);entries.append((label,a['images'][0].copy()))
                    if len(entries)<2:continue
                    w=110;left=165;top=42;im=Image.new('RGB',(left+6*w,top+len(entries)*w+8),'white');draw=ImageDraw.Draw(im);draw.text((5,4),f'CBR {rate_cost(u,2)["actual_cbr"]:.5f} / EsN0 {sn} dB',fill='black')
                    for i,col in enumerate(cols):draw.text((left+i*w+3,24),str(col),fill='black')
                    for i,(label,a) in enumerate(entries):
                        draw.text((4,top+i*w+8),label,fill='black')
                        for k2,img in enumerate(a):im.paste(Image.fromarray(img.transpose(1,2,0)).resize((w-3,w-3)),(left+k2*w,top+i*w))
                    im.save(p/f'compare_{k}.jpg',quality=85,optimize=True)
    json_write(p/'report_status.json',{'complete_test_jobs':complete,'all_five_complete':len(complete)==len(JOBS),'test_key':key,'live':live})
    files.extend(f for f in p.iterdir() if f.is_file() and f.suffix in ('.csv','.png','.jpg','.json'))
    out=root/('review_live.zip' if live else f'review_{key}.zip');tmp=out.with_suffix('.tmp.zip')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in sorted(set(files)):z.write(f,f.relative_to(root))
    tmp.replace(out);print('Review:',out,f'{out.stat().st_size/2**20:.2f} MiB',flush=True)
