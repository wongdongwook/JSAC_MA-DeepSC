"""CPU-only plots and small review archives. No weight or raw tensor archive."""
from pathlib import Path
import zipfile
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw
from joint_common import *
LABELS={'analog_joint':'Analog + Joint FT','analog_frozen':'Analog (280k frozen)','q16_neural':'Q16 Neural','q64_neural':'Q64 Neural','q128_neural':'Q128 Neural','q256_neural':'Q256 Neural','q64_app':'Q64 APP','cross_app':'Q64 Neural-trained / APP RX'}
METRICS={'psnr_db':'Identity PSNR (dB)','ssim':'Identity SSIM','lpips':'Identity LPIPS','accuracy_pct':'Target accuracy (%)','changed_only_pct':'Changed-only accuracy (%)','preserve_pct':'Non-target preservation (%)','tx_energy':'Mean normalized TX energy','payload_ber':'Hard-sign BER','bit_bce':'Bit BCE (nats)'}

def savefig(fig,p):
    t=p.with_name(p.stem+'.tmp'+p.suffix);fig.savefig(t,dpi=110,bbox_inches='tight');plt.close(fig);t.replace(p)

def plot(df,p):
    for metric,label in METRICS.items():
        if metric not in df:continue
        q=df[df.target!='Identity'] if metric.endswith('_pct') else df[df.target=='Identity'];q=q.dropna(subset=[metric]);q=q.groupby(['units','snr_db','series'],as_index=False)[metric].mean()
        if q.empty:continue
        for typ,panels in [('snr',VAL_UNITS),('cbr',(-6.,-3.,0.,3.,10.,18.))]:
            fig,axs=plt.subplots(1,3,figsize=(15,4.6),sharey=True) if typ=='snr' else plt.subplots(2,3,figsize=(14,8),sharey=True)
            for ax,anchor in zip(axs.flat,panels):
                v=q[q.units==anchor] if typ=='snr' else q[q.snr_db==anchor]
                for j,g in v.groupby('series'):
                    g=g.sort_values('snr_db' if typ=='snr' else 'units');x=g.snr_db if typ=='snr' else g.units/384.;y=g[metric]
                    if metric=='payload_ber':y=np.maximum(y,1e-8);ax.set_yscale('log')
                    ax.plot(x,y,'o-',ms=3,lw=1.4,label=LABELS[j])
                if typ=='cbr':ax.set_xscale('log')
                if metric.endswith('_pct'):ax.set_ylim(0,100)
                ax.set(xlabel='Es/N0 (dB)' if typ=='snr' else 'Actual CBR',ylabel=label,title=f'CBR={rate(anchor):.5f}' if typ=='snr' else f'Es/N0={anchor:g} dB');ax.grid(alpha=.25)
            handles={}
            for ax in axs.flat:
                for h,l in zip(*ax.get_legend_handles_labels()):handles[l]=h
            fig.legend(handles.values(),handles.keys(),loc='lower center',ncol=4,fontsize=8);fig.subplots_adjust(bottom=.15);fig.suptitle('Direct finite-alphabet MASCN (no FEC)'+(' | observed zero plotted at 1e-8' if metric=='payload_ber' else ''),fontsize=11);fig.tight_layout(rect=(0,.11,1,.94));savefig(fig,p/f'{typ}_{metric}.png')

def montage(entries,out,title):
    data=[];ids=None;cols=None
    for label,fp in entries:
        if not fp.is_file():continue
        with np.load(fp,allow_pickle=False) as a:
            if ids is None:ids=a['ids'].copy();cols=a['columns'].copy()
            if not (np.array_equal(ids,a['ids']) and np.array_equal(cols,a['columns'])):raise ValueError('Preview IDs/columns mismatch')
            data.append((label,a['images'][0].copy()))
    if len(data)<2:return
    w=105;left=215;top=46;im=Image.new('RGB',(left+len(cols)*w,top+len(data)*w+10),'white');d=ImageDraw.Draw(im);d.text((5,4),title,fill='black')
    for j,col in enumerate(cols):d.text((left+j*w+3,26),str(col),fill='black')
    for i,(lab,a) in enumerate(data):
        d.text((4,top+i*w+8),lab,fill='black')
        for j,img in enumerate(a):im.paste(Image.fromarray(img.transpose(1,2,0)).resize((w-3,w-3)),(left+j*w,top+i*w))
    t=out.with_name(out.stem+'.tmp.jpg');im.save(t,quality=86,optimize=True);t.replace(out)

def report(root,live=True,test_n=256,repeats=1,dense=False,checkpoint='selected'):
    root=Path(root);c=read(root/'config.json');n=test_n or 2000;k=f'test_n{n:04d}_r{repeats}_{checkpoint}'+('_dense' if dense else '');p=root/('live_report' if live else f'paper_figures/{k}');p.mkdir(parents=True,exist_ok=True);files=[root/f for f in ('config.json','PREFLIGHT.json','rate_plan.csv','test_grid.csv') if (root/f).is_file()];hist=[];frames=[];done=[];manifests=[];vsets=[]
    for j in JOBS:
        d=root/j
        for f in ('validation_manifest.json','FIT_COMPLETE.json','status.json','selection.json','history.csv','train_loss.csv','warmup.csv','MIGRATED.json'):
            if (d/f).is_file():files.append(d/f)
        files.extend(d.glob('val_*.csv'));files.extend(d.glob('calibration_*.json'));files.extend(d.glob('constellation_*.csv'));vs={int(f.stem.split('_')[1]) for f in d.glob('val_*.csv')};vsets.append(vs)
        if (d/'history.csv').is_file():h=pd.read_csv(d/'history.csv');h['job']=j;hist.append(h)
        if not live:
            t=d/k
            if not (t/'EVAL_COMPLETE.json').is_file():continue
            a=read(t/'manifest.json');manifests.append((a['ids'],a['repeats'],a['conditions']));frames.append(pd.read_csv(t/'metrics.csv'));done.append(j);files.extend(t/f for f in ('manifest.json','EVAL_COMPLETE.json','metrics.csv'))
    if hist:
        h=pd.concat(hist,ignore_index=True);atomic_csv(p/'history_all.csv',h);fig,axs=plt.subplots(2,3,figsize=(13,8))
        for ax,met in zip(axs.flat,('psnr_db','lpips','low_psnr','high_psnr','changed_only','power')):
            for j,g in h.groupby('job'):ax.plot(g.step,g[met],'.-',label=LABELS[j])
            ax.set(xlabel='Joint updates',ylabel=met);ax.grid(alpha=.2)
        handles,labels=axs.flat[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=3,loc='lower center',fontsize=8);fig.tight_layout(rect=(0,.08,1,1));savefig(fig,p/'learning.png')
    if live:
        common=set.intersection(*vsets) if vsets else set()
        if common:
            step=max(common)
            for j in JOBS:
                q=pd.read_csv(root/j/f'val_{step:06d}.csv');q['series']=j;q['comparison_step']=step;frames.append(q)
            for u in VAL_UNITS:
                for s in (-6.,0.,3.,18.):montage([(LABELS[j],root/j/'validation'/f'step{step:06d}'/'previews'/f'{key(u,s)}.npz') for j in JOBS],p/f'preview_{key(u,s)}.jpg',f'Validation common step {step} | CBR {rate(u):.5f} | {s:g} dB')
    else:
        if manifests:assert all(x==manifests[0] for x in manifests),'Test manifests differ'
        for u in VAL_UNITS:
            for s in (-6.,0.,3.,18.):
                entries=[(LABELS[j],root/j/k/'joint'/'previews'/f'{key(u,s)}.npz') for j in done]+[(LABELS['analog_frozen'],root/'analog_joint'/k/'analog_frozen'/'previews'/f'{key(u,s)}.npz'),(LABELS['cross_app'],root/'q64_neural'/k/'cross_app'/'previews'/f'{key(u,s)}.npz')]
                montage(entries,p/f'preview_{key(u,s)}.jpg',f'CBR {rate(u):.5f} | {s:g} dB')
    if any((root/j/'selection.json').is_file() for j in JOBS if JOBS[j][0]):
        fig,axs=plt.subplots(2,3,figsize=(12,8));axs.flat[-1].axis('off')
        for ax,j in zip(axs.flat,[j for j in JOBS if JOBS[j][0]]):
            d=root/j;step=read(d/'selection.json')['step'] if (d/'selection.json').is_file() else None
            for st,label in [(0,'Initial'),(40000,'Parent 40k'),(c['steps'] if checkpoint=='latest' and not live else step,'Latest' if checkpoint=='latest' and not live else 'Selected')]:
                if st is None or not (d/f'constellation_{st:06d}.csv').is_file():continue
                q=pd.read_csv(d/f'constellation_{st:06d}.csv');ax.scatter(q.I,q.Q,s=10,alpha=.65,label=f'{label} {st}')
            ax.set(title=LABELS[j],xlabel='I',ylabel='Q',aspect='equal');ax.grid(alpha=.2);ax.legend(fontsize=7)
        fig.tight_layout();savefig(fig,p/'constellations.png')
    if frames:
        df=pd.concat(frames,ignore_index=True);atomic_csv(p/'all_metrics.csv',df);plot(df,p);x=df[df.target=='Identity'];e=df[df.target!='Identity'];agg=x.groupby('series')[['psnr_db','ssim','lpips','tx_energy']].mean().join(e.groupby('series')[['accuracy_pct','changed_only_pct','preserve_pct']].mean());atomic_csv(p/'summary_all_sampled_conditions.csv',agg.reset_index());coarse=df[df.snr_db.isin(SNRS)];cx=coarse[coarse.target=='Identity'];ce=coarse[coarse.target!='Identity'];balanced=cx.groupby('series')[['psnr_db','ssim','lpips','tx_energy']].mean().join(ce.groupby('series')[['accuracy_pct','changed_only_pct','preserve_pct']].mean());atomic_csv(p/'summary.csv',balanced.reset_index())
        rows=[]
        for (j,u),v in x.groupby(['series','units']):
            a=v[v.snr_db==0];b=v[v.snr_db==3]
            if a.empty or b.empty:continue
            rows.append({'series':j,'units':u,'actual_cbr':rate(u),'psnr_drop_3_to_0':float(b.psnr_db.iloc[0]-a.psnr_db.iloc[0]),'lpips_rise_3_to_0':float(a.lpips.iloc[0]-b.lpips.iloc[0])})
        if rows:atomic_csv(p/'cliff_summary.csv',rows)
    atomic_json(p/'report_status.json',{'live':live,'test_key':k,'completed_jobs':done,'all_complete':len(done)==len(JOBS),'common_validation_step':max(common) if live and common else None,'warning':'Single source seed; aggregated conditions not independent trials; measured tx energy in CSV; no overhead modeled. summary.csv equally weights the original 96 coarse conditions.'})
    files.extend(f for f in p.iterdir() if f.is_file() and f.suffix in ('.csv','.png','.jpg','.json') and '.tmp' not in f.name);out=root/('review_live.zip' if live else f'review_{k}.zip');tmp=out.with_suffix('.tmp.zip')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in sorted(set(files)):z.write(f,f.relative_to(root))
    tmp.replace(out);print('Review archive',out,f'{out.stat().st_size/2**20:.2f} MiB',flush=True)


def combined_report(root,test_n=0,repeats=3,dense=True):
    root=Path(root);n=test_n or 2000;suffix='_dense' if dense else '';prefix=f'test_n{n:04d}_r{repeats}';keys=[f'{prefix}_{ck}{suffix}' for ck in ('latest','selected')];p=root/'paper_figures'/f'{prefix}_both{suffix}';p.mkdir(parents=True,exist_ok=True)
    statuses=[read(root/'paper_figures'/k/'report_status.json') for k in keys];full=all(x['all_complete'] for x in statuses)
    rows=[]
    for j in JOBS:
        d=root/j;h=pd.read_csv(d/'history.csv');r={'job':j,'parent_steps':read(root/'config.json')['parent_steps'],'latest_steps':int(h.step.max()),'selected_steps':read(d/'selection.json')['step']}
        for st in (40000,80000,120000):
            q=h[h.step==st]
            if not q.empty:
                for m in ('psnr_db','lpips','ssim','changed_only','high_psnr','low_psnr'):r[f'val_{m}_{st}']=float(q.iloc[0][m])
        rows.append(r)
    atomic_csv(p/'checkpoint_comparison.csv',rows)
    if full:
        a,b=[pd.read_csv(root/'paper_figures'/k/'all_metrics.csv') for k in keys];cols=['series','units','snr_db','target'];z=a.merge(b,on=cols,suffixes=('_latest','_selected'),validate='one_to_one');assert len(z)==len(a)==len(b)
        out=z[cols].copy()
        for m in METRICS:
            if m+'_latest' in z and m+'_selected' in z:out['delta_selected_minus_latest_'+m]=z[m+'_selected']-z[m+'_latest']
        atomic_csv(p/'paired_checkpoint_deltas.csv',out)
    atomic_json(p/'report_status.json',{'all_complete':full,'reports':statuses,'warning':'No test-based checkpoint selection. Latest compares equal cumulative training budgets; selected uses validation only.'})
    output=root/f'review_{prefix}_both{suffix}.zip';tmp=output.with_suffix('.tmp.zip');seen=set()
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as dest:
        for k in keys:
            with zipfile.ZipFile(root/f'review_{k}.zip') as src:
                for name in src.namelist():
                    if name not in seen:dest.writestr(name,src.read(name));seen.add(name)
        for f in p.iterdir():
            if f.is_file() and f.suffix in ('.csv','.json'):dest.write(f,f.relative_to(root))
    tmp.replace(output);print('Combined review archive',output,f'{output.stat().st_size/2**20:.2f} MiB',flush=True)
