from common import *
from models import TARGETS,ATTRS
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import zipfile

METRICS=('psnr_db','ssim','lpips','mse','accuracy_pct','all_attribute_mean_pct','changed_only_pct','preserve_pct','tx_es','noise_power_complex','zero_energy')

def savefig(fig,p):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);fig.savefig(p.with_suffix('.png'),dpi=160,bbox_inches='tight');fig.savefig(p.with_suffix('.pdf'),bbox_inches='tight');plt.close(fig)

def plots(root,df,out):
    for protocol in df.protocol.unique():
        d=df[df.protocol==protocol];q=d[d.target=='Identity'];e=d[d.target!='Identity'];dest=out/protocol
        # Paper-style attribute target panels, one column per SNR.
        snrs=sorted(e.snr_db.unique());fig,ax=plt.subplots(4,len(snrs),figsize=(4*len(snrs),10),squeeze=False,sharex=True,sharey=True)
        for i,t in enumerate(TARGETS[1:]):
            for j,s in enumerate(snrs):
                a=ax[i,j];z=e[(e.target==t)&(e.snr_db==s)].sort_values('requested_cr');a.plot(z.requested_cr,z.accuracy_pct,'o-',label='Variable-CR MASCN');a.set_ylim(0,100);a.set_title(f'{t} | {s} dB');a.grid(alpha=.25);a.set_xlabel('Requested CR');a.set_ylabel('Target accuracy (%)')
        fig.tight_layout();savefig(fig,dest/'fig6_style_target_accuracy')
        for metric in ('psnr_db','ssim','lpips','accuracy_pct','changed_only_pct','preserve_pct','tx_es'):
            if metric in ('psnr_db','ssim','lpips','tx_es'):z=q
            else:z=e.groupby(['requested_cr','actual_cr','snr_db'],as_index=False)[metric].mean()
            for axis,group in [('actual_cr','snr_db'),('snr_db','requested_cr')]:
                fig,a=plt.subplots(figsize=(7,4.5))
                for v,g in z.groupby(group):
                    g=g.sort_values(axis);a.plot(g[axis],g[metric],'o-',label=f'{v:g}'+(' dB' if group=='snr_db' else ' CR'))
                a.set_xlabel('Actual complex CBR' if axis=='actual_cr' else 'Es/N0 (dB)');a.set_ylabel(metric);a.grid(alpha=.3);a.legend(ncol=2,fontsize=8);fig.tight_layout();savefig(fig,dest/f'{axis}_{metric}')

def live(root):
    root=Path(root);out=root/'live_report';out.mkdir(exist_ok=True);p=root/'checkpoints/rate_sampling.csv'
    if p.exists():
        try:
            d=pd.read_csv(p);d=d.dropna(subset=['requested_cr','snr_db']);fig,ax=plt.subplots(1,2,figsize=(9,3.5));ax[0].hist(d.requested_cr,bins=np.linspace(.1,1,10));ax[0].set(xlabel='Requested CR',ylabel='D updates');ax[1].hist(d.snr_db,bins=np.linspace(0,27,10));ax[1].set(xlabel='Sampled Es/N0 (dB)');fig.tight_layout();savefig(fig,out/'rate_sampling');
            if len(d):atomic_json(out/'sampling_summary.json',{'n':len(d),'requested_cr_min':float(d.requested_cr.min()),'requested_cr_max':float(d.requested_cr.max()),'requested_cr_mean':float(d.requested_cr.mean()),'snr_min':float(d.snr_db.min()),'snr_max':float(d.snr_db.max()),'snr_mean':float(d.snr_db.mean()),'max_cr_rounding_error':float((d.requested_cr-d.actual_cr).abs().max())})
        except (pd.errors.EmptyDataError,pd.errors.ParserError):pass
    p=root/'checkpoints/train_log.csv'
    if p.exists():
        try:
            d=pd.read_csv(p);fig,ax=plt.subplots(2,2,figsize=(10,6));
            for a,n in zip(ax.flat,('d','g','g_rec','g_prg')):
                z=d[['step',n]].dropna();a.plot(z.step,z[n].rolling(min(100,max(1,len(z)//10)),min_periods=1).mean());a.set(xlabel='D updates',ylabel=n);a.grid(alpha=.2)
            fig.tight_layout();savefig(fig,out/'training_loss')
        except (pd.errors.EmptyDataError,pd.errors.ParserError):pass
    p=list((root/'train_monitor').glob('step_*/*.csv'))
    if p:
        d=pd.concat([pd.read_csv(x) for x in p],ignore_index=True);a=d[d.target=='Identity'].groupby('step')[['psnr_db','ssim','lpips']].mean();b=d[d.target!='Identity'].groupby('step')[['accuracy_pct']].mean();q=a.join(b).reset_index();atomic_frame(out/'monitor_summary.csv',q);fig,ax=plt.subplots(2,2,figsize=(10,6));
        for aa,n in zip(ax.flat,('psnr_db','ssim','lpips','accuracy_pct')):aa.plot(q.step,q[n],'o-');aa.set(xlabel='D updates (train monitor, not test)',ylabel=n);aa.grid(alpha=.2)
        fig.tight_layout();savefig(fig,out/'monitor_curves')
    print('Live report:',out,flush=True)

def release(root):
    root=Path(root);c=read(root/'config.json');w=root/'weights_release';w.mkdir(exist_ok=True);rows=[]
    for src,name,kind in [('checkpoints/final_gen.pt','mascn_variable_final.pt','generator'),('checkpoints/final_disc.pt','mascn_discriminator_final.pt','discriminator'),('classifier/best.pt','independent_evaluator_best.pt','classifier')]:
        ck=load(root/src);dest=w/name;save(dest,{'model':ck['model'],'step':ck['step'],'architecture':{'kind':kind,'width':c['width'],'blocks':c['blocks'],'max_bottleneck_real_channels':96,'image_size':128,'attribute_order':list(ATTRS)},'source_sha256':sha(root/src)})
        rows.append({'file':str(dest.relative_to(root)),'kind':kind,'step':ck['step'],'bytes':dest.stat().st_size,'sha256':sha(dest),'source_sha256':sha(root/src)})
    atomic_frame(root/'checkpoint_manifest.csv',pd.DataFrame(rows))

def archive(root,name,paths):
    root=Path(root);out=root/name;tmp=out.with_name(out.name+'.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(set(paths)):
            if p.is_file():z.write(p,p.relative_to(root))
    os.replace(tmp,out);print('ZIP',out,out.stat().st_size,flush=True)

def report(root):
    root=Path(root);c=read(root/'config.json');live(root);frames=[]
    for snr in c['eval_snrs']:
        d=root/'evaluation'/f'snr_{snr}'
        if not (d/'COMPLETE.json').exists():raise RuntimeError(f'Missing evaluation completion {d}')
        md=read(d/'manifest.json');assert md['config']==c and md['generator_sha256']==sha(root/'checkpoints/final_gen.pt') and md['classifier_sha256']==sha(root/'classifier/best.pt')
        files=sorted(d.glob('cr_*.csv.gz'));expected=1 if c['pilot'] else 9
        assert len(files)==expected
        for p in files:
            a=pd.read_csv(p);assert len(a)==len(md['test_ids'])*c['repeats']*5;assert a.snr_db.eq(snr).all();assert set(a.id)==set(md['test_ids']);frames.append(a)
    f=pd.concat(frames,ignore_index=True);assert not f.duplicated(['requested_cr','snr_db','id','repeat','target']).any();out=root/'paper_figures';out.mkdir(exist_ok=True)
    keys=['requested_cr','actual_cr','k','snr_db','target'];rows=[]
    for protocol,z in [('all_random_test',f),('balanced_seven_source_groups',f[f.balanced_source!='not_balanced'])]:
        if z.empty:continue
        for key,g in z.groupby(keys):
            r=dict(zip(keys,key));r.update(protocol=protocol,n_images=g.id.nunique(),n_draws=len(g),n_repeats=g.repeat.nunique(),changed_n=int(g.changed.sum()));r.update({k:g[k].mean() for k in METRICS});rows.append(r)
    a=pd.DataFrame(rows);atomic_frame(out/'metrics.csv',a);grouped=f.groupby(keys+['balanced_source'],as_index=False)[list(METRICS)].mean();atomic_frame(out/'by_source.csv',grouped)
    plots(root,a,out);s=[]
    for p,g in a.groupby('protocol'):
        i=g[g.target=='Identity'];e=g[g.target!='Identity'];s.append({'protocol':p,'psnr_db':i.psnr_db.mean(),'ssim':i.ssim.mean(),'lpips':i.lpips.mean(),'identity_all5_accuracy_pct':i.accuracy_pct.mean(),'target_accuracy_pct':e.accuracy_pct.mean(),'changed_only_pct':e.changed_only_pct.mean(),'preserve_pct':e.preserve_pct.mean(),'cells':len(i)})
    atomic_frame(out/'summary.csv',pd.DataFrame(s));release(root)
    # Archive only evaluation evidence, never weights, raw cache or source JPEGs.
    metrics=[root/'config.json',root/'PREFLIGHT.json',root/'cache/READY.json',root/'cache/split.json',root/'checkpoint_manifest.csv']
    for name in ('checkpoints','classifier','evaluation','paper_figures','live_report','train_monitor','status'):
        metrics.extend(p for p in (root/name).rglob('*') if p.is_file() and (p.suffix in ('.csv','.json','.gz')))
    atomic_json(out/'report_manifest.json',{'evaluation_rows':len(f),'evaluation_cells':int(f[['requested_cr','snr_db']].drop_duplicates().shape[0]),'test_n':int(f.id.nunique()),'noise_repeats':c['repeats'],'balanced_source_n':int(f[f.balanced_source!='not_balanced'].id.nunique()),'generator_sha256':sha(root/'checkpoints/final_gen.pt'),'classifier_sha256':sha(root/'classifier/best.pt'),'protocol':'final checkpoint; no test-based model selection'})
    metrics.append(out/'report_manifest.json');metrics.extend(p for p in (root/'environment').glob('*') if p.is_file());archive(root,'review_metrics.zip',metrics)
    archive(root,'review_figures.zip',[p for d in ('paper_figures','live_report') for p in (root/d).rglob('*') if p.suffix in ('.png','.pdf','.csv')])
    if c['private_images']:archive(root,'review_private_images.zip',[p for d in ('evaluation','train_monitor') for p in (root/d).rglob('*.png')])
    atomic_json(root/'RUN_COMPLETE.json',{'version':VERSION,'all_complete':True,'d_updates':read(root/'checkpoints/COMPLETE.json')['d_updates'],'evaluation_cells':sum(read(root/'evaluation'/f'snr_{s}'/'COMPLETE.json')['cells'] for s in c['eval_snrs']),'evaluation_rows':len(f),'source_code_sha256':c['code_sha'],'warning':'Single training seed; technical noise repeats; reconstructed prefix implementation; no comparison with mismatched earlier protocols.'})
    print('ALL COMPLETE: True',flush=True)
