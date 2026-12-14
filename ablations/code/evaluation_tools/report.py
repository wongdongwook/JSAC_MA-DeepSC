"""Evidence-first plots. No interpolation across nonmatching physical rates or protocols."""
from common import *
import argparse,math,shutil,zipfile
import numpy as np,pandas as pd
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
plt.rcParams.update({'font.size':10,'axes.titlesize':10,'axes.labelsize':10,'legend.fontsize':8,'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':170})
METRICS={'psnr_db':'Identity PSNR (dB)','ssim':'Identity SSIM','lpips':'Identity LPIPS','accuracy_pct':'Target accuracy (%)','changed_only_pct':'Changed-only accuracy (%)','preserve_pct':'Preserved attributes (%)','payload_ber':'Constellation/payload BER','tx_energy':'Measured TX energy'}
LABELS={'MASCN':'MASCN','MDAN':'MDAN + DeepJSCC-V','CycleGAN (DA)':'CycleGAN + DeepJSCC-V','DeepJSCC-V (no DA)':'DeepJSCC-V (no DA)','DeepJSCC-V (Retrained)':'DeepJSCC-V (Retrained; native ref.)','analog_frozen':'Analog (280k frozen)','analog_joint':'Analog + Joint FT','q16_neural':'Q16 Neural','q64_neural':'Q64 Neural','q128_neural':'Q128 Neural','q256_neural':'Q256 Neural','q64_app':'Q64 APP','cross_app':'Q64 Neural-trained / APP RX','qam_hard':'QAM Hard','learned_hard':'Learned Hard','qam_soft':'QAM Soft','learned_soft':'Learned Soft','learned_soft_rx':'Learned Soft + RX FT','analog_matched':'Analog (equal symbols)','quant_only':'Quantization only (no channel)','03_no_task':'No Task','06_frozen_curriculum':'Frozen Curriculum','jscc_noda':'JSCC (no DA)','separate_mdan_jscc':'Separate MDAN + JSCC','awgn':'Native AWGN','zero':'Sionna zero-shot','adapted':'Sionna adapted'}
# Stable categorical colors and different markers, line styles. Avoid attributing native reference as a translator.
COLORS={'MASCN':'#0072B2','MDAN':'#009E73','CycleGAN (DA)':'#D55E00','DeepJSCC-V (no DA)':'#CC79A7','DeepJSCC-V (Retrained)':'#666666','analog_frozen':'#0072B2','analog_joint':'#E69F00','q16_neural':'#9467bd','q64_neural':'#777777','q128_neural':'#D55E00','q256_neural':'#8c564b','q64_app':'#CC79A7','cross_app':'#009E73','awgn':'#0072B2','zero':'#999999','adapted':'#D55E00'}
MARKERS=['o','s','^','D','v','P','X','<','>','*'];STYLES=['-','--','-.',':']

def save(fig,p):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);fig.savefig(p.with_suffix('.png'),bbox_inches='tight',dpi=180);fig.savefig(p.with_suffix('.pdf'),bbox_inches='tight');plt.close(fig)
def label(k):return LABELS.get(k,k)
def prep(d):
 d=d.copy();
 if 'actual_cbr' not in d:
  if 'cbr' not in d:raise ValueError('No actual CBR column; cannot relabel nominal CR as CBR')
  d['actual_cbr']=d.cbr
 if 'series' not in d:d['series']=d.method
 if 'protocol' in d and 'all' in set(d.protocol):d=d[d.protocol=='all']
 d['actual_cbr']=d.actual_cbr.round(9);return d

def metric_data(d,metric):
 if metric not in d:return pd.DataFrame()
 # Never apply reconstruction metrics to unpaired domain edits.
 if metric in ('psnr_db','ssim','lpips','payload_ber','tx_energy'):q=d[d.target=='Identity'].copy()
 else:q=d[d.target!='Identity'].copy()
 q=q[q[metric].notna()].copy();return q

def style(k,i):return dict(color=COLORS.get(k,plt.get_cmap('tab10')(i%10)),marker=MARKERS[i%len(MARKERS)],linestyle='--' if k=='DeepJSCC-V (Retrained)' or 'quant_only' in k else STYLES[(i//10)%4],markersize=3,linewidth=1.5)

def plot_study(d,out,title,paper=False):
 out=Path(out);out.mkdir(parents=True,exist_ok=True);d=prep(d);names=list(dict.fromkeys(d.series));
 for metric in METRICS:
  q=metric_data(d,metric)
  if q.empty:continue
  # Native-target reference intentionally uses different source protocol; label as such.
  for axis in ('snr','cbr'):
   # Paper fixed-CR methods do not necessarily have common actual CBR. SNR plot at nominal CR is labeled.
   fix='cr' if axis=='snr' and paper and 'cr' in q and not q.get('prefix_ood',pd.Series(False,index=q.index)).any() else 'actual_cbr' if axis=='snr' else 'snr_db';x='snr_db' if axis=='snr' else 'actual_cbr'
   values=sorted(q[fix].dropna().unique());
   if not values:continue
   if axis=='snr':
    if fix=='cr':pick=[v for v in (.2,.7) if v in values] or [values[0],values[-1]]
    else:pick=list(dict.fromkeys([values[0],values[len(values)//2],values[-1]])); preferred=[v for v in values if any(abs(v-t)<1e-7 for t in (.002604167,.041666667,.34375))];pick=preferred if len(preferred)>=2 else pick
   else:pick=[v for v in (-6,-3,0,3,10,18) if v in values] or values[:6]
   fig,axs=plt.subplots(1,len(pick),figsize=(4.2*len(pick),3.7),squeeze=False,sharey=True);axes=axs.ravel();handles={};raw=[]
   for ax,v in zip(axes,pick):
    w=q[np.isclose(q[fix],v,atol=1e-10,rtol=0)]
    for i,k in enumerate(names):
     z=w[w.series==k].groupby(x,as_index=False)[metric].mean().sort_values(x)
     if z.empty:continue
     # No-channel control should not be interpreted as a noisy digital transmission.
     kw=style(k,i);h,=ax.plot(z[x],z[metric],label=label(k),**kw);handles[label(k)]=h;z['series']=k;z['fixed_axis']=fix;z['fixed_value']=v;raw.append(z)
    ax.set_title(('Nominal CR' if fix=='cr' else 'Actual CBR' if fix=='actual_cbr' else 'Recorded SNR')+f' = {v:.5g}'+(' dB' if fix=='snr_db' else ''));ax.set_xlabel('Recorded SNR / Es/N0 (dB)' if axis=='snr' else 'Actual complex uses / RGB value');ax.grid(alpha=.22)
    if axis=='cbr' and (w.actual_cbr>0).all():ax.set_xscale('log')
    if metric in ('accuracy_pct','changed_only_pct','preserve_pct'):ax.set_ylim(0,101)
   axes[0].set_ylabel(METRICS[metric]);fig.suptitle(title,fontsize=12);fig.legend(list(handles.values()),list(handles),loc='lower center',ncol=min(4,max(1,len(handles))),frameon=False);fig.tight_layout(rect=(0,.16,1,.91));save(fig,out/f'{axis}_{metric}')
   if raw:atomic_csv(out/f'{axis}_{metric}_source.csv',pd.concat(raw,ignore_index=True))
 if paper and 'cr' in d and not d.get('prefix_ood',pd.Series(False,index=d.index)).any():
  q=metric_data(d,'accuracy_pct');targets=list(q.target.unique());snrs=sorted(q.snr_db.unique());fig,axs=plt.subplots(len(targets),len(snrs),figsize=(4*len(snrs),2.9*len(targets)),squeeze=False,sharex=True,sharey=True);hs={}
  for i,t in enumerate(targets):
   for j,s in enumerate(snrs):
    ax=axs[i,j]
    for kidx,k in enumerate(names):
     w=q[(q.series==k)&(q.target==t)&(q.snr_db==s)].groupby('cr',as_index=False).accuracy_pct.mean();
     if len(w):h,=ax.plot(w.cr,w.accuracy_pct,label=label(k),**style(k,kidx));hs[label(k)]=h
    ax.set_title(f'{t} | {s:g} dB');ax.set_ylim(0,101);ax.grid(alpha=.2)
    if i==len(targets)-1:ax.set_xlabel('Nominal CR')
    if j==0:ax.set_ylabel('Accuracy (%)')
  fig.suptitle('JSAC-style task reproduction (native reference separately labeled)',fontsize=12);fig.legend(hs.values(),hs.keys(),loc='lower center',ncol=3,frameon=False);fig.tight_layout(rect=(0,.06,1,.96));save(fig,out/'paper_style_accuracy')


def constellation(history,out):
 out=Path(out);out.mkdir(parents=True,exist_ok=True);jobs=['q16_neural','q64_neural','q128_neural','q256_neural','q64_app'];fig,axs=plt.subplots(len(jobs),4,figsize=(11.2,2.4*len(jobs)),squeeze=False);rows=[];coords=[]
 for i,j in enumerate(jobs):
  p=Path(history)/'checkpoints_meta'/j;sel=read(p/'selection.json')['step'];steps=[0,sel,120000];a=[]
  for st in steps:
   f=p/f'constellation_{st:06d}.csv';x=pd.read_csv(f).sort_values('index');assert list(x['index'])==list(range(len(x))) and len(x)==int(j.split('_')[0][1:]);a.append(x[['I','Q']].to_numpy());x['job']=j;x['step']=st;coords.append(x)
  lim=max(np.abs(np.concatenate(a)).max()*1.15,.1)
  for k,(st,z) in enumerate(zip(steps,a)):
   ds=np.linalg.norm(z[:,None,:]-z[None,:,:],axis=-1);np.fill_diagonal(ds,np.inf);nn=ds.min(1);rows.append({'job':j,'checkpoint_policy':('initial','selected','latest')[k],'step':st,'Q':len(z),'minimum_pairwise_distance':float(nn.min()),'median_nearest_neighbor':float(np.median(nn)),'rms_displacement_from_0k':float(np.sqrt(np.mean(np.sum((z-a[0])**2,axis=1)))),'mean_uniform_point_power':float(np.mean((z*z).sum(1))),'max_point_power':float(np.max((z*z).sum(1))),'note':'Unscaled saved coordinates; not empirical TX usage probabilities.'});axs[i,k].scatter(z[:,0],z[:,1],s=10 if len(z)<100 else 5,color='#0072B2');axs[i,k].set_title(('0k','Selected','120k')[k]+f' ({st//1000}k)')
  ax=axs[i,3];ax.scatter(a[0][:,0],a[0][:,1],s=7,facecolors='none',edgecolors='#777777',label='0k');ax.scatter(a[2][:,0],a[2][:,1],s=6,c='#D55E00',label='120k');ax.set_title('0k / 120k overlay');
  if i==0:ax.legend(loc='upper right',fontsize=7)
  for ax in axs[i]:ax.axhline(0,c='0.8',lw=.5);ax.axvline(0,c='0.8',lw=.5);ax.set(xlim=(-lim,lim),ylim=(-lim,lim),aspect='equal',xlabel='I');ax.grid(alpha=.12)
  axs[i,0].set_ylabel(label(j)+'\nQ axis')
 fig.suptitle('Saved trainable constellation coordinates (not synthesized QAM)',fontsize=13);fig.tight_layout(rect=(0,0,1,.97));save(fig,out/'constellation_0k_selected_120k_overlay');atomic_csv(out/'constellation_coordinates.csv',pd.concat(coords,ignore_index=True).drop_duplicates());atomic_csv(out/'minimum_pairwise_distance.csv',pd.DataFrame(rows))


def combined_panels(hist,out):
 # Visually integrated, but intentionally separate protocol families. Same CBR/SNR labels
 # are not sufficient to prove matched noise, power, sample IDs or evaluator identity.
 specs=[('channel_transfer','Native AWGN / Sionna flat transfer'),('uncoded_soft','Sionna uncoded scalar quantization'),('direct_120k_latest','Sionna finite alphabet, 120k')];sets=[]
 for name,title in specs:
  p=Path(hist)/name/'metrics.csv'
  if not p.exists():continue
  d=prep(pd.read_csv(p));
  if name=='channel_transfer':d=d[(d.channel=='flat')&(d.source_model=='Reconstruction-first')].copy();d['series']=d.variant
  sets.append((name,title,d))
 if not sets:return
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 for metric in ('psnr_db','accuracy_pct','ssim','lpips'):
  # Choose two exactly present rates in every study, never interpolate or use nominal CR.
  qs=[metric_data(d,metric) for _,_,d in sets];common=set(qs[0].actual_cbr)
  for q in qs[1:]:common&=set(q.actual_cbr)
  if not common:continue
  rates=sorted(common);pick=list(dict.fromkeys([rates[0],rates[-1]]));fig,axs=plt.subplots(len(pick),len(sets),figsize=(4.3*len(sets),3.4*len(pick)),squeeze=False,sharey='row');raw=[]
  for i,rate in enumerate(pick):
   for j,((name,title,d),q) in enumerate(zip(sets,qs)):
    ax=axs[i,j];w=q[q.actual_cbr==rate]
    for kidx,(k,z) in enumerate(w.groupby('series')):
     z=z.groupby('snr_db',as_index=False)[metric].mean();ax.plot(z.snr_db,z[metric],label=label(k),**style(k,kidx));z['series']=k;z['study']=name;z['actual_cbr']=rate;raw.append(z)
    ax.set_title(title+f'\nCBR = {rate:.5f}');ax.set_xlabel('Recorded SNR (dB)');ax.grid(alpha=.2);ax.legend(fontsize=7,loc='best')
    if j==0:ax.set_ylabel(METRICS[metric]);
    if metric=='accuracy_pct':ax.set_ylim(0,101)
  fig.suptitle('Historical comparison by protocol (not a matched-head-to-head claim)',fontsize=12);fig.tight_layout(rect=(0,0,1,.94));save(fig,out/f'combined_snr_{metric}');atomic_csv(out/f'combined_snr_{metric}_source.csv',pd.concat(raw,ignore_index=True))
 atomic_json(out/'protocol_notes.json',{'comparison':'Panels use exact overlapping actual CBR only. Each study retains recorded SNR/noise convention, test/evaluator and checkpoint policy. No across-study paired claim. Transfer is fading vs native AWGN, not same-channel equivalence.','require_for_overlay':['same dataset/test IDs','same target construction and classifier','same physical complex channel uses','same Es/N0 definition and measured TX power','same source model and policy']})


def direct_panels(base,out):
 # Use only actual previews produced for explicitly identical test ID/condition by original worker.
 roots={j:Path(base)/j for j in DIRECT_JOBS};ready=[j for j,p in roots.items() if (p/'manifest.json').exists()];
 if not ready:return
 manifests=[read(roots[j]/'manifest.json') for j in ready];assert len({digest(m['panel_ids']) for m in manifests})==1,'Different sample IDs; no paired grids'
 records=[];tables=[]
 for j in ready:
  p=roots[j]/'sample_metrics.csv.gz'
  if p.exists():tables.append(pd.read_csv(p))
 if not tables:return
 d=pd.concat(tables,ignore_index=True);out=Path(out);out.mkdir(parents=True,exist_ok=True);atomic_csv(out/'all_sample_metrics.csv.gz',d)
 # Classify examples with predeclared reference, not choosing weights on test.
 q=d[(d.job=='q256_neural')&(d.checkpoint=='latest')&(d['mode']=='joint')&(d.target=='Identity')&(d.units==1)&(d.snr_db==3)].sort_values(['psnr_db','sample_id']);ids=manifests[0]['panel_ids'];pick=[(ids[0],'representative')]
 if len(q):pick += [(int(q.iloc[round((len(q)-1)*f)].sample_id),lab) for f,lab in ((.9,'high_quality'),(.5,'median_quality'),(.1,'low_quality'))]
 t=d[(d.job=='q256_neural')&(d.checkpoint=='latest')&(d['mode']=='joint')&(d.target!='Identity')&(d.units==1)&(d.snr_db==3)].groupby('sample_id').accuracy_pct.mean()
 for group,l in [(t[t==100],'low_cbr_success'),(t[t<100],'failure')]:
  if len(group):pick.append((int(group.sort_index().index[0]),l))
 for i,category in pick:
  for policy in ('latest','selected'):
   for u,s in [(1,-6),(1,3),(16,3),(132,18)]:
    previews=[]
    for j in ready:
     modes=['joint']+(['analog_frozen'] if j=='analog_joint' else ['cross_app'] if j=='q64_neural' else [])
     for mode in modes:
      pol='latest' if mode=='analog_frozen' else policy;p=roots[j]/'sample_review'/pol/mode/f'id{i:05d}'/f'u{u:03d}_s{s:+g}'/'previews';files=list(p.glob('*.jpg'))+list(p.glob('*.png'))
      if len(files)==1:previews.append((label(j if mode=='joint' else mode),files[0]))
    if len(previews)<2:continue
    fig,axs=plt.subplots(len(previews),1,figsize=(12,2.5*len(previews)),squeeze=False)
    for ax,(name,p) in zip(axs.ravel(),previews):ax.imshow(plt.imread(p));ax.set_title(name,fontsize=10);ax.axis('off')
    fig.suptitle(f'{policy} | test ID {i} | CBR={u/384:.6f} | Es/N0={s} dB');fig.tight_layout(rect=(0,0,1,.96));dest=out/category/f'{policy}_id{i:05d}_u{u:03d}_s{s:+g}';save(fig,dest);records.append({'id':i,'category':category,'checkpoint':policy,'units':u,'snr':s,'methods':[x[0] for x in previews],'path':str(dest.relative_to(out))+'.png'})
 atomic_json(out/'selected_samples.json',{'panels':records,'sample_ids':ids,'note':'Original preview grids rendered for same sample IDs; 1 repeat default; not used to select checkpoint.'})


def usage_report(base,out):
 frames=[pd.read_csv(p) for p in Path(base).glob('*/symbol_usage_summary.csv')];out=Path(out);out.mkdir(parents=True,exist_ok=True)
 if not frames:return
 d=pd.concat(frames,ignore_index=True);atomic_csv(out/'effective_codebook_size.csv',d)
 for u in sorted(d.units.unique()):
  q=d[d.units==u];fig,axs=plt.subplots(1,3,figsize=(11,3.5),squeeze=False)
  for ax,(ck,z) in zip(axs.ravel(),q.groupby('checkpoint',sort=False)):
   for idx,(j,w) in enumerate(z.groupby('job')):ax.plot(w.snr_db,w.q_eff/w.Q,label=label(j),**style(j,idx))
   ax.set(title=ck,xlabel='Es/N0 (dB)',ylabel='Qeff / Q',ylim=(0,1.02));ax.grid(alpha=.2);ax.legend(fontsize=7)
  fig.tight_layout();save(fig,out/f'effective_codebook_u{u:03d}')
 for j in sorted(d.job.unique()):
  root=Path(base)/j;fig,axs=plt.subplots(3,3,figsize=(11,7),squeeze=False)
  for row,ck in enumerate(('initial','selected','latest')):
   for col,u in enumerate((1,16,132)):
    ax=axs[row,col];p=root/'symbol_usage'/ck/f'u{u:03d}_s+3'/'counts.csv'
    if p.exists():z=pd.read_csv(p);ax.bar(z['index'],z.probability,width=1,color='#0072B2');ax.set_title(f'{ck}, CBR {u/384:.4f}');ax.set_xlabel('Symbol index');ax.set_ylabel('Probability')
    else:ax.set_title('Not verified');ax.axis('off')
  fig.tight_layout();save(fig,out/f'symbol_usage_histogram_{j}')


def report(workspace,out,hist=None):
 out=Path(out);hist=Path(hist or HERE/'historical');dest=out/'figures';dest.mkdir(parents=True,exist_ok=True)
 for p in sorted(hist.glob('*/metrics.csv')):
  study=p.parent.name;d=pd.read_csv(p);sub=dest/study
  if study=='channel_transfer':
   for (channel,source),z in d.groupby(['channel','source_model']):plot_study(z.assign(series=z.variant),sub/slug(channel)/slug(source),f'{source} | {channel}: native vs transfer')
  elif study=='coded_ldpc':
   for (source,bits),z in d.groupby(['source_model','modulation_bits'],dropna=False):plot_study(z,sub/slug(source)/slug(f'mod_bits_{bits}'),source+f' | LDPC bridge, modulation label bits={bits}')
  else:plot_study(d,sub,study.replace('_',' '))
 if (hist/'direct_120k_latest/checkpoints_meta').is_dir():constellation(hist/'direct_120k_latest',dest/'constellation_analysis')
 combined_panels(hist,dest/'combined_comparison')
 # Existing reconstruction-first source report may not be attached here. Read its actual files if present,
 # without trying to infer labels or merge incompatible tables.
 root=Path(workspace)/'runs/celeba_h200_reconstruction_first_v1';seen=set()
 for p in sorted(root.glob('paper_figures/**/*.csv')):
  if p.name not in ('all_metrics.csv','metrics_summary.csv','metrics.csv','metrics_all.csv'):continue
  try:
   d=pd.read_csv(p)
   if not {'target','snr_db','method'}.issubset(d) or not ('actual_cbr' in d or 'cbr' in d):continue
   h=sha(p)
   if h in seen:continue
   seen.add(h);sub=dest/'native_reconstruction_first'/slug(str(p.parent.relative_to(root)));sub.mkdir(parents=True,exist_ok=True);atomic_csv(sub/'original_metrics.csv',d);atomic_json(sub/'provenance.json',{'path':str(p),'sha256':h,'note':'Server source report; retained separately. Check manifest before comparing.'});plot_study(d,sub,'Native reconstruction-first source report')
  except Exception as e:print('Native table not plotted:',p,e,flush=True)
 for job in ('digits_paper','celeba_paper','digits_extreme'):
  p=out/job/'metrics.csv'
  if p.exists():plot_study(pd.read_csv(p),dest/job,job.replace('_',' '),paper=True)
 direct_panels(out/'direct',dest/'direct_qualitative_review');usage_report(out/'direct',dest/'constellation_usage')
 print('Reports:',dest,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--workspace',default='~/sclee/JSAC');p.add_argument('--out',required=True);p.add_argument('--history');a=p.parse_args();report(Path(a.workspace).expanduser(),a.out,a.history)
