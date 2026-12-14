"""Import only observed numeric results, provenance and coordinates. No inferred metrics."""
from common import *
import argparse,zipfile,shutil
import pandas as pd

SPECS={
 'early_variable':('paper_figures.zip','paper_figures/metrics_summary.csv','paper_figures/report_manifest.json'),
 'channel_transfer':('MADeepSC_Sionna_review_compact.zip','paper_figures/metrics.csv','paper_figures/manifest.json'),
 'coded_ldpc':('sionna_autoencoder_metrics.zip','paper_figures/test_n2000_r3/metrics_all.csv','paper_figures/test_n2000_r3/report_manifest.json'),
 'uncoded_soft':('sionna_uncoded_results.zip','paper_figures/test_n2000_r3/all_metrics.csv','paper_figures/test_n2000_r3/report_status.json'),
 'direct_40k_selected':('padc_direct_results.zip','paper_figures/test_n0256_r1_selected/all_metrics.csv','paper_figures/test_n0256_r1_selected/report_status.json'),
 'direct_120k_selected':('padc_long_metrics.zip','paper_figures/test_n2000_r3_selected_dense/all_metrics.csv','paper_figures/test_n2000_r3_selected_dense/report_status.json'),
 'direct_120k_latest':('padc_long_metrics.zip','paper_figures/test_n2000_r3_latest_dense/all_metrics.csv','paper_figures/test_n2000_r3_latest_dense/report_status.json')}

def import_archives(src,out):
 src=Path(src);out=Path(out);out.mkdir(parents=True,exist_ok=True);states={}
 for study,(name,table,manifest) in SPECS.items():
  p=src/name;dst=out/study;dst.mkdir(exist_ok=True)
  if not p.is_file():states[study]='MISSING archive';continue
  with zipfile.ZipFile(p) as z:
   names=set(z.namelist());assert table in names and manifest in names
   for fn,new in [(table,'metrics.csv'),(manifest,'report_manifest.json'),('config.json','source_config.json')]:
    if fn in names:(dst/new).write_bytes(z.read(fn))
   d=pd.read_csv(dst/'metrics.csv');states[study]={'rows':len(d),'source_archive':name,'table':table,'archive_sha256':sha(p),'table_sha256':sha(dst/'metrics.csv')}
   atomic_json(dst/'provenance.json',states[study]);base=table.rsplit('/',1)[0]
   for fn in names:
    if fn.startswith(base+'/') and fn.count('/')==base.count('/')+1 and fn.endswith(('.csv','.json')) and fn not in (table,manifest):
     (dst/Path(fn).name).write_bytes(z.read(fn))
   if study.startswith('direct_120k'):
    for j in DIRECT_JOBS:
     folder=dst/'checkpoints_meta'/j;folder.mkdir(parents=True,exist_ok=True)
     for fn in names:
      if fn.startswith(j+'/') and fn.count('/')==1 and (Path(fn).name.startswith(('constellation_','calibration_')) or Path(fn).name in ('selection.json','history.csv','FIT_COMPLETE.json','MIGRATED.json','validation_manifest.json')):
       (folder/Path(fn).name).write_bytes(z.read(fn))
     # preserve manifest IDs and checkpoint signatures for later protocol verification
     for policy in ('latest','selected'):
      n=f'{j}/test_n2000_r3_{policy}_dense/manifest.json'
      if n in names:(folder/f'test_{policy}_manifest.json').write_bytes(z.read(n))
 atomic_json(out/'import_status.json',states);return states

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--archives',required=True);p.add_argument('--out',required=True);a=p.parse_args();print(import_archives(a.archives,a.out))
