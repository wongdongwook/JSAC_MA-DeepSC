"""Read-only parent checkpoint migration. The v1 package/data are never edited."""
import shutil,fcntl,os
from pathlib import Path
from joint_common import *

FILES=('initial.pt','latest.pt','selected.pt')

def parent_info(parent):
    parent=Path(parent).resolve();c=read(parent/'config.json')
    if c.get('version')!=PARENT_VERSION or c.get('steps')!=40000 or c.get('code_sha')!=PARENT_CODE_SHA:
        raise RuntimeError('Expected exact completed 40k PADC Direct v1 run')
    if not read(parent/'PREFLIGHT.json')['passed']:raise RuntimeError('Parent preflight failed')
    hashes={}
    for j in JOBS:
        p=parent/j;done=read(p/'FIT_COMPLETE.json')
        if done['trained_steps']!=c['steps']:raise RuntimeError(f'Parent incomplete: {j}')
        for n in FILES:hashes[f'{j}/{n}']=sha(p/n)
        for n in ('validation_manifest.json','selection.json','FIT_COMPLETE.json'):hashes[f'{j}/{n}']=sha(p/n)
    return c,hashes

def make_config(parent,root,steps):
    old,hashes=parent_info(parent)
    if steps<=old['steps']:raise ValueError('New cumulative steps must exceed 40000')
    return {**old,'version':VERSION,'steps':steps,'code_sha':code_hash(Path(__file__).parent),'parent_run':str(Path(parent).resolve()),'parent_steps':old['steps'],'parent_code_sha':old['code_sha'],'parent_config_sha':sha(Path(parent)/'config.json'),'parent_files':hashes}

def migrate(root,c,old=None):
    root=Path(root);parent=Path(c['parent_run']);old=old or read(parent/'config.json')
    if sha(parent/'config.json')!=c['parent_config_sha']:raise RuntimeError('Parent config changed')
    # Completed markers live only in the new run. Never replace migrated progress.
    for j in JOBS:
        dest=root/j;src=parent/j
        if (dest/'MIGRATED.json').is_file():
            m=read(dest/'MIGRATED.json');assert m['parent_config_sha']==c['parent_config_sha'] and m['parent_latest_sha']==c['parent_files'][f'{j}/latest.pt'];continue
        if dest.exists():raise RuntimeError(f'Unexpected unmarked destination {dest}; use a new output')
        tmp=root/f'.migrate-{j}'
        if tmp.exists():shutil.rmtree(tmp) # only incomplete staging directory, not source
        tmp.mkdir()
        for n in (*FILES,'validation_manifest.json','selection.json','FIT_COMPLETE.json'):
            assert sha(src/n)==c['parent_files'][f'{j}/{n}'],f'Parent file changed {src/n}'
        sig={'config':old,'job':j,'sionna':'2.2.0','source_g':280000};newsig={**sig,'config':c}
        complete=read(src/'FIT_COMPLETE.json');selection=read(src/'selection.json')
        for n in FILES:
            ck=load(src/n);assert ck['signature']==sig,(j,n,'signature mismatch')
            expected={'initial.pt':0,'latest.pt':c['parent_steps'],'selected.pt':complete['selected_step']}[n]
            assert ck['step']==expected,(j,n,ck['step'],expected)
            if n=='latest.pt':
                assert 'optimizer' in ck and ck['optimizer']['state'] and ck['history'][-1]['step']==expected
                assert ck['history'][0]['step']==0
                elapsed=ck['elapsed'];atomic_csv(tmp/'history.csv',ck['history']);atomic_csv(tmp/'train_loss.csv',ck['losses'])
                save(tmp/f'milestone_{expected:06d}.pt',{'signature':newsig,'step':expected,'model':ck['model'],'calibration':ck['calibration'],'score':ck['history'][-1]['score']})
            if n=='selected.pt':assert ck['step']==selection['step'] and ck['score']==selection['score']
            ck['signature']=newsig;save(tmp/n,ck);del ck
        vm=read(src/'validation_manifest.json');assert vm['signature']==sig;vm['signature']=newsig;atomic_json(tmp/'validation_manifest.json',vm)
        atomic_json(tmp/'selection.json',selection)
        for pat in ('val_*.csv','calibration_*.json','constellation_*.csv','warmup.csv'):
            for f in src.glob(pat):shutil.copy2(f,tmp/f.name)
        # Old validation CSVs and history remain; only new previews are generated.
        atomic_json(tmp/'status.json',{'state':'ready/continued','step':c['parent_steps'],'target':c['steps'],'selected_step':selection['step'],'elapsed_training_seconds':elapsed,'updates_per_second':c['parent_steps']/max(elapsed,1e-9)})
        atomic_json(tmp/'MIGRATED.json',{'parent_config_sha':c['parent_config_sha'],'parent_latest_sha':c['parent_files'][f'{j}/latest.pt'],'from_step':c['parent_steps'],'previous_selected_step':selection['step'],'optimizer_restored':True,'parent_run':str(parent)})
        os.replace(tmp,dest);print('MIGRATED',j,'from',c['parent_steps'],'selected',selection['step'],flush=True)
