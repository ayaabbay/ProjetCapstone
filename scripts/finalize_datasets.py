"""Targeted checks around existing prepared views; no conversion or learning.

Use a NEW output directory. Optional before-snapshot belongs to this run only;
never reuse it to claim integrity of another historical snapshot.
"""
from __future__ import annotations
import argparse
import base64
import csv
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.data.common import require_local, sha256, write_json, check_disk_space

EXPECTED_EDITS={
    '.gitignore','README.md','requirements.txt','scripts/check_git_safety.py',
    'src/data/robin_psg_experimental.py','reports/phase4/syrip/v1/dataset_view.py',
    'reports/phase4/syrip/v1/prepare_view.py','reports/phase4/syrip/v1/tests/test_preparation.py',
}


def metadata(p):
    s=p.stat()
    return dict(size=s.st_size,mtime_ns=s.st_mtime_ns,flags=getattr(s,'st_flags',0),blocks=s.st_blocks)


def preservation(snapshot):
    require_local(snapshot);before=json.loads(snapshot.read_text())
    problems=[];allocation=[];edits=[];same=0;meta_only=0
    for r in before['originals']:
        p=ROOT/r['path']
        if not p.is_file():problems.append({'path':r['path'],'issue':'missing original'});continue
        current=metadata(p)
        if any(current[k]!=r[k]for k in ['size','mtime_ns','flags']):
            problems.append({'path':r['path'],'issue':'original metadata/residency changed','before':r,'after':current})
        if current['blocks']!=r['blocks']:allocation.append({'path':r['path'],'delta_bytes':(current['blocks']-r['blocks'])*512})
    for r in before['artifacts']:
        p=ROOT/r['path']
        if not p.is_file():problems.append({'path':r['path'],'issue':'missing prior artifact'});continue
        s=metadata(p)
        if r['path']in EXPECTED_EDITS:
            if s['flags']&0x40000000:problems.append({'path':r['path'],'issue':'edited file became dataless'})
            else:edits.append({'path':r['path'],'before_sha256':r.get('sha256'),'after_sha256':sha256(p)})
        elif r.get('sha256'):
            if s['flags']&0x40000000 or sha256(p)!=r['sha256']:
                problems.append({'path':r['path'],'issue':'prior artifact content/residency changed'})
            else:same+=1
        else:
            meta_only+=1
            if any(s[k]!=r[k]for k in ['size','mtime_ns','flags']):problems.append({'path':r['path'],'issue':'prior dataless metadata changed'})
    venv_changes=[];venv_timestamp_observations=[]
    # RECORD references from the installed packages allow a targeted content
    # check when an import exposes sub-microsecond timestamp differences.
    # This is not a hash captured before the run, nor a residency proof.
    site=ROOT/'.venv/lib/python3.12/site-packages';records={}
    for record in list(site.glob('scipy-*.dist-info/RECORD'))+list(site.glob('sympy-*.dist-info/RECORD')):
        require_local(record)
        records.update({str((site/name).resolve()):(digest,record) for name,digest,size in csv.reader(record.open()) if digest})
    for r in before['venv']:
        p=ROOT/r['path']
        if not p.is_file():venv_changes.append(r['path']);continue
        s=p.stat()
        if s.st_size==r['size']and s.st_mtime_ns==r['mtime_ns']:continue
        ref=records.get(str(p.resolve()))
        if ref and s.st_size==r['size']and abs(s.st_mtime_ns-r['mtime_ns'])<1000 and not s.st_flags&0x40000000:
            actual=sha256(p);encoded=base64.urlsafe_b64encode(bytes.fromhex(actual)).decode().rstrip('=')
            if ref[0]=='sha256='+encoded:
                venv_timestamp_observations.append({'path':r['path'],'mtime_delta_ns':s.st_mtime_ns-r['mtime_ns'],
                    'size_unchanged':True,'sha256':actual,'matches_installed_RECORD':True,
                    'reference':str(ref[1].relative_to(ROOT))});continue
        venv_changes.append(r['path'])
    return {'snapshot_sha256':sha256(snapshot),'scope':'known source paths by metadata; old local artifacts by SHA; no exhaustive source-content re-audit',
        'originals_checked':len(before['originals']),'prior_artifacts_checked':len(before['artifacts']),
        'prior_artifacts_same_content':same,'prior_artifacts_metadata_only':meta_only,
        'intentional_code_document_edits':edits,'unexpected_changes':problems,
        'original_allocation_observations':allocation,'venv_files_checked':len(before['venv']),
        'venv_changes':venv_changes,'venv_timestamp_observations':venv_timestamp_observations,
        'venv_strict_metadata_unchanged':not venv_changes and not venv_timestamp_observations,
        'venv_residency_initial_flags_captured':False,
        'free_before_bytes':before['free_bytes'],'free_after_bytes':shutil.disk_usage(ROOT).free,
        'passed':not problems and not venv_changes}


def manifests(cfg, output):
    import pandas as pd
    from src.data.phase2c_common import validate_splits
    info={};cross=defaultdict(set);source=[]
    for name,c in cfg['datasets'].items():
        p=ROOT/c['manifest'];require_local(p)
        f=pd.read_csv(p,keep_default_na=False,dtype=str)
        if name=='syrip':
            base=ROOT/'reports/phase2d/v3/syrip_manifest.csv';require_local(base)
            original=pd.read_csv(base,keep_default_na=False,dtype=str)
            validate_splits(original)
            lookup=original.set_index('sample_id')
            for r in f.to_dict('records'):
                old=lookup.loc[r['sample_id']]
                if (r['role'],r['group_id'])!=(old.role,old.group_id):raise ValueError('YOLO role/group changed')
            usable=f.loc[f.status=='included']
            complete=original.loc[original.eligible.str.lower()=='true']
            for r in complete.to_dict('records'):source.append(r)
            info[name]={'source_manifest_sha256':sha256(base),'source_eligible':len(complete),
                        'pilot_roles':f.loc[(f.cohort=='real')&(f.role!='test')].groupby('role').size().to_dict(),
                        'synthetic_scope':'review_required; unchanged numeric view is not semantic clearance'}
        else:
            validate_splits(f);usable=f.loc[f.eligible.str.lower()=='true']
            info[name]={}
        info[name].update({'path':c['manifest'],'sha256':sha256(p),'eligible':len(usable),
                           'roles':usable.groupby('role').size().to_dict()})
        if name=='robin':
            ann=usable.loc[usable.annotations_local.str.lower()=='true']
            info[name]['annotated_roles']=ann.groupby('role').size().to_dict()
            info[name]['missing_txt']=usable.loc[usable.annotations_local.str.lower()!='true','recording'].tolist()
        if name=='mini':
            source.extend(usable.to_dict('records'))
            from src.data.common import dataset_root,is_local,checked_path
            base=dataset_root('MINI-RGBD_web');availability=[]
            for r in usable.to_dict('records'):
                state={k:is_local(checked_path(base,r[k]))for k in ['rgb','depth','joints_2Ddep','joints_3D']}
                availability.append({'sequence':r['sequence'],'frame_id':r['frame_id'],'role':r['role'],
                    **state,'pose_accessible_now':all(state.values())})
            a=pd.DataFrame(availability);a.to_csv(output/'mini_current_availability.csv',index=False)
            info[name]['accessible_pose_now']=int(a.pose_accessible_now.sum())
            info[name]['accessible_rgb_depth_now']=int((a.rgb&a.depth).sum())
            info[name]['availability_scope']='stat only over known v3 paths; original roles preserved'
    # Reuse the established joint MINI/SyRIP provenance/content constraint.
    for r in source:
        for k in ['group_id','sha256','source_sha256','rgb_sha256','pixel_sha256']:
            if r.get(k):cross[('provenance'if k=='group_id'else'content',r[k])].add(r['role'])
    bad=[k for k,v in cross.items()if len(v)>1]
    if bad:raise ValueError(f'Known joint MINI/SyRIP cross-role links: {bad[:3]}')
    info['joint_mini_syrip']={'known_links_no_cross_role':True,'subject_independence_verified':False,
        'near_duplicate_exhaustiveness_claimed':False,'metadata_only':True}
    return info


def equal_tree(a,b):
    import torch
    if torch.is_tensor(a):return torch.equal(a,b)if not a.is_floating_point()else bool(torch.all((a==b)|(torch.isnan(a)&torch.isnan(b))))
    if isinstance(a,dict):return a.keys()==b.keys()and all(equal_tree(a[k],b[k])for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b)and all(equal_tree(x,y)for x,y in zip(a,b))
    return a==b


def shape_tree(data):
    import torch
    return {k:{'shape':list(v.shape),'dtype':str(v.dtype),'finite_values':int(torch.isfinite(v).sum()),
               'elements':v.numel()}for k,v in data.items()if torch.is_tensor(v)}


def batches(output):
    import numpy as np
    import torch
    from src.data.model_inputs import load_dataset,vision_pose_inputs,air_mobilenet_inputs,robin_moment_inputs
    from src.data.phase2c_common import make_loader
    from src.data.syrip_yolo import batch_loader
    torch.set_num_threads(1);torch.manual_seed(2026);np.random.seed(2026)
    result={};mini=None
    for name in ['syrip','mini','face','air','robin']:
        start=time.monotonic();ds=load_dataset(name,'train',limit_records=1,verify_hashes=True)
        loader=batch_loader if name=='syrip'else make_loader
        try:
            a=next(iter(loader(ds,batch_size=1,seed=2026)))
            available_pose=True
        except OSError as error:
            from src.data.common import DataNotLocalError
            if name!='mini' or not isinstance(error,DataNotLocalError):raise
            # Actual residency no longer matches historical v3 eligibility.
            # Reuse existing partial reader; never make a replacement pose.
            import pandas as pd
            from src.data.model_inputs import contracts
            from src.data.phase2c_mini import MINIRGBDDataset
            f=pd.read_csv(ROOT/contracts()['datasets']['mini']['manifest'],keep_default_na=False,
                          dtype={'sequence':str,'frame_id':str})
            f=f.loc[f.role=='train'].head(1)
            ds=MINIRGBDDataset(f,role='train',size=(256,192),require_pose=False,verify_hashes=True)
            a=next(iter(loader(ds,batch_size=1,seed=2026)));available_pose=False
        b=next(iter(loader(ds,batch_size=1,seed=2026)))
        if not equal_tree(a,b):raise ValueError(f'Nonreproducible reader {name}')
        if name in ['mini','face']:adapt=vision_pose_inputs(a,25 if name=='mini'else 68)
        elif name=='air':adapt=air_mobilenet_inputs(a)
        elif name=='robin':adapt=robin_moment_inputs(a)
        else:adapt=a
        if name=='mini' and available_pose:mini=a
        result[name]={'role':'train','sample_count':1,'raw':shape_tree(a),'adapted':shape_tree(adapt),
            'seed':2026,'repeated_batch_identical':True,'model_instantiated':False,
            'seconds_including_reader_checks':time.monotonic()-start,
            'tensor_bytes':sum(v.numel()*v.element_size()for v in a.values()if torch.is_tensor(v)),
            'sample_metadata':a.get('metadata',a.get('sample_id'))}
        if name=='mini':result[name]['pose_available']=available_pose
        print(f'{name}: train batch and masks passed',flush=True)
    # 2C MINI figure predates pose recovery; add just this missing control.
    if mini is None:
        result['visualization']={'new_figure':False,'reason':'MINI pose now unavailable; existing RGB/depth and train-only SyRIP/face figures reused'}
        return result
    import matplotlib.pyplot as plt
    im=mini['image'][0].permute(1,2,0).numpy();p=mini['keypoints'][0].numpy();m=mini['loss_mask'][0].numpy()
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    axes[0].imshow(im);axes[0].scatter(p[m,0],p[m,1],s=12,c='lime')
    for j in np.flatnonzero(m):axes[0].text(p[j,0],p[j,1],str(j),fontsize=5,color='yellow')
    axes[0].set_title('MINI train —25 indices source, sans noms inventés')
    axes[1].imshow(mini['depth'][0],cmap='viridis');axes[1].scatter(p[m,0],p[m,1],s=8,c='red')
    axes[1].set_title('Profondeur brute et mêmes coordonnées2D')
    for ax in axes:ax.set_axis_off()
    fig.tight_layout();fig.savefig(output/'mini_train_pose_check.png',dpi=140);plt.close(fig)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--before-snapshot',type=Path)
    args=parser.parse_args();out=args.output.resolve()
    if out.is_relative_to(ROOT/'Data')or not out.is_relative_to(ROOT/'reports'):
        raise SystemExit('Use a new reports subdirectory, outside Data')
    if out.exists():raise SystemExit('Output already exists; refusing to overwrite prior evidence')
    check_disk_space(ROOT);out.mkdir(parents=True)
    os.environ.setdefault('MPLBACKEND','Agg');os.environ.setdefault('MPLCONFIGDIR',str(out/'.matplotlib'))
    os.environ.setdefault('MNE_DONTWRITE_HOME','true')
    started=time.monotonic()
    from src.data.model_inputs import contracts
    write_json(out/'manifest_checks.json',manifests(contracts(),out))
    write_json(out/'loader_checks.json',batches(out))
    from check_git_safety import audit
    g=audit();write_json(out/'git_safety.json',g)
    if g['risky_candidates']or not g['ignore_examples_passed']:raise ValueError('Git safety check failed')
    if args.before_snapshot:
        result=preservation(args.before_snapshot);write_json(out/'integrity_after.json',result)
        if not result['passed']:raise ValueError('Preservation check failed; inspect evidence')
    versions={d.metadata['Name']:d.version for d in importlib.metadata.distributions()}
    sources=[p for d in ['src','tests','scripts','configs']for p in (ROOT/d).rglob('*')
             if p.is_file()and not p.is_symlink()and '__pycache__'not in p.parts and p.suffix in ['.py','.json','.txt']]
    hashes={str(p.relative_to(ROOT)):sha256(p)for p in sources if not getattr(p.stat(),'st_flags',0)&0x40000000}
    write_json(out/'reproduction.json',{'created_utc':datetime.now(timezone.utc).isoformat(),
        'command':sys.argv,'python':sys.version,'platform':sys.platform,'versions':versions,
        'seed':2026,'num_workers':0,'source_hashes':hashes,'training_or_model_inference':False,
        'seconds':time.monotonic()-started,'max_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
        'rss_scope':'this process; macOS units; not an estimate for a learned model'})
    print(json.dumps({'passed':True,'output':str(out.relative_to(ROOT)),
                      'seconds':time.monotonic()-started},indent=2))


if __name__=='__main__':main()
