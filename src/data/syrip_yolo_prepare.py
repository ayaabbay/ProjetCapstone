"""Build derived labels/symlinks after train-only policy freeze; never trains."""
from collections import Counter,defaultdict
from datetime import datetime,timezone
from pathlib import Path
import argparse
import hashlib
import io
import json
import os
import shutil
import csv
from src.data.syrip_yolo import OUT,ROOT,SOURCE,FLIP17,local_bytes,csv_rows,sha,clip_box,normalize

MANIFEST=ROOT/'reports/phase2d/v3/syrip_manifest.csv'


def write_json(name,value):
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def table(name,rows):
    with (OUT/name).open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def load_json(name):
    return json.loads(local_bytes(SOURCE/name))


def audit_row(row,annotation):
    x,y,w,h=annotation['bbox'];W,H=int(row['width']),int(row['height'])
    c=clip_box(annotation['bbox'],W,H)
    visible=[(a,b)for a,b,v in zip(annotation['keypoints'][0::3],annotation['keypoints'][1::3],annotation['keypoints'][2::3])if v==2]
    hull=[min(a for a,b in visible),min(b for a,b in visible),max(a for a,b in visible),max(b for a,b in visible)]if len(visible)>=2 else []
    changed=any(abs(a-b)>1e-6 for a,b in zip(c,[x,y,x+w,y+h]))
    return {'sample_id':row['sample_id'],'pool':row['pool'],'cohort':row['evaluation_cohort'],'role':row['role'],'group_id':row['group_id'],
            'image':row['image'],'annotation_file':row['annotation_file'],'annotation_id':row['annotation_id'],
            'source_xywh':json.dumps(annotation['bbox']),'clipped_xyxy':json.dumps(c),
            'clipped':changed,'area_retained':(c[2]-c[0])*(c[3]-c[1])/(w*h),
            'visible_v2_count':len(visible),'visible_hull_xyxy':json.dumps(hull),
            'visible_hull_area_over_clipped':((hull[2]-hull[0])*(hull[3]-hull[1])/((c[2]-c[0])*(c[3]-c[1])))if hull else '',
            'strict_exclusion_would_drop':changed,'labeled_points_changed':False}


def freeze():
    assert shutil.disk_usage(ROOT).free>5*2**30
    if (OUT/'annotation_policy.json').exists():raise RuntimeError('Policy exists; do not reselect')
    rows=[r for r in csv_rows(MANIFEST)if r['eligible']=='True'and r['role']=='train']
    evidence=[]
    for name in sorted({r['annotation_file']for r in rows}):
        data=load_json(name);anns={int(a['id']):a for a in data['annotations']}
        for row in rows:
            if row['annotation_file']==name:evidence.append(audit_row(row,anns[int(float(row['annotation_id']))]))
    table('train_strategy_comparison.csv',evidence)
    stats={}
    for pool in ['infant','pretrain_mixed']:
        rr=[r for r in evidence if r['pool']==pool];changed=[r for r in rr if r['clipped']]
        stats[pool]={'n':len(rr),'clipped':len(changed),'min_retained_area_clipped':min(r['area_retained']for r in changed),
                     'max_retained_area_clipped':max(r['area_retained']for r in changed)}
    policy={'version':'phase4a-syrip-v1','frozen_at':datetime.now(timezone.utc).isoformat(),
            'decision_input_role':'train_only','decision_input_sha256':sha(OUT/'train_strategy_comparison.csv'),
            'source_manifest_sha256':sha(MANIFEST),'train_observations':stats,
            'strategy':'intersect_source_bbox_with_continuous_raster_[0,W]x[0,H]',
            'rationale':'Preserve source object-box semantics; clip padding outside image. Visible-point hull cannot certify full body extent. Exclusion loses valid infant annotations without evidence of corrupt points.',
            'no_tuned_area_threshold':True,'keypoints':'unchanged labeled points; v0 xy=0 under false supervision mask',
            'invalid':'quarantine absent/dataless, empty/nonfinite box, dimension/hash mismatch, invalid/out-of-raster labeled point',
            'pool':'infant_only','pretrain_mixed':'audit_only_not_in_pilot',
            'roles':'inherit phase2d_v3 groups; never reassign',
            'test':'annotation structure may be exported after freeze; no pixel read/no model scoring in4A',
            'choice_status':'prepared_default_for_review_before_installation_or_training'}
    write_json('annotation_policy.json',policy)
    print(json.dumps(stats,indent=2))


def build():
    from PIL import Image
    assert shutil.disk_usage(ROOT).free>5*2**30
    policy=json.loads(local_bytes(OUT/'annotation_policy.json'))
    assert policy['source_manifest_sha256']==sha(MANIFEST)
    assert policy['decision_input_sha256']==sha(OUT/'train_strategy_comparison.csv')
    source_rows=csv_rows(MANIFEST);lookup={}
    for name in sorted({r['annotation_file']for r in source_rows}):
        d=load_json(name)
        digest=sha(SOURCE/name)
        for r in (r for r in source_rows if r['annotation_file']==name):assert r['annotation_sha256']==digest
        lookup[name]={int(a['id']):a for a in d['annotations']}
    audit=[];view=[];pixels=[];counts=Counter();all_manifest=[]
    for r in source_rows:
        all_manifest.append({'sample_id':r['sample_id'],'role':r['role'],'pool':r['pool'],'eligible_v3':r['eligible'],
                             'reason':r['exclusion_reason']if r['eligible']!='True'else 'mixed_audit_only'if r['pool']!='infant'else 'candidate'})
        if r['eligible']!='True':continue
        a=lookup[r['annotation_file']][int(float(r['annotation_id']))]
        assert int(a['image_id'])==int(float(r['image_id']))
        audit.append(audit_row(r,a))
        if r['pool']!='infant':continue
        role=r['role'];name=r['sample_id'].replace(':','__');image=SOURCE/r['image']
        status='included';reason='';exif='not_read_test';checked_hash=False
        try:
            values=normalize(a['bbox'],a['keypoints'],int(r['width']),int(r['height']))
            if not image.is_file() or image.stat().st_flags&0x40000000:raise OSError('not_local')
            if role!='test':
                blob=local_bytes(image)
                if hashlib.sha256(blob).hexdigest()!=r['sha256']:raise ValueError('hash_mismatch')
                checked_hash=True
                with Image.open(io.BytesIO(blob))as im:
                    if im.size!=(int(r['width']),int(r['height'])):raise ValueError('dimensions_mismatch')
                    exif=int(im.getexif().get(274,1));im.verify()
                if not blob.endswith(b'\xff\xd9'):raise ValueError('jpeg_missing_end_marker_no_repair')
                pixels.append({'sample_id':r['sample_id'],'role':role,'image':r['image'],'sha256':r['sha256'],'exif_orientation':exif})
                if exif!=1:raise ValueError('exif_orientation_requires_explicit_adapter')
        except (ValueError,OSError)as exc:status='quarantined';reason=str(exc)
        rel_label=f'yolo_view/labels/{role}/{name}.txt';rel_image=f'yolo_view/images/{role}/{name}.jpg'
        if status=='included':
            target=OUT/rel_image;target.parent.mkdir(parents=True,exist_ok=True)
            relative=os.path.relpath(image,target.parent)
            if target.is_symlink():assert os.readlink(target)==relative
            elif target.exists():raise RuntimeError('Refuse overwriting image')
            else:target.symlink_to(relative)
            label=OUT/rel_label;label.parent.mkdir(parents=True,exist_ok=True)
            label.write_text(' '.join(f'{v:.10f}'for v in values)+'\n')
            counts[f'{role}|{r["evaluation_cohort"]}']+=1
        view.append({'sample_id':r['sample_id'],'role':role,'pool':r['pool'],'cohort':r['evaluation_cohort'],'group_id':r['group_id'],
                     'image':r['image'],'view_image':rel_image,'label_path':rel_label,'width':r['width'],'height':r['height'],
                     'source_sha256':r['sha256'],'pixel_sha256':r['pixel_sha256'],'annotation_sha256':r['annotation_sha256'],
                     'annotation_file':r['annotation_file'],'annotation_id':r['annotation_id'],
                     'bbox_source_xywh':json.dumps(a['bbox']),'bbox_derived_xyxy':audit[-1]['clipped_xyxy'],
                     'clipped':audit[-1]['clipped'],'labeled_points_changed':False,'v0_coordinates_zeroed':True,
                     'exif_orientation':exif,'image_sha_rechecked_4a':checked_hash,
                     'pilot_eligible':role in ['train','validation'] and r['evaluation_cohort']=='real',
                     'usage_scope':'test_sealed'if role=='test'else 'pilot_real'if r['evaluation_cohort']=='real'else 'synthetic_semantics_review_required',
                     'label_sha256':sha(OUT/rel_label)if status=='included'else '', 'status':status,'reason':reason})
    table('bbox_strategy_audit.csv',audit);table('source_disposition.csv',all_manifest)
    table('view_manifest.csv',view);table('image_reads.csv',pixels)
    for role in ['train','validation','test']:
        rr=[r for r in view if r['role']==role and r['status']=='included']
        table(f'{role}_manifest.csv',rr)
        # Relative lists preserve relocatability and never resolve image symlinks.
        (OUT/f'yolo_view/{role}.txt').write_text(''.join('./images/'+role+'/'+Path(r['view_image']).name+'\n'for r in rr))
    def yaml(name,role):
        return '\n'.join(['# Prepared view; no download directive. Test intentionally absent.',
               'train: train_real.txt','val: '+role+'.txt',
               'kpt_shape: [17, 3]','flip_idx: '+json.dumps(FLIP17),'names: {0: person}'])+'\n'
    (OUT/'yolo_view/infant_real_validation.yaml').write_text(yaml('real','validation_real'))
    for cohort in ['real','synthetic']:
        rr=[r for r in view if r['role']=='validation'and r['cohort']==cohort and r['status']=='included']
        (OUT/f'yolo_view/validation_{cohort}.txt').write_text(''.join('./images/validation/'+Path(r['view_image']).name+'\n'for r in rr))
    real_train=[r for r in view if r['role']=='train'and r['cohort']=='real'and r['status']=='included']
    (OUT/'yolo_view/train_real.txt').write_text(''.join('./images/train/'+Path(r['view_image']).name+'\n'for r in real_train))
    (OUT/'yolo_view/pilot_real_validation.yaml').write_text(yaml('real','validation_real').replace('train: train.txt','train: train_real.txt'))
    chosen=[];used=set()
    for cohort,clipped in [('real',True),('real',False),('real',True),('real',False)]:
        rr=[r for r in view if r['role']=='train'and r['cohort']==cohort and r['status']=='included'and r['clipped']==clipped and r['group_id']not in used]
        rr.sort(key=lambda r:hashlib.sha256(('phase4a:2026:'+r['sample_id']).encode()).hexdigest())
        if not rr:raise ValueError('No suitable train-only overfit sample')
        chosen.append(rr[0]);used.add(rr[0]['group_id'])
    table('overfit4_manifest.csv',chosen)
    diagnostic=[];used_diagnostic=set()
    for cohort,clipped in [('real',True),('real',False),('synthetic',True),('synthetic',False)]:
        rr=[r for r in view if r['role']=='train'and r['cohort']==cohort and r['status']=='included'and r['clipped']==clipped and r['group_id']not in used_diagnostic]
        rr.sort(key=lambda r:hashlib.sha256(('phase4a:2026:'+r['sample_id']).encode()).hexdigest())
        diagnostic.append(rr[0]);used_diagnostic.add(rr[0]['group_id'])
    table('diagnostic_mixed4_initial.csv',diagnostic)
    (OUT/'yolo_view/overfit4.txt').write_text(''.join('./images/train/'+Path(r['view_image']).name+'\n'for r in chosen))
    (OUT/'yolo_view/overfit4.yaml').write_text('\n'.join(['# Diagnostic train only; same four samples used as diagnostic val.',
          'train: overfit4.txt','val: overfit4.txt','kpt_shape: [17,3]',
          'flip_idx: '+json.dumps(FLIP17),'names: {0: person}'])+'\n')
    write_json('view_summary.json',{'counts':dict(counts),'status':dict(Counter(r['status']for r in view)),
                'box_overflow_all':sum(r['clipped']for r in audit),'audit_rows':len(audit),
                'image_reads':len(pixels),'test_pixels_read':0,'policy_sha256':sha(OUT/'annotation_policy.json'),
                'view_manifest_sha256':sha(OUT/'view_manifest.csv'),'image_storage':'relative_symlinks_no_pixel_copy',
                'library_integration_tested':False,'overfit4':[r['sample_id']for r in chosen]})
    print(json.dumps(json.loads((OUT/'view_summary.json').read_text()),indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['freeze','build'],required=True);a=p.parse_args()
    freeze()if a.stage=='freeze'else build()


if __name__=='__main__':main()
