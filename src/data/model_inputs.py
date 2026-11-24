"""Small model-input adapters over the validated readers, without any model.

No downloads, fitting, replacement labels or new partitioning. The current
manifests are explicit; historical reader defaults remain untouched.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import torch

from .common import PROJECT_ROOT, require_local, dataset_root


def contracts():
    path=PROJECT_ROOT/'configs/model_input_contracts.json'
    require_local(path)
    return json.loads(path.read_text())


def load_dataset(name, role='train', limit_records=None, *, verify_hashes=False):
    """Reuse existing readers, with latest *explicit* manifests and no test use.

    limit_records restricts a diagnostic view after checking full source roles;
    it does not create or modify partitions.
    """
    if role not in ['train','validation']:raise ValueError('Finalization diagnostics do not load test pixels')
    c=contracts()['datasets'][name]
    manifest_path=PROJECT_ROOT/c['manifest'];require_local(manifest_path)
    if name=='syrip':
        from .syrip_yolo import PreparedDataset
        ds=PreparedDataset(role=role,manifest_path=manifest_path,cohort='real')
        if limit_records is not None:ds.rows=ds.rows[:_positive_limit(limit_records)]
        return ds
    import pandas as pd
    from .phase2c_common import validate_splits
    frame=pd.read_csv(manifest_path,keep_default_na=False,dtype={'sequence':str,'frame_id':str,'recording':str})
    validate_splits(frame)
    frame=frame.loc[frame.role==role]
    if limit_records is not None:frame=frame.head(_positive_limit(limit_records))
    if name=='mini':
        from .phase2c_mini import MINIRGBDDataset
        return MINIRGBDDataset(frame,role=role,size=tuple(c['size_hw']),verify_hashes=verify_hashes)
    if name=='face':
        from .phase2c_pose import InfAnFaceDataset
        return InfAnFaceDataset(frame,role=role,size=tuple(c['size_hw']),verify_hashes=verify_hashes)
    if name=='air':
        from .air400_dataset import AIR400WindowDataset, truth
        # CSV exclusions leave the historic decoded_frames column textual
        # or empty. Validate only counts the window reader will consume.
        eligible = frame.eligible_exploration.map(truth)
        included = frame.loc[eligible].copy()
        _air_count_columns(included)
        frame = pd.concat([included, frame.loc[~eligible]]).sort_index()
        return AIR400WindowDataset(frame.to_dict('records'),dataset_root('AIR_400'),alignment=c['alignment'],
            image_size=tuple(c['size_hw']),window_s=c['window_s'],stride_s=c['window_s'],
            output_fps=c['output_fps'],verify_hashes=verify_hashes)
    if name=='robin':
        from .robin_psg_experimental import RobinAuthorWindowDataset,load_pinned_author_contract
        # A limited diagnostic should pick an annotated record, never relabel an
        # unavailable TXT. The full reader retains its existing exclusion logic.
        if limit_records is not None:
            full=pd.read_csv(manifest_path,keep_default_na=False,dtype={'recording':str})
            frame=full.loc[(full.role==role)&full.annotations_local.astype(str).str.lower().eq('true')].head(limit_records)
        return RobinAuthorWindowDataset(frame,role=role,clock=c['clock'],window_s=c['window_s'],
            verify_hashes=verify_hashes,contract=load_pinned_author_contract())
    raise ValueError('Unknown dataset contract')


def _positive_limit(value):
    if not isinstance(value,int) or isinstance(value,bool) or value<1:raise ValueError('Positive integer record limit required')
    return value


def _air_count_columns(frame):
    import pandas as pd
    for key in ['decoded_frames','signal_samples']:
        values=pd.to_numeric(frame[key],errors='raise')
        if not np.isfinite(values).all() or (values%1!=0).any():raise ValueError('Nonintegral AIR sample count')
        frame[key]=values.astype('int64')


def vision_pose_inputs(batch, joint_count):
    """Fixed image normalization; preserve geometry, coordinates and masks."""
    if joint_count not in [25,68]:raise ValueError('Explicit indexed25 or MultiPIE68 contract required')
    image=batch['image']
    points=batch['keypoints'];mask=batch['loss_mask'].bool()
    if image.ndim!=4 or image.shape[1]!=3 or not image.is_floating_point():raise ValueError('RGB BCHW float input required')
    if points.shape!=(image.shape[0],joint_count,2) or mask.shape!=points.shape[:-1]:raise ValueError('Point contract mismatch')
    if not torch.isfinite(image).all() or not torch.isfinite(points[mask]).all():raise ValueError('Non-finite supervised input')
    if (image<0).any() or (image>1).any():raise ValueError('Expected unnormalized RGB in[0,1]')
    norm=contracts()['image_normalization']
    mean=image.new_tensor(norm['mean']).reshape(1,3,1,1);std=image.new_tensor(norm['std']).reshape(1,3,1,1)
    return {'image':(image-mean)/std,'keypoints_px':points,'loss_mask':mask,'affine':batch['affine'],
            'content_mask':batch['content_mask'],'normalization_fitted_on_dataset':False,
            'roi_convention':'whole_image_letterbox;not_oracle_crop_or_detection','joint_count':joint_count}


def air_mobilenet_inputs(batch):
    from .phase2c_air import normalize_video
    x,y=batch['video'],batch['respiration']
    if x.ndim!=5 or x.shape[1]!=3 or x.shape[2]!=80 or y.shape!=x.shape[:1]+x.shape[2:3]:raise ValueError('Expected B3x80xHxW and Bx80')
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():raise ValueError('Non-finite AIR input or target')
    alignment=batch.get('alignment')
    if alignment!='official_clip_linear' and not (isinstance(alignment,(list,tuple)) and set(alignment)=={'official_clip_linear'}):raise ValueError('Explicit AIR official_clip_linear required')
    n=contracts()['image_normalization'];video=normalize_video(x,n['mean'],n['std'])
    # The encoder consumes BTCHW, then its embeddings can feed a GRU as BTE.
    return {'video_btchw':video.permute(0,2,1,3,4).contiguous(),'target':y,
            'times_s':batch['times_s'],'target_mask':torch.isfinite(y),
            'alignment':'official_clip_linear','physiological_alignment_verified':False}


def robin_moment_inputs(batch):
    """200Hz authors' grid ->16Hz antialiased signal,480+32 masked samples.

    Targets are not interpolated. A bin is positive if an observed positive
    source sample *cell* overlaps it; all contributing annotations must be
    available or the result stays NaN/false. This conservative binning may
    broaden an event by less than one16Hz bin per boundary.
    """
    cfg=contracts()['datasets']['robin']
    x=batch['signal'];valid=batch['signal_mask'].bool()
    y=batch['event_indicators'];ym=batch['annotation_mask'].bool()
    if x.ndim!=3 or x.shape[1:]!=(2,6000) or valid.shape!=x.shape:raise ValueError('Expected Bx2x6000 source signals')
    if y.ndim!=3 or y.shape[0]!=x.shape[0] or y.shape[-1]!=6000 or ym.shape!=y.shape:raise ValueError('Event mask shape mismatch')
    if not valid.all() or not torch.isfinite(x).all():raise ValueError('MOMENT contract refuses missing signal samples/channels; no zero imputation')
    from .robin_psg_experimental import CLOCK,load_pinned_author_contract
    types=load_pinned_author_contract()['event_types'];k=types.index(cfg['target_type'])
    if y.shape[1]!=len(types):raise ValueError('Source event type count differs')
    metadata=batch.get('metadata',[])
    if not isinstance(metadata,list) or len(metadata)!=x.shape[0] or any(r.get('clock')!=CLOCK or r.get('event_types')!=types for r in metadata):
        raise ValueError('Clock and source event-type order required per sample')
    supervised=ym[:,k]
    if not torch.isfinite(y[:,k][supervised]).all() or not torch.isin(y[:,k][supervised],y.new_tensor([0.,1.])).all():raise ValueError('Source indicators must be finite binary under mask')
    # Explicit bounded FIR, with NumPy already present. No scipy import: part
    # of that installed package is currently dataless, and hydration is forbidden.
    # 251 symmetric taps, Kaiser beta5, 8Hz cutoff on the authors'200Hz grid;
    # zero extension at edges, centred convolution (no group delay), then
    # linear sampling at exact j*200/16 positions. This is a documented
    # preprocessing convention, not a reconstruction of physiological time.
    raw=x.detach().cpu().numpy()
    n=np.arange(-125,126,dtype=np.float64)
    kernel=np.sinc(2*8*n/200)*(2*8/200)*np.kaiser(251,5)
    kernel/=kernel.sum()
    times=np.arange(480,dtype=np.float64)*12.5
    reduced=np.asarray([[np.interp(times,np.arange(6000),np.convolve(channel,kernel,mode='same'))
                         for channel in sample]for sample in raw],dtype=np.float32)
    if reduced.shape[-1]!=480 or not np.isfinite(reduced).all():raise ValueError('Resampling contract failure')
    starts=np.floor(np.arange(480)*12.5).astype(np.int64)
    stops=np.ceil((np.arange(480)+1)*12.5).astype(np.int64)
    target=torch.full((x.shape[0],512),float('nan'),dtype=y.dtype,device=y.device)
    target_mask=torch.zeros_like(target,dtype=torch.bool)
    for j,(a,b)in enumerate(zip(starts,stops)):
        observed=supervised[:,a:b].all(-1)
        target[observed,j]=(y[:,k,a:b][observed]>0).any(-1).to(y.dtype)
        target_mask[:,j]=observed
    result=x.new_zeros((x.shape[0],2,512));result[:,:,:480]=torch.from_numpy(reduced).to(x.device)
    input_mask=torch.zeros((x.shape[0],512),dtype=torch.bool,device=x.device);input_mask[:,:480]=True
    return {'x_enc':result,'input_mask':input_mask,'target':target,'target_mask':target_mask,
            'source_bin_start':torch.from_numpy(starts),'source_bin_stop_exclusive':torch.from_numpy(stops),
            'target_type':cfg['target_type'],'clock':CLOCK,'physiological_alignment_verified':False,
            'normalization':'none_fitted;raw_calibrated_units;model_RevIN_if_used_is_separate',
            'normalization_fitted_on_dataset':False,'metadata':metadata}
