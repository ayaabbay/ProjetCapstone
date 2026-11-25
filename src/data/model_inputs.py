"""Small model-input adapters over the validated readers, without any model.

No downloads, fitting, replacement labels or new partitioning. The current
manifests are explicit; historical reader defaults remain untouched.
"""
from __future__ import annotations

import json
import torch

from .common import PROJECT_ROOT, require_local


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
    frame=pd.read_csv(manifest_path,keep_default_na=False,dtype={'sequence':str,'frame_id':str})
    validate_splits(frame)
    frame=frame.loc[frame.role==role]
    if limit_records is not None:frame=frame.head(_positive_limit(limit_records))
    from .phase2c_mini import MINIRGBDDataset
    return MINIRGBDDataset(frame, role=role, size=tuple(c['size_hw']), verify_hashes=verify_hashes)


def _positive_limit(value):
    if not isinstance(value,int) or isinstance(value,bool) or value<1:raise ValueError('Positive integer record limit required')
    return value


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
