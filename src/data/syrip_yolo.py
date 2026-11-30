"""Read-only inputs and YOLO geometric contracts. No Ultralytics import/training."""
from pathlib import Path
import csv
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/phase4/syrip/v1'
SOURCE = ROOT / 'Data/syrip'
FLIP17 = [0,2,1,4,3,6,5,8,7,10,9,12,11,14,13,16,15]


def local_bytes(path):
    p=Path(path)
    resolved = p.resolve()
    if p.absolute().is_relative_to(SOURCE) or resolved.is_relative_to(SOURCE):
        from .syrip_release import released_rows, verified_bytes

        matches = [r for role in ("train", "validation") for r in released_rows(role)
                   if SOURCE / r["image"] == p.absolute() == resolved]
        if len(matches) != 1:
            raise ValueError("Raw SyRIP file is outside the explicitly released development images")
        item = matches[0]
        return verified_bytes(SOURCE, item["image"], item["sha256"])
    if not p.is_file() or getattr(p.stat(),'st_flags',0) & 0x40000000:
        raise OSError(f'Unavailable; no hydration: {p}')
    return p.read_bytes()


def sha(path):
    return hashlib.sha256(local_bytes(path)).hexdigest()


def csv_rows(path):
    return list(csv.DictReader(local_bytes(path).decode().splitlines()))


def clip_box(box, width, height):
    if len(box)!=4 or not all(math.isfinite(v) for v in box):
        raise ValueError('Non-finite or malformed bbox')
    x,y,w,h=box
    if w<=0 or h<=0 or width<=0 or height<=0:raise ValueError('Nonpositive dimensions')
    clipped=[max(0.,x),max(0.,y),min(float(width),x+w),min(float(height),y+h)]
    if clipped[2]<=clipped[0] or clipped[3]<=clipped[1]:raise ValueError('Empty bbox intersection')
    return clipped


def normalize(box, keypoints, width, height):
    b=clip_box(box,width,height)
    if len(keypoints)!=51 or not all(math.isfinite(v) for v in keypoints):raise ValueError('17 finite triplets required')
    points=[]
    for x,y,v in zip(keypoints[0::3],keypoints[1::3],keypoints[2::3]):
        if v not in [0,1,2]:raise ValueError('Invalid COCO visibility')
        if v and not (0<=x<width and 0<=y<height):raise ValueError('Labeled keypoint outside raster; no correction')
        points.extend([x/width if v else 0.,y/height if v else 0.,v])
    if not any(points[2::3]):raise ValueError('No labeled keypoints')
    return [0,(b[0]+b[2])/(2*width),(b[1]+b[3])/(2*height),(b[2]-b[0])/width,(b[3]-b[1])/height]+points


def decode_label(line):
    import numpy as np
    a=np.asarray([float(x) for x in line.split()],dtype=np.float64)
    if a.shape!=(56,) or not np.isfinite(a).all():raise ValueError('56 finite fields required')
    if a[0]!=0 or not ((a[1:5]>=0)&(a[1:5]<=1)).all() or (a[3:5]<=0).any():raise ValueError('Invalid class or normalized bbox')
    b=a[1:5]
    if (b[:2]-b[2:]/2 < -1e-9).any() or (b[:2]+b[2:]/2 > 1+1e-9).any():raise ValueError('Box outside unit square')
    k=a[5:].reshape(17,3)
    if not np.isin(k[:,2],[0,1,2]).all() or (k[:,:2]<0).any() or (k[:,:2]>1).any():raise ValueError('Invalid keypoints')
    if (k[k[:,2]==0,:2]!=0).any():raise ValueError('Nonzero missing coordinates')
    return a


def letterbox_geometry(source_hw, target_hw):
    """Return YOLO's uniform gain, rounded raster size and actual top-left pad."""
    height, width = source_hw
    target_height, target_width = target_hw
    gain = min(target_height / height, target_width / width)
    resized_width, resized_height = round(width * gain), round(height * gain)
    left = round((target_width - resized_width) / 2 - 0.1)
    top = round((target_height - resized_height) / 2 - 0.1)
    return gain, (resized_width, resized_height), (left, top)


def letterbox(image, label, size=320):
    """YOLO continuous-coordinate scale r + integer padding; not 2C centres."""
    import cv2
    import numpy as np
    h,w=image.shape[:2]
    r, (nw, nh), (left, top) = letterbox_geometry((h, w), (size, size))
    result=np.full((size,size,3),114,dtype=np.uint8)
    result[top:top+nh,left:left+nw]=cv2.resize(image,(nw,nh),interpolation=cv2.INTER_LINEAR)
    content=np.zeros((size,size),dtype=bool);content[top:top+nh,left:left+nw]=True
    b=label[1:5].copy();b[:2]*=[w,h];b[2:]*=[w,h]
    b[:2]=b[:2]*r+[left,top];b[2:]*=r;b/=size
    k=label[5:].reshape(17,3).copy();mask=k[:,2]>0
    k[mask,:2]=(k[mask,:2]*[w,h]*r+[left,top])/size
    matrix=np.array([[r,0,left],[0,r,top],[0,0,1]],dtype=np.float64)
    return result,b,k,content,matrix


def flip_normalized(box, points):
    b=box.copy();b[0]=1-b[0]
    k=points[FLIP17].copy();m=k[:,2]>0;k[m,0]=1-k[m,0]
    return b,k


class PreparedDataset:
    """Contract loader for local train/validation, not Ultralytics integration."""
    def __init__(self, role='train', size=320, sample_ids=None,cohort='real',
                 manifest_path=None, source_root=None, allow_unreviewed=False):
        if role not in ['train','validation']:raise ValueError('Test pixels sealed in Phase4A')
        if not isinstance(size,int) or size<=0 or size%32:raise ValueError('Size must be positive multiple of32')
        if cohort!='real' and not allow_unreviewed:raise ValueError('Synthetic semantics require explicit research opt-in')
        path=Path(manifest_path) if manifest_path is not None else OUT/'view_manifest.csv'
        self.output_root=path.resolve().parent
        if source_root is None:
            from .common import dataset_root
            source_root=dataset_root('syrip')
        self.source_root=Path(source_root).resolve()
        self.rows=[r for r in csv_rows(path) if r['role']==role and r['status']=='included']
        if cohort is not None:self.rows=[r for r in self.rows if r['cohort']==cohort]
        if sample_ids is not None:self.rows=[r for r in self.rows if r['sample_id'] in sample_ids]
        self.size=size

    def __len__(self):return len(self.rows)

    def __getitem__(self,index):
        import io
        import numpy as np
        import torch
        from PIL import Image
        row=self.rows[index]
        if self.source_root == SOURCE:
            from .syrip_release import ReleasedPoseView, authorize

            released = authorize(row)
            view = ReleasedPoseView(released["corrected_role"], self.size)
            i = next(i for i, record in enumerate(view.rows) if record["sample_id"] == row["sample_id"])
            return view[i]
        from .common import checked_path
        p=checked_path(self.source_root,row['image'])
        blob=validate_image_readonly(p,row['source_sha256'],(int(row['width']),int(row['height'])))
        # Stored raster; no EXIF transpose, color change or source write.
        image=np.array(Image.open(io.BytesIO(blob)).convert('RGB'))
        if image.shape[:2]!=(int(row['height']),int(row['width'])):raise ValueError('Changed dimensions')
        label_blob=local_bytes(checked_path(self.output_root,row['label_path']))
        if row.get('label_sha256') and hashlib.sha256(label_blob).hexdigest()!=row['label_sha256']:raise ValueError('Label hash mismatch')
        label=decode_label(label_blob.decode())
        im,b,k,content,affine=letterbox(image,label,self.size)
        return {'image':torch.from_numpy(im.transpose(2,0,1).copy()).float()/255,
                'boxes':torch.from_numpy(b[None].astype('float32')),
                'keypoints':torch.from_numpy(k[None].astype('float32')),
                'supervision_mask':torch.from_numpy((k[:,2]>0)[None]),
                'visible_mask':torch.from_numpy((k[:,2]==2)[None]),
                'content_mask':torch.from_numpy(content),'affine':torch.from_numpy(affine),
                'sample_id':row['sample_id']}


def batch_loader(dataset,batch_size=2,seed=2026,shuffle=False):
    import torch
    return torch.utils.data.DataLoader(dataset,batch_size=batch_size,num_workers=0,shuffle=shuffle,
                                       generator=torch.Generator().manual_seed(seed))


def validate_image_readonly(path, expected_sha256=None, expected_size=None):
    """Fail closed on JPEG repair/EXIF needs. No save or source modification."""
    import io
    from PIL import Image
    blob=local_bytes(path)
    if expected_sha256 and hashlib.sha256(blob).hexdigest()!=expected_sha256:raise ValueError('Image hash mismatch')
    with Image.open(io.BytesIO(blob)) as image:
        if expected_size and image.size!=tuple(expected_size):raise ValueError('Changed dimensions')
        if image.getexif().get(274,1)!=1:raise ValueError('EXIF orientation requires explicit adapter')
        if image.format=='JPEG' and not blob.endswith(b'\xff\xd9'):raise ValueError('JPEG repair forbidden')
        image.verify()
    return blob


def yolo_runtime_config(view_root=None):
    """Portable, explicit pilot dictionary; no stored machine-specific path."""
    view=Path(view_root).resolve() if view_root is not None else OUT/'yolo_view'
    for name in ['train_real.txt','validation_real.txt']:
        local_bytes(view/name)
    return {'path':str(view),'train':'train_real.txt','val':'validation_real.txt',
            'kpt_shape':[17,3],'flip_idx':FLIP17.copy(),'names':{0:'person'}}
