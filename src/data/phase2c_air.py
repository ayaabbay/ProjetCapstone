"""Reuse Phase 2A without changing its alignment or source manifests."""
from .air400_dataset import AIR400WindowDataset, make_dataloader
from .phase2c_common import OUT


def air_dataset(role=None, *, image_size=(96, 96), window_s=8, output_fps=10, verify_hashes=False):
    import pandas as pd
    from .common import dataset_root
    frame = pd.read_csv(OUT / "manifests/air400.csv")
    if role is not None:
        frame = frame.loc[frame.role == role]
    return AIR400WindowDataset(frame.to_dict("records"), dataset_root("AIR_400"), alignment="official_clip_linear",
                              image_size=image_size, window_s=window_s, stride_s=window_s,
                              output_fps=output_fps, verify_hashes=verify_hashes)


def normalize_video(video, mean, std):
    """Optional caller-selected RGB normalization. No pretrained model is selected."""
    import torch
    m = torch.as_tensor(mean, dtype=video.dtype, device=video.device)
    s = torch.as_tensor(std, dtype=video.dtype, device=video.device)
    if m.shape != (3,) or s.shape != (3,) or not torch.isfinite(m).all() or not torch.isfinite(s).all() or (s <= 0).any():
        raise ValueError("Three finite means and three positive scales required")
    shape = (1, 3, 1, 1, 1) if video.ndim == 5 else (3, 1, 1, 1)
    if video.ndim not in (4, 5):
        raise ValueError("Expected CTHW or BCTHW")
    return (video - m.reshape(shape)) / s.reshape(shape)
