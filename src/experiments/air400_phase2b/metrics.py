"""Métriques sur les cibles HDF5, sans transformation en précision médicale."""
import numpy as np
import pandas as pd


def signal_metrics(target, prediction):
    y, p = np.asarray(target, dtype=float).ravel(), np.asarray(prediction, dtype=float).ravel()
    if y.size != p.size or not y.size or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Signaux métriques invalides")
    sd_y, sd_p = float(y.std()), float(p.std())
    correlation = None if min(sd_y, sd_p) < 1e-10 else float(np.clip(np.corrcoef(y, p)[0, 1], -1, 1))
    return {"mae":float(np.abs(p-y).mean()), "rmse":float(np.sqrt(np.mean((p-y)**2))),
            "pearson_r":correlation, "target_std":sd_y, "prediction_std":sd_p,
            "negative_prediction_fraction":float(np.mean(p < 0)), "samples":int(y.size)}


def per_clip_metrics(metadata, target, prediction, *, method, fold):
    rows = []
    for clip, group in metadata.groupby("clip_id", sort=True):
        indices = group.index.to_numpy()
        rows.append({"clip_id":clip, "group_id":group.group_id.iloc[0], "method":method, "fold":fold,
                     "windows":len(indices), **signal_metrics(target[indices], prediction[indices])})
    return rows


def group_metrics(clips):
    frame = pd.DataFrame(clips)
    rows = []
    for (method, group), part in frame.groupby(["method", "group_id"], sort=True):
        correlations = part.pearson_r.dropna()
        rows.append({"method":method, "group_id":group, "clips":len(part),
                     "clip_macro_mae":float(part.mae.mean()), "clip_macro_rmse":float(part.rmse.mean()),
                     "clip_macro_pearson_r":float(correlations.mean()) if len(correlations) else None,
                     "defined_correlations":len(correlations)})
    return rows


def macro_summary(groups):
    rows = []
    for method, part in pd.DataFrame(groups).groupby("method"):
        corr = part.clip_macro_pearson_r.dropna()
        rows.append({"method":method, "groups":len(part), "clips":int(part.clips.sum()),
                     "group_macro_mae":float(part.clip_macro_mae.mean()),
                     "group_macro_rmse":float(part.clip_macro_rmse.mean()),
                     "group_macro_pearson_r":float(corr.mean()) if len(corr) else None})
    return rows
