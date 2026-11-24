"""Recalcule indépendamment les métriques sauvegardées avec NumPy, sans modèle."""
import argparse
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from src.data.common import write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,default=ROOT/"reports/air400_phase2b/v2")
    args=parser.parse_args();out=args.run_dir
    meta=pd.read_csv(out/"windows.csv");table=pd.read_csv(out/"metrics_by_clip.csv")
    summary=json.loads((out/"run_summary.json").read_text())
    rows=[];worst=0.
    with np.load(out/"predictions.npz",allow_pickle=False) as arrays:
        y=arrays["target"].astype(float)
        predictions={"temporal_cnn":arrays["prediction"].astype(float),"training_mean":arrays["training_mean"].astype(float),"zero":np.zeros_like(y)}
        for method,p in predictions.items():
            for clip,part in meta.groupby("clip_id"):
                ids=part.index.to_numpy();diff=p[ids]-y[ids]
                mae=float(np.abs(diff).mean());rmse=float(np.sqrt(np.mean(diff**2)))
                corr=None if min(y[ids].std(),p[ids].std())<1e-10 else float(np.corrcoef(y[ids].ravel(),p[ids].ravel())[0,1])
                stored=table[(table.method==method)&(table.clip_id==clip)].iloc[0]
                worst=max(worst,abs(mae-stored.mae),abs(rmse-stored.rmse))
                assert abs(mae-stored.mae)<1e-12 and abs(rmse-stored.rmse)<1e-12
                assert pd.isna(stored.pearson_r) if corr is None else abs(corr-stored.pearson_r)<1e-12
                assert np.all(np.diff(arrays["times_s"][ids].ravel())>0)
                rows.append({"method":method,"group":part.group_id.iloc[0],"mae":mae,"rmse":rmse,"corr":corr})
        frame=pd.DataFrame(rows)
        for result in summary["metrics"]:
            groups=frame[frame.method==result["method"]].groupby("group")[["mae","rmse","corr"]].mean()
            assert abs(groups.mae.mean()-result["group_macro_mae"])<1e-12
            assert abs(groups.rmse.mean()-result["group_macro_rmse"])<1e-12
            if result["group_macro_pearson_r"] is not None:assert abs(groups['corr'].mean()-result["group_macro_pearson_r"])<1e-12
    write_json(out/"evaluation_verification.json",{"independent_numpy_recalculation":True,"clip_method_rows_checked":len(rows),
        "maximum_absolute_mae_rmse_difference":worst,"pearson_rechecked":True,"group_macro_summaries_match":True,
        "timestamps_strictly_increasing_per_clip":True})
    print("Vérification indépendante réussie :",len(rows),"lignes, écart MAE/RMSE maximal",worst)


if __name__=="__main__":main()
