"""Analyse les annotations après l'inventaire ; aucun téléchargement ni entraînement."""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("MPLCONFIGDIR",str(Path(__file__).resolve().parents[1]/"reports/.matplotlib"))
os.environ.setdefault("MPLBACKEND","Agg")
os.environ.setdefault("MNE_DONTWRITE_HOME","true")
os.environ.setdefault("XDG_CACHE_HOME",str(Path(__file__).resolve().parents[1]/"reports/.cache"))
Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True,exist_ok=True)

import pandas as pd
from src.data.common import data_root, output_dir, write_json,check_disk_space
from src.data import air400_loader,mini_rgbd_loader,syrip_loader,infanface_loader,neonatal_psg_loader
from src.data.preparation import prepare_metadata


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root")
    parser.add_argument("--reports",default="reports")
    parser.add_argument("--visualize",action="store_true")
    parser.add_argument("--dataset",action="append",choices=["AIR_400","MINI-RGBD_web","syrip","infanface-public","neonatal_robin_polysomnography"],help="Réexaminer uniquement les jeux sélectionnés, en conservant les autres résultats")
    args=parser.parse_args()
    root,out=data_root(args.data_root),output_dir(args.reports,args.data_root)
    inventory=pd.read_csv(out/"file_inventory.csv",low_memory=False)
    saved=out/"annotation_analysis.json"
    summary=json.loads(saved.read_text(encoding="utf-8")) if args.dataset and saved.exists() else {}
    disk_checks=[]
    for name,loader in [("AIR_400",air400_loader),("MINI-RGBD_web",mini_rgbd_loader),("syrip",syrip_loader),
                        ("infanface-public",infanface_loader),("neonatal_robin_polysomnography",neonatal_psg_loader)]:
        if args.dataset and name not in args.dataset:
            continue
        print("Analyse " + name,flush=True)
        disk_checks.append({"stage":"before_"+name,**check_disk_space(out)})
        try:
            summary[name]=loader.analyze(root,out,inventory)
        except Exception as exc:
            summary[name]={"analysis_failed":f"{type(exc).__name__}: {exc}"}
            write_json(out/"annotation_analysis.json",summary)
            raise
        write_json(out/"annotation_analysis.json",summary)
        disk_checks.append({"stage":"after_"+name,**check_disk_space(out)})
        write_json(out/"analysis_disk_checks.json",disk_checks)
    summary["preparation"]=prepare_metadata(out,inventory)
    write_json(out/"annotation_analysis.json",summary)
    if "subject_provenance" in summary.get("AIR_400",{}):
        from src.data.readiness import air400_readiness
        write_json(out/"air400_phase2_readiness.json",air400_readiness(summary["AIR_400"],out,inventory))
    if args.visualize:
        import matplotlib.pyplot as plt
        from src.data.visualize import VISUALIZERS
        for name,visualize in VISUALIZERS.items():
            if not args.dataset or name in args.dataset:
                print("Visualisation "+name,flush=True)
                for figure in visualize(root,out):
                    plt.close(figure)


if __name__=="__main__":
    main()
