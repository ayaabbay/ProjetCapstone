"""Exécute les sources dans des copies locales ignorées, avec le Python courant."""
import argparse
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault("MPLCONFIGDIR",str(ROOT/"reports/.matplotlib"))
os.environ.setdefault("IPYTHONDIR",str(ROOT/"reports/.ipython"))
os.environ.setdefault("JUPYTER_CONFIG_DIR",str(ROOT/"reports/.jupyter"))
os.environ.setdefault("JUPYTER_DATA_DIR",str(ROOT/"reports/.jupyter_data"))
os.environ.setdefault("JUPYTER_RUNTIME_DIR",str(ROOT/"reports/.jupyter_runtime"))
os.environ.setdefault("MNE_DONTWRITE_HOME","true")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE","1")
os.environ.setdefault("XDG_CACHE_HOME",str(ROOT/"reports/.cache"))
sys.dont_write_bytecode=True

import nbformat
from nbclient import NotebookClient
from jupyter_client.kernelspec import KernelSpecManager
from jupyter_client import AsyncKernelManager
from src.data.common import data_root,output_dir,write_json,check_disk_space


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root")
    parser.add_argument("--reports",default=str(ROOT/"reports"))
    parser.add_argument("--notebook",action="append",help="Relancer uniquement les notebooks nommés, en conservant les résultats des autres")
    args=parser.parse_args()
    root=data_root(args.data_root)
    reports=output_dir(args.reports,root)
    os.environ["NANNYCARE_DATA_ROOT"]=str(root)
    os.environ["NANNYCARE_REPORTS"]=str(reports)
    executed=ROOT/"notebooks/executed"
    executed.mkdir(parents=True,exist_ok=True)
    kernel_home=reports/".jupyter_data/kernels"
    kernel_dir=kernel_home/"nannycare-local"
    kernel_dir.mkdir(parents=True,exist_ok=True)
    write_json(kernel_dir/"kernel.json",{"argv":[sys.executable,"-m","ipykernel_launcher","-f","{connection_file}"],
                                        "display_name":"NANNYCARE local","language":"python"})
    manager=KernelSpecManager(kernel_dirs=[str(kernel_home)])
    previous=reports/"notebook_execution.json"
    import json
    results=[row for row in json.loads(previous.read_text()) if row["notebook"] not in args.notebook] if args.notebook and previous.exists() else []
    for path in sorted((ROOT/"notebooks").glob("0*.ipynb")):
        if args.notebook and path.name not in args.notebook:
            continue
        before=check_disk_space(reports)
        print("Exécution "+path.name,flush=True)
        notebook=nbformat.read(path,as_version=4)
        try:
            km=AsyncKernelManager(kernel_name="nannycare-local",kernel_spec_manager=manager,ip="127.0.0.1")
            NotebookClient(notebook,km=km,startup_timeout=180,timeout=300,resources={"metadata":{"path":str(ROOT)}},allow_errors=False).execute(cleanup_kc=True)
            images=sum(any(mime in output.get("data",{}) for mime in ("image/png","image/svg+xml")) for cell in notebook.cells for output in cell.get("outputs",[]))
            if images==0:
                raise RuntimeError("Aucune figure intégrée dans les sorties du notebook")
            nbformat.write(notebook,executed/path.name)
            outputs=sum(len(cell.get("outputs",[])) for cell in notebook.cells)
            results.append({"notebook":path.name,"status":"passed","cells_executed":sum(cell.cell_type=="code" for cell in notebook.cells),"outputs":outputs,"integrated_figures":images,"disk_before":before,"disk_after":check_disk_space(reports)})
        except Exception as exc:
            nbformat.write(notebook,executed/path.name)
            results.append({"notebook":path.name,"status":"failed","error":f"{type(exc).__name__}: {exc}"})
        write_json(reports/"notebook_execution.json",sorted(results,key=lambda row:row["notebook"]))
    if any(row["status"]!="passed" for row in results):
        raise SystemExit(1)


if __name__=="__main__":
    main()
