"""Exécute seulement le notebook de résultats 2B ; aucun entraînement dans ce notebook."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT = ROOT/"reports/air400_phase2b/v2"
for key,folder in {"MPLCONFIGDIR":".matplotlib","IPYTHONDIR":".ipython","JUPYTER_CONFIG_DIR":".jupyter",
                   "JUPYTER_DATA_DIR":".jupyter_data","JUPYTER_RUNTIME_DIR":".runtime","XDG_CACHE_HOME":".cache"}.items():
    os.environ[key] = str(OUT/folder)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import nbformat
from nbclient import NotebookClient
from jupyter_client import AsyncKernelManager
from jupyter_client.kernelspec import KernelSpecManager
from src.data.common import check_disk_space, write_json


def main():
    before = check_disk_space(ROOT,minimum_bytes=3*1024**3)
    home = OUT/".jupyter_data/kernels"
    kernel = home/"nannycare-2b"
    kernel.mkdir(parents=True,exist_ok=True)
    runtime = OUT/".runtime"
    runtime.mkdir(parents=True,exist_ok=True)
    write_json(kernel/"kernel.json",{"argv":[sys.executable,"-m","ipykernel_launcher","-f","{connection_file}"],
                                      "display_name":"NANNYCARE 2B résultats","language":"python"})
    path = ROOT/"notebooks/07_air400_experimental_baseline.ipynb"
    notebook = nbformat.read(path,as_version=4)
    km = AsyncKernelManager(kernel_name="nannycare-2b",kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(home)]),
                            transport="tcp",ip="127.0.0.1",connection_file=str(runtime/"connection.json"))
    result = {"notebook":path.name,"disk_before":before,"training_in_notebook":False}
    try:
        NotebookClient(notebook,km=km,startup_timeout=180,timeout=180,resources={"metadata":{"path":str(ROOT)}},allow_errors=False).execute(cleanup_kc=True)
        figures = sum("image/png" in o.get("data",{}) for c in notebook.cells for o in c.get("outputs",[]))
        if figures < 6:raise RuntimeError("Figures de résultats manquantes")
        result.update(status="passed",code_cells=sum(c.cell_type=="code" for c in notebook.cells),integrated_figures=figures)
    except Exception as exc:
        result.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        nbformat.write(notebook,ROOT/"notebooks/executed"/path.name)
        result["disk_after"] = check_disk_space(ROOT,minimum_bytes=3*1024**3)
        write_json(OUT/"notebook_execution.json",result)
        print(result,flush=True)


if __name__ == "__main__":main()
