"""Execute only new Phase 2C notebooks, with a project-local kernel and no training."""
from pathlib import Path
import os
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/"reports/phase2c/v1"
os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD="0",PYTHONDONTWRITEBYTECODE="1",
                  MPLCONFIGDIR=str(OUT/".matplotlib"),MNE_DONTWRITE_HOME="true",
                  JUPYTER_DATA_DIR=str(OUT/".jupyter"),JUPYTER_RUNTIME_DIR=str(OUT/".jupyter/runtime"),
                  IPYTHONDIR=str(OUT/".ipython"))
import nbformat
from nbclient import NotebookClient
from src.data.common import write_json,check_disk_space


def run():
    check_disk_space(ROOT)
    kernel=OUT/".jupyter/kernels/nannycare-phase2c"
    kernel.mkdir(parents=True,exist_ok=True)
    write_json(kernel/"kernel.json",{"argv":[str(ROOT/".venv/bin/python"),"-m","ipykernel_launcher","-f","{connection_file}"],
                "display_name":"NANNYCARE Phase 2C","language":"python","env":{"TORCH_DEVICE_BACKEND_AUTOLOAD":"0","PYTHONDONTWRITEBYTECODE":"1"}})
    rows=[]
    for path in sorted((ROOT/"notebooks").glob("*phase2c.ipynb")):
        start=time.monotonic()
        book=nbformat.read(path,as_version=4)
        client=NotebookClient(book,timeout=300,kernel_name="nannycare-phase2c",resources={"metadata":{"path":str(ROOT)}},allow_errors=False)
        client.execute()
        destination=ROOT/"notebooks/executed"/path.name
        nbformat.write(book,destination)
        row={"notebook":str(path.relative_to(ROOT)),"executed":str(destination.relative_to(ROOT)),"status":"passed",
             "seconds":round(time.monotonic()-start,3),"code_cells":sum(c.cell_type=="code" for c in book.cells)}
        rows.append(row)
        write_json(OUT/"notebook_execution.json",{"status":"passed" if len(rows)==5 else "running","notebooks":rows})
        print(row,flush=True)
    if len(rows)!=5:raise ValueError("Expected five Phase 2C notebooks")


if __name__=="__main__":run()
