"""Exécute seulement le notebook 06, avec sorties et caches propres à la phase 2A."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT/"reports/air400_phase2a"
for key, folder in {"MPLCONFIGDIR":".matplotlib", "IPYTHONDIR":".ipython", "JUPYTER_CONFIG_DIR":".jupyter",
                    "JUPYTER_DATA_DIR":".jupyter_data", "JUPYTER_RUNTIME_DIR":".runtime", "XDG_CACHE_HOME":".cache"}.items():
    os.environ[key] = str(OUT/folder)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import nbformat
from nbclient import NotebookClient
from jupyter_client import AsyncKernelManager
from jupyter_client.kernelspec import KernelSpecManager
from src.data.common import check_disk_space, write_json


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transport", choices=("tcp", "ipc"), default="ipc")
    args = parser.parse_args()
    before = check_disk_space(ROOT)
    kernel_home = OUT/".jupyter_data/kernels"
    kernel = kernel_home/"nannycare-air400-2a"
    kernel.mkdir(parents=True, exist_ok=True)
    runtime = OUT/".runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    write_json(kernel/"kernel.json", {"argv":[sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                                      "display_name":"NANNYCARE AIR-400 2A", "language":"python"})
    path = ROOT/"notebooks/06_air400_preparation.ipynb"
    notebook = nbformat.read(path, as_version=4)
    connection = dict(transport=args.transport, ip=str(runtime/"air400") if args.transport == "ipc" else "127.0.0.1")
    km = AsyncKernelManager(kernel_name="nannycare-air400-2a", kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernel_home)]),
                            connection_file=str(runtime/"connection.json"), **connection)
    result = {"notebook":path.name, "transport":args.transport, "disk_before":before}
    try:
        NotebookClient(notebook, km=km, startup_timeout=180, timeout=300,
                       resources={"metadata":{"path":str(ROOT)}}, allow_errors=False).execute(cleanup_kc=True)
        figures = sum("image/png" in output.get("data", {}) for cell in notebook.cells for output in cell.get("outputs", []))
        if figures < 3:
            raise RuntimeError("Visualisations attendues absentes")
        result.update(status="passed", code_cells=sum(cell.cell_type == "code" for cell in notebook.cells), integrated_figures=figures)
    except Exception as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        executed = ROOT/"notebooks/executed"
        executed.mkdir(parents=True, exist_ok=True)
        nbformat.write(notebook, executed/path.name)
        result["disk_after"] = check_disk_space(ROOT)
        write_json(OUT/"notebook_execution.json", result)
        print(result, flush=True)


if __name__ == "__main__":
    main()
