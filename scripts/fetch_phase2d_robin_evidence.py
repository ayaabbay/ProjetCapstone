"""Archive only small official code/config/license documents; never dataset assets."""
from pathlib import Path
import hashlib
import json
import re
import shutil
import ssl
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"reports/phase2d/v2/official_sources"
BASE="https://api.github.com/repos/mackelab/neonatal_apnea_prediction"
FILES=("src/neonatal_utils.py","config/dataset/neonatal.yaml","LICENSE","README.md")


def get(url,limit=256*1024):
    import certifi
    request=urllib.request.Request(url,headers={"User-Agent":"NANNYCARE-local-evidence-review","Accept":"application/vnd.github+json"})
    with urllib.request.urlopen(request,context=ssl.create_default_context(cafile=certifi.where()),timeout=25) as response:
        body=response.read(limit+1)
        if len(body)>limit:raise ValueError("Refused oversized documentation response")
        return body


def run():
    if shutil.disk_usage(ROOT).free<2*2**30:raise OSError("Insufficient disk")
    meta=json.loads(get(BASE+"/commits/main"))
    sha=meta["sha"]
    if not re.fullmatch(r"[0-9a-f]{40}",sha):raise ValueError("Invalid official commit")
    OUT.mkdir(parents=True,exist_ok=True)
    rows=[]
    for file in FILES:
        url=f"https://raw.githubusercontent.com/mackelab/neonatal_apnea_prediction/{sha}/{file}"
        body=get(url)
        target=OUT/file.replace("/","__")
        target.write_bytes(body)
        rows.append({"repository_path":file,"commit":sha,"url":url,"local_path":str(target.relative_to(ROOT)),
                     "bytes":len(body),"sha256":hashlib.sha256(body).hexdigest()})
    result={"commit":sha,"commit_url":meta["html_url"],"commit_date":meta["commit"]["committer"]["date"],
            "retrieved_files":rows,"executed_fetched_code":False,"dataset_downloads":False,"model_downloads":False}
    (OUT.parent/"official_code_sources.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":run()
