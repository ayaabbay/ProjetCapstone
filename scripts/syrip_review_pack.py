"""Build an offline annotation tool for five explicitly approved SyRIP review cases."""

import base64
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.syrip_security_audit import DEST, signed_inventories
from src.data.syrip_finetuning import COCO17
from src.data.syrip_release import verified_bytes
from src.data.syrip_yolo import SOURCE, decode_label

NOTES = {
    1: "Vérifier les repères du visage, le côté partiellement occulté et la boîte.",
    146: "Revoir la visibilité des repères du visage et des membres recouverts.",
    279: "Vérifier le visage, les membres gauches et la cheville droite au bord du cadre.",
    300: "Vérifier en priorité épaule, coude et poignet droits.",
    479: "Vérifier le visage vu de dos, le coude gauche et le poignet gauche."
}


def export():
    master, repaired = signed_inventories()
    indexed = {r["image"]:r for r in master}
    table = {r["image"]:r for r in repaired}
    cases = []
    for number, message in NOTES.items():
        rel = f"images/train_infant/train{number:05}.jpg"
        entry, review = indexed[rel], table[rel]
        if (entry["role"] not in {"train", "validation"} or entry["evaluation_cohort"] != "real"
                or review["sha256"] != entry["sha256"] or review["corrected_role"]):
            raise ValueError("Review entry is outside the approved exception")
        blob = verified_bytes(SOURCE,rel,entry["sha256"])
        label = verified_bytes(ROOT/"reports/finetuning_syrip_full",review["yolo_label"],review["converted_sha256"])
        values = decode_label(label.decode())
        width,height = int(entry["width"]),int(entry["height"])
        box = (values[1:5]*[width,height,width,height]).tolist()
        points = (values[5:].reshape(17,3)*[width,height,1]).tolist()
        cases.append({"id":number,"sha256":entry["sha256"],"review":message,"width":width,"height":height,
                      "image":base64.b64encode(blob).decode(),"box":box,"points":points})
    template = (ROOT/"scripts/syrip_review_tool.html").read_text()
    html = template.replace("__CASES__",json.dumps(cases)).replace("__JOINTS__",json.dumps(COCO17))
    with (DEST/"manual_review.html").open("x") as f:
        f.write(html)
    print("Cases preparados",list(NOTES),flush=True)


if __name__ == "__main__":
    export()
