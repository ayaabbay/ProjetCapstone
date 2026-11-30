"""Open an offline two-reader posture annotation queue for approved images."""

import argparse
from contextlib import contextmanager
import csv
import fcntl
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import secrets
import sys
from urllib.parse import parse_qs, urlparse
import webbrowser

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from scripts.posture_proposals import MINI_OUTPUT, SYRIP_OUTPUT
from scripts.syrip_posture import CONFIG, PRIVATE, REVIEW_LABELS, frame_at, mini_registry, raster_sha, safe_manifest, target_label, validate_manifest
from scripts.mini_pose_train import read_json, save_json
from src.data.syrip_release import released_rows


class ReviewQueue:
    def __init__(self, manifest, dataset, shortlist=False):
        self.manifest = safe_manifest(manifest)
        self.cfg = read_json(CONFIG)
        self.entries = {}
        self.hints = {}
        if dataset=="syrip":
            for role in ("train","validation"):
                for row in released_rows(role):
                    self.entries[row["sample_id"]] = {
                        "id":row["sample_id"],"source":str(ROOT/"Data/syrip"/row["image"]),
                        "sha256":row["sha256"],"role":role,"scene_id":row["scene_group"],
                        "provenance_id":row["provenance_id"],"sequence_id":"",
                    }
            hints = SYRIP_OUTPUT
        else:
            if not MINI_OUTPUT.is_file():
                raise ValueError("Generate MINI-RGBD proposals before opening this queue")
            hints = MINI_OUTPUT
            for path,(_,row) in mini_registry().items():
                self.entries[row["sample_id"]] = {
                    "id":row["sample_id"],"source":str(path),"sha256":row["rgb_sha256"],"role":row["role"],
                    "sequence_id":row["sequence"],"provenance_id":row["group_id"],"scene_id":row["group_id"],
                }
        if hints.is_file():
            with hints.open(newline="",encoding="utf-8") as fp:
                for row in csv.DictReader(fp):
                    entry = self.entries.get(row["sample_id"])
                    if entry is None or row["source_sha256"]!=entry["sha256"] or entry["role"]!=row["role"]:
                        raise ValueError("Proposal outside the signed review catalog")
                    if row["proposal"]:
                        self.hints[entry["id"]] = row
        if dataset=="mini":
            self.entries = {id:self.entries[id] for id in sorted(
                self.hints,key=lambda id:(self.hints[id]["proposal"]!="lateral",
                                          -float(self.hints[id]["joint_side_strength"])))}
        if shortlist:
            with (ROOT/"reports/aya_final/syrip_posture_shortlist.csv").open(newline="",encoding="utf-8") as stream:
                selected=list(csv.DictReader(stream))
            self.entries={row["sample_id"]:self.entries[row["sample_id"]] for row in selected}

    @contextmanager
    def rows(self):
        with self.manifest.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            rows = read_json(self.manifest) if self.manifest.exists() else []
            yield rows

    @staticmethod
    def bucket(rows):
        return {r["source"]:r for r in rows if r.get("frame") is None}

    @staticmethod
    def allowed(row, phase, reviewer):
        if phase=="first":
            return row is None
        if row is None:
            return False
        if phase=="second":
            return row["status"]=="pending_second_review" and row["reviewer"].casefold()!=reviewer.casefold()
        return phase=="metadata" and row["status"]=="pending_provenance"

    def next(self, phase, reviewer, excluded):
        with self.rows() as rows:
            existing = self.bucket(rows)
            eligible = [e for e in self.entries.values() if self.allowed(existing.get(e["source"]),phase,reviewer)]
            if phase=="second":
                eligible.sort(key=lambda e: hashlib.sha256(f"{reviewer.casefold()}:{e['id']}".encode()).digest())
            item = next((e for e in eligible if e["id"] not in excluded),None)
            return {"remaining":len(eligible),"total":len(self.entries),"item":None if item is None else {
                **{key:item[key] for key in ("id","role","sequence_id","scene_id","provenance_id")},
                "suggestion_available":phase=="first" and item["id"] in self.hints}}

    def hint(self, sample, phase, reviewer, provisional):
        with self.rows() as rows:
            if (phase!="first" or provisional not in REVIEW_LABELS
                    or not self.allowed(self.bucket(rows).get(self.entries[sample]["source"]),phase,reviewer)):
                raise ValueError("Suggestions are available only after a provisional first reading")
            hint = self.hints.get(sample)
            return None if hint is None else {key:hint[key] for key in
                ("proposal","model_score","torso_roll_deg","smil_alignment") if key in hint}

    def submit(self, data):
        entry = self.entries[data["sample"]]
        reviewer, phase = data["reviewer"],data["phase"]
        with self.rows() as rows:
            row = self.bucket(rows).get(entry["source"])
            if not self.allowed(row,phase,reviewer):
                raise ValueError("Review already recorded or reviewer is ineligible")
            if phase!="metadata":
                label, evidence = data.get("label"),data.get("evidence","").strip()
                if label not in REVIEW_LABELS or not evidence:
                    raise ValueError("Choose a posture and describe the visible evidence or uncertainty")
            if phase=="first":
                frame = frame_at(Path(entry["source"]),None)
                row = {"sample_id":entry["id"],"source":entry["source"],"source_sha256":entry["sha256"],
                       "raster_sha256":raster_sha(frame),"frame":None,"role":None,
                       "label":target_label(label),"source_posture":label,"evidence":evidence,
                       "reviewer":reviewer,"rights_reference":"","infant_id":"","sequence_id":entry["sequence_id"],
                       "scene_id":entry["scene_id"],"provenance_id":entry["provenance_id"],
                       "first_provisional":data.get("provisional") if data.get("provisional") in REVIEW_LABELS else label,
                       "suggestion_revealed":bool(data.get("suggestion_revealed") and entry["id"] in self.hints),
                       "status":"pending_second_review"}
                rows.append(row)
            if phase=="second":
                row.update(second_reviewer=reviewer,second_label=target_label(label),
                           second_source_posture=label,second_evidence=evidence)
                row["status"] = "pending_provenance" if row["label"]==row["second_label"] else "disagreement"
            for key in ("rights_reference","infant_id","sequence_id"):
                incoming = data.get(key,"").strip()
                if incoming and row[key] and incoming!=row[key]:
                    raise ValueError(f"Conflicting evidence for {key}")
                if incoming:
                    row[key] = incoming
            if row["status"]=="pending_provenance" and all(row[k] for k in ("rights_reference","infant_id","sequence_id")):
                row["status"],row["role"] = "qualified",entry["role"]
                try:
                    validate_manifest(rows,self.cfg)
                except (OSError, ValueError) as error:
                    row["status"],row["role"],row["qualification_error"] = "pending_provenance",None,str(error)
                else:
                    row.pop("qualification_error",None)
            save_json(self.manifest,rows)
            return {"status":row["status"],"blocker":row.get("qualification_error")}


def serve(queue, port, auto_open):
    token = secrets.token_urlsafe(24)
    html = (ROOT/"scripts/posture_annotation.html").read_text().replace("__TOKEN__",token)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, status, payload, mime="application/json"):
            self.send_response(status)
            self.send_header("Content-Type",mime)
            self.send_header("Cache-Control","no-store")
            self.send_header("X-Content-Type-Options","nosniff")
            self.send_header("Referrer-Policy","no-referrer")
            self.send_header("Content-Length",str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def reply(self,status,data):
            self.send(status,json.dumps(data,ensure_ascii=False).encode())

        def do_GET(self):
            url = urlparse(self.path)
            if url.path=="/" and parse_qs(url.query).get("token")==[token]:
                self.send(200,html.encode(),"text/html; charset=utf-8")
            elif url.path=="/image" and parse_qs(url.query).get("token")==[token]:
                try:
                    sample = parse_qs(url.query)["sample"][0]
                    raster = frame_at(Path(queue.entries[sample]["source"]),None)
                    height,width = raster.shape[:2]
                    scale = min(1.,1200/max(width,height))
                    if scale<1:
                        raster = cv2.resize(raster,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
                    ok,jpg = cv2.imencode(".jpg",raster)
                    if not ok:
                        raise ValueError("Could not encode image")
                    self.send(200,jpg.tobytes(),"image/jpeg")
                except (KeyError,ValueError,OSError) as error:
                    self.reply(404,{"error":str(error)})
            else:
                self.reply(404,{"error":"Page introuvable"})

        def do_POST(self):
            if self.headers.get("X-Review-Token")!=token or self.headers.get_content_type()!="application/json":
                self.reply(403,{"error":"Session locale invalide"})
                return
            try:
                length = int(self.headers.get("Content-Length","0"))
                if not 0<length<=65536:
                    raise ValueError("Invalid request length")
                data = json.loads(self.rfile.read(length))
                reviewer, phase = data["reviewer"].strip(), data["phase"]
                if not reviewer or len(reviewer)>120 or phase not in ("first","second","metadata"):
                    raise ValueError("Choose a reviewer identifier and a valid phase")
                data["reviewer"] = reviewer
                if self.path=="/next":
                    result = queue.next(phase,reviewer,data.get("excluded",[]))
                elif self.path=="/hint":
                    result = queue.hint(data["sample"],phase,reviewer,data.get("provisional"))
                elif self.path=="/submit":
                    result = queue.submit(data)
                else:
                    self.reply(404,{"error":"Page introuvable"})
                    return
                self.reply(200,result)
            except (KeyError,TypeError,ValueError,OSError) as error:
                self.reply(400,{"error":str(error)})

    with HTTPServer(("127.0.0.1",port),Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/?token={token}"
        print(f"Interface locale ouverte sur {url}",flush=True)
        if auto_open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,default=PRIVATE/"posture-labels-v1.json")
    parser.add_argument("--dataset",choices=("syrip","mini"),default="syrip")
    parser.add_argument("--port",type=int,default=8765)
    parser.add_argument("--open",action="store_true")
    parser.add_argument("--shortlist",action="store_true",help="Review the diverse SyRIP shortlist")
    args = parser.parse_args()
    if args.shortlist and args.dataset!="syrip":
        parser.error("--shortlist is available for SyRIP")
    serve(ReviewQueue(args.manifest,args.dataset,args.shortlist),args.port,args.open)
