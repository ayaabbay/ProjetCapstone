"""Compare only the official archive directory with pinned SyRIP roles."""

from collections import Counter
import io
import json
from pathlib import Path, PurePosixPath
import sys
from urllib.request import Request, urlopen
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.syrip_security_audit import signed_inventories
from src.data.syrip_release import SOURCE, released_rows, verified_bytes

URL = "https://coe.northeastern.edu/Research/AClab/SyRIP/SyRIP_Posture.zip"
SIZE = 161368421
ETAG = '"99e4965-61c5e2a9252c0"'


class Tail(io.RawIOBase):
    def __init__(self):
        self.position = 0
        self.bytes_read = 0

    def seek(self, offset, whence=0):
        self.position = {0: 0, 1: self.position, 2: SIZE}[whence] + offset
        return self.position

    def tell(self):
        return self.position

    def seekable(self):
        return True

    def read(self, n=-1):
        start = self.position
        end = SIZE if n<0 else min(start+n, SIZE)
        if end <= start:
            return b""
        if start < SIZE-2*2**20:
            raise ValueError("Only the bounded ZIP tail may be read")
        headers = {"Range": f"bytes={start}-{end-1}", "If-Match": ETAG, "Accept-Encoding": "identity"}
        with urlopen(Request(URL, headers=headers), timeout=30) as response:
            if (response.status!=206 or response.headers.get("ETag")!=ETAG
                    or response.headers.get("Content-Range")!=f"bytes {start}-{end-1}/{SIZE}"):
                raise OSError("Unverified ZIP directory range")
            data = response.read(end-start+1)
        if len(data)!=end-start:
            raise OSError("Truncated ZIP directory")
        self.position = end
        self.bytes_read += len(data)
        return data


def main():
    tail = Tail()
    with zipfile.ZipFile(tail) as z:
        entries = z.infolist()
        annotation_members = [x.filename for x in entries if x.filename.lower().endswith((".json",".csv",".xlsx"))]
    pictures = [x for x in entries if x.filename.lower().endswith((".jpg",".jpeg",".png"))]
    roles = {role: released_rows(role) for role in ("train","validation")}
    master, _ = signed_inventories()
    reserved_names = {PurePosixPath(r["image"]).name.casefold() for r in master if r["role"]=="test"}
    listed = {}
    for split, flag in (("train", "train"), ("validation", "validate")):
        group = [x for x in pictures if any(p.casefold().startswith(flag) for p in PurePosixPath(x.filename).parts[:-1])]
        names = {PurePosixPath(x.filename).name.casefold() for x in group}
        crc = {(x.file_size,x.CRC) for x in group}
        match = {}
        for role, cohort in roles.items():
            hashes = Counter()
            for r in cohort:
                blob = verified_bytes(SOURCE, r["image"], r["sha256"])
                hashes["name"] += PurePosixPath(r["image"]).name.casefold() in names
                hashes["identical_crc_and_size"] += (len(blob),zlib.crc32(blob)) in crc
            match[role] = dict(hashes)
        listed[split] = {"pictures": len(group), "matches_local_development": match,
                         "matches_local_reserved_by_name_only": len(names & reserved_names)}
    print(json.dumps({"official":URL, "bytes":SIZE, "etag":ETAG, "archive_transferred_bytes":tail.bytes_read,
                      "central_entries":len(entries), "pictures":len(pictures), "annotation_members":annotation_members,
                      "overlap":listed, "archive_payloads_opened":0}, allow_nan=False))


if __name__ == "__main__":
    main()
