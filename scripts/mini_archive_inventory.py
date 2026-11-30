"""Inspect only the official MINI-RGBD ZIP directory using bounded HTTP ranges."""

import argparse
from collections import Counter
import io
import ipaddress
import json
from pathlib import Path, PurePosixPath
import subprocess
import zipfile

URL = "https://obj-web.iosb.fraunhofer.de/content/sensornetze/bewegungsanalyse/MINI-RGBD_web.zip"
SIZE = 7303947900
ETAG = '"6aa784c1d61fd71:0"'
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/finetuning/syrip-security-v2"


class ZipRanges(io.RawIOBase):
    def __init__(self, address=None):
        self.position = 0
        self.window = None
        self.cached_only = False
        self.address = ipaddress.IPv4Address(address) if address else None
        if self.address and not self.address.is_global:
            raise ValueError("Expected a public address returned by the official TLS endpoint")

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        base = {0: 0, 1: self.position, 2: SIZE}[whence]
        if base + offset < 0:
            raise OSError("Invalid ZIP seek")
        self.position = base + offset
        return self.position

    def seekable(self):
        return True

    def read(self, n=-1):
        end = SIZE if n == -1 else min(SIZE, self.position+n)
        if end <= self.position:
            return b""
        length = end-self.position
        if self.window is not None:
            start, data = self.window
            if start <= self.position and end <= start+len(data):
                blob = data[self.position-start:end-start]
                self.position = end
                return blob
        if self.cached_only:
            raise ValueError("ZIP media reads must stay inside a selected window")
        if length > 32 * 2**20:
            raise ValueError("ZIP directory window exceeds the bounded metadata budget")
        blob = self.fetch(self.position,end)
        self.position = end
        return blob

    def fetch(self, start, end):
        block = 2**20
        return b"".join(self._load_range(offset,min(end,offset+block)) for offset in range(start,end,block))

    def _load_range(self, start, end):
        output = bytearray()
        empty_attempts = 0
        while start < end:
            window = f"{start}-{end-1}"
            length = end-start
            cmd = ["curl","--silent","--show-error","--fail","--include",
                   "--max-time","25","--max-filesize",str(length),
                   "--header",f"If-Match: {ETAG}","--range",window]
            if self.address:
                cmd += ["--resolve",f"obj-web.iosb.fraunhofer.de:443:{self.address}"]
            cmd.append(URL)
            result = subprocess.run(cmd,capture_output=True)
            header, sep, blob = result.stdout.partition(b"\r\n\r\n")
            if header.startswith(b"HTTP/1.1 200 Connection established"):
                header, sep, blob = blob.partition(b"\r\n\r\n")
            headers = dict(line.lower().split(b": ",1) for line in header.splitlines()[1:] if b": " in line)
            if sep and header and b" 206" in header.splitlines()[0]:
                if (headers.get(b"content-range") != f"bytes {window}/{SIZE}".encode()
                        or headers.get(b"etag") != ETAG.encode() or len(blob)>length):
                    raise OSError("Official archive identity or partial response changed")
                if result.returncode in (0,18,28,56) and blob:
                    output.extend(blob)
                    start+=len(blob)
                    empty_attempts=0
                    continue
            elif header and (b" 200" in header.splitlines()[0] or b" 412" in header.splitlines()[0]):
                raise OSError("The server did not respect the pinned archive range")
            empty_attempts+=1
            if empty_attempts>=3:
                raise OSError(f"Official ZIP range {window} failed three times: {result.stderr.decode(errors='replace').strip()}")
        return bytes(output)


def inventory():
    with zipfile.ZipFile(ZipRanges()) as archive:
        counts, size_by_seq = {}, Counter()
        selected, names = [], []
        for item in archive.infolist():
            parsed = PurePosixPath(item.filename).parts
            if len(parsed) != 4 or not parsed[1].isdigit() or item.is_dir():
                continue
            seq, modality, name = parsed[1:]
            counts.setdefault(seq, Counter())[modality] += 1
            if seq == "03":
                continue  # Only aggregate central directory metadata for the reserved sequence.
            if seq in {"09", "10", "11", "12"} and modality in {"rgb","depth","fg_mask","joints_2Ddep","joints_3D"}:
                size_by_seq[seq] += item.file_size
                selected.append({"name":item.filename,"bytes":item.file_size,"compressed":item.compress_size,
                                 "crc32":item.CRC,"offset":item.header_offset})
                names.append(item.filename)
        if not selected or len(set(names)) != len(names):
            raise ValueError("Unexpected official ZIP member namespace")
        return {"url":URL,"size":SIZE,"etag":ETAG,"counts":counts,"additional_uncompressed_bytes":size_by_seq,
                "selected":selected,"payload_read_bytes":0}


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    result = inventory()
    with (OUT/"mini-official-index.json").open("x") as stream:
        json.dump(result, stream, indent=2)
    print({k:v for k,v in result.items() if k != "selected"}, flush=True)
