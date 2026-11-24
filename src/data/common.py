"""Configuration, chemins sûrs et primitives de lecture partagées."""
from __future__ import annotations

import hashlib
import json
import os
import stat as stat_module
import shutil
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASETS = ("AIR_400", "MINI-RGBD_web", "syrip", "infanface-public", "neonatal_robin_polysomnography")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


def check_disk_space(path: Path, minimum_bytes=2 * 1024**3) -> dict:
    """Arrête une campagne avant écriture si la marge disponible devient insuffisante."""
    usage = shutil.disk_usage(path)
    result = {"checked_at_utc": datetime.now(timezone.utc).isoformat(),
              "free_bytes": usage.free, "minimum_bytes": minimum_bytes}
    if usage.free < minimum_bytes:
        raise OSError(f"Espace insuffisant : {usage.free / 1024**3:.2f} Gio libres ; minimum {minimum_bytes / 1024**3:.1f} Gio. Aucun nettoyage automatique.")
    return result


class DataNotLocalError(OSError):
    """Entrée File Provider visible, mais contenu non présent sur le disque."""


def is_local(path: Path) -> bool:
    return path.is_file() and not getattr(path.stat(),"st_flags",0) & getattr(stat_module,"SF_DATALESS",0x40000000)


def require_local(path: Path):
    if not is_local(path):
        raise DataNotLocalError(f"Contenu non local (dataless) ou fichier absent : {path}")


def data_root(value=None) -> Path:
    """Priorité : argument, NANNYCARE_DATA_ROOT, configuration locale, ./Data."""
    configured = value or os.environ.get("NANNYCARE_DATA_ROOT")
    config = PROJECT_ROOT / "config.local.json"
    if not configured and config.exists():
        configured = json.loads(config.read_text(encoding="utf-8")).get("data_root")
    root = Path(configured).expanduser() if configured else PROJECT_ROOT / "Data"
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    root = root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dossier Data introuvable : {root}. Configurer NANNYCARE_DATA_ROOT.")
    return root


def dataset_root(name: str, root=None) -> Path:
    path = data_root(root) / name
    if not path.is_dir():
        raise FileNotFoundError(f"Dataset absent : {path}")
    return path


def checked_path(root: Path, relative) -> Path:
    """Empêche une annotation de lire un fichier hors du dataset."""
    path = (root / str(relative)).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Chemin hors du dataset : {relative}")
    return path


def output_dir(path, root=None) -> Path:
    source, output = data_root(root), Path(path).expanduser().resolve()
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Les sorties doivent être séparées du dossier Data (ni parent, ni sous-dossier).")
    output.mkdir(parents=True, exist_ok=True)
    return output


def sha256(path: Path) -> str:
    require_local(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value):
    def encode(item):
        if hasattr(item, "item"):
            return item.item()
        if hasattr(item, "tolist"):
            return item.tolist()
        return str(item)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False, default=encode) + "\n", encoding="utf-8")


def read_image(path: Path, unchanged=False):
    import cv2
    require_local(path)
    flag = cv2.IMREAD_UNCHANGED if unchanged else cv2.IMREAD_COLOR
    image = cv2.imread(str(path), flag)
    if image is None:
        raise ValueError(f"Image illisible : {path}")
    return image


def read_video_frame(path: Path, index=0):
    import cv2
    require_local(path)
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Vidéo illisible : {path}")
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"Frame {index} illisible : {path}")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        capture.release()
