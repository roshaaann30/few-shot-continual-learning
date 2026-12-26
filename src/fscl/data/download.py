"""Dataset download helpers (standard library only).

Only the sources documented in ``docs/DATASETS.md`` are supported; the URLs are fixed in
code and never taken from user input. Downloads are idempotent: existing files with the
expected size are skipped, and a ``SOURCE.json`` manifest records exactly what was fetched
(source, revision, file count, total bytes) so that dataset versions are traceable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

MVTEC_HF_REPO = "foersben/mvtec-ad"
# Pin the mirror revision so the dataset version is fixed. Updated deliberately only.
MVTEC_HF_REVISION_DEFAULT = "c75b39616f84db43677bcc8228caaafaf5096d7f"
NEU_CLS_URL = "https://ndownloader.figshare.com/files/54094775"
NEU_CLS_SHA256 = "df3f85c2826ac2f3b9fa1a9bc750781a80775c9fba00f7b8bc86138bfb4b1e94"

_DEFECT_FILE = re.compile(r"^(?P<cat>[a-z_]+)/test/(?P<defect>[a-z_]+)/(?P<name>\d+\.png)$")


def _get_json(url: str) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "fscl-dataset-fetch/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)


def _fetch(url: str, dest: Path, expected_size: int | None = None) -> int:
    if dest.exists() and (expected_size is None or dest.stat().st_size == expected_size):
        return dest.stat().st_size
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "fscl-dataset-fetch/0.1"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as fh:
        while chunk := resp.read(1 << 16):
            fh.write(chunk)
    size = tmp.stat().st_size
    if expected_size is not None and size != expected_size:
        tmp.unlink()
        raise OSError(f"size mismatch for {url}: got {size}, expected {expected_size}")
    tmp.replace(dest)
    return size


def download_mvtec_defects(
    root: Path, revision: str = MVTEC_HF_REVISION_DEFAULT, workers: int = 8
) -> dict[str, Any]:
    """Download the anomalous test images of MVTec AD (defect types only, no masks/no 'good').

    Layout: ``root/<category>/<defect_type>/<id>.png``.
    """
    info = _get_json(
        f"https://huggingface.co/api/datasets/{MVTEC_HF_REPO}/revision/{revision}?blobs=true"
    )
    sha = info["sha"]
    files = []
    for sib in info["siblings"]:
        m = _DEFECT_FILE.match(sib["rfilename"])
        if m and m["defect"] != "good":
            files.append((sib["rfilename"], int(sib["size"]), m))
    if not files:
        raise RuntimeError("no defect images found in mirror listing; mirror layout changed?")
    log.info("MVTec AD mirror %s@%s: %d defect images", MVTEC_HF_REPO, sha[:10], len(files))

    def job(item: tuple[str, int, re.Match[str]]) -> int:
        rfile, size, m = item
        url = f"https://huggingface.co/datasets/{MVTEC_HF_REPO}/resolve/{sha}/{rfile}"
        return _fetch(url, root / m["cat"] / m["defect"] / m["name"], size)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        total = sum(pool.map(job, files))
    manifest = {
        "source": f"hf://datasets/{MVTEC_HF_REPO}",
        "revision": sha,
        "subset": "test split, anomalous images only",
        "files": len(files),
        "bytes": total,
        "license": "CC BY-NC-SA 4.0 (MVTec AD)",
    }
    (root / "SOURCE.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def download_neu_cls(root: Path) -> dict[str, Any]:
    """Download NEU-CLS (figshare article 28903550) and flatten to ``root/<class>/<file>.jpg``."""
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "NEU-CLS.zip"
    _fetch(NEU_CLS_URL, archive)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != NEU_CLS_SHA256:
        raise OSError(f"NEU-CLS checksum mismatch: {digest}")
    count = 0
    with zipfile.ZipFile(archive) as zf:
        for name in zf.namelist():
            if not name.lower().endswith(".jpg"):
                continue
            stem = Path(name).name
            cls = re.sub(r"_\d+\.jpg$", "", stem.lower())
            if "/" in cls or ".." in cls:
                raise ValueError(f"unexpected file name in archive: {name}")
            dest = root / "images" / cls / stem
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(zf.read(name))
            count += 1
    manifest = {
        "source": NEU_CLS_URL,
        "sha256": digest,
        "files": count,
        "license": "not stated by distributor; treated as research-only",
    }
    (root / "SOURCE.json").write_text(json.dumps(manifest, indent=2))
    return manifest


_NORMAL_FILE = re.compile(r"^(?P<cat>[a-z_]+)/train/good/(?P<name>\d+\.png)$")
NORMAL_PER_PRODUCT_DEFAULT = 50
NORMAL_SAMPLE_SEED = 0


def select_normal_files(
    rfilenames: list[str], per_product: int, seed: int = NORMAL_SAMPLE_SEED
) -> list[str]:
    """A seeded sample of ``per_product`` defect-free *training* images per product.

    Only MVTec's ``train/good`` images are eligible: they are disjoint from every defect
    image used for few-shot episodes (all of which come from ``test/``).
    """
    by_cat: dict[str, list[str]] = {}
    for f in rfilenames:
        if m := _NORMAL_FILE.match(f):
            by_cat.setdefault(m["cat"], []).append(f)
    out: list[str] = []
    for cat in sorted(by_cat):
        files = sorted(by_cat[cat])
        order = sorted(files, key=lambda f: hashlib.sha256(f"{seed}:{f}".encode()).hexdigest())
        out += sorted(order[:per_product])
    return out


def download_mvtec_normals(
    root: Path,
    per_product: int = NORMAL_PER_PRODUCT_DEFAULT,
    revision: str = MVTEC_HF_REVISION_DEFAULT,
    workers: int = 8,
) -> dict[str, Any]:
    """Download a fixed sample of MVTec AD defect-free training images (D31).

    Layout: ``root/<category>/<id>.png``, kept apart from the defect images so the defect
    dataset (its classes and fingerprint) is unchanged.
    """
    info = _get_json(
        f"https://huggingface.co/api/datasets/{MVTEC_HF_REPO}/revision/{revision}?blobs=true"
    )
    sha = info["sha"]
    sizes = {sib["rfilename"]: int(sib["size"]) for sib in info["siblings"]}
    files = select_normal_files(list(sizes), per_product)
    if not files:
        raise RuntimeError("no train/good images found in mirror listing; layout changed?")

    def job(rfile: str) -> int:
        m = _NORMAL_FILE.match(rfile)
        assert m is not None
        url = f"https://huggingface.co/datasets/{MVTEC_HF_REPO}/resolve/{sha}/{rfile}"
        return _fetch(url, root / m["cat"] / m["name"], sizes[rfile])

    with ThreadPoolExecutor(max_workers=workers) as pool:
        total = sum(pool.map(job, files))
    manifest = {
        "source": f"hf://datasets/{MVTEC_HF_REPO}",
        "revision": sha,
        "subset": f"train/good, {per_product} per product (sha256-ranked, seed "
        f"{NORMAL_SAMPLE_SEED})",
        "files": len(files),
        "bytes": total,
        "license": "CC BY-NC-SA 4.0 (MVTec AD)",
    }
    (root / "SOURCE.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Download supported datasets")
    p.add_argument("dataset", choices=["mvtec_ad", "mvtec_ad_normal", "neu_cls"])
    p.add_argument("--root", type=Path, default=Path("data/raw"))
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.dataset == "mvtec_ad":
        print(json.dumps(download_mvtec_defects(args.root / "mvtec_ad"), indent=2))
    elif args.dataset == "mvtec_ad_normal":
        print(json.dumps(download_mvtec_normals(args.root / "mvtec_ad_normal"), indent=2))
    else:
        print(json.dumps(download_neu_cls(args.root / "neu_cls"), indent=2))


if __name__ == "__main__":
    main()
