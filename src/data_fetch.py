"""Inspect and download the public OSF datasets, recording provenance.

Usage: python -m src.data_fetch [--list-only]

Writes data/raw/manifest.json (file, size, SHA-256, OSF checksum match) and
data/raw/fetch_log.txt (every HTTP status or error). Exits with status 2, leaving the log,
if a dataset cannot be reached.

Das et al. Experiment 2 (added on the author's decision, 9 Dec 2026): its original file names
and some columns contain Prolific IDs, and some columns hold free-text demographics. Its files
are therefore saved under anonymous names derived from the OSF file id
(``p<first 12 hex digits of SHA-256(osf file id)>.xlsx``). The original names are never written
to disk, printed or logged, and the manifest records only the OSF file id and the checksums. The
raw files themselves are kept byte-for-byte so that their SHA-256 can be checked against OSF.
They stay in data/raw/ (ignored by git). The loader in src/data_preprocess.py keeps only
whitelisted keypress columns, so IDs and free text never reach data/processed/ or results/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
API = "https://api.osf.io/v2/nodes/{}/files/osfstorage/"

# The parent nodes named in the papers hold no files; data live in child components.
SOURCES = {
    "gupta_rickard_2024": dict(node="j3uc8", view_only=None, keep=r"^/data/.*\.csv$"),
    "gupta_rickard_2022": dict(node="khaqv", view_only=None, keep=r"^/br.*\.csv$"),
    "das_2025_exp1": dict(node="5d6ew", view_only="bae01453135847bbb3526b731271f86a",
                          keep=r"/Experiment 1 in-lab study/.*\.mat$",
                          folders=r"Datasets from all experiments|Experiment 1 in-lab study"),
    "das_2025_exp2": dict(node="5d6ew", view_only="bae01453135847bbb3526b731271f86a",
                          keep=r"/Experiment 2 online study/.*\.xlsx$",
                          folders=r"Datasets from all experiments|Experiment 2 online study", anonymise=True),
    "das_2025_exp3": dict(node="5d6ew", view_only="bae01453135847bbb3526b731271f86a",
                          keep=r"/Experiment 3 with advance information/.*\.mat$",
                          folders=r"Datasets from all experiments|Experiment 3 with advance information"),
    "das_2025_exp4": dict(node="5d6ew", view_only="bae01453135847bbb3526b731271f86a",
                          keep=r"/Experiment 4 without advance information/.*\.mat$",
                          folders=r"Datasets from all experiments|Experiment 4 without advance information"),
}


def anon_name(osf_id: str, suffix: str) -> str:
    """Anonymous, stable file name for sources whose original names hold IDs."""
    return "p" + hashlib.sha256(osf_id.encode()).hexdigest()[:12] + suffix


class Client:
    def __init__(self) -> None:
        self.s, self.log = requests.Session(), []

    def get(self, url: str, view_only: str | None, tries: int = 8) -> requests.Response:
        params = {"view_only": view_only} if view_only and "view_only" not in url else None
        err = ""
        for t in range(tries):
            try:
                r = self.s.get(url, params=params, timeout=90)
                self.log.append(f"HTTP {r.status_code} {url.split('?')[0]}")
                if r.status_code == 200:
                    return r
                err = f"HTTP {r.status_code}: {r.text[:200]}"
                if r.status_code in (401, 403, 404, 410):
                    break
                if r.status_code == 429:        # OSF rate limit: wait as told, or back off
                    ra = r.headers.get("Retry-After", "")
                    time.sleep(float(ra) if ra.replace(".", "", 1).isdigit() else min(15 * 2**t, 300))
                    continue
            except requests.RequestException as e:
                err = f"{type(e).__name__}: {e}"
                self.log.append(f"ERROR {url.split('?')[0]} {err}")
            time.sleep(2**t)
        raise ConnectionError(err)

    def pages(self, url: str | None, vo: str | None) -> list[dict]:
        out: list[dict] = []
        while url:
            j = self.get(url, vo).json()
            out += j["data"]
            url = (j.get("links") or {}).get("next")
        return out


def list_files(c: Client, node: str, vo: str | None, folders: str | None) -> list[dict]:
    """All files of a node and its child components."""
    def walk(url: str) -> list[dict]:
        out = []
        for f in c.pages(url, vo):
            a = f["attributes"]
            if a["kind"] == "folder":
                if folders is None or re.search(folders, a["name"]):
                    out += walk(f["relationships"]["files"]["links"]["related"]["href"])
            else:
                h = ((a.get("extra") or {}).get("hashes") or {}).get("sha256")
                out.append(dict(node=node, path=a["materialized_path"], size=a["size"],
                                osf_sha256=h, url=f["links"]["download"], osf_id=f["id"]))
        return out

    files = walk(API.format(node))
    for child in c.pages(f"https://api.osf.io/v2/nodes/{node}/children/", vo):
        files += list_files(c, child["id"], vo, folders)
    return files


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# OpenNeuro ds006502 (CC0): behaviour only (keypress events of the day-1 training run). The
# public S3 bucket gives each object's version id and MD5 (ETag); OpenNeuro publishes no
# SHA-256 for these small text files, so the download is checked against the MD5 of the pinned
# object version and its SHA-256 is recorded in the manifest.
OPENNEURO = {"openneuro_ds006502": dict(dataset="ds006502", keep=r"sub-\d+/ses-meg1/meg/.*task-training.*_events\.tsv$")}
S3 = "https://s3.amazonaws.com/openneuro.org"


def fetch_openneuro(c: Client, name: str, src: dict, list_only: bool) -> list[dict]:
    keys, token = [], None
    while True:
        q = f"{S3}?list-type=2&prefix={src['dataset']}/" + (f"&continuation-token={requests.utils.quote(token)}" if token else "")
        x = c.get(q, None).text
        keys += [k for k in re.findall(r"<Key>([^<]+)</Key>", x) if re.search(src["keep"], k)]
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", x)
        if not m:
            break
        token = m.group(1)
    print(f"{name}: {len(keys)} data files")
    if list_only:
        return []
    recs = []
    for k in sorted(keys):
        dest = RAW / name / Path(k).name
        dest.parent.mkdir(parents=True, exist_ok=True)
        head = c.s.head(f"{S3}/{k}", timeout=60)
        etag, ver = head.headers.get("ETag", "").strip('"'), head.headers.get("x-amz-version-id")
        if not (dest.exists() and hashlib.md5(dest.read_bytes()).hexdigest() == etag):
            dest.write_bytes(c.get(f"{S3}/{k}" + (f"?versionId={ver}" if ver else ""), None).content)
        b = dest.read_bytes()
        recs.append(dict(file=str(dest.relative_to(ROOT)), s3_key=k, s3_version_id=ver, bytes=len(b), sha256=sha256(b),
                         repository=f"OpenNeuro {src['dataset']}", md5=hashlib.md5(b).hexdigest(),
                         matches_source=hashlib.md5(b).hexdigest() == etag))
    return recs


def fetch(list_only: bool = False) -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    c, manifest, failed = Client(), {}, {}
    for name, src in SOURCES.items():
        try:
            listing = list_files(c, src["node"], src["view_only"], src.get("folders"))
            wanted = [f for f in listing if re.search(src["keep"], f["path"])]
            print(f"{name}: {len(listing)} files listed, {len(wanted)} data files")
            anon = src.get("anonymise", False)
            if list_only:
                for f in listing:
                    shown = anon_name(f["osf_id"], Path(f["path"]).suffix) if anon and f in wanted else f["path"]
                    print(f"   {f['node']} {shown} {f['size']}")
                continue

            def one(f: dict) -> dict:
                fname = anon_name(f["osf_id"], Path(f["path"]).suffix) if anon else Path(f["path"]).name
                dest = RAW / name / fname
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not (dest.exists() and sha256(dest.read_bytes()) == f["osf_sha256"]):
                    dest.write_bytes(c.get(f["url"], src["view_only"]).content)
                h = sha256(dest.read_bytes())
                return dict(file=str(dest.relative_to(ROOT)), osf_node=f["node"], osf_file_id=f["osf_id"],
                            osf_path=None if anon else f["path"], bytes=dest.stat().st_size, sha256=h,
                            matches_osf=(h == f["osf_sha256"]) if f["osf_sha256"] else None)

            with ThreadPoolExecutor(2) as ex:
                recs = sorted(ex.map(one, wanted), key=lambda r: r["file"])
            if not recs or any(r["matches_osf"] is False for r in recs):
                raise ConnectionError("missing files or checksum mismatch")
            manifest[name] = recs
        except Exception as e:  # noqa: BLE001 - logged, and reported through the exit code
            failed[name] = f"{type(e).__name__}: {e}"
            print(f"{name}: FAILED {failed[name]}", file=sys.stderr)
    for name, src in OPENNEURO.items():
        try:
            recs = fetch_openneuro(c, name, src, list_only)
            if not list_only:
                if not recs or any(not r["matches_source"] for r in recs):
                    raise ConnectionError("missing files or checksum (MD5) mismatch")
                manifest[name] = recs
        except Exception as e:  # noqa: BLE001
            failed[name] = f"{type(e).__name__}: {e}"
            print(f"{name}: FAILED {failed[name]}", file=sys.stderr)
    (RAW / "fetch_log.txt").write_text("\n".join(c.log + [f"FAILED {k}: {v}" for k, v in
                                                        failed.items()]) + "\n")
    if not list_only:
        (RAW / "manifest.json").write_text(json.dumps(dict(sources=manifest, failed=failed),
                                                      indent=1))
    return 2 if failed else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--list-only", action="store_true")
    sys.exit(fetch(ap.parse_args().list_only))
