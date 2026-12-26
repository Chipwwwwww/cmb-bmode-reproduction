"""Check all published PySM template bytes used for Paper I, without a download.

Run with requirements-prd-maps.txt in the same environment as the map job.
The search order mirrors pysm3.utils.data.RemoteData in version 3.4.6.
The reference hashes identify our input files, not a signature by NERSC.
"""
from __future__ import annotations

import csv
from hashlib import file_digest
from pathlib import Path, PurePosixPath
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "evidence/pysm-templates.csv"
BASE = "https://portal.nersc.gov/project/cmb/pysm-data/"


def manifest(file=MANIFEST):
    rows = {}
    with file.open(newline="") as stream:
        for row in csv.DictReader(stream):
            url = row["source"]
            key = url.removeprefix(BASE)
            parts = PurePosixPath(key).parts
            if (not url.startswith(BASE) or not parts or ".." in parts or
                    key.startswith("/") or "\\" in key or key in rows or
                    not re.fullmatch(r"[0-9a-f]{64}", row["sha256"]) or int(row["bytes"]) < 1):
                raise ValueError(f"invalid or duplicate template entry {url}")
            rows[key] = int(row["bytes"]), row["sha256"]
    if not rows:
        raise ValueError("empty template inventory")
    return rows


def verify(expected, folders, cached):
    errors = []
    for key, (nbytes, digest) in expected.items():
        # Local overrides take precedence over the copy in the Astropy cache.
        path = next((p / key for p in folders if (p / key).exists()), None)
        if path is None and BASE + key in cached:
            path = Path(cached[BASE + key])
        if path is None or not path.is_file():
            errors.append(f"{key} missing")
            continue
        if path.stat().st_size != nbytes:
            errors.append(f"{key} size differs")
            continue
        with path.open("rb") as src:
            if file_digest(src, "sha256").hexdigest() != digest:
                errors.append(f"{key} SHA-256 differs")
    return errors


def main():
    from astropy.utils.data import cache_contents
    from pysm3.utils.data import RemoteData

    expected = manifest()
    provider = RemoteData()
    if provider.data_url != BASE:
        raise RuntimeError("Review the input source after a PySM data URL change.")
    dirs = [Path.cwd(), *map(Path, provider.data_folders)]
    errors = verify(expected, dirs, cache_contents())
    if errors:
        sys.exit("\n".join(errors))
    print(f"PySM inputs verified: {len(expected)} files, {sum(n for n,_ in expected.values())} bytes")


if __name__ == "__main__":
    main()
