"""Recompute the B-mode detection examples with Python 3.12.

Without options this verifies the payload using the Python standard library.
See README.md for the reference, numerical and map-inclusive runs.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parent
NUM = ("reference forecast interval symmetric geometry small envelopes design "
       "design_interval curves replay calibration response_interval cleaning_interval").split()
MAPS = "maps_centre maps_fitted maps_leak maps_planned sky_check map_precision scatter".split()


def inventory():
    files = {}
    for line in (ROOT/"SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        f = ROOT/name
        if (name in files or not f.is_file() or f.is_symlink() or
                not f.resolve().is_relative_to(ROOT) or sha256(f.read_bytes()).hexdigest() != digest):
            raise ValueError("Missing, duplicate, or changed file " + name)
        files[name] = digest
    if "reproduce.py" not in files or "expected.json" not in files:
        raise ValueError("Incomplete inventory")
    print("Matched", len(files), "release files", flush=True)
    return files


def commands(mode, workers):
    if mode != "render":
        yield "verify/check_limits.py"
    if mode == "reference":
        yield "verify/paper_i_reference.py"
        yield "verify/paper_i_small.py"
        yield "verify/paper_i_geometry.py"
        return
    if mode != "render":
        yield "verify/paper_i_templates.py"
        if mode == "full":
            for stage in ("prepare", "simulate", "collect", "precision"):
                yield f"scripts/rebuild_paper_i_maps.py {stage} --workers {workers}"
        for test in ("eigen", "order", "composite", "search"):
            yield f"verify/path7_exact.py {test}"
        for name in ("scans", "linear", "fixed", "design", "reach"):
            yield f"verify/path7_{name}.py"
        for name in NUM:
            args = f" --workers {workers}" if name == "interval" else ""
            yield f"verify/paper_i_{name}.py{args}"
    for part in ("tables", "evidence", "figures"):
        yield f"outputs/{part}.py"
    yield "export/evidence/verify_projections.py"


def launch(mode, dest, py_maps, workers, strict):
    files = inventory()
    if mode == "verify":
        return
    if dest is None or dest.exists() or dest.resolve().is_relative_to(ROOT):
        raise ValueError("Supply a new --out directory outside the release")
    if mode == "full" and (not py_maps or not os.access(py_maps, os.X_OK)):
        raise ValueError("Supply the second interpreter with --maps-python")
    logdir = dest/"logs"
    work = dest/"work"
    dest.mkdir(parents=True)
    logdir.mkdir()
    (work/"results").mkdir(parents=True)
    used = set()
    for name in files:
        if name.startswith("results/"):
            # Never stage a reference value in the place of a fresh calculation.
            if mode == "render" or (mode == "numeric" and Path(name).stem[8:] in MAPS):
                used.add(name)
            else:
                continue
        elif not name.startswith(("src/", "scripts/", "verify/", "data/", "outputs/")) and name not in (
                "evidence/pysm-templates.csv", "export/evidence/verify_projections.py"):
            continue
        target = work/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/name, target)
    expected = json.loads((ROOT/"expected.json").read_text())
    if mode == "reference":
        expected = {f"results/paper_i_{n}.json": expected[f"results/paper_i_{n}.json"]
                    for n in ("reference", "small", "geometry")}
    for name in used:
        del expected[name]
    if any((work/n).exists() for n in expected):
        raise ValueError("Existing output in workspace")
    env = dict(os.environ, WORKERS=str(workers), PYTHONHASHSEED="0", PYTHONNOUSERSITE="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", MPLBACKEND="Agg", MPLCONFIGDIR=str(dest/"mpl"))
    for key in ("PYTHONPATH", "PYSM_CACHE", "PAPER_I_COMPLEX128", "SOURCE_DATE_EPOCH"):
        env.pop(key, None)
    summary = dict(mode=mode, python=platform.python_version(), platform=platform.system(),
                   machine=platform.machine(), workers=workers, reused=sorted(used), steps=[])

    def record():
        (dest/"run.json").write_text(json.dumps(summary, indent=2)+"\n")
    for i, cmd in enumerate(commands(mode, workers), 1):
        log = logdir/f"{i:02d}.log"
        print(i, cmd, flush=True)
        interpreter = py_maps if cmd.startswith("scripts/rebuild_paper_i_maps.py") else sys.executable
        start = monotonic()
        with log.open("wb") as stream:
            rc = subprocess.run([interpreter, "-u", *cmd.split()], cwd=work, env=env,
                                stdout=stream, stderr=subprocess.STDOUT).returncode
        summary["steps"].append(dict(command=cmd, seconds=round(monotonic()-start, 2), exit=rc))
        record()
        if rc:
            raise RuntimeError(f"Command failed, inspect {log}")
        if cmd.endswith("verify_projections.py"):
            shutil.copyfile(log, work/"export/evidence/projection-check.csv")
    missing = [n for n in expected if not (work/n).is_file()]
    actual = {n:sha256((work/n).read_bytes()).hexdigest() for n in expected if n not in missing}
    different = [n for n in actual if actual[n] != expected[n]]
    summary.update(actual=actual, missing=missing, different=different)
    record()
    print(len(actual)-len(different), "of", len(expected), "recomputed files byte-identical")
    for name in missing + different:
        print("missing" if name in missing else "different", name)
    if missing or (different and strict):
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("verify", "reference", "render", "numeric", "full"),
                   nargs="?", default="verify")
    p.add_argument("--out", type=lambda s:Path(s).expanduser().resolve())
    p.add_argument("--maps-python", type=lambda s:Path(s).expanduser().absolute())
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--strict", action="store_true", help="fail if any recomputed bytes differ")
    args = p.parse_args()
    if args.workers < 1:
        p.error("at least one worker needed")
    launch(args.mode, args.out, args.maps_python, args.workers, args.strict)
