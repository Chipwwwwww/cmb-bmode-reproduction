"""PySM/HEALPix pipeline for Paper I. Run in a disposable checkout.

python scripts/rebuild_paper_i_maps.py prepare   # downloads several GB
python scripts/rebuild_paper_i_maps.py simulate --workers 6
python scripts/rebuild_paper_i_maps.py collect
python scripts/rebuild_paper_i_maps.py precision  # optional new, double storage
Use requirements-prd-maps.txt, with caches outside version control.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT/"data/cache/pysm"
NAMES = ("litebird2022", "litebird2026", "so_goal_opt", "so_base_pess", "s4_sat")
DUST = ("d1", "d4", "d7", "d10", "d12")


def run(script, *args):
    start = time.monotonic()
    print(script, *args, flush=True)
    subprocess.run([sys.executable, "-u", script, *map(str, args)], cwd=ROOT, check=True)
    print(f"finished in {time.monotonic()-start:.1f} s", flush=True)


def prepare():
    CACHE.mkdir(parents=True, exist_ok=True)
    with (ROOT/"data/instruments/bands.csv").open() as stream:
        frequencies = sorted({float(row["nu_ghz"]) for row in csv.DictReader(stream)} | {353., 30., 23., 217.})
    for model in ("s1", *DUST):
        run("scripts/pysm_alms.py", model, CACHE, *frequencies)
    run("scripts/check_paper_i_pysm.py")
    run("scripts/pysm_spectra.py", CACHE, ",".join(DUST), "s1")
    if not os.environ.get("PAPER_I_COMPLEX128"):
        run("scripts/pysm_scatter.py", CACHE, ",".join((*DUST, "s1")))


def simulate(workers):
    script = "verify/path7_maps.py"
    run(script, 0, 0, "leak")
    for mode, nsim in [("planned", 2000), ("", 1000), ("centre", 500)]:
        for name in NAMES:
            run(script, nsim, workers, *([mode] if mode else []), name)
            if not mode:
                # The pair simulation is embedded in this same call, with
                # exactly the same draws. Do not count it as a replication.
                path = ROOT/"results"/f"path7_maps_{name}.json"
                rows = [a for a in json.loads(path.read_text()) if a["sky"] in ("envelope", "closest")]
                assert len(rows) == 2
                path.with_name(f"path7_maps_pair_{name}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "simulate", "collect", "precision"))
    parser.add_argument("--workers", type=int, default=6)
    settings = parser.parse_args()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"
    if settings.step == "precision":
        CACHE = CACHE.with_name("pysm-c128")
        os.environ["PAPER_I_COMPLEX128"] = "1"
    else:
        os.environ.pop("PAPER_I_COMPLEX128", None)
    os.environ["PYSM_CACHE"] = str(CACHE)
    if settings.step == "prepare":
        prepare()
    elif settings.step == "simulate":
        simulate(settings.workers)
    elif settings.step == "collect":
        folder = ROOT/"results"
        run("verify/paper_i_collect_maps.py")
        run("verify/paper_i_sky_check.py")
        shutil.copyfile(folder/"path7_maps_leak.json", folder/"paper_i_maps_leak.json")
        shutil.copyfile(CACHE/"scatter.json", folder/"paper_i_scatter.json")
    else:
        prepare()
        run("verify/paper_i_sky_check.py", "--double")
