"""Regenerate deterministic diagnostics and preserve the trials as counted.

Use the pinned map environment. Optionally give a directory with the raw
simulator outputs. Count every draw once per sky and test, including the
pair in the standard run. Do not treat it as a second replication.
"""
from pathlib import Path
import json
import sys
import numpy as np
import path7_maps as maps


def collect(src, mode, name):
    key = f"path7_maps_{mode and mode+'_'}{name}.json"
    data = json.loads((src/key).read_text())
    diagnostic = maps.survey(name, 0, 0, mode)
    assert len(data) == len(diagnostic)+(0 if mode == "centre" else 2)
    changes = []
    for d in data:
        assert d["nsim"] == {"planned": 2000, "": 1000, "centre": 500}[mode]
        assert d["seed"] == (maps.PLANNED_SEED if mode == "planned" else maps.SEED)
        pair = (d["sky"], d["envelope"])
        if d["sky"] in maps.DUSTS:
            metrics = diagnostic.pop(pair)
            assert abs(metrics["r95"]-d["r95"]) < 1.e-12
            # Compare the original and projected formula only for the audit log.
            changes.append({k: abs(metrics[k]-d[k]) for k in ("ratio_mean", "ratio_max", "ratio_max_all")})
            # Earlier simulator outputs lacked the peak and matrix diagnostics.
            # Serialize the combined rows in one order for both input versions.
            d.update(metrics)
            fields = ("ratio_mean", "ratio_max", "centre", "ratio_max_all",
                      "peak_bin", "peak_share", "scaled_excess", "f_eff")
            diagnostics = {key: d.pop(key) for key in fields}
            d.update(diagnostics)
        for field in ("detection", "exclusion", "false_alarm", "false_exclusion"):
            count = d[field]*d["nsim"]
            assert abs(count-round(count)) < 1.e-9 and 0 <= count <= d["nsim"]
    assert not diagnostic
    print(key, {k: max(x[k] for x in changes) for k in changes[0]}, flush=True)
    return data


def main(src, modes):
    output = maps.ROOT/"results"
    for mode in modes:
        label = mode or "fitted"
        rows = {name: collect(src, mode, name) for name in maps.ex.NAMES}
        (output/f"paper_i_maps_{label}.json").write_text(json.dumps(rows, indent=1, allow_nan=False)+"\n")


if __name__ == "__main__":
    src = Path(sys.argv[1]) if sys.argv[1:] else maps.ROOT/"results"
    main(src, [("" if m == "fitted" else m) for m in sys.argv[2:]] or ["planned", "", "centre"])
