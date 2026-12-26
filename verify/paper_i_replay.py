"""Combine the randomized diagnostics and fixed-weight comparisons."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def cleaning_example(name):
    """Trace the cost of a third null at fixed multipoles."""
    import path7_linear as ml
    from bmode_hide import foregrounds as fg
    m = fg.ForegroundModel()
    p,b = ml.ps.problem(name)
    s = b.survey
    groups = ml.pm.columns(s.nu,m.beta_d,m.temp_d,m.beta_s,s.sync_ref_ghz)
    i, = [i for i,(lo,hi) in enumerate(b.bins) if (lo,hi)==(60,74)]
    data = dict(ell=list(map(int,b.bins[i])),ghz=s.nu.tolist())
    for j,key in ((1,"two"),(2,"three")):
        V = [v for group in groups[:j] for v in group]
        fixed = ml.Fixed(p,ml.weights(p,V))
        data[key] = dict(w=fixed.weights[i].tolist(), noise=float(fixed.weights[i]**2 @ p.noise[i]),
                         foreground=float(fixed.foreground[i]))
    return data


def collect(folder):
    def result(part):
        return json.loads((folder/f"path7_{part}.json").read_text())
    out = {part: result(part) for part in ("exact_eigen", "exact_order", "exact_search", "exact_composite",
                                            "scans_known", "linear", "design_check")}
    reach, fixed = result("reach"), result("fixed")
    out["reach"] = {k: reach[k] for k in ("look", "gain", "excess", "offset", "bands", "peak")}
    out["fixed"] = {k: fixed[k] for k in ("designs", "levels", "simulation")}
    for name in reach["look"]:
        assert "bonferroni" in reach["look"][name]
        assert "se" in reach["gain"][name]["centre 0.001"]["ignored"]
    out["cleaning"] = {name:cleaning_example(name) for name in reach["look"]}
    return out


if __name__ == "__main__":
    result = collect(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"results")
    (ROOT/"results/paper_i_replay.json").write_text(json.dumps(result, indent=1, sort_keys=True, allow_nan=False)+"\n")
