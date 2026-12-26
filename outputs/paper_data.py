"""Input names, units and rounding conventions."""
import csv
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT/"export"
NAMES = ("litebird2022","litebird2026","so_goal_opt","so_base_pess","s4_sat")
SHORT = dict(zip(NAMES, ("LB22","LB26","SO-G","SO-B","S4")))
DUST = ("d1","d4","d7","d10","d12")
MODELS = ("none","baseline","wide")
FG = MODELS[1:]


def load(part):
    return json.loads((ROOT/"results"/f"paper_i_{part}.json").read_text())


def inputs(file):
    with (ROOT/"data/instruments"/(file+".csv")).open() as f:
        return [row for row in csv.DictReader(f) if row["instrument"] in NAMES]


def bands(name):
    return [r for r in inputs("bands") if r["instrument"] == name]


def projected(name, sky, label, kind="planned"):
    return next(r for r in load("maps_"+kind)[name] if r["sky"]==sky and r["envelope"]==label)


def count(row, rate="false_alarm"):
    n = row["nsim"]
    k = row[rate]*n
    if not (0 <= k <= n) or abs(round(k)-k) > 1.e-9:
        raise ValueError("fractional Monte Carlo count")
    return round(k)


def interval(k,n):
    """Equal-tailed two-sided Clopper--Pearson interval, pointwise."""
    from scipy.stats import beta
    return (0. if k == 0 else beta.ppf(.025,k,n+1-k),
            1. if k == n else beta.isf(.025,k+1,n-k))


def directed(x, up, digits=3):
    y = Decimal(str(x))*1000
    return str(y.quantize(Decimal(1).scaleb(-digits), rounding=ROUND_CEILING if up else ROUND_FLOOR))


def scenario_label(name):
    return {"none":"Zero", "baseline":"Base", "wide":"Wide"}[name]
