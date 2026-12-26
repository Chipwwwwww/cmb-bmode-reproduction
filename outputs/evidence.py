"""Machine-readable inputs and results for the numerical comparisons."""
import argparse
import csv
import io
from pathlib import Path
import sys
import numpy as np
from scipy.stats import chi2

sys.path.insert(0,str(Path(__file__).resolve().parent))
import paper_data as data
from paper_data import NAMES,SHORT,MODELS,count,interval,load


def sky_rates():
    for kind in ("planned","fitted","centre"):
        all_rows = load("maps_"+kind)
        for name in NAMES:
            for x in all_rows[name]:
                n = x["nsim"]
                row = dict(run=kind,design=SHORT[name],foreground=x["sky"],bound=x["envelope"],
                           draws=n,seed=x["seed"],r95=x["r95"])
                for field in ("false_alarm","detection","exclusion","false_exclusion"):
                    k = count(x,field)
                    lo,hi = interval(k,n)
                    row.update({field+"_hits":k,field:k/n,field+"_lo":lo,field+"_hi":hi})
                yield row


def sky_projection():
    rows = load("maps_planned")
    for name, records in load("sky_check").items():
        for x in records:
            match, = [r for r in rows[name] if (r["sky"],r["envelope"])==(x["sky"],x["envelope"])]
            yield dict(design=SHORT[name], foreground=x["sky"], bound=x["envelope"],
                       violation_bin_low=x["bin"][0],violation_bin_high=x["bin"][1],
                       largest_normalized_excess=x["excess"], scaled_observed=x["observed"],
                       scaled_ceiling=x["ceiling"],ratio_above_1percent=match["ratio_max"],
                       mean_shift_in_null_sd=x["contrast_sd"],independent_proxy=x["proxy"],
                       coupled_rate=match["false_alarm"],coupled_minus_proxy=match["false_alarm"]-x["proxy"])


def profiles():
    bins0 = [(2,3),(4,5),(6,7),(8,9),(10,12),(13,15),(16,18),(19,21),(22,25),(26,29)]
    for name, rows in load("sky_check").items():
        bins = (bins0+[(j,j+14) for j in range(30,180,15)]+[(180,191)] if name.startswith("litebird")
                else [(j,j+14) for j in range(30,300,15)])
        for x in rows:
            for (a,b),f,u,s in zip(bins,x["projected_powers"],x["projected_limits"],x["shares"],strict=True):
                yield dict(design=SHORT[name],foreground=x["sky"],bound=x["envelope"],ell_lo=a,ell_hi=b,
                           projected_Cl=f,ceiling_Cl=u,power_ratio=f/u,kappa2_share=s)


def budgets():
    d,cert = load("design"),load("design_interval")
    for k in NAMES:
        z = cert["designs"][k]
        denom = cert["share_denominator"]
        for i,nu in enumerate(d[k]["frequencies"]):
            yield dict(design=SHORT[k],GHz=nu,original_share=d[k]["initial"][i],
                       base_units=z["candidate"]["shares"][i], balanced_units=z["balanced"]["shares"][i],
                       total_units=denom)


def cut_brackets():
    for k, group in load("interval")["forecasts"].items():
        for label, x in group.items():
            for kind in ("r95","upper50"):
                for side, y in zip(("lower","upper"),x[kind],strict=True):
                    yield dict(design=SHORT[k],bound=label,target=kind,side=side,r=y["r"],cut=y["q"],
                               null_above=y["null_above"],alternative_below=y["alt_below"],
                               active_bins=y["active"],matrix_overlap=x["overlap"])


def plans():
    # The full precision map weights are useful for reproducing S.
    sys.path.insert(0,str(data.ROOT/"verify"))
    import path7_exact as ex
    import path7_scans as ps
    from paper_i_forecast import SCENARIOS
    report = load("forecast")
    for name in NAMES:
        for env in MODELS:
            p,b = ps.problem(name, **SCENARIOS[env])
            r = report[name][env]["r95"]
            t = p.t_all(r)
            w,_,s = p.best_all(t)
            g = p.modes*ex.g(t)
            for i,(a,h) in enumerate(b.bins):
                z = dict(design=SHORT[name],bound=env,r95=r,ell_lo=int(a),ell_hi=int(h),n=p.modes[i],
                         tensor_Cl=p.T[i],lens_Cl=p.lens[i],dust_Cl=b.dust[i],sync_Cl=b.sync[i],
                         t=t[i],s=s[i],score_coefficient=p.modes[i]*t[i]/(1.+t[i])/s[i],
                         kappa2_share=g[i]/g.sum(),critical=report[name][env]["q_high"])
                for j,f in enumerate(b.survey.nu):
                    z[f"w{j+1}"] = w[i,j]
                for j in range(p.n,15):
                    z[f"w{j+1}"] = ""
                yield z


def power():
    for x in load("curves")["curves"]:
        for r,p in zip(x["r"],x["power"],strict=True):
            yield dict(design=SHORT[x["name"]],bound=x["model"],target_r=r,power=p)


def distributions():
    x = load("curves")["example"]
    t = x["eigen"][0]-1
    c = t/(1.+t)
    for s in sorted([*np.linspace(0.,58.,1501), x["threshold"]]):
        yield dict(S=s, null_density=chi2.pdf(s/c,x["n"])/c, alt_density=chi2.pdf(s/t,x["n"])/t,
                   cut=x["threshold"])


def symmetric():
    for name,x in load("symmetric")["designs"].items():
        for key in ("lower","upper"):
            v = x[key]
            yield dict(design=SHORT[name],side=key,r95_endpoint=v["r"],cut=v["q"],
                       null_above=v["null_above"],alt_below=v["alt_below"])


def cleaning():
    for name,x in load("replay")["cleaning"].items():
        for key in ("two","three"):
            g = x[key]
            for nu,v in zip(x["ghz"],g["w"],strict=True):
                yield dict(design=SHORT[name],nulls=key,lo=x["ell"][0],hi=x["ell"][1],
                           GHz=nu,weight=v,total_noise_Cl=g["noise"],total_fg_bound_Cl=g["foreground"])


def response():
    doc = load("response_interval")
    for name,design in doc["designs"].items():
        for kind in ("gain","centre"):
            v = design[kind]
            upper = v["bracket"][1]
            for i,(weight,score) in enumerate(zip(v["weights"],upper["score"],strict=True)):
                x = dict(design=SHORT[name],error=kind,epsilon="0.001",k=v["k"],bin_index=i,
                         r=upper["r"],cut=upper["q"],null_above=upper["null_above"],
                         alt_below=upper["alt_below"],coefficient_estimate=score,
                         denominator=doc["units"])
                for j in range(15):
                    x[f"numerator_{j+1}"] = weight[j] if j<len(weight) else ""
                yield x


def rates():
    for k,x in load("replay")["reach"]["look"].items():
        for typ in ("fixed_r","any_r","bonferroni"):
            n = x["draws"]
            h = round(n*x[typ])
            lo,hi = interval(h,n)
            yield dict(design=SHORT[k],procedure=typ,draws=n,hits=h,estimate=h/n,
                       lower=lo,upper=hi,seed=x["seed"],r95=x["integer_r95"])


FILES = {"sky-rates":sky_rates, "sky-projection":sky_projection, "mask-profiles":profiles,
         "allocation":budgets, "brackets":cut_brackets, "weights":plans,
         "power":power,"illustration":distributions, "scan":rates,
         "symmetric":symmetric,"cleaning":cleaning,"response":response}


def render(generate):
    text = io.StringIO()
    count_rows = 0
    for record in generate():
        if not count_rows:
            table = csv.DictWriter(text,fieldnames=list(record),lineterminator="\n")
            table.writeheader()
        table.writerow(record)
        count_rows += 1
    return text.getvalue(),count_rows


def main(check):
    dest = data.OUT/"evidence"
    dest.mkdir(exist_ok=True,parents=True)
    for name,make in FILES.items():
        file = dest/(name+".csv")
        result,n = render(make)
        if not check:
            file.write_text(result)
        elif file.read_text()!=result:
            raise SystemExit("stale audit file "+file.name)
        print(name,n)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    main(parser.parse_args().check)
