"""Generate all Paper I numeric tables and check both copies."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import paper_data as data
from paper_data import NAMES, SHORT, DUST, FG, MODELS, directed, load


def table(fmt, head, lines):
    return "\n".join([r"\begin{ruledtabular}",r"\begin{tabular}{"+fmt+"}",
                      *head,r"\hline",*lines,r"\end{tabular}",r"\end{ruledtabular}"])+"\n"


def row(seq):
    return " & ".join(map(str,seq))+r" \\"


def thresholds():
    """Forecast comparison. Each field is an estimate rounded to nearest."""
    f = load("forecast")
    s = {r["instrument"]:r for r in data.inputs("surveys")}
    lines = []
    for k in NAMES:
        x, meta = f[k]["baseline"], s[k]
        lines.append(row([SHORT[k], len(data.bands(k)), meta["f_sky"],
                          meta["ell_min"]+"--"+meta["ell_max"],meta["A_L"],
                          *[f'{1.e3*f[k][m]["r95"]:.3f}' for m in MODELS],
                          f'{1.e3*x["upper50"]:.3f}',f'{100*x["power001"]:.2f}']))
    head = [r" & & & & & \multicolumn{3}{c}{$10^3\rs$} & \multicolumn{2}{c}{Base} \\",
            r"\cline{6-8}\cline{9-10}",
            row(["Design","Bands",r"$f_{\rm sky}$",r"$\ell$",r"$A_L$","Zero","Base","Wide",
                 r"$10^3 r_{\rm med}$",r"Power (\%)"])]
    return table("lrrcrrrrrr",head,lines)


def cleaning():
    linear = load("replay")["linear"]
    data0 = load("forecast")
    ceilings = load("symmetric")["designs"]
    lines = []
    for k in NAMES:
        a = linear[k+" baseline"]
        r = data0[k]["baseline"]
        vals = [r["r95"]]+[a["rows"][kind]["r95"] for kind in ("none","mean spectra","+ dust index")]
        vals += [r["no_low_ell"],r["rounded"]["r95"]]
        pair = ceilings[k]
        bracket = directed(pair["lower"]["r"],False)+"--"+directed(pair["upper"]["r"],True)
        lines.append(row([SHORT[k],*[f"{1.e3*z:.3f}" for z in vals],bracket,f'{100*r["fixed_size"]:.3f}']))
    return table("lrrrrrrrr",[row(["Design","Optimal","ILC","Two nulls","Three nulls",
                                  r"$\ell\geq30$","Rounded","Both ceilings",r"Fixed size (\%)"])],lines)


def maps():
    lines = []
    for k in NAMES:
        for j,label in enumerate(FG):
            sample = data.projected(k,"d1",label)
            hits = [data.count(data.projected(k,d,label)) for d in ("none",*DUST)]
            lines.append(row([SHORT[k] if not j else "", data.scenario_label(label),
                              f'{sample["f_eff"]:.4f}' if not j else "",
                              f'{1.e3*sample["r95"]:.3f}',*hits]))
    return table("llrrrrrrrr",[row(["Design","Bound",r"$f_{\rm eff}$",r"$10^3\rs$",
                                    "No foreground",*DUST])],lines)


def allocation():
    doc = load("design_interval")["designs"]
    lines = []
    for k in NAMES:
        d = doc[k]
        a = d["lower"]["r"]
        # Outward rounding is essential for the first two entries.
        out = [directed(d[key][env][1]["r"],True) for key in ("candidate","balanced") for env in FG]
        lines.append(row([SHORT[k],directed(a,False),*out]))
    head = [r" & & \multicolumn{2}{c}{Base design} & \multicolumn{2}{c}{Two-envelope design} \\",
            r"\cline{3-4}\cline{5-6}",
            row(["Design","Base lower bound","Base","Wide","Base","Wide"])]
    return table("lrrrrr",head,lines)


def systematics():
    cal = load("calibration")
    limits = load("response_interval")["designs"]
    bg = {r["instrument"]:r for r in load("replay")["scans_known"]}
    lines = []
    for k in NAMES:
        nums = [f"{1.e3*bg[k][q]:.3f}" for q in ("noise 1%", "lensing 5%", "noise 1%, lensing 5%")]
        means, bounds = [], []
        for kind in ("gain","centre"):
            v = cal[k][kind]
            p,e = (100*v["rms"][q] for q in ("average","se"))
            digits = 2 if e > .05 else 3 if e > .001 else 4
            means.append(f"${p:.{digits}f}"+r"\pm"+f"{e:.{digits}f}$")
            bounds.append(directed(limits[k][kind]["bracket"][1]["r"],True))
        lines.append(row([SHORT[k],*nums,*means,*bounds]))
    head = [r" & \multicolumn{3}{c}{Background, $10^3\rs$}"
            r" & \multicolumn{2}{c}{Rejections (\%)} & \multicolumn{2}{c}{Hard bounds} \\",
            r"\cline{2-4}\cline{5-6}\cline{7-8}",
            row(["Design","Noise","Lens","Both","Gain","Center","Gain","Center"])]
    return table("lrrrrrrr",head,lines)


def inputs():
    lines = []
    def fields(label, rows, spec):
        first = True
        for key, description in spec:
            cells = [v[key].rstrip("0").rstrip(".") if "." in v[key] else v[key] for v in rows]
            if key == "alpha_knee":
                cells = [r"$"+v+"$" for v in cells]
            lines.append(row([label if first else "",description,*cells,*([""]*(8-len(cells)))]))
            first = False
    freq, width, depth = ("nu_ghz",r"$\nu$"),("fwhm_arcmin",r"$\theta$"),("noise_uk_arcmin",r"$\Delta$")
    red, index = ("ell_knee",r"$\ell_k$"),("alpha_knee",r"$a$")
    for k in NAMES[:2]:
        parts = data.bands(k)
        for start in (0,8):
            fields(SHORT[k],parts[start:start+8],[freq,width,depth])
            lines.append(r"\hline")
    a,b = (data.bands(k) for k in NAMES[2:4])
    assert all(r[key]==s[key] for r,s in zip(a,b,strict=True)
               for key in [freq[0],width[0],index[0]])
    fields("SO",a,[freq,width,index])
    fields("SO-G",a,[depth,red])
    fields("SO-B",b,[depth,red])
    lines.append(r"\hline")
    fields("S4",data.bands(NAMES[-1]),[freq,width,depth,red,index])
    return table("llrrrrrrrr", [r"Design & Input & \multicolumn{8}{c}{Values in increasing frequency order within each group} \\"],lines)


TABLES = dict(thresholds=thresholds, cleaning=cleaning, maps=maps, allocation=allocation,
              systematics=systematics, inputs=inputs)


def main(check):
    stale = []
    for name, make in TABLES.items():
        tex = make()
        for dest in [data.HERE,data.OUT]:
            folder = dest/"tables"
            file = folder/(name+".tex")
            if check:
                if not file.exists() or file.read_text()!=tex:
                    stale.append(str(file))
            else:
                folder.mkdir(exist_ok=True,parents=True)
                file.write_text(tex)
    print(len(TABLES),"tables,",len(stale),"stale copies")
    if stale:
        raise SystemExit("\n".join(stale))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    main(p.parse_args().check)
