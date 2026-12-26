"""Render the four original Paper I figures in vector PDF and production EPS."""
import os
from pathlib import Path
import shutil
import sys

os.environ.setdefault("SOURCE_DATE_EPOCH", "1798243200")
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np
from scipy.stats import chi2

sys.path.insert(0,str(Path(__file__).resolve().parent))
import paper_data as data

INK, BLUE, ORANGE, GREEN, GRAY = "#1b202a","#113c70","#c25515","#14826c","#60656e"
STYLE = dict(fontsize=8.8, handlelength=2.2, frameon=False, handletextpad=.5, columnspacing=1.15)
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.0, "mathtext.fontset": "dejavusans",
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
    "axes.labelsize": 9.3, "axes.labelpad": 2.0,
    "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 8.7, "ytick.labelsize": 8.7,
    "xtick.major.width": .65,"ytick.major.width": .65, "xtick.major.size": 3.1, "ytick.major.size": 3.1,
    "xtick.minor.width": .55, "ytick.minor.width": .55,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "lines.linewidth": 1.5, "lines.markersize": 3.9, "lines.solid_capstyle": "round",
})


def heading(ax, label, title):
    ax.set_title(f"({label})  "+title, fontsize=9.6, loc="left", fontweight="normal", pad=7.)


def geometry():
    d = data.load("curves")["example"]
    n, (L,l), q = d["n"],d["eigen"],d["threshold"]
    fig = plt.figure(figsize=(7.0,2.89))
    a = fig.add_axes([.09,.208,.352,.590])
    b = fig.add_axes([.552,.208,.427,.658])
    v = np.linspace(0,2*np.pi,801)
    a.axvline(0,color="#b9bdc1",lw=.65)
    a.axhline(0,color="#b9bdc1",lw=.65)
    for x,y,col,ls,txt in [(1,1,INK,"-",r"$I$"),(L,l,ORANGE,"--",r"$D$"),
                            (L,1,BLUE,(0,(5,1.6,1.2,1.6)),r"$D_*$")]:
        a.plot(np.sqrt(x)*np.cos(v),np.sqrt(y)*np.sin(v),color=col,ls=ls,label=txt)
    a.set(xlim=(-1.78,1.78), ylim=(-1.23,1.23), xlabel="Active direction",ylabel="Inactive direction")
    a.set_xticks([-1,0,1])
    a.set_yticks([-1,0,1])
    a.set_aspect("equal",adjustable="box")
    a.legend(loc="lower center",bbox_to_anchor=(.5,.956),ncols=3,**STYLE)
    fig.text(.09,.902,"(a)  Whitened covariances",fontsize=9.6)
    x = np.linspace(0,58,1501)
    for t,col,shade,ls,txt in [(L-1,BLUE,"#cfdfed","-","Clipped alternative"),
                               ((L-1)/L,INK,"#9d9fa4","--","Null")]:
        pdf = chi2.pdf(x/t,n)/t
        y = np.r_[q,x[x>q]]
        b.fill_between(y,chi2.pdf(y/t,n)/t,0,color=shade,lw=0)
        b.plot(x,pdf,ls=ls,color=col,label=txt,zorder=4)
    b.axvline(q,ls=":",color=ORANGE,lw=1.55,zorder=5)
    b.text(q+1,.096,r"$q$",color=ORANGE)
    b.set(xlim=(0,58),ylim=(0,.126),xlabel=r"Statistic $S$",ylabel="Probability density")
    b.set_yticks([0,.04,.08,.12],["0","0.04","0.08","0.12"])
    b.legend(loc="upper right",borderaxespad=.12,**STYLE)
    b.text(36,.0475, f'Power {100*d["power"]:.1f}%', ha="center",fontsize=8.8,color=BLUE)
    heading(b,"b","Least favorable laws")
    return fig


def detection():
    data0 = data.load("curves")["curves"]
    fig,(a,b) = plt.subplots(1,2,figsize=(7.,3.05))
    fig.subplots_adjust(left=.087,bottom=.19,right=.979,top=.764,wspace=.28)
    styles = [(GRAY,(0,(2,1.6)),"LB22 zero"),(BLUE,"-","LB22 base"),
              (ORANGE,(0,(6,1.7)),"LB22 wide"),(GREEN,(0,(5,1.5,1,1.5)),"S4 base")]
    for y,(col,ls,label) in zip(data0,styles,strict=True):
        a.plot(1000*np.array(y["r"]),y["power"],color=col,ls=ls,label=label)
        a.plot(1000*y["r95"],.95,marker="o",color=col,ms=4)
        b.step([1]+y["last_ell"],[0.]+y["cumulative"],where="post",color=col,ls=ls)
    a.set(xscale="log",xlim=(.05,60),ylim=(0,1.035),xlabel=r"Target $1000\,r$",ylabel="Worst-case power")
    b.set(xscale="log",xlim=(1.7,312),ylim=(0,1.035),xlabel=r"Last multipole $\ell$",
          ylabel="Cumulative fraction")
    a.set_xticks([.1,.3,1,3,10,30],["0.1","0.3","1","3","10","30"])
    b.set_xticks([2,5,10,30,100,300],[2,5,10,30,100,300])
    for ax in [a,b]:
        ax.set_yticks([0,.25,.5,.75,1],["0","0.25","0.5","0.75","1"])
        ax.xaxis.set_minor_formatter(NullFormatter())
    a.axhline(.95,lw=.65,color="#777777",zorder=0)
    b.axvline(30,lw=.65,color="#777777",zorder=0)
    heading(a,"a","Detection at 5% size")
    heading(b,"b","Squared separation by multipole")
    fig.legend(*a.get_legend_handles_labels(),ncols=4,loc="upper center",bbox_to_anchor=(.52,.994),**STYLE)
    return fig


def projected():
    rows = data.load("sky_check")
    fig,(a,b) = plt.subplots(1,2,figsize=(7.,3.06),sharey=True)
    fig.subplots_adjust(left=.094,bottom=.19,right=.978,top=.758,wspace=.118)
    for i,(ax,key,title) in enumerate([(a,"litebird2022","LiteBIRD 2022"),(b,"s4_sat","CMB-S4 SAT")]):
        bins = ([(2,3),(4,5),(6,7),(8,9),(10,12),(13,15),(16,18),(19,21),(22,25),(26,29)]
                +[(k,k+14) for k in range(30,180,15)]+[(180,191)] if not i
                else [(k,k+14) for k in range(30,300,15)])
        x = np.mean(bins,axis=1)
        for sky,col,mark in [("d10",BLUE,"o"),("d12",ORANGE,"^")]:
            for env,ls in [("baseline","-"),("wide","--")]:
                d, = [r for r in rows[key] if r["sky"]==sky and r["envelope"]==env]
                y = np.array(d["projected_powers"])/d["projected_limits"]
                use = np.flatnonzero(np.array(d["shares"])>.01)
                ax.plot(x,y,color=col,ls=ls,marker=mark,markevery=use.tolist(),ms=4.1,
                        label=sky+(" base" if env=="baseline" else " wide"))
        ax.set(yscale="log",xlabel=r"Bin midpoint $\ell$",xlim=(0,300 if i else 195),ylim=(.045,33))
        ax.set_yticks([.05,.1,.3,1,3,10,30],["0.05","0.1","0.3","1","3","10","30"])
        ax.axhline(1,color=INK,lw=.8,zorder=0)
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks([30,90,150,210,270] if i else [0,45,90,135,180])
        heading(ax,"ab"[i],title)
    a.set_ylabel("Foreground power / ceiling")
    fig.legend(*a.get_legend_handles_labels(),ncols=4,loc="upper center",bbox_to_anchor=(.52,.994),**STYLE)
    return fig


def design():
    src = data.load("design")
    cert = data.load("design_interval")
    fig,(a,b) = plt.subplots(1,2,figsize=(7.,3.0),sharey=True,gridspec_kw=dict(width_ratios=[1.5,1.]))
    fig.subplots_adjust(left=.085,bottom=.225,right=.987,top=.752,wspace=.10)
    for i,(ax,key,title) in enumerate([(a,"litebird2026","LiteBIRD 2026 concept"),
                                        (b,"so_base_pess","SO baseline, pessimistic knee")]):
        d = src[key]
        z = cert["designs"][key]
        grid = np.arange(len(d["frequencies"]))
        for dx,kind,label,col in [(-.255,"initial","Original","#aeb2b9"),
                                 (0,"candidate","Base design",BLUE),
                                 (.255,"balanced","Two-envelope design",ORANGE)]:
            y = np.array(d[kind]) if kind=="initial" else np.array(z[kind]["shares"])/cert["share_denominator"]
            ax.bar(grid+dx,100*y,width=.237,color=col,linewidth=0,label=label)
        ax.set(ylim=(0,91),xlim=(-.60,len(grid)-.40),xlabel="Band center (GHz)")
        ax.set_yticks([0,20,40,60,80])
        ax.set_xticks(grid,[f"{x:.0f}" for x in d["frequencies"]],rotation=40 if not i else 0)
        ax.tick_params(axis="x",pad=2)
        ax.yaxis.grid(True,color="#dddddd",lw=.6)
        ax.set_axisbelow(True)
        heading(ax,"ab"[i],title)
    a.set_ylabel("Inverse variance (%)")
    fig.legend(*a.get_legend_handles_labels(),ncols=3,loc="upper center",bbox_to_anchor=(.524,.994),**STYLE)
    return fig


FIGURES = dict(geometry=geometry,detection=detection,projected=projected,design=design)


def main():
    mpl.rcParams["svg.hashsalt"] = "paper-i"
    base, formal = data.HERE/"figures", data.OUT/"figures"
    for path in [base,formal]:
        path.mkdir(exist_ok=True,parents=True)
    for key, draw in FIGURES.items():
        fig = draw()
        fig.savefig(base/(key+".pdf"), metadata={"Title":key.capitalize(), "Creator":"Matplotlib"})
        shutil.copyfile(base/(key+".pdf"),formal/(key+".pdf"))
        fig.savefig(formal/(key+".eps"),format="eps",metadata={"Creator":"Matplotlib"})
        plt.close(fig)
        print(key, (base/(key+".pdf")).stat().st_size)


if __name__ == "__main__":
    main()
