"""Plot the actual frozen S0 outputs; all historical groups remain in tables."""
from pathlib import Path
import json
import shutil
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
from ihr.io import sha256_file,write_json
from ihr.stage4_experiments import verify_run


def main():
    report=ROOT/"reports/stage4";registry=json.loads((report/"results_manifest.json").read_text())
    runs={r["experiment"]:ROOT/r["run_id"] for r in registry["experiments"]}
    for p in runs.values():
        if verify_run(p)["status"]!="completed":raise ValueError("Only closed passing S0 runs may be analyzed")
    history=runs["s0_history"];validation=runs["s0_validation"]
    out=report/"figures";out.mkdir(exist_ok=True)
    inputs={str((p/"artifact_index.json").relative_to(ROOT)):sha256_file(p/"artifact_index.json") for p in runs.values()}
    inputs["reports/stage4/analyze_stage4.py"]=sha256_file(__file__)
    for name in ("information_summary.csv","mass_summary.csv"):
        shutil.copyfile(history/name,report/name)
    info=pd.read_csv(report/"information_summary.csv");mass=pd.read_csv(report/"mass_summary.csv")
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    produced=[]
    def save(fig,name):
        for ext in ("png","pdf"):
            p=out/f"{name}.{ext}";fig.savefig(p,dpi=180,facecolor="white");produced.append(p)
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.3),layout="constrained")
    plotted_ratios=[]
    for n in (100,300):
        for tau,color in ((.5,"#0072B2"),(1.5,"#D55E00")):
            z=mass[(mass.generator=="GEN-IID")&(mass.n==n)&(mass.tau==tau)&(mass.b==1)].sort_values("m")
            style="-" if n==100 else "--";marker="o" if n==100 else "s"
            label=f"n={n}, tau={tau:g} (R=20)"
            axes[0].plot(z.fraction_of_external_nodes,z.pooled_true_retention,style,marker=marker,color=color,label=label)
            axes[1].plot(z.fraction_of_external_nodes,z.ratio_relative_to_C0,style,marker=marker,color=color,label=label)
            plotted_ratios.extend(z.ratio_relative_to_C0.dropna().tolist())
    axes[0].set(ylabel="Pooled true mass retained",ylim=(-.02,1.05))
    axes[1].set(ylabel="False/true mass ratio relative to C0",ylim=(-.02,max(1.05,1.05*max(plotted_ratios,default=1))))
    for ax in axes:ax.set_xlabel("m / (n-3)");ax.grid(alpha=.2)
    axes[1].legend(fontsize=8)
    fig.suptitle("Historical IID positive graphs: suppression and signal loss (descriptive)")
    save(fig,"mass_tradeoff")

    z=info[info.generator=="GEN-IID"].copy();z["condition"]=[f"n{int(r.n)} tau{r.tau:g} b{r.b:g}" for r in z.itertuples()]
    methods=["RE3","RE4","ABS3","EXT3-C10","EXT5-C05","EXT5-C10","EXT5-C20"]
    conditions=list(dict.fromkeys(z.sort_values(["n","tau","b"]).condition))
    table=z.pivot(index="condition",columns="moment_set",values="ratio_to_RE3").reindex(index=conditions,columns=methods)
    data=np.log2(table.to_numpy());finite=data[np.isfinite(data)]
    bound=max(1.,float(np.max(np.abs(finite)))) if len(finite) else 1.
    fig,ax=plt.subplots(figsize=(10,5.9),layout="constrained")
    im=ax.imshow(np.ma.masked_invalid(data),cmap="RdBu_r",norm=TwoSlopeNorm(vmin=-bound,vcenter=0,vmax=bound),aspect="auto")
    ax.set_xticks(range(len(methods)),methods,rotation=25,ha="right");ax.set_yticks(range(len(conditions)),conditions)
    for i in range(len(conditions)):
        for j in range(len(methods)):
            value=table.iloc[i,j];ax.text(j,i,"NA" if not np.isfinite(value) else f"{value:.2f}",ha="center",va="center",fontsize=8,
                color="white" if np.isfinite(data[i,j]) and abs(data[i,j])>.55*bound else "black")
    fig.colorbar(im,ax=ax,label="log2(I_b / I_b(RE3)); unregularized historical covariance")
    ax.set_title("Oracle local information ratios; R=20 per condition, no fits\nb=0 rows are directional boundary diagnostics, not detection accuracy",fontsize=11)
    save(fig,"information_ratios")

    fig,ax=plt.subplots(figsize=(10,4.8),layout="constrained");methods=methods[1:]
    for n,offset,color in ((100,-.13,"#0072B2"),(300,.13,"#D55E00")):
        q=z[(z.n==n)&(z.tau==1.5)&(z.b==1)].set_index("moment_set").reindex(methods)
        x=np.arange(len(methods))+offset
        for xx,row in zip(x,q.itertuples()):
            if np.isfinite(row.paired_ratio_p025) and np.isfinite(row.paired_ratio_p975) and row.paired_ratio_p025>0:
                ax.vlines(xx,row.paired_ratio_p025,row.paired_ratio_p975,color=color,alpha=.65)
        ax.scatter(x,q.ratio_to_RE3,color=color,label=f"n={n} historical point estimate")
        ax.scatter(x,q.paired_ratio_median,facecolors="none",edgecolors=color,marker="s",label=f"n={n} bootstrap median")
    ax.axhline(1,color=".4",linestyle="--");ax.set_yscale("log")
    ax.set_xticks(range(len(methods)),methods,rotation=20,ha="right");ax.set_ylabel("I_b / I_b(RE3), log scale")
    ax.set_title("Strong positive IID: 200 paired whole-graph bootstrap percentile ranges")
    ax.legend(fontsize=8,loc="upper left",bbox_to_anchor=(1.02,1.));ax.grid(axis="y",alpha=.2)
    save(fig,"information_bootstrap")

    groups=[json.loads(p.read_text()) for p in (history/"group_covariance").glob("*.json")]
    group=next(g for g in groups if g["generator"]=="GEN-IID" and g["n"]==100 and g["tau"]==1.5 and g["b"]==1)
    fig,ax=plt.subplots(figsize=(7.3,6.4),layout="constrained")
    im=ax.imshow(np.array(group["sample_correlation"],float),cmap="RdBu_r",vmin=-1,vmax=1)
    names=group["moment_names"];ax.set_xticks(range(9),names,rotation=45,ha="right");ax.set_yticks(range(9),names)
    fig.colorbar(im,ax=ax,label="Whole-graph Pearson correlation")
    ax.set_title("Historical IID n100, tau=1.5, b=1; R=20")
    save(fig,"moment_correlation")
    numerical={name:json.loads((validation/f"{name}.json").read_text()) for name in ("exact_probability","motifs","gaussian","kernel")}
    write_json(report/"numerical_validation.json",{"status":"passed","validation_run":str(validation.relative_to(ROOT)),
        "raw_section_hashes":{name:sha256_file(validation/f"{name}.json") for name in numerical},
        "exact_cases":len(numerical["exact_probability"]["checks"]),
        "maximum_exact_error":max(max(c["errors"].values()) for c in numerical["exact_probability"]["checks"]),
        "maximum_gaussian_64_128_scaled_error":max(c["quadrature_scaled_error"] for c in numerical["gaussian"]["checks"]),
        "maximum_gradient_scaled_error":max(c["gradient_scaled_error"] for c in numerical["gaussian"]["checks"]),
        "exact_rank_designs":len(numerical["kernel"]["exact_rank_designs"]),"new_performance_graphs":0})
    produced.extend([report/"information_summary.csv",report/"mass_summary.csv",report/"numerical_validation.json"])
    write_json(report/"analysis_manifest.json",{"inputs":inputs,"outputs":{str(p.relative_to(ROOT)):sha256_file(p) for p in produced},
        "figures":8,"visual_inspection_completed":False,"historical_graphs":260,
        "unit":"whole graph","bootstrap":"200 paired whole-graph historical draws; percentile ranges are descriptive, not confirmation",
        "CAL_information_omitted_because_iid_formulas_are_not_exact":True})
    print("Created four PNG/PDF figure pairs and full S0 tables",flush=True)


if __name__=="__main__":main()
