#!/usr/bin/env python3
"""Read closed S2 evidence; export only figures supported by actual outputs.

No estimator, simulator, optimizer, covariance fitter or bootstrap is called.
Old failed validation attempts remain visible beside corrected runs. Geometry,
historical Oracle and DEV are kept distinct. EVAL2 is never substituted by DEV.
"""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import csv
from datetime import datetime,timezone
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from threadpoolctl import threadpool_limits


PHASES=("s2a_validation","s2b_geometry","s2c_oracle","s2d_development","s2e_holdout")
SCOPES={PHASES[0]:"deterministic validation",PHASES[1]:"deterministic geometry / historical S1 diagnostic",
    PHASES[2]:"historical S1 EVAL reuse / Oracle mechanism",PHASES[3]:"DEV exploratory graph-only development",
    PHASES[4]:"EVAL2 independent internal validation, only if separately authorized"}
SETS=("RE3","EXT3-C10","EXT5-C10")
METHODS=("B0","B1","N1","B3","S2-ORACLE-W","RE4-I","RE4-ORACLE-W","N2")
COLORS=dict(zip(METHODS,("#777777","#111111","#7B3294","#D95F02","#0072B2","#009E73","#66A61E","#166C47")))
SHORT={"B0":"B0 old RE3","B1":"B1 RE3-I","N1":"N1 EXT3","B3":"B3 EXT5-I",
    "S2-ORACLE-W":"EXT5 Oracle-W","RE4-I":"RE4-I","RE4-ORACLE-W":"RE4 Oracle-W","N2":"N2 EXT5-FGMM"}
SCALE=np.array([7.,70.,5.,1000.,1.,1.,5.,5.,5.])
INDEX={"RE3":[0,1,2],"RE4":[0,1,2,3],"EXT3-C10":[0,4,7],"EXT5-C10":[0,4,5,2,7]}
TERMS=("linear_squared","curvature_squared","fit_squared","linear_curvature_cross","linear_fit_cross","curvature_fit_cross")
TERM_COLORS=("#0072B2","#D95F02","#009E73","#7B3294","#666666","#B79F00")
SKILL_PATH=Path("/Users/saxon.zhu/.agents/skills/matplotlib/SKILL.md")
VISUAL_SKILL_PATH=Path("/Users/saxon.zhu/.agents/skills/scientific-visualization/SKILL.md")
PROTOCOL_PATH=Path("/Users/saxon.zhu/Downloads/IHR_Stage4_S2_graph_only_estimation_protocol.md")
PHASE_LETTERS=dict(zip("ABCD",PHASES[:4]))


def clean(value):
    if isinstance(value,dict):return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,np.ndarray)):return [clean(v) for v in value]
    if isinstance(value,np.generic):return clean(value.item())
    if isinstance(value,float) and not math.isfinite(value):return None
    return value


def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):h.update(block)
    return h.hexdigest()


def content_hash(value):return hashlib.sha256(json.dumps(clean(value),sort_keys=True,allow_nan=False).encode()).hexdigest()


def number(value,default=math.nan):
    try:
        result=float(value);return result if math.isfinite(result) else default
    except (TypeError,ValueError):return default


def boolean(value):return value is True or str(value).lower()=="true"


def array(value):
    if value is None:return np.array([])
    try:
        result=np.asarray(value,float)
        return result if result.ndim else np.array([])
    except (TypeError,ValueError):return np.array([])


def stage_row(row,phase):return {"phase":phase,"scope":SCOPES[phase],**row}


def checkpoint_relative_path(run,path):
    """Relocate an attested checkpoint without reading its old absolute path."""
    path=Path(path)
    if not path.is_absolute():return str(path)
    try:return str(path.relative_to(run["directory"]))
    except ValueError:
        parts=path.parts;identity=Path(run["entry"]["run_id"]).parts
        matches=[i for i in range(len(parts)-len(identity)+1) if parts[i:i+len(identity)]==identity]
        if len(matches)!=1:raise ValueError("Absolute checkpoint path has no unique closed run identity")
        relative=Path(*parts[matches[0]+len(identity):])
        if str(relative) not in run["index"]:raise ValueError("Relocated checkpoint is absent from the closed artifact index")
        return str(relative)


class Evidence:
    def __init__(self,root):
        self.root=Path(root).resolve();self.inputs={};self.runs=[]
        self.registry=self.json(self.root/"reports/stage4/s2/results_manifest.json")
        for entry in self.registry.get("experiments",[]):
            path=(self.root/entry["run_id"]).resolve()
            if not path.is_relative_to(self.root):raise ValueError("Run path escapes the study root")
            # A registry entry without a closed manifest is not a data source.
            if not (path/"run_manifest.json").exists():continue
            manifest=self.json(path/"run_manifest.json")
            for field in ("run_id","experiment","status","source_sha256","config_hash"):
                if manifest.get(field)!=entry.get(field):raise ValueError(f"Registry/closed manifest mismatch: {field}")
            if manifest.get("status") in (None,"running","pending"):
                raise ValueError("Only a final closed manifest can be analysed")
            if manifest.get("artifact_index_sha256")!=entry.get("artifact_index_sha256"):
                raise ValueError("Registry and closed artifact index differ")
            if manifest.get("source_sha256")!=entry.get("source_sha256"):
                raise ValueError("Registry and closed study source differ")
            index=self.json(path/"artifact_index.json",manifest["artifact_index_sha256"])
            self.runs.append({"entry":entry,"directory":path,"manifest":manifest,"index":index})

    def bytes(self,path,expected=None):
        path=Path(path);value=digest(path)
        if expected is not None and value!=expected:raise ValueError(f"Closed input checksum changed: {path}")
        self.inputs[str(path.relative_to(self.root))]=value
        return path.read_bytes()

    def json(self,path,expected=None):
        data=self.bytes(path,expected)
        return json.loads(gzip.decompress(data) if str(path).endswith(".gz") else data)

    def file(self,run,name,kind="json"):
        if name not in run["index"]:return None
        path=(run["directory"]/name).resolve()
        if not path.is_relative_to(run["directory"]):raise ValueError("Artifact path escapes the closed run")
        data=self.bytes(path,run["index"][name])
        if kind=="csv":
            rows=[]
            for row in csv.DictReader(data.decode().splitlines()):
                for key,value in list(row.items()):
                    if value is None or value=="":row[key]=None
                    elif value[:1] in ("[","{"):
                        try:row[key]=json.loads(value)
                        except json.JSONDecodeError:pass
                    elif value.lower() in ("true","false"):row[key]=value.lower()=="true"
                rows.append(row)
            return rows
        return json.loads(gzip.decompress(data) if name.endswith(".gz") else data)

    def select(self,source):
        chosen={}
        for phase in PHASES:
            eligible=[r for r in self.runs if r["entry"]["experiment"]==phase and r["entry"]["source_sha256"]==source]
            if eligible:chosen[phase]=max(eligible,key=lambda r:(r["entry"].get("created_at",""),r["entry"]["run_id"]))
        return chosen


class Exports:
    def __init__(self,root,key):
        self.root=Path(root);self.directory=self.root/"reports/stage4/s2/analysis"/key
        self.directory.mkdir(parents=True,exist_ok=False);self.figures=[];self.tables=[];self.skipped=[];self.quality=[]

    def csv(self,name,rows):
        path=self.directory/name;fields=sorted({k for row in rows for k in row})
        if path.exists():raise FileExistsError(f"Refusing to overwrite analysis evidence: {path}")
        with path.open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fields or ["status"],lineterminator="\n");writer.writeheader()
            for row in rows:writer.writerow({k:json.dumps(clean(v),sort_keys=True,separators=(",",":")) if isinstance(v,(dict,list,tuple,np.ndarray)) else clean(v) for k,v in row.items()})
        self.tables.append({"path":name,"rows":len(rows),"sha256":digest(path)})
        return path

    def figure(self,fig,name,rows,caption,scope):
        if not rows:
            plt.close(fig);self.skipped.append({"figure":name,"reason":"no actual source rows"});return
        csv_path=self.csv(name+".csv",rows)
        paths=[{"path":csv_path.name,"sha256":digest(csv_path)}]
        # Show complete zero/boundary markers while keeping nonnegative axes.
        for ax in fig.axes:
            for line in ax.lines:
                if line.get_marker() not in (None,"None","none",""):line.set_clip_on(False)
        fig.canvas.draw()
        for ext in ("png","pdf"):
            path=self.directory/(name+"."+ext)
            metadata={"CreationDate":None,"ModDate":None} if ext=="pdf" else None
            fig.savefig(path,dpi=300,facecolor="white",metadata=metadata,bbox_inches=None)
            paths.append({"path":path.name,"sha256":digest(path)})
        title=fig._suptitle.get_text() if fig._suptitle else name
        labels=list(dict.fromkeys(f"{ax.get_xlabel()} versus {ax.get_ylabel()}" for ax in fig.axes if ax.get_xlabel() or ax.get_ylabel()))
        alt=f"{title}. {scope}. {len(rows)} saved source rows. Panels show: {'; '.join(labels)}. Missing and failed records are retained in the accompanying CSV. {caption}"
        size=fig.get_size_inches().tolist();plt.close(fig)
        text=f"# {name}\n\nScope: {scope}.\n\n{caption}\n\nThe accompanying CSV retains missing values and warnings. No new fit, simulation or bootstrap is performed by this script.\n"
        path=self.directory/(name+".caption.md");path.write_text(text)
        paths.append({"path":path.name,"sha256":digest(path)})
        path=self.directory/(name+".alt.txt");path.write_text(alt+"\n")
        paths.append({"path":path.name,"sha256":digest(path)})
        self.figures.append({"id":name,"scope":scope,"source_rows":len(rows),"files":paths,
            "caption":caption,"alt_text":alt,"png_dpi":300,"size_inches":size,"manual_visual_review":"pending"})


def axes_grid(rows,cols,title,width=None,height=None):
    fig,axes=plt.subplots(rows,cols,figsize=(width or 5*cols,height or 3.5*rows),squeeze=False,layout="constrained")
    fig.suptitle(title)
    for ax in axes.flat:ax.grid(alpha=.15)
    return fig,axes


def positive_axis(ax,values,axis="y",linthresh=1e-6):
    """Use log only for positive data; explicit zero remains at zero on symlog."""
    values=[number(v) for v in values];values=[v for v in values if math.isfinite(v)]
    if not values:return
    setter=ax.set_yscale if axis=="y" else ax.set_xscale
    if min(values)>0:
        setter("log")
        if axis=="x":ax.set_xlim(min(values)/1.35,max(values)*1.35)
        else:ax.set_ylim(min(values)/1.35,max(values)*1.35)
    else:
        setter("symlog",linthresh=linthresh)
        if min(values)>=0:
            high=max(max(values)*1.5,linthresh)
            if axis=="x":ax.set_xlim(0,high)
            else:ax.set_ylim(0,high)


def signed_zero(ax):
    ax.axhline(0,color="#777777",linewidth=.65,linestyle=":")


def legend_outside(fig,axes,ncol=4):
    seen={}
    for ax in np.asarray(axes,dtype=object).flat:
        handles,labels=ax.get_legend_handles_labels()
        for h,label in zip(handles,labels):
            if label and not label.startswith("_"):seen.setdefault(label,h)
    if seen:fig.legend(seen.values(),seen.keys(),loc="outside lower center",ncol=ncol,frameon=False,fontsize=8)


def endpoints(ax,x,point,low=None,high=None,*,color="black",marker="o",label=None):
    p,l,h=number(point),number(low),number(high)
    if math.isfinite(p):ax.plot(x,p,marker=marker,color=color,linestyle="none",label=label)
    if math.isfinite(l) and math.isfinite(h):ax.plot([x,x],[l,h],color=color,linewidth=1.)


def draw_sem(ax,x,point,sem,**kwargs):
    p,s=number(point),number(sem)
    endpoints(ax,x,p,p-s if math.isfinite(s) else None,p+s if math.isfinite(s) else None,**kwargs)
    if math.isfinite(s) and s<0:ax.plot(x,p,"rx",markersize=8)


def check_rows(node,path="",context=None):
    context=dict(context or {})
    if isinstance(node,dict):
        for key in ("n","alpha","v","b","Q","moment_set"):
            if key in node and isinstance(node[key],(str,int,float)):context[key]=node[key]
        if isinstance(node.get("public_point"),dict):context.update(node["public_point"])
        if isinstance(node.get("passed"),bool) and "max_mixed_error_ratio" in node:
            yield {**context,"check_path":path,**{k:v for k,v in node.items() if not isinstance(v,(dict,list))}}
            return
        for key,value in node.items():
            if isinstance(value,dict):yield from check_rows(value,path+"/"+key,context)
            elif isinstance(value,list) and value and isinstance(value[0],dict):
                for i,item in enumerate(value):yield from check_rows(item,path+f"/{key}/{i}",context)


def validation_data(evidence):
    rows=[];sections=[]
    for run in evidence.runs:
        if run["entry"]["experiment"]!="s2a_validation":continue
        summary=evidence.file(run,"summary.json")
        if summary is None:continue
        source=run["entry"]["source_sha256"];run_id=run["entry"]["run_id"]
        for section,payload in summary.get("sections",{}).items():
            sections.append({"run_id":run_id,"source_sha256":source,"section":section,"status":payload.get("status"),
                "comparisons":payload.get("comparisons"),"failed_comparisons":payload.get("failed_comparisons"),
                "wall_seconds":payload.get("wall_seconds"),"formal_run_status":run["entry"]["status"]})
            for check in check_rows(payload):rows.append({"run_id":run_id,"source_sha256":source,"section":section,**check})
    return rows,sections


def plot_validation(exports,rows,sections):
    if not sections:return
    labels=list(dict.fromkeys(r["section"] for r in sections));sources=list(dict.fromkeys(r["source_sha256"] for r in sections))
    fig,axes=axes_grid(1,2,"F8 Formal numerical validation history — failed attempts retained",width=15,height=5.5)
    palette=plt.get_cmap("tab10")
    for i,source in enumerate(sources):
        offset=(i-(len(sources)-1)/2)*.16
        for j,section in enumerate(labels):
            selected=[r for r in rows if r["source_sha256"]==source and r["section"]==section]
            errors=[number(r.get("max_mixed_error_ratio")) for r in selected]
            finite=[x for x in errors if math.isfinite(x)]
            if finite:axes[0,0].plot(j+offset,max(finite),"o" if all(boolean(r.get("passed")) for r in selected) else "X",
                color=palette(i),label=source[:12] if j==0 else None)
        timing=[r for r in sections if r["source_sha256"]==source]
        axes[0,1].plot(np.arange(len(labels))+offset,[next((number(r.get("wall_seconds")) for r in timing if r["section"]==s),math.nan) for s in labels],
            "o",color=palette(i),label=source[:12])
    for ax in axes.flat:ax.set_xticks(range(len(labels)),labels,rotation=28,ha="right")
    axes[0,0].axhline(1,color="#B34700",linestyle="--",label="Declared tolerance ratio = 1")
    positive_axis(axes[0,0],[number(r.get("max_mixed_error_ratio")) for r in rows]+[1.],linthresh=1e-7)
    axes[0,0].set_ylabel("Largest saved mixed-error / tolerance ratio")
    positive_axis(axes[0,1],[r.get("wall_seconds") for r in sections],linthresh=.01)
    axes[0,1].set_ylabel("Saved section wall seconds")
    legend_outside(fig,axes)
    exports.figure(fig,"F8_validation_history",rows,
        "Each marker is the maximum of all defined saved checks in a section; the full checks and failures remain in CSV. X markers denote at least one failed comparison. "
        "Different source hashes are separate formal attempts, not repeat performance samples. Zero errors remain visible on a symlog scale. Timing is recorded section wall time, not total project cost.","deterministic validation")


def load_geometry(evidence,run):
    names={"population":"geometry_grid.csv","inversion":"population_inversion.csv","collision":"near_collisions.csv",
        "history":"historical_feasibility.csv","profile":"profile_branches.json.gz","summary":"geometry_summary.json"}
    result={key:evidence.file(run,name,"csv" if name.endswith(".csv") else "json") for key,name in names.items()}
    return result


def plot_geometry(exports,data):
    pop=data.get("population") or [];inversions=data.get("inversion") or [];collisions=data.get("collision") or []
    exports.csv("geometry_all_population.csv",pop);exports.csv("geometry_all_inversions.csv",inversions)
    exports.csv("geometry_all_near_collisions.csv",collisions);exports.csv("historical_S1_feasibility.csv",data.get("history") or [])
    tau_levels=(0.,.5,1.,1.5,2.,2.5);a_styles={2.:("o","-"),5.:("s","--"),9.:("^",":")}
    method_colors={"RE3":"#444444","EXT3-C10":"#7B3294","EXT5-C10":"#0072B2"}
    for n in (100,300):
        selected=[r for r in pop if number(r.get("n"))==n and r.get("kind")=="grid"]
        if not selected:continue
        fig,axes=axes_grid(3,3,f"F1 Population parameter-to-moment map — n={n}; Q128",width=15,height=11)
        for i,a in enumerate((2.,5.,9.)):
            for j,(index,label) in enumerate(((0,"Projected mean mu"),(4,"Absence A10"),(7,"Weighted triangle C10"))):
                ax=axes[i,j];all_values=[]
                for k,tau in enumerate(tau_levels):
                    group=sorted([r for r in selected if number(r.get("a"))==a and number(r.get("tau"))==tau],key=lambda r:number(r.get("b")))
                    values=[array(r.get("values_Q128")) for r in group]
                    ys=[float(v[index]) if v.shape==(9,) else math.nan for v in values];all_values.extend(ys)
                    ax.plot([number(r.get("b")) for r in group],ys,marker=("o","s","^","D","v","P")[k],
                        markersize=3,linestyle=("-","--",":","-.","--",":")[k],label=f"tau={tau:g}")
                ax.set_title(f"a={a:g}; {label}");ax.set_xlabel("Population b");ax.set_ylabel(label)
                positive_axis(ax,all_values,linthresh=1e-7)
        legend_outside(fig,axes,6)
        exports.figure(fig,f"F1_parameter_moment_map_n{n}",selected,
            "The saved Q128 population values cover all three prescribed background means and all six heterogeneity levels. Lines connect only adjacent available grid b values; missing population values create gaps. "
            "Positive values use logarithmic axes; any exact zero is retained on a symlog axis with linear threshold 1e-7. A10/C10 are named by the protocol's n-specific marks. These are population maps, not random-graph observations.","deterministic geometry")
    for n in (100,300):
        selected=[r for r in pop if number(r.get("n"))==n and r.get("kind")=="grid"]
        if not selected:continue
        fig,axes=axes_grid(2,3,f"F1 Fixed-scale Jacobian spectrum — n={n}; deterministic population grid")
        for ax,tau in zip(axes.flat,tau_levels):
            all_singular=[]
            ax.set_title(f"tau={tau:g}");ax.set_xlabel("True population b");ax.set_ylabel("Smallest singular value of scaled J")
            for method in SETS:
                for a,(marker,line) in a_styles.items():
                    group=sorted([r for r in selected if number(r.get("tau"))==tau and number(r.get("a"))==a],key=lambda r:number(r["b"]))
                    ys=[]
                    for row in group:
                        spectrum=((row.get("population") or {}).get("spectra") or {}).get(method,{})
                        singular=spectrum.get("singular_values") or []
                        ys.append(number(singular[-1]) if len(singular) else math.nan)
                    all_singular.extend(ys)
                    ax.plot([number(r["b"]) for r in group],ys,marker=marker,linestyle=line,color=method_colors[method],markersize=3,label=f"{method}; a={a:g}")
            ax.set_xscale("symlog",linthresh=.03);ax.set_xlim(0,4.4)
            positive_axis(ax,all_singular,linthresh=1e-9)
        legend_outside(fig,axes,3)
        exports.figure(fig,f"F1_spectrum_n{n}",selected,
            "All grid backgrounds and strengths are included. Singular values use the fixed nine-moment scales and unit c,v,b parameter scales at Q128; they are not covariance-whitened Fisher information. "
            "Missing population results create gaps. The b axis is symlog with linear threshold 0.03; singular values use log unless an exact zero requires symlog with threshold 1e-9. No negative singular value is invented by axis margins. Finite grid evidence does not certify global identification.","deterministic geometry")
    if inversions:
        fig,axes=axes_grid(2,3,"F2 Population inversion error — every method and node scale",width=16,height=9)
        norm=Normalize(0,2.5);cmap=plt.get_cmap("viridis")
        for i,n in enumerate((100,300)):
            for j,method in enumerate(SETS):
                ax=axes[i,j];group=[r for r in inversions if number(r.get("n"))==n and r.get("method")==method]
                count=0
                for row in group:
                    y=number(row.get("returned_b_absolute_error"));x=number(row.get("b"));a=number(row.get("a"))
                    if not math.isfinite(y):continue
                    marker="X" if not boolean(row.get("legal_output")) else "*" if row.get("kind")=="off_grid" else a_styles.get(a,("D","-"))[0]
                    ax.scatter(x,y,c=[cmap(norm(number(row.get("tau"))))],marker=marker,s=28,edgecolors="#444444",linewidths=.3);count+=1
                ax.axhline(1e-5,color="#777777",linestyle=":");ax.set_yscale("symlog",linthresh=1e-6)
                positive_axis(ax,[r.get("returned_b_absolute_error") for r in group]+[1e-5],linthresh=1e-6)
                ax.set_title(f"n={n}; {method}; finite {count}/{len(group)}")
                ax.set_xlabel("Target population b");ax.set_ylabel("Returned |b_hat − b|")
        fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),ax=axes.ravel().tolist(),label="Population tau")
        handles=[Line2D([],[],marker=marker,color="#444444",linestyle="none",label=label) for marker,label in (("o","a=2"),("s","a=5"),("^","a=9"),("*","off-grid"),("X","numerical output marked illegal"))]
        fig.legend(handles=handles,loc="outside lower center",ncol=5,frameon=False)
        exports.figure(fig,"F2_population_inversion",inversions,
            "The observations are deterministic Q128 population moments, not random graphs. Returned estimates and their errors are shown separately from the gate's discovered-candidate accessibility. "
            "All grid and predeclared off-grid inversion rows, failures and warnings remain in CSV; finite counts are labelled. X marks finite numerical returns classified as illegal. The dotted error scale is the declared b-access tolerance, not a confidence boundary.","deterministic geometry")
        status_rows=[]
        fig,axes=axes_grid(1,2,"F2 Inversion statuses — warning rows are retained",width=14,height=5)
        statuses=sorted({str(r.get("status")) for r in inversions});palette=plt.get_cmap("tab20")
        for ax,n in zip(axes.flat,(100,300)):
            bottom=np.zeros(len(SETS))
            for j,status in enumerate(statuses):
                values=[sum(number(r.get("n"))==n and r.get("method")==m and str(r.get("status"))==status for r in inversions) for m in SETS]
                ax.bar(np.arange(len(SETS)),values,bottom=bottom,color=palette(j%20),label=status);bottom+=values
                status_rows.extend({"n":n,"method":m,"status":status,"count":v} for m,v in zip(SETS,values))
            ax.set_xticks(range(len(SETS)),SETS,rotation=15);ax.set_title(f"n={n}");ax.set_ylabel("Planned deterministic inversions")
        legend_outside(fig,axes,3)
        exports.figure(fig,"F2_inversion_statuses",status_rows,"Counts include every planned inversion status. Counts are deterministic tasks, not independent graph replications.","deterministic geometry")
    if any(r.get("distance_Q128") is not None for r in collisions):
        fig,axes=axes_grid(2,3,"F1 Finite near-collision pairs — Q64 shortlist re-evaluated at Q128",width=18,height=9)
        for i,n in enumerate((100,300)):
            for j,method in enumerate(SETS):
                ax=axes[i,j];unique={}
                for row in collisions:
                    if number(row.get("n"))==n and row.get("moment_set")==method and row.get("distance_Q128") is not None:
                        unique.setdefault((row.get("first_point_id"),row.get("second_point_id")),row)
                group=sorted(unique.values(),key=lambda r:number(r.get("distance_Q128")))
                for k,(order,marker,offset) in enumerate(((64,"o",-.07),(128,"s",.07))):
                    ax.plot(np.arange(len(group))+offset,[number(r.get(f"distance_Q{order}")) for r in group],marker,linestyle="none",label=f"Q{order}",markersize=4)
                ax.set_xticks(range(len(group)),[f"{str(r.get('first_point_id'))[:5]} /\n{str(r.get('second_point_id'))[:5]}" for r in group],rotation=50,ha="right",fontsize=7)
                ax.set_title(f"n={n}; {method}; {len(group)} distinct pairs")
                ax.set_xlabel("Point-ID pair (full IDs in CSV)");ax.set_ylabel("Fixed-scale Euclidean moment distance")
                positive_axis(ax,[r.get(f"distance_Q{q}") for r in group for q in (64,128)])
        legend_outside(fig,axes,2)
        exports.figure(fig,"F1_near_collisions",collisions,
            "The top three finite-grid pairs selected by Q64 distance for each n, moment set and declared b-separation are re-evaluated at Q128. This is not a continuous global minimum or evidence of equality of graph distributions. "
            "Pairs repeated across b-separation thresholds are displayed once within each n/moment-set panel; every threshold/rank row and missing-search state remains in CSV. Point IDs label the categorical x positions, with no data-label overlap. W0 is the same fixed-scale identity metric.","deterministic geometry")
    plot_population_boundaries(exports,pop,inversions,data.get("history") or [])
    plot_profiles(exports,data.get("profile") or {})


def plot_population_boundaries(exports,pop,inversions,history):
    boundary_rows=[]
    lookup={r.get("point_id"):r for r in pop}
    for row in inversions:
        point=lookup.get(row.get("point_id"),{});error=array(row.get("returned_parameter_error"))
        estimate=row.get("estimate") or {}
        for j,parameter in enumerate(("c","v","b")):
            target=point.get(parameter,row.get(parameter))
            boundary_rows.append({**row,"parameter":parameter,"target":target,"returned_value":estimate.get(parameter),
                "parameter_error":float(error[j]) if error.shape==(3,) else None,
                "target_on_public_face":number(target) in ((-8.,5.) if j==0 else (0.,6.25) if j==1 else (0.,4.)),
                "returned_on_public_face":number(estimate.get(parameter)) in ((-8.,5.) if j==0 else (0.,6.25) if j==1 else (0.,4.))})
    exports.csv("population_all_parameter_boundary_rows.csv",boundary_rows)
    if boundary_rows:
        fig,axes=axes_grid(2,3,"F2 Population inversion signed errors and public faces",width=17,height=8)
        for i,n in enumerate((100,300)):
            for j,parameter in enumerate(("c","v","b")):
                ax=axes[i,j];group=[r for r in boundary_rows if number(r.get("n"))==n and r.get("parameter")==parameter]
                for k,method in enumerate(SETS):
                    selected=[r for r in group if r.get("method")==method]
                    for face,marker in ((False,"o"),(True,"s")):
                        finite=[r for r in selected if boolean(r.get("target_on_public_face"))==face and math.isfinite(number(r.get("parameter_error"))) and boolean(r.get("legal_output"))]
                        if finite:ax.plot([number(r.get("target")) for r in finite],[number(r.get("parameter_error")) for r in finite],
                            marker,linestyle="none",markersize=3,alpha=.6,color={"RE3":"#444444","EXT3-C10":"#7B3294","EXT5-C10":"#0072B2"}[method],
                            label=f"{method}; {'target face' if face else 'target interior'}")
                    illegal=[r for r in selected if not boolean(r.get("legal_output")) and math.isfinite(number(r.get("parameter_error")))]
                    if illegal:ax.plot([number(r.get("target")) for r in illegal],[number(r.get("parameter_error")) for r in illegal],"X",linestyle="none",color="#B34700",label="finite illegal numerical return" if k==0 else None)
                signed_zero(ax);ax.set_yscale("symlog",linthresh=1e-6)
                ax.set_title(f"n={n}; {parameter}; finite {sum(math.isfinite(number(r.get('parameter_error'))) for r in group)}/{len(group)}")
                ax.set_xlabel(f"Target population {parameter}");ax.set_ylabel(f"Returned {parameter} − target")
        legend_outside(fig,axes,3)
        exports.figure(fig,"F2_population_parameter_boundary",boundary_rows,
            "Signed coordinate errors are reported for every saved numerical return; legal_output remains an explicit table field. Square markers denote target parameters on the frozen public-box faces c∈{-8,5}, v∈{0,6.25}, b∈{0,4}. "
            "No random-graph uncertainty is attached to these deterministic inversions. Box-corner population tasks did not plan inversions and are retained in geometry_all_population.csv. Failed and absent returns remain in the denominator.","deterministic geometry")
    if history:
        fig,axes=axes_grid(1,2,"F2 Historical S1 necessary feasibility and finite-graph bounds",width=14,height=5)
        scenes=sorted({(number(r.get("n")),number(r.get("tau")),number(r.get("b_evaluation_label"))) for r in history})
        summary=[]
        for i,(n,tau,b) in enumerate(scenes):
            rows=[r for r in history if (number(r.get("n")),number(r.get("tau")),number(r.get("b_evaluation_label")))==(n,tau,b)]
            count=sum(boolean(r.get("necessary_violation")) for r in rows)
            axes[0,0].plot(i,count/len(rows),"o",color="#7B3294")
            finite=[number(r.get("exact_mean_absence_b_upper")) for r in rows]
            finite=[v for v in finite if math.isfinite(v)]
            if finite:endpoints(axes[0,1],i,float(np.median(finite)),min(finite),max(finite),color="#0072B2")
            summary.append({"n":n,"tau":tau,"b_evaluation_label":b,"whole_graph_units":len(rows),"necessary_violations":count})
        labels=[f"{int(n)}/{tau:g}/{b:g}" for n,tau,b in scenes]
        for ax in axes.flat:ax.set_xticks(range(len(scenes)),labels,rotation=55,ha="right");ax.set_xlabel("n / tau / b evaluation label")
        axes[0,0].set_ylabel("Necessary-condition violation fraction");axes[0,0].set_ylim(0,1.02)
        axes[0,1].set_ylabel("Exact mean/absence b upper bound; median and range")
        exports.figure(fig,"F2_historical_feasibility",history,
            "The first20 already-generated graphs per historical S1 scene are reused as diagnostics. Each graph contributes once to its scene. Violations are retained, with no graph exclusion or significance interpretation. "
            "Intervals in the right panel are the full observed range of finite necessary b upper bounds around their median, not confidence intervals; undefined bound states remain in CSV. These graphs are reused later by historical Oracle diagnostics.","historical S1 reuse / geometry diagnostic")
        exports.csv("historical_feasibility_scene_counts.csv",summary)


def plot_profiles(exports,payload):
    rows=payload.get("rows",[]);exports.csv("profile_status_and_payloads.csv",rows)
    for n in (100,300):
        for tau in (0.,.5,1.5):
            group=sorted([r for r in rows if number(r.get("n"))==n and number(r.get("tau"))==tau],key=lambda r:number(r.get("b")))
            points=[]
            for row in group:
                profile=((row.get("profile") or {}).get("exact_profile") or {})
                for branch in profile.get("branches",[]):
                    for p in branch.get("points",[]):points.append({"n":n,"tau":tau,"target_b":row.get("b"),"point_id":row.get("point_id"),
                        "branch_id":branch.get("branch_id"),"profile_status":profile.get("status"),**p})
            if not points:continue
            fig,axes=axes_grid(3,len(group),f"F1 EXT3 exact-mean/A branch search — n={n}, tau={tau:g}",width=4.1*len(group),height=10)
            palette=plt.get_cmap("tab20")
            for j,row in enumerate(group):
                target=number(row.get("b"));selected=[p for p in points if number(p.get("target_b"))==target]
                branch_ids=list(dict.fromkeys(str(p.get("branch_id")) for p in selected))
                for k,branch_id in enumerate(branch_ids):
                    branch=sorted([p for p in selected if str(p.get("branch_id"))==branch_id],key=lambda p:number(p.get("b")))
                    xs=[number(p.get("b")) for p in branch]
                    for i,field in enumerate(("v","C_residual","profile_derivative")):
                        axes[i,j].plot(xs,[number(p.get(field)) for p in branch],"o-",markersize=2,color=palette(k%20),label=f"branch {branch_id}")
                axes[0,j].set_title(f"Target b={target:g}")
                for i,label in enumerate(("Branch v","C10 − target C10","dC10/db at fixed mu,A")):
                    axes[i,j].set_ylabel(label);axes[i,j].set_xlabel("Profile b")
                    axes[i,j].set_xlim(left=0)
                    axes[i,j].set_yscale("symlog",linthresh=1e-7 if i else .01)
                    if i:signed_zero(axes[i,j])
                    else:positive_axis(axes[i,j],[p.get("v") for p in selected],linthresh=.01)
            legend_outside(fig,axes,6)
            exports.figure(fig,f"F1_profile_n{n}_tau{str(tau).replace('.','p')}",points,
                "These are discovered finite branch samples at the declared search quadrature, with the target supplied by population moments. Different branch ids are kept separate. "
                "Lines connect saved finite samples within a branch; they do not assert continuous feasibility between samples or certify the full parameter domain. "
                "Missing/unfinished branches are not filled or converted to a feasible hull. The derivative can be negative or undefined; zero lines are retained. Branch search and near-optimal b spans are sensitivity diagnostics, not confidence intervals or global injectivity proofs.","deterministic geometry")
    background=[]
    for row in rows:
        fb=((row.get("profile") or {}).get("fixed_background") or {})
        background.extend({"n":row.get("n"),"tau":row.get("tau"),"target_b":row.get("b"),"point_id":row.get("point_id"),**p} for p in fb.get("rows",[]))
    exports.csv("fixed_background_response_all_rows.csv",background)
    if not background:return
    fig,axes=axes_grid(2,2,"F1 C10 fixed-background response — total and true mass are distinct",width=13,height=8)
    palette=plt.get_cmap("viridis")
    for i,n in enumerate((100,300)):
        for j,tau in enumerate((0.,.5,1.5)):
            # All target-b versions use the same fixed background. Use the
            # first predetermined target only for display; export every copy.
            available=[r for r in background if number(r.get("n"))==n and number(r.get("tau"))==tau]
            if not available:continue
            target=min(number(r.get("target_b")) for r in available)
            selected=sorted([r for r in available if number(r.get("target_b"))==target],key=lambda r:number(r.get("b")))
            for k,field in enumerate(("C10","C10_b_at_fixed_background")):
                axes[i,k].plot([number(r["b"]) for r in selected],[number(r.get(field)) for r in selected],"-",color=palette(j/3),label=f"total; tau={tau:g}")
                truefield="true_C10" if k==0 else "true_C10_derivative"
                axes[i,k].plot([number(r["b"]) for r in selected],[number(r.get(truefield)) for r in selected],"--",color=palette(j/3),label=f"true mass; tau={tau:g}")
        for k in range(2):
            axes[i,k].set_title(f"n={n}");axes[i,k].set_xlabel("Population b");axes[i,k].set_ylabel("C10" if k==0 else "Partial derivative at fixed background")
            if k:signed_zero(axes[i,k])
    legend_outside(fig,axes,3)
    exports.figure(fig,"F1_fixed_background_C10",background,
        "The finite-model total weighted triangle moment and its true-mass component are different quantities. Dashed lines describe true mass only, whose peak need not coincide with a total-moment turning point. "
        "All saved scans are exported. Identical fixed-background scans repeated for different target-b profiles are displayed once using the first predetermined target; this is a display deduplication, not new independent evidence.","deterministic geometry")


def load_fits(evidence,run,phase):
    if phase=="s2c_oracle":
        files={"rows":"oracle_fit_rows.csv","extra":"oracle_extra_diagnostic_rows.csv","risk":"oracle_risk_summary.json.gz",
            "paired":"oracle_paired_risk.csv","summary":"oracle_summary.json","index":"oracle_checkpoint_index.json",
            "saved_draws":"oracle_paired_bootstrap.json.gz"}
    else:
        files={"rows":"development_fit_rows.csv","extra":"development_mechanism_rows.csv","risk":"development_risk_summary.json.gz",
            "paired":"development_paired_risk.json.gz","summary":"development_summary.json","index":"development_checkpoint_index.json",
            "adaptive":"adaptive_weight_summary.json","plan":"development_plan.json","saved_draws":"development_bootstrap.json.gz",
            "bank":"bank/bank_freeze.json"}
    data={key:evidence.file(run,name,"csv" if name.endswith(".csv") else "json") for key,name in files.items()}
    for key in ("rows","extra","risk","paired"):
        data[key]=[stage_row(row,phase) for row in data.get(key) or []]
    raw_rows=data.get("rows") or []
    identities=[(r.get("scenario_id"),number(r.get("replicate")),r.get("method")) for r in raw_rows]
    if len(identities)!=len(set(identities)):raise ValueError("Duplicate planned graph/method row in closed fits")
    diagnostic_map={};pilot_map={};mismatch_map={};residual_map={};candidates=[];audits=[]
    for row in raw_rows:
        key=(row.get("scenario_id"),number(row.get("replicate")),row.get("method"))
        base={"phase":phase,"scope":SCOPES[phase],"scenario_id":row.get("scenario_id"),"n":row.get("n"),
            "tau":row.get("true_tau"),"true_b":row.get("true_b"),"replicate":row.get("replicate"),"graph_hash":row.get("graph_hash"),
            "method":row.get("method"),"fit_status":row.get("fit_status"),"diagnostic_status":"undefined_no_closed_numerical_checkpoint"}
        if phase=="s2c_oracle":diagnostic_map[key]=base
        residual_map[key]={**base,"residual_status":"undefined_no_closed_numerical_checkpoint","legal_output":row.get("legal_output"),"objective":row.get("objective")}
        if phase=="s2d_development" and row.get("method")=="N2":
            pilot_map[key]={**base,"pilot_status":"undefined_no_closed_numerical_checkpoint","pilot_legal":False}
            if number(row.get("true_tau"))==1.5 and number(row.get("true_b"))==1 and number(row.get("replicate"))<10:
                mismatch_map[key]={**base,"status":"undefined_no_closed_numerical_checkpoint"}
    for checkpoint in data.get("index") or []:
        path=checkpoint.get("checkpoint")
        if not path or not str(path).endswith(".json.gz"):continue
        relative=checkpoint_relative_path(run,path)
        if relative not in run["index"]:raise ValueError("Checkpoint is absent from the closed run index")
        if run["index"][relative]!=checkpoint.get("checkpoint_sha256"):raise ValueError("Checkpoint indexes disagree")
        payload=evidence.file(run,relative);scene=payload.get("scenario",{});rep=payload.get("replicate")
        true_b=number(scene.get("b"));sid=scene.get("id")
        for method,fit in (payload.get("fits") or {}).items():
            base={"phase":phase,"scope":SCOPES[phase],"scenario_id":sid,"n":scene.get("n"),"tau":scene.get("tau"),
                "true_b":scene.get("b"),"replicate":rep,"graph_hash":payload.get("graph_hash") or (payload.get("original_record") or {}).get("graph_hash"),"method":method,"fit_status":fit.get("status"),"checkpoint":relative}
            key=(sid,number(rep),method)
            for candidate in fit.get("candidates",[]):
                candidates.append({**base,"candidate_Q":candidate.get("Q"),"theta":candidate.get("theta"),
                    "candidate_objective":candidate.get("objective"),"candidate_source":candidate.get("source"),
                    "optimizer_success":candidate.get("optimizer_success"),"gradient_full":candidate.get("gradient_full")})
            for audit in (fit.get("quadrature_audit") or {}).get("rows",[]):audits.append({**base,**audit})
            if phase=="s2c_oracle":
                post=fit.get("oracle_postfit_diagnostic") or {};linear=(payload.get("linear_diagnostics") or {}).get(post.get("linear_reference"),{})
                nonlinear=(fit.get("estimate") or {}).get("b") if fit.get("legal_output") else None
                row={**base,"nonlinear_b_error":number(nonlinear)-true_b if nonlinear is not None else None}
                for field_name,name in (("unconstrained_estimate","linear"),("translated_box_estimate","translated_box"),("tangent_cone_estimate","tangent_cone")):
                    theta=array(linear.get(field_name));row[name+"_b_error"]=float(theta[2]-true_b) if theta.shape==(3,) else None
                decomposition=post.get("exact_decomposition") or {};row["decomposition_status"]=decomposition.get("status")
                if decomposition.get("decomposition_defined"):
                    terms=np.r_[array(decomposition["squared_terms"])[:,2],array(decomposition["cross_terms"])[:,2]]
                    row.update(dict(zip(TERMS,map(float,terms))));row["decomposition_identity_error"]=decomposition.get("identity_max_error")
                row["diagnostic_status"]="saved_postfit_diagnostic";diagnostic_map[key]=row
            if method=="N2":
                pilot=(fit.get("pipeline_stages") or {}).get("pilot") or {};theta=array(pilot.get("theta"));cal=fit.get("calibration") or {}
                true=np.array([number(scene.get("alpha"))+math.log(number(scene.get("n"))-1),number(scene.get("tau"))**2,true_b])
                pilot_map[key]={**base,"pilot_status":pilot.get("status"),"pilot_legal":pilot.get("legal_output"),"pilot_theta":pilot.get("theta"),
                    "pilot_error":theta-true if theta.shape==(3,) else None,"calibration_status":cal.get("status"),"calibration_source":cal.get("source"),
                    "fallback":fit.get("fallback"),"weight_hash":fit.get("weight_hash"),"diagnostic_status":"saved_pipeline_stage"}
            # Recover only residuals already saved for the returned candidate.
            theta=array(fit.get("theta"));matching=[]
            for candidate in fit.get("candidates",[]):
                candidate_theta=array(candidate.get("theta"))
                if theta.shape==(3,) and candidate_theta.shape==(3,) and np.array_equal(theta,candidate_theta):matching.append(candidate)
            chosen=max(matching,key=lambda c:number(c.get("Q"),0)) if matching else {}
            residual=array(chosen.get("scaled_residual"))
            residual_map[key]={**base,"objective":fit.get("objective"),"moment_set":fit.get("moment_set"),
                "residual_Q":chosen.get("Q"),"scaled_residual":residual.tolist() if residual.size else None,
                "residual_status":"saved_matching_returned_candidate" if residual.size else "undefined_no_saved_matching_returned_candidate",
                "boundary":fit.get("boundary"),"near_optimal":fit.get("near_optimal"),"legal_output":fit.get("legal_output")}
        adaptive=payload.get("diagnostic") or {}
        diagnostic=adaptive.get("working_covariance_mismatch_at_fixed_true_J") or {}
        diagnostic_key=(sid,number(rep),"N2")
        if diagnostic_key in mismatch_map:
            mismatch_map[diagnostic_key].update(diagnostic or {"status":adaptive.get("status","undefined_missing_mismatch")})
            mismatch_map[diagnostic_key]["adaptive_postfit_status"]=adaptive.get("status")
    if len(residual_map)!=len(raw_rows):raise ValueError("Returned-residual table lost a planned graph/method denominator")
    if phase=="s2c_oracle" and len(diagnostic_map)!=len(raw_rows):raise ValueError("Oracle diagnostic table lost a planned graph/method denominator")
    if phase=="s2d_development" and len(pilot_map)!=sum(r.get("method")=="N2" for r in raw_rows):
        raise ValueError("Pilot table lost a planned N2 graph denominator")
    data.update(diagnostics=list(diagnostic_map.values()),candidates=candidates,audits=audits,
        pilots=list(pilot_map.values()),mismatch=list(mismatch_map.values()),residuals=list(residual_map.values()))
    replay_saved_loss_draws(data)
    return data


def replay_saved_loss_draws(data):
    """Transform the runner's archived draw indices; generate no resamples."""
    draws=data.get("saved_draws") or {};loss={}
    def interval(low,high):
        return {"low":float(np.quantile(low,.025)),"high":float(np.quantile(high,.975)),"confidence":.95,
            "source":"deterministic_loss_transform_of_archived_whole_graph_indices","new_draws_generated":0}
    for risk in data.get("risk") or []:
        scene=risk.get("scenario") or {};sid=scene.get("id");payload=draws.get(sid)
        if not payload:continue
        raw=payload.get("indices");indices=np.asarray(raw)
        if content_hash(raw)!=payload.get("indices_hash"):raise ValueError("Archived paired indices hash differs")
        selected=sorted([r for r in data.get("rows") or [] if r.get("scenario_id")==sid and r.get("method")==risk.get("method")],key=lambda r:number(r.get("replicate")))
        R=int(number(risk.get("planned"),0))
        if len(selected)!=R or indices.ndim!=2 or indices.shape[1]!=R or indices.dtype.kind not in "iu" or indices.min()<0 or indices.max()>=R:
            raise ValueError("Saved whole-graph resamples do not match the closed planned graph rows")
        errors=np.array([number(r.get("b_error")) if boolean(r.get("legal_output")) else math.nan for r in selected])
        finite=np.isfinite(errors);maximum=number(risk.get("missing_loss_upper"),max(number(scene.get("b")),4.-number(scene.get("b"))))
        lo=np.where(finite,np.abs(errors),0.);hi=np.where(finite,np.abs(errors),maximum)
        lo2,hi2=lo*lo,hi*hi
        loss[(sid,risk.get("method"))]=(lo2,hi2,indices)
        risk.update(rmse_lower=float(np.sqrt(lo2.mean())),rmse_upper=float(np.sqrt(hi2.mean())),
            mae_interval_saved_draws=interval(lo[indices].mean(1),hi[indices].mean(1)),
            rmse_interval_saved_draws=interval(np.sqrt(lo2[indices].mean(1)),np.sqrt(hi2[indices].mean(1))),
            archived_indices_hash=payload.get("indices_hash"),archived_draw_count=len(indices),new_draws_generated=0)
    for pair in data.get("paired") or []:
        sid=(pair.get("scenario") or {}).get("id");new=loss.get((sid,pair.get("method")));base=loss.get((sid,pair.get("baseline","B1")))
        if new is None or base is None:continue
        nl,nu,indices=new;bl,bu,base_indices=base
        if not np.array_equal(indices,base_indices):raise ValueError("Methods have different archived whole-graph pairs")
        pair.update(rmse_difference_lower=float(np.sqrt(nl.mean())-np.sqrt(bu.mean())),
            rmse_difference_upper=float(np.sqrt(nu.mean())-np.sqrt(bl.mean())),
            rmse_difference_interval=interval(np.sqrt(nl[indices].mean(1))-np.sqrt(bu[indices].mean(1)),
                np.sqrt(nu[indices].mean(1))-np.sqrt(bl[indices].mean(1))))


def scene_key(row):
    scene=row.get("scenario") or {}
    return int(number(scene.get("n",row.get("n")),0)),number(scene.get("tau",row.get("true_tau",row.get("tau")))),number(scene.get("b",row.get("true_b",row.get("b"))))


def plot_paired(exports,data,phase):
    pairs=data.get("paired") or []
    if not pairs:return
    family="F5"
    for method in ("S2-ORACLE-W",) if phase=="s2c_oracle" else ("N1","N2","B3"):
        selected=sorted([r for r in pairs if r.get("method")==method],key=scene_key)
        if not selected:continue
        fig,axes=axes_grid(1,3,f"{family} {SHORT.get(method,method)} vs B1 — {SCOPES[phase]}",width=19,height=max(5,len(selected)*.35))
        for j,row in enumerate(selected):
            n,tau,b=scene_key(row);diff=row.get("mae_difference_interval") or {};ratio=row.get("mae_ratio_interval") or {}
            complete=boolean(row.get("both_complete",False)) or number(row.get("mae_difference_lower"))==number(row.get("mae_difference_upper"))
            point=row.get("mae_difference") if complete else None
            if point is None and complete:point=row.get("mae_difference_lower")
            rmse_point=row.get("rmse_difference_lower") if complete else None
            for ax,p,interval,null in ((axes[0,0],point,diff,0),(axes[0,1],row.get("mae_ratio",row.get("mae_ratio_upper")) if complete else None,ratio,1),
                (axes[0,2],rmse_point,row.get("rmse_difference_interval") or {},0)):
                low,high=number(interval.get("low")),number(interval.get("high"));value=number(p)
                if math.isfinite(low) and math.isfinite(high):ax.plot([low,high],[j,j],color=COLORS.get(method,"black"))
                if math.isfinite(value):ax.plot(value,j,"o",color=COLORS.get(method,"black"))
                ax.axvline(null,color="#777777",linestyle=":")
            if not complete:
                axes[0,0].plot([number(row.get("mae_difference_lower")),number(row.get("mae_difference_upper"))],[j,j],color="#D95F02",linewidth=4,alpha=.4)
                axes[0,2].plot([number(row.get("rmse_difference_lower")),number(row.get("rmse_difference_upper"))],[j,j],color="#D95F02",linewidth=4,alpha=.4)
        labels=[f"n={scene_key(r)[0]}, tau={scene_key(r)[1]:g}, b={scene_key(r)[2]:g}" for r in selected]
        for ax in axes.flat:ax.set_yticks(range(len(selected)),labels);ax.invert_yaxis()
        axes[0,0].set_xlabel("Paired MAE difference; new − B1");axes[0,1].set_xlabel("Paired MAE ratio; new / B1");axes[0,2].set_xlabel("Paired RMSE difference; new − B1")
        exports.figure(fig,f"{family}_{phase}_{method.replace('-','_')}_paired_MAE",selected,
            "MAE intervals are read from the saved whole-graph paired bootstrap; RMSE intervals deterministically transform the same archived indices, with no new resamples, refits or graph units. These are 95% exploratory intervals for this phase, not the planned 97.5% EVAL2 primary confirmation. "
            "When outputs are missing, orange segments and interval endpoints retain the saved public-range best/worst loss sensitivity. Missing ratio denominators remain undefined, with counts in the table. A sensitivity range is not itself a confidence interval.",SCOPES[phase])


def plot_main_risk(exports,data,phase):
    rows=data.get("rows") or [];risks=data.get("risk") or []
    exports.csv(phase+"_risk_saved_draw_replay.csv",risks)
    for n in (100,300):
        selected=[r for r in risks if scene_key(r)[0]==n]
        if not selected:continue
        scenes=sorted({scene_key(r)[1:] for r in selected});methods=[m for m in METHODS if any(r.get("method")==m for r in selected)]
        fig,axes=axes_grid(1,2,f"F5 Whole-pipeline b risk — n={n}; {SCOPES[phase]}",width=17,height=6)
        for j,metric in enumerate(("mae","rmse")):
            ax=axes[0,j];extent=[]
            for k,method in enumerate(methods):
                for x,scene in enumerate(scenes):
                    row=next((r for r in selected if scene_key(r)[1:]==scene and r.get("method")==method),None)
                    if row is None:continue
                    position=x+(k-(len(methods)-1)/2)*.085
                    complete=number(row.get("defined"))==number(row.get("planned"))
                    low=number(row.get(metric+"_lower"));high=number(row.get(metric+"_upper"))
                    interval=row.get(metric+"_interval_saved_draws") or {}
                    cilow,cihigh=number(interval.get("low")),number(interval.get("high"));extent.extend((low,high,cilow,cihigh))
                    if math.isfinite(cilow) and math.isfinite(cihigh):ax.plot([position,position],[cilow,cihigh],color=COLORS.get(method),linewidth=.8)
                    if complete:endpoints(ax,position,low,color=COLORS.get(method),marker=("o","s","^","D","v","P","X","*")[METHODS.index(method)],label=SHORT.get(method,method) if x==0 else None)
                    elif math.isfinite(low) and math.isfinite(high):
                        ax.plot([position,position],[low,high],color=COLORS.get(method),linewidth=3,alpha=.45,
                            label=SHORT.get(method,method)+"; missing-loss range" if x==0 else None)
            ax.set_xticks(range(len(scenes)),[f"{tau:g}/{b:g}" for tau,b in scenes],rotation=35)
            ax.set_xlabel("tau / true b");ax.set_ylabel("b MAE" if metric=="mae" else "b RMSE")
            positive_axis(ax,extent,linthresh=1e-4)
        legend_outside(fig,axes,4)
        exports.figure(fig,f"F5_{phase}_absolute_risk_n{n}",selected,
            "All planned whole graphs remain in each denominator. Complete here means finite legal numerical returns, not successful KKT validation; returns with saved KKT failures remain in the risks. Complete methods have point estimates and exploratory 95% archived-resample intervals. When any output is missing, a thick segment is the public-b-range lower/upper loss sensitivity and a thin segment covers its archived-resample endpoint intervals; no complete-case superiority claim is made. "
            "RMSE bounds use sqrt(mean(lower/upper squared loss)) separately. Intervals reuse the runner's archived whole-graph indices; no new random draws, fitting or weight selection occur. Historical Oracle reuse and DEV are distinct from separately authorized EVAL2 confirmation.",SCOPES[phase])
    coverage=[]
    for risk in risks:
        scene=risk.get("scenario") or {};method=risk.get("method")
        selected=[r for r in rows if r.get("scenario_id")==scene.get("id") and r.get("method")==method]
        planned=int(number(risk.get("planned"),len(selected)));fallback=sum(bool(r.get("fallback")) and boolean(r.get("legal_output")) for r in selected)
        legal=sum(boolean(r.get("legal_output")) for r in selected)
        coverage.append({"phase":phase,"scope":SCOPES[phase],"n":scene.get("n"),"tau":scene.get("tau"),"true_b":scene.get("b"),
            "scenario_id":scene.get("id"),"method":method,"planned":planned,"legal_without_recorded_fallback":legal-fallback,
            "fallback":fallback,"undefined_or_illegal":planned-legal,"candidate_paused":risk.get("candidate_paused",False),
            "status_counts":risk.get("status_counts")})
    exports.csv(phase+"_pipeline_coverage_and_fallback.csv",coverage)
    if coverage:
        fig,axes=axes_grid(2,1,f"F5 Output coverage and recorded fallback — {SCOPES[phase]}",width=18,height=10)
        for ax,n in zip(axes.flat,(100,300)):
            selected=sorted([r for r in coverage if number(r.get("n"))==n],key=lambda r:(scene_key(r),METHODS.index(r["method"])))
            xs=np.arange(len(selected));bottom=np.zeros(len(selected))
            for field,color,hatch in (("legal_without_recorded_fallback","#0072B2",None),("fallback","#D95F02","//"),("undefined_or_illegal","#888888","xx")):
                values=[number(r.get(field))/number(r.get("planned")) for r in selected]
                ax.bar(xs,values,bottom=bottom,color=color,hatch=hatch,label=field.replace("_"," "));bottom+=values
            ax.set_xticks(xs,[f"{number(r.get('tau')):g}/{number(r.get('true_b')):g}\n{r['method']}{'*' if boolean(r.get('candidate_paused')) else ''}" for r in selected],rotation=65,ha="right",fontsize=7)
            ax.set_ylim(0,1.02);ax.set_title(f"n={n}; * denotes a paused geometry candidate");ax.set_ylabel("Fraction of planned graph outputs")
        legend_outside(fig,axes,3)
        exports.figure(fig,f"F5_{phase}_coverage_fallback",coverage,
            "Every method is evaluated on its own full planned set of graph units, with one row per graph/method. Methods share the same graph units and are paired, not independent replications. B3 in DEV reuses the actual N2 pilot without a new fit or new graph. "
            "Fallback is the runner's recorded transition, and legal_without_recorded_fallback is distinct from solver-quality success. All status counts and paused candidates remain in CSV.",SCOPES[phase])
    plot_saved_fit_statuses(exports,data,phase)


def plot_saved_fit_statuses(exports,data,phase):
    rows=data.get("rows") or [];status_rows=[]
    statuses=sorted({str(r.get("fit_status")) for r in rows})
    if not rows:return
    methods=[m for m in METHODS if any(r.get("method")==m for r in rows)]
    fig,axes=axes_grid(2,len(statuses),f"F5 Saved numerical fit statuses — {SCOPES[phase]}",width=max(12,5*len(statuses)),height=8)
    for i,n in enumerate((100,300)):
        scenes=sorted({scene_key(r)[1:] for r in rows if number(r.get("n"))==n})
        for j,status in enumerate(statuses):
            ax=axes[i,j];matrix=np.full((len(methods),len(scenes)),np.nan)
            for k,method in enumerate(methods):
                for x,scene in enumerate(scenes):
                    selected=[r for r in rows if number(r.get("n"))==n and scene_key(r)[1:]==scene and r.get("method")==method]
                    if not selected:continue
                    count=sum(str(r.get("fit_status"))==status for r in selected);rate=count/len(selected);matrix[k,x]=rate
                    status_rows.append({"phase":phase,"scope":SCOPES[phase],"n":n,"tau":scene[0],"true_b":scene[1],
                        "method":method,"fit_status":status,"count":count,"planned":len(selected),"fraction":rate})
                    ax.text(x,k,f"{count}/{len(selected)}",ha="center",va="center",fontsize=8,color="white" if rate<.55 else "black")
            plotted=ax.imshow(matrix,cmap="cividis",vmin=0,vmax=1,aspect="auto",interpolation="nearest")
            ax.grid(False);ax.set_xticks(range(len(scenes)),[f"{tau:g}/{b:g}" for tau,b in scenes],rotation=35)
            ax.set_yticks(range(len(methods)),[SHORT[m] for m in methods]);ax.set_title(f"n={n}; {status}");ax.set_xlabel("tau / true b")
    fig.colorbar(plotted,ax=axes.ravel().tolist(),label="Fraction of all planned graph outputs in saved status",shrink=.85)
    exports.figure(fig,f"F5_{phase}_saved_fit_statuses",status_rows,
        "Each cell reports the count and full planned denominator for exactly the saved fit_status; no status is discarded or relabelled as success. The common colour scale is a fraction from zero to one. "
        "Finite legal returns can still have kkt_not_satisfied or weakly_identified statuses, and those returns remain in the full-pipeline risks and distributions. Each method shares graph units with the other methods; these counts are not additional independent graphs.",SCOPES[phase])


def plot_oracle_mechanism(exports,data):
    rows=data.get("diagnostics") or [];exports.csv("historical_Oracle_linear_QP_nonlinear.csv",rows)
    if not any(math.isfinite(number(r.get("nonlinear_b_error"))) or math.isfinite(number(r.get("linear_b_error"))) for r in rows):
        exports.skipped.append({"figure":"F3_historical_Oracle_risk","reason":"no defined saved linear/nonlinear diagnostic"});return
    approximations=(("linear","Unconstrained linear","#666666"),("tangent_cone","Tangent-cone QP","#B79F00"),
        ("translated_box","Translated-box QP","#009E73"),("nonlinear","Nonlinear numerical fit","#0072B2"))
    for n in (100,300):
        selected=[r for r in rows if number(r.get("n"))==n]
        if not selected:continue
        fig,axes=axes_grid(2,3,f"F3 Historical Oracle mechanism — n={n}; defined-subset diagnostics",width=17,height=9)
        termfig,term_axes=axes_grid(2,3,f"F3 Exact signed b-error terms — n={n}; historical Oracle",width=17,height=9)
        for i,b in enumerate((0.,1.)):
            for j,tau in enumerate((0.,.5,1.5)):
                ax=axes[i,j];tax=term_axes[i,j];group=[r for r in selected if number(r.get("tau"))==tau and number(r.get("true_b"))==b]
                methods=[m for m in METHODS if any(r.get("method")==m for r in group)]
                matched={m:[r for r in group if r.get("method")==m and all(math.isfinite(number(r.get(field+"_b_error"))) for field,_,_ in approximations)] for m in methods}
                term_matched={m:[r for r in group if r.get("method")==m and all(math.isfinite(number(r.get(t))) for t in TERMS)] for m in methods}
                for k,(field,label,color) in enumerate(approximations):
                    for x,method in enumerate(methods):
                        values=[number(r.get(field+"_b_error")) for r in matched[method]]
                        if values:ax.bar(x+(k-1.5)*.18,float(np.mean(np.square(values))),width=.17,color=color,label=label if x==0 else None)
                for x,method in enumerate(methods):
                    common=term_matched[method]
                    for k,term in enumerate(TERMS):
                        if common:tax.bar(x+(k-2.5)*.13,float(np.mean([number(r[term]) for r in common])),width=.12,
                            color=TERM_COLORS[k],hatch="//" if "cross" in term else None,label=term.replace("_"," ") if x==0 else None)
                    if common:tax.plot(x,float(np.mean([sum(number(r[t]) for t in TERMS) for r in common])),"D",color="black",markersize=3,label="Signed six-term sum" if x==0 else None)
                for axis,counts in ((ax,matched),(tax,term_matched)):
                    axis.set_xticks(range(len(methods)),[f"{SHORT.get(m,m)}\nn={len(counts[m])}/{sum(r.get('method')==m for r in group)}" for m in methods],rotation=28,ha="right")
                    axis.set_title(f"tau={tau:g}, b={b:g}");axis.set_yscale("symlog",linthresh=1e-5)
                signed_zero(tax);ax.set_ylim(bottom=0)
                ax.set_ylabel("Mean squared b error on defined diagnostic subset");tax.set_ylabel("Signed mean algebraic b-error terms")
        legend_outside(fig,axes);legend_outside(termfig,term_axes,3)
        exports.figure(fig,f"F3_historical_Oracle_risk_n{n}",selected,
            "All twelve historical conditions are included across the two node-scale figures. Linear and QP calculations use each method's declared fixed weight at true parameters; the translated parameter box and tangent cone are distinct. "
            "Within each method, the four risk bars use the same subset where all four diagnostics are defined; labels show matched/planned n. Different methods may still have different matched subsets. CSV keeps every undefined/rank-failed record and numerical returns with KKT warnings. These are descriptive diagnostics of saved numerical returns, not certified optimal risk; whole-pipeline status counts and missing-output risk sensitivity appear in F5.",SCOPES["s2c_oracle"])
        exports.figure(termfig,f"F3_historical_Oracle_signed_terms_n{n}",selected,
            "The three squared components and all three signed cross terms use the same algebraically defined subset. Their signed sum recovers that subset's nonlinear b MSE. Negative cross terms remain below zero; this is an exact algebraic accounting, not an independent additive variance decomposition. No SEM or confidence interval is invented for these means.",SCOPES["s2c_oracle"])


def plot_distributions_and_background(exports,data,phase):
    rows=data.get("rows") or [];risks=data.get("risk") or []
    if not rows:return
    exports.csv(phase+"_all_fit_rows.csv",rows);exports.csv(phase+"_all_risk_rows.csv",risks)
    for n in sorted({int(number(r.get("n"),0)) for r in rows}):
        scenes=sorted({scene_key(r)[1:] for r in rows if number(r.get("n"))==n})
        if not scenes:continue
        cols=min(3,len(scenes));nr=math.ceil(len(scenes)/cols)
        fig,axes=axes_grid(nr,cols,f"F6 b estimate ECDF — n={n}; {SCOPES[phase]}",width=16,height=3.5*nr)
        for ax,(tau,b) in zip(axes.flat,scenes):
            group=[r for r in rows if number(r.get("n"))==n and scene_key(r)[1:]==(tau,b)]
            for method in METHODS:
                planned=[r for r in group if r.get("method")==method]
                values=sorted(number(r.get("b_hat")) for r in planned if boolean(r.get("legal_output")) and math.isfinite(number(r.get("b_hat"))))
                if values:ax.step(values,np.arange(1,len(values)+1)/len(values),where="post",color=COLORS.get(method),label=f"{SHORT.get(method,method)}")
                if planned:exports.quality.append({"phase":phase,"n":n,"tau":tau,"b":b,"method":method,"display":"ECDF",
                    "planned":len(planned),"defined":len(values),"undefined":len(planned)-len(values)})
            ax.axvline(b,color="#555555",linestyle=":");ax.set_title(f"tau={tau:g}; true b={b:g}")
            ax.set_xlabel("Estimated b; exact zeros retained");ax.set_ylabel("ECDF on defined outputs")
            ax.set_ylim(0,1.02);ax.set_xlim(left=0)
        for ax in list(axes.flat)[len(scenes):]:ax.set_visible(False)
        legend_outside(fig,axes,4)
        exports.figure(fig,f"F6_{phase}_b_ECDF_n{n}",[r for r in rows if number(r.get("n"))==n],
            "Every available condition is shown. ECDFs use only defined numerical outputs, with planned/undefined counts retained in quality CSV and full loss sensitivity retained in risk tables. "
            "Exact zeros are not replaced by numerical floors. A threshold or positive estimate is an estimation diagnostic, not a Type-I error or detection-power result. Positive-generation graphs with N3=0 remain in the original samples.",SCOPES[phase])
    distribution_rows=[]
    for risk in risks:
        scene=risk.get("scenario") or {};method=risk.get("method");planned=int(number(risk.get("planned"),0))
        selected=[r for r in rows if r.get("scenario_id")==scene.get("id") and r.get("method")==method]
        values=np.array([number(r.get("b_hat")) for r in selected if boolean(r.get("legal_output")) and math.isfinite(number(r.get("b_hat")))])
        if planned==0:continue
        missing=planned-len(values);near=int(np.sum(values<=1e-8));positive=int(np.sum(values>.1));exact=int(np.sum(values==0))
        distribution_rows.append({"phase":phase,"scope":SCOPES[phase],"n":scene.get("n"),"tau":scene.get("tau"),"true_b":scene.get("b"),
            "method":method,"planned":planned,"defined":len(values),"undefined":missing,"exact_zero_count":exact,
            "near_zero_lower":near/planned,"near_zero_upper":(near+missing)/planned,
            "P_b_gt_0_1_lower":positive/planned,"P_b_gt_0_1_upper":(positive+missing)/planned,
            "bias_on_defined_subset":float(np.mean(values-number(scene.get("b")))) if len(values) else None,
            "median_on_defined_subset":float(np.median(values)) if len(values) else None,
            "N3_zero_graphs":sum(number(r.get("N3"))==0 for r in selected),"is_detection_test":False})
    exports.csv(phase+"_null_low_b_diagnostics.csv",distribution_rows)
    if distribution_rows:
        fig,axes=axes_grid(2,3,f"F6 Zero/positive estimate rates and b bias — {SCOPES[phase]}",width=18,height=8)
        for i,n in enumerate((100,300)):
            scenes=sorted({scene_key(r)[1:] for r in distribution_rows if number(r.get("n"))==n})
            for k,method in enumerate(METHODS):
                for x,scene in enumerate(scenes):
                    row=next((r for r in distribution_rows if number(r.get("n"))==n and scene_key(r)[1:]==scene and r.get("method")==method),None)
                    if not row:continue
                    position=x+(k-3)*.07
                    for j,(low,high) in enumerate((("near_zero_lower","near_zero_upper"),("P_b_gt_0_1_lower","P_b_gt_0_1_upper"))):
                        endpoints(axes[i,j],position,row[low] if row[low]==row[high] else None,row[low],row[high],color=COLORS[method],label=SHORT[method] if x==0 else None)
                    endpoints(axes[i,2],position,row.get("bias_on_defined_subset"),color=COLORS[method],label=SHORT[method] if x==0 else None)
            for ax in axes[i]:ax.set_xticks(range(len(scenes)),[f"{tau:g}/{b:g}" for tau,b in scenes],rotation=35);ax.set_xlabel("tau / true b");ax.set_title(f"n={n}")
            axes[i,0].set_ylabel("P(b_hat ≤ 1e-8), missing-output bounds");axes[i,1].set_ylabel("P(b_hat > 0.1), missing-output bounds")
            for ax in axes[i,:2]:ax.set_ylim(0,1.02)
            signed_zero(axes[i,2]);axes[i,2].set_ylabel("b bias on defined subset")
        legend_outside(fig,axes,4)
        exports.figure(fig,f"F6_{phase}_zero_rates_bias",distribution_rows,
            "All observed conditions are retained, including null, low-positive and other planned strengths. Rate endpoints assign missing outputs to neither/all qualifying outcomes, keeping the full planned denominator. These sensitivity bounds are not confidence intervals or detection tests. "
            "Bias is explicitly a defined-output descriptive statistic. Exact zeros, near-zero counts, undefined outputs and generated N3=0 graphs remain separately recorded in CSV.",SCOPES[phase])
    metric_rows=[]
    for risk in risks:
        scene=risk.get("scenario") or {};metrics=risk.get("parameter_metrics",risk.get("metrics_on_defined_subset",{})) or {}
        for parameter,values in metrics.items():metric_rows.append({"n":scene.get("n"),"tau":scene.get("tau"),"b":scene.get("b"),"method":risk.get("method"),"parameter":parameter,**values})
    exports.csv(phase+"_background_parameter_metrics.csv",metric_rows)
    if not metric_rows:return
    fig,axes=axes_grid(2,4,f"F7 Background-parameter errors — {SCOPES[phase]}",width=19,height=9)
    for i,n in enumerate((100,300)):
        scenes=sorted({(number(r.get("tau")),number(r.get("b"))) for r in metric_rows if number(r.get("n"))==n})
        for j,parameter in enumerate(("a","c","v","tau")):
            ax=axes[i,j]
            for method in METHODS:
                for x,scene in enumerate(scenes):
                    found=next((r for r in metric_rows if number(r.get("n"))==n and r.get("parameter")==parameter and r.get("method")==method and (number(r.get("tau")),number(r.get("b")))==scene),None)
                    if found:draw_sem(ax,x+.025*(METHODS.index(method)-3),found.get("mae"),found.get("mae_mcse"),color=COLORS.get(method),marker="o",label=SHORT.get(method,method) if x==0 else None)
            ax.set_xticks(range(len(scenes)),[f"{t:g}/{b:g}" for t,b in scenes],rotation=40)
            ax.set_title(f"n={n}; {parameter}");ax.set_ylabel("MAE on defined outputs");ax.set_xlabel("tau / true b");ax.set_yscale("symlog",linthresh=1e-4)
            parameter_rows=[r for r in metric_rows if number(r.get("n"))==n and r.get("parameter")==parameter]
            extent=[]
            for r in parameter_rows:
                p,s=number(r.get("mae")),number(r.get("mae_mcse"),0)
                extent.extend((p,p-s,p+s))
            positive_axis(ax,extent,linthresh=1e-4)
    legend_outside(fig,axes)
    exports.figure(fig,f"F7_{phase}_background_errors",metric_rows,
        "All available scene/method parameter metrics are read from the saved summaries. Error extents, only where supplied, are ±1 empirical whole-graph MCSE and are not confidence intervals. "
        "Negative supplied SEM values would be retained and flagged with a red X, never converted by absolute value. Closure-unidentified parameters and failed outputs remain undefined, with their denominators in CSV.",SCOPES[phase])


def plot_residuals(exports,data,phase):
    rows=data.get("residuals") or [];exports.csv(phase+"_returned_residuals_and_hulls.csv",rows)
    if not any(array(r.get("scaled_residual")).size or (r.get("near_optimal") or {}).get("b_span") for r in rows):
        exports.skipped.append({"figure":f"F7_{phase}_residuals_sensitivity","reason":"no returned-candidate residual or evaluated b span is defined"});return
    fig,axes=axes_grid(1,2,f"F7 Saved returned-candidate residuals — {SCOPES[phase]}",width=15,height=6)
    methods=[m for m in METHODS if any(r.get("method")==m for r in rows)]
    expanded=[]
    for k,method in enumerate(methods):
        selected=[r for r in rows if r.get("method")==method]
        for r in selected:
            residual=array(r.get("scaled_residual"))
            for component,value in enumerate(residual):expanded.append({**r,"component_index":component,"scaled_residual_value":float(value)})
        finite=[(r,array(r.get("scaled_residual"))) for r in selected if array(r.get("scaled_residual")).size]
        for r,residual in finite:
            axes[0,0].plot(np.arange(len(residual))+(k-(len(methods)-1)/2)*.06,residual,"o",markersize=2,alpha=.3,color=COLORS[method],label=SHORT[method] if r is finite[0][0] else None)
        spans=[]
        for r in selected:
            span=(r.get("near_optimal") or {}).get("b_span")
            if span and len(span)==2:spans.append(number(span[1])-number(span[0]))
        if spans:endpoints(axes[0,1],k,float(np.median(spans)),min(spans),max(spans),color=COLORS[method])
    signed_zero(axes[0,0]);axes[0,0].set_yscale("symlog",linthresh=1e-4)
    axes[0,0].set_xlabel("Moment index within the method's declared set");axes[0,0].set_ylabel("Saved (observed − fitted) / public moment scale")
    axes[0,1].set_xticks(range(len(methods)),[SHORT[m] for m in methods],rotation=30,ha="right")
    axes[0,1].set_ylabel("Evaluated near-optimal b-span width; median and range")
    positive_axis(axes[0,1],[number((r.get("near_optimal") or {}).get("b_span",[0,0])[1])-number((r.get("near_optimal") or {}).get("b_span",[0,0])[0]) for r in rows if (r.get("near_optimal") or {}).get("b_span")],linthresh=1e-4)
    legend_outside(fig,axes,4)
    exports.figure(fig,f"F7_{phase}_residuals_sensitivity",rows,
        "Residuals are taken only from a saved candidate exactly matching the returned theta; no population moment or objective is re-evaluated. Each method uses its own declared moment order, which remains in the table. Objectives with different W are not compared. "
        "Near-optimal b spans cover saved evaluated candidates only. They are numerical sensitivity ranges, not confidence intervals, a continuous feasible hull or a global optimum certificate. Undefined residuals/spans and all fit statuses remain in CSV.",SCOPES[phase])
    exports.csv(phase+"_returned_residual_components.csv",expanded)


def plot_development_mechanism(exports,data):
    pilots=data.get("pilots") or [];mismatch=data.get("mismatch") or [];adaptive=data.get("adaptive") or []
    exports.csv("DEV_all_pilots.csv",pilots);exports.csv("DEV_covariance_mismatch.csv",mismatch);exports.csv("DEV_adaptive_weight_summary.csv",adaptive)
    if any(array(r.get("pilot_error")).shape==(3,) for r in pilots):
        fig,axes=axes_grid(1,3,"F4 Actual EXT5 pilot errors — DEV only",width=15,height=5)
        for j,key in enumerate(("c","v","b")):
            for n,marker in ((100,"o"),(300,"s")):
                values=[]
                for r in pilots:
                    error=array(r.get("pilot_error"))
                    if number(r.get("n"))==n and error.shape==(3,) and np.isfinite(error[j]):values.append(float(error[j]))
                if values:
                    values=sorted(values);axes[0,j].step(values,np.arange(1,len(values)+1)/len(values),where="post",linestyle="-" if n==100 else "--",label=f"n={n}; {len(values)}/{sum(number(r.get('n'))==n for r in pilots)} defined")
            axes[0,j].set_xlabel(f"Pilot {key} error");axes[0,j].set_ylabel("ECDF on defined pilots")
            axes[0,j].set_ylim(0,1.02);axes[0,j].axvline(0,color="#777777",linewidth=.65,linestyle=":")
        legend_outside(fig,axes)
        exports.figure(fig,"F4_DEV_pilot_error",pilots,
            "Pilot estimates come from actual fixed-scale EXT5 pipeline stages, rather than an Oracle pilot or a choice among best-performing methods. Undefined/failed pilots and calibration transitions remain in the table. "
            "These DEV distributions are exploratory; the shared target graph also determines the pilot and resulting weights.",SCOPES["s2d_development"])
    if any(math.isfinite(number(r.get("lower"))) for r in mismatch):
        fig,axes=axes_grid(1,2,"F4 Working-covariance mismatch relative to independent S1 CAL reference",width=13,height=5)
        for n,marker in ((100,"o"),(300,"s")):
            selected=[r for r in mismatch if number(r.get("n"))==n]
            axes[0,0].plot([number(r.get("lower")) for r in selected],[number(r.get("upper")) for r in selected],marker,linestyle="none",label=f"n={n}")
            axes[0,1].plot([number(r.get("general_bound")) for r in selected],[number(r.get("variance_ratio")) for r in selected],marker,linestyle="none",label=f"n={n}")
        positive_axis(axes[0,0],[r.get("lower") for r in mismatch],"x",.01)
        positive_axis(axes[0,0],[r.get("upper") for r in mismatch],"y",.01)
        positive_axis(axes[0,1],[r.get("general_bound") for r in mismatch],"x",.01)
        positive_axis(axes[0,1],[r.get("variance_ratio") for r in mismatch],"y",.01)
        axes[0,0].set_xlabel("Smallest generalized eigenvalue");axes[0,0].set_ylabel("Largest generalized eigenvalue")
        axes[0,1].set_xlabel("Saved upper / lower mismatch bound");axes[0,1].set_ylabel("Saved target variance / reference optimum")
        legend_outside(fig,axes)
        exports.figure(fig,"F4_DEV_covariance_mismatch",mismatch,
            "The reference is itself an estimated independent S1 R500 covariance, not known population truth. The spectral bound applies at the fixed true J in this diagnostic and does not control pilot-J or mean-anchor bias. "
            "Rank failures, epsilon>=1 and unavailable bounds are retained in CSV rather than clipped. They never select actual graph-only weights.",SCOPES["s2d_development"])
    if any(number(r.get("defined"),0)>0 for r in adaptive):
        fig,axes=axes_grid(1,2,"F4 Same-graph adaptive weight terms — DEV diagnostic subset",width=14,height=5)
        for i,row in enumerate(adaptive):
            draw_sem(axes[0,0],i-.1,row.get("mean_w_epsilon"),row.get("w_epsilon_mcse"),color="#0072B2",label="mean w·epsilon" if i==0 else None)
            draw_sem(axes[0,0],i+.1,row.get("mean_w_R"),row.get("w_R_mcse"),color="#D95F02",label="mean w·R" if i==0 else None)
            for j,key in enumerate(("mean_noise_squared","mean_curvature_squared","mean_noise_curvature_cross")):
                axes[0,1].bar(i+(j-1)*.22,number(row.get(key)),width=.2,color=TERM_COLORS[j],hatch="//" if j==2 else None,label=key if i==0 else None)
        for ax in axes.flat:ax.set_xticks(range(len(adaptive)),[str(r.get("scenario_id"))[:8] for r in adaptive],rotation=30);ax.set_yscale("symlog",linthresh=1e-5)
        for ax in axes.flat:signed_zero(ax)
        axes[0,0].set_ylabel("Signed mean ± saved empirical MCSE");axes[0,1].set_ylabel("Signed squared/cross error terms")
        legend_outside(fig,axes)
        exports.figure(fig,"F4_DEV_adaptive_weight_terms",adaptive,
            "Independent calibration simulations do not make the pilot-dependent weight independent of the target graph. Signed means, supplied MCSE and signed cross terms are retained; the proxy decomposition is not a global Taylor validity claim or a formal bias test. "
            "Only the predeclared diagnostic subset contributes; planned/defined/undefined counts remain in the table.",SCOPES["s2d_development"])
        six_rows=[{**r,**(r.get("six_b_squared_error_mean_terms") or {})} for r in adaptive]
        if any(r.get("six_b_squared_error_mean_terms") for r in adaptive):
            fig,axes=axes_grid(1,1,"F3 DEV graph-only nonlinear signed six-term accounting",width=12,height=6)
            ax=axes[0,0]
            for i,row in enumerate(six_rows):
                for j,term in enumerate(TERMS):
                    ax.bar(i+(j-2.5)*.13,number(row.get(term)),width=.12,color=TERM_COLORS[j],hatch="//" if "cross" in term else None,label=term.replace("_"," ") if i==0 else None)
                endpoints(ax,i,row.get("b_mse_on_decomposition_subset"),color="black",marker="D",label="Nonlinear MSE on same subset" if i==0 else None)
            ax.set_xticks(range(len(six_rows)),[f"{str(r.get('scenario_id'))[:8]}\nn={r.get('nonlinear_decomposition_defined',0)}/{r.get('planned')}" for r in six_rows])
            signed_zero(ax);ax.set_yscale("symlog",linthresh=1e-5);ax.set_ylabel("Signed mean algebraic b-error terms")
            legend_outside(fig,axes,3)
            exports.figure(fig,"F3_DEV_graph_only_signed_terms",six_rows,
                "These saved exact nonlinear decompositions use the actual graph-only N2 fixed final weight at the true-J diagnostic. All three squared terms and all three signed cross terms are preserved, with the same-subset nonlinear MSE as a black diamond. "
                "Defined/planned subset counts are explicit. This DEV mechanism subset is descriptive; it does not replace whole-pipeline full-denominator risk or independent EVAL2 confirmation.",SCOPES["s2d_development"])


def plot_resources(exports,stage_data,run_rows):
    resources=[];audit_rows=[];candidate_rows=[]
    for phase,data in stage_data.items():
        for row in data.get("rows") or []:
            resources.append({"phase":phase,"scope":SCOPES[phase],"method":row.get("method"),"n":row.get("n"),
                "fit_status":row.get("fit_status"),"wall_seconds":row.get("wall_seconds"),"population_calls":row.get("population_calls"),
                "legal_output":row.get("legal_output"),"graph_hash":row.get("graph_hash")})
        audit_rows.extend(data.get("audits") or []);candidate_rows.extend(data.get("candidates") or [])
    exports.csv("all_fit_resource_rows.csv",resources);exports.csv("all_saved_candidate_metadata.csv",candidate_rows)
    exports.csv("all_saved_quadrature_audits.csv",audit_rows)
    for phase in ("s2c_oracle","s2d_development"):
        scoped=[r for r in resources if r.get("phase")==phase]
        if not any(math.isfinite(number(r.get("wall_seconds"))) or math.isfinite(number(r.get("population_calls"))) for r in scoped):continue
        fig,axes=axes_grid(1,2,"F8 Recorded fit costs — methods and repeated fits are not new graphs",width=14,height=5)
        fig.suptitle(f"F8 Recorded fit costs — {SCOPES[phase]}")
        methods=[m for m in METHODS if any(r.get("method")==m for r in scoped)]
        for i,method in enumerate(methods):
            for j,field in enumerate(("wall_seconds","population_calls")):
                values=[number(r.get(field)) for r in scoped if r.get("method")==method];values=[v for v in values if math.isfinite(v)]
                if values:endpoints(axes[0,j],i,float(np.median(values)),float(np.min(values)),float(np.max(values)),color=COLORS.get(method))
        for j,field in enumerate(("wall_seconds","population_calls")):
            axes[0,j].set_xticks(range(len(methods)),[SHORT.get(m,m) for m in methods],rotation=25)
            positive_axis(axes[0,j],[r.get(field) for r in scoped],linthresh=.01)
        axes[0,0].set_ylabel("Saved per-fit wall seconds; median and full range")
        axes[0,1].set_ylabel("Saved population calls; median and full range")
        exports.figure(fig,f"F8_{phase}_fit_resources",scoped,
            "Point markers are medians and line segments are full observed ranges, not confidence intervals. All statuses and missing counters remain in CSV. "
            "Per-fit wall time excludes separately charged one-time public-grid/bank and controller costs; complete phase totals remain in run metadata. Historical Oracle and DEV have separate figures and are never interpreted as independent graph replications.",SCOPES[phase])
    for phase in ("s2c_oracle","s2d_development"):
        scoped_audits=[r for r in audit_rows if r.get("phase")==phase]
        if not scoped_audits:continue
        fig,axes=axes_grid(1,2,f"F8 Saved candidate integration audit — {SCOPES[phase]}",width=14,height=5)
        for method in sorted({str(r.get("method")) for r in scoped_audits}):
            group=[r for r in scoped_audits if r.get("method")==method]
            axes[0,0].plot([number(r.get("scaled_moment_delta_inf")) for r in group],[number(r.get("scaled_gradient_delta_inf")) for r in group],"o",markersize=3,alpha=.5,color=COLORS.get(method,"#444444"),label=SHORT.get(method,method))
            axes[0,1].plot([number(r.get("main_objective")) for r in group],[number(r.get("audit_objective")) for r in group],"o",markersize=3,alpha=.5,color=COLORS.get(method,"#444444"),label=SHORT.get(method,method))
        for ax,xfield,yfield in ((axes[0,0],"scaled_moment_delta_inf","scaled_gradient_delta_inf"),(axes[0,1],"main_objective","audit_objective")):
            positive_axis(ax,[r.get(xfield) for r in scoped_audits],"x",1e-8)
            positive_axis(ax,[r.get(yfield) for r in scoped_audits],"y",1e-8)
        axes[0,0].set_xlabel("Saved scaled moment difference");axes[0,0].set_ylabel("Saved scaled gradient difference")
        axes[0,1].set_xlabel("Main-order fixed objective");axes[0,1].set_ylabel("Audit-order same fixed objective")
        legend_outside(fig,axes)
        exports.figure(fig,f"F8_{phase}_candidate_quadrature",scoped_audits,
            "Every saved audit row is retained, including polish triggers and budget/rank warnings in its linked fit. Objective values are compared only across quadrature orders for the same candidate and fixed W, not across changing weights. "
            "The plot does not rerun optimization or certify globality.",SCOPES[phase])
    exports.csv("closed_run_resources_and_statuses.csv",run_rows)
    geometry=stage_data.get("s2b_geometry") or {};pop=geometry.get("population") or []
    geometry_resources=[{**{k:r.get(k) for k in ("point_id","n","a","tau","b","kind","status")},**(r.get("resources") or {})} for r in pop]
    exports.csv("geometry_point_resources_all_statuses.csv",geometry_resources)
    if any(math.isfinite(number(r.get("wall_seconds"))) for r in geometry_resources):
        fig,axes=axes_grid(1,2,"F8 Deterministic geometry task resources — no random graph units",width=13,height=5)
        for n,marker in ((100,"o"),(300,"s")):
            group=[r for r in geometry_resources if number(r.get("n"))==n]
            axes[0,0].plot([number(r.get("b")) for r in group],[number(r.get("wall_seconds")) for r in group],marker,linestyle="none",markersize=3,alpha=.55,label=f"n={n}")
            axes[0,1].plot([number(r.get("b")) for r in group],[number(r.get("worker_lifetime_peak_rss_bytes"))/2**20 for r in group],marker,linestyle="none",markersize=3,alpha=.55,label=f"n={n}")
        for ax in axes.flat:ax.set_xlabel("Population b")
        axes[0,0].set_ylabel("Point-task wall seconds");axes[0,1].set_ylabel("Worker-lifetime peak RSS (MiB)")
        legend_outside(fig,axes,2)
        exports.figure(fig,"F8_geometry_resources",geometry_resources,
            "Each point is a saved deterministic point task, not an independent generated graph. Peak RSS is the worker's lifetime maximum and excludes children; it is not the incremental memory of one point. Initialization/controller/near-collision processing costs are separately recorded in geometry_summary.json and closed run metadata.","deterministic geometry resources")
    development=stage_data.get("s2d_development") or {};summary=development.get("summary") or {}
    bank=development.get("bank") or summary.get("bank") or {}
    bank_rows=[{"record":"actual_bank_build","scope":SCOPES["s2d_development"],**bank}] if bank else []
    bank_rows.extend({"record":"sensitivity_execution_status","scope":SCOPES["s2d_development"],**row} for row in summary.get("planned_not_run_diagnostics",[]))
    exports.csv("DEV_bank_build_and_sensitivity_status.csv",bank_rows)
    if "s2d_development" not in stage_data:
        exports.skipped.append({"figure":"F8_bank_sample_size_and_spacing_sensitivity","reason":"DEV has no closed source in selected scope; no sensitivity result exists"})
    elif any("D7" in str(row.get("diagnostic")) and row.get("status")=="planned_not_run" for row in bank_rows):
        exports.skipped.append({"figure":"F8_bank_sample_size_and_spacing_sensitivity","reason":"Frozen runner records D7 R32/R64/R128 and bank spacing as planned_not_run; actual bank build is not a sensitivity experiment"})


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[3])
    parser.add_argument("--source-sha256");parser.add_argument("--inspect-only",action="store_true")
    parser.add_argument("--draft",action="store_true",help="Mark this hash directory as a draft preview.")
    parser.add_argument("--phases",nargs="+",choices=tuple(PHASE_LETTERS),default=list(PHASE_LETTERS),
        help="Closed stages to analyse; all closed formal A attempts are retained. No EVAL2 analysis is provided.")
    args=parser.parse_args(argv);root=args.root.resolve();evidence=Evidence(root)
    freeze_path=root/"reports/stage4/s2/source_freeze.json"
    freeze=evidence.json(freeze_path) if freeze_path.exists() else {}
    source=args.source_sha256 or freeze.get("source_sha256")
    if not source and evidence.runs:source=max(evidence.runs,key=lambda r:r["entry"].get("created_at",""))["entry"]["source_sha256"]
    chosen=evidence.select(source);allowed={PHASE_LETTERS[p] for p in args.phases}|{"s2a_validation"}
    run_rows=[{**r["entry"],"selected_for_current_source":chosen.get(r["entry"]["experiment"]) is r and r["entry"]["experiment"] in allowed,
        "scope":SCOPES.get(r["entry"]["experiment"],"unknown")} for r in evidence.runs]
    checks,validation_sections=validation_data(evidence);data={};availability=[]
    for phase in PHASES:
        run=chosen.get(phase)
        if phase=="s2e_holdout":
            availability.append({"phase":phase,"scope":SCOPES[phase],"status":"not_rendered_without_separate_EVAL2_analysis_authorization",
                "closed_run_present":run is not None,"reason":"No DEV or Oracle result is substituted for EVAL2"});continue
        if phase not in allowed:
            availability.append({"phase":phase,"scope":SCOPES[phase],"status":"excluded_by_explicit_analysis_scope","closed_run_present":run is not None});continue
        if run is None:
            availability.append({"phase":phase,"scope":SCOPES[phase],"status":"no_closed_run_for_selected_source"});continue
        availability.append({"phase":phase,"scope":SCOPES[phase],"status":run["entry"]["status"],"run_id":run["entry"]["run_id"]})
        if phase=="s2b_geometry":data[phase]=load_geometry(evidence,run)
        elif phase in ("s2c_oracle","s2d_development"):data[phase]=load_fits(evidence,run,phase)
    inspection={"selected_source_sha256":source,"selected_runs":{p:r["entry"]["run_id"] for p,r in chosen.items() if p in allowed},
        "analysis_status":"draft_preview" if args.draft else "unreviewed_analysis",
        "requested_phase_scope":sorted(allowed),
        "availability":availability,"validation_attempts":len({r["run_id"] for r in validation_sections}),
        "input_files_read":len(evidence.inputs),"new_simulation_or_fit_calls":0}
    if args.inspect_only:print(json.dumps(clean(inspection),indent=2));return inspection
    skill_hash=digest(SKILL_PATH) if SKILL_PATH.exists() else None
    visual_skill_hash=digest(VISUAL_SKILL_PATH) if VISUAL_SKILL_PATH.exists() else None
    protocol_hash=digest(PROTOCOL_PATH) if PROTOCOL_PATH.exists() else None
    key=content_hash({"script":digest(__file__),"source":source,"runs":run_rows,"scope":sorted(allowed),
        "draft":args.draft,"skills":[skill_hash,visual_skill_hash],"protocol":protocol_hash,"inputs":evidence.inputs})[:16]
    exports=Exports(root,key)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.titlesize":10,"axes.labelsize":9,
        "legend.fontsize":8,"pdf.fonttype":42,"ps.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
    with threadpool_limits(limits=1):
        exports.csv("stage_availability.csv",availability);exports.csv("formal_validation_all_checks.csv",checks)
        exports.csv("formal_validation_all_sections.csv",validation_sections);plot_validation(exports,checks,validation_sections)
        if "s2b_geometry" in data:plot_geometry(exports,data["s2b_geometry"])
        for phase in ("s2c_oracle","s2d_development"):
            if phase not in data:continue
            current=data[phase]
            exports.csv(phase+"_all_extra_method_rows.csv",current.get("extra") or [])
            exports.csv(phase+"_all_paired_risk_rows.csv",current.get("paired") or [])
            plot_main_risk(exports,current,phase);plot_paired(exports,current,phase);plot_distributions_and_background(exports,current,phase)
            plot_residuals(exports,current,phase)
            if phase=="s2c_oracle":plot_oracle_mechanism(exports,current)
            else:plot_development_mechanism(exports,current)
        plot_resources(exports,data,run_rows)
    graph_units=[]
    for phase,current in data.items():
        by_graph=defaultdict(list)
        for row in current.get("rows") or []:
            if row.get("graph_hash"):by_graph[(row.get("scenario_id"),number(row.get("replicate")))].append(row)
        for (scenario_id,replicate),rows in by_graph.items():
            hashes={r["graph_hash"] for r in rows}
            if len(hashes)!=1:raise ValueError("Methods in one planned graph draw disagree on the graph hash")
            graph_units.append({"phase":phase,"scope":SCOPES[phase],"scenario_id":scenario_id,"replicate":replicate,
                "graph_hash":next(iter(hashes)),"method_output_rows":len(rows),
                "methods":sorted({r.get("method") for r in rows}),"independent_graph_units":1,
                "reuses_historical_S1":phase=="s2c_oracle","new_DEV_unit":phase=="s2d_development"})
    exports.csv("whole_graph_unit_inventory.csv",graph_units)
    exports.csv("defined_and_undefined_display_counts.csv",exports.quality)
    warnings=[]
    for phase,current in data.items():
        for row in current.get("inversion",current.get("rows",[])) or []:
            status=row.get("status",row.get("fit_status"))
            if status not in ("ok","complete","completed"):warnings.append({"phase":phase,"scope":SCOPES[phase],**row})
    exports.csv("all_retained_warning_rows.csv",warnings)
    manifest={**inspection,"created_at_UTC":datetime.now(timezone.utc).isoformat(),"script_sha256":digest(__file__),
        "selection_rule":"latest closed run by created_at within current frozen source; all older formal A attempts retained",
        "input_sha256":evidence.inputs,"figures":exports.figures,"tables":exports.tables,"skipped_figures":exports.skipped,
        "figure_count":len(exports.figures),"new_fit_simulation_bootstrap_calls":0,
        "negative_values_and_cross_terms_clipped":False,"near_optimal_hulls_are_confidence_intervals":False,
        "unexecuted_stages_have_performance_figures":False,"EVAL2_authorized_or_run_by_this_script":False,
        "saved_resample_replay":{"new_random_draws":0,"new_refits":0,"weight_changes":0,
            "derived_metrics":"MAE/RMSE interval endpoints and paired RMSE differences deterministically transform archived runner indices; missing outputs retain lower/upper public-range squared-loss bounds"},
        "independent_unit":"one planned whole-graph draw identified by scenario_id/replicate; methods, bootstrap draws, historical prefixes and bank reuse do not add graph units",
        "destination":{"medium":"internal scientific report","journal":None,"publisher_requirements":"not specified; no journal-compliance claim"},
        "protocol_provenance":{"path":str(PROTOCOL_PATH),"sha256":protocol_hash},
        "manual_visual_review":{"status":"pending","reviewed_figures":[],"review_notes":[],
            "checks":["external legends readable and uncropped","all signed values retain extent","scope and denominators explicit","undefined states linked to CSV"]},
        "skill_provenance":{"name":"Matplotlib","path":str(SKILL_PATH),"sha256":skill_hash,
            "scientific_visualization":{"path":str(VISUAL_SKILL_PATH),"sha256":visual_skill_hash},
            "guidance":"OO figures, Agg, external legends, explicit error semantics, PNG/PDF and visual inspection",
            "reference":"https://doi.org/10.48550/arXiv.2609.00065"},
        "libraries":{"numpy":np.__version__,"matplotlib":matplotlib.__version__}}
    path=exports.directory/"analysis_manifest.json";path.write_text(json.dumps(clean(manifest),indent=2,allow_nan=False)+"\n")
    lines=["# S2 source-grounded analysis","",f"Status: {inspection['analysis_status']}.","",f"Selected frozen study source: `{source}`.","",
        "The formal failed A attempts remain in validation history. Geometry, historical Oracle reuse, DEV and unexecuted EVAL2 are distinct scopes.","",
        "No simulation, estimator fitting, weight selection or bootstrap is performed here. Sensitivity ranges are not confidence intervals.","",
        "## Actual stage availability",""]
    lines.extend(f"- {r['phase']}: {r['status']} ({r['scope']})." for r in availability)
    lines.extend(["","## Exported figures",""])
    lines.extend(f"- [{r['id']}]({r['id']}.png), [PDF]({r['id']}.pdf), [data]({r['id']}.csv), [caption]({r['id']}.caption.md)." for r in exports.figures)
    lines.extend(["","Manual visual review is pending; its explicit status is recorded in analysis_manifest.json.","",
        "Plotting guidance: the local Matplotlib skill; provenance/hash and Scientific Agent Skills DOI are recorded in the manifest."])
    (exports.directory/"README.md").write_text("\n".join(lines)+"\n")
    figure_manifest={"source_sha256":source,"script_sha256":digest(__file__),"input_sha256":evidence.inputs,
        "figures":exports.figures,"skipped_figures":exports.skipped,"manual_visual_review":manifest["manual_visual_review"]}
    (exports.directory/"figure_manifest.json").write_text(json.dumps(clean(figure_manifest),indent=2,allow_nan=False)+"\n")
    manifest["output_sha256"]={p.name:digest(p) for p in sorted(exports.directory.iterdir()) if p.is_file() and p.name!="analysis_manifest.json"}
    manifest["output_hash_excludes_self"]=True
    path.write_text(json.dumps(clean(manifest),indent=2,allow_nan=False)+"\n")
    result={"directory":str(exports.directory),"figures":len(exports.figures),"manifest_sha256":digest(path),"inspection":inspection}
    print(json.dumps(clean(result),indent=2));return result


if __name__=="__main__":main()
