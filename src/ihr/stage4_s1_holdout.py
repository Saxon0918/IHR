"""Independent evaluation after calibration weight hashes are closed."""
import csv
import json
from pathlib import Path
import numpy as np

from .io import content_hash,sha256_file,write_json,jsonable
from .stage4_s1_experiments import find_run,load_series,read_gzip,save_gzip,seed_for


def csv_rows(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fields=sorted({k for row in rows for k,v in row.items() if not isinstance(v,(dict,list,tuple,np.ndarray))})
    with path.open("w",newline="") as stream:
        w=csv.DictWriter(stream,fields,extrasaction="ignore",lineterminator="\n");w.writeheader();w.writerows(jsonable(rows))


def run_holdout(root,directory,config,version):
    from .stage4_s1_contrasts import evaluate_frozen_contrasts
    B=find_run(root,"s1b_covariance",version["source_sha256"]);directory=Path(directory)
    plan=json.loads((B/"core_plan.json").read_text());refs=json.loads((B/"population_references.json").read_text())
    rows=[];comparisons=[];primary=[];severe=[];unique_eval=0;complete=True
    for sid,p in plan.items():
        s=p["scenario"];ev=load_series(B/p["evaluation"]["directory"]);frozen={};calmeta={}
        unique_eval+=len(ev["X"]);complete=complete and len(ev["X"])>=200
        for c in p["calibration"]:
            if sha256_file(B/c["weights"])!=c["weights_sha256"]:raise ValueError("Frozen calibration weight file changed")
            result=read_gzip(B/c["weights"])
            for label,fit in result["fits"].items():
                if fit.get("calibration_only_sensitivity",False):continue
                frozen[label]=fit;calmeta[label]=fit
        labels=list(frozen);pairs=[]
        for label,f in frozen.items():
            name=f.get("moment_set");R=f.get("calibration_R");cov=f.get("covariance_method");batch=f.get("batch",0)
            baseline=next((k for k,z in frozen.items() if z.get("moment_set")=="RE3" and z.get("calibration_R")==R and z.get("covariance_method")==cov and z.get("batch",0)==batch),None)
            if baseline and label!=baseline:pairs.append((label,baseline))
            if name=="NEST-AC":
                base=next((k for k,z in frozen.items() if z.get("moment_set")=="NEST-A" and z.get("calibration_R")==R and z.get("covariance_method")==cov and z.get("batch",0)==batch),None)
                if base:pairs.append((label,base))
            if cov=="CF-COV":
                raw=next((k for k,z in frozen.items() if z.get("moment_set")==name and z.get("calibration_R")==R and z.get("covariance_method")=="RAW" and z.get("batch",0)==batch),None)
                if raw:pairs.append((label,raw))
        result=evaluate_frozen_contrasts(frozen,ev["X"],np.array(refs[sid]["values"]),s["b"],n=s["n"],N3=ev["N3"],
            comparisons=[{"left":a,"right":b,"confidence":config["descriptive_confidence"]} for a,b in pairs],
            bootstrap_draws=config["bootstrap_draws"],rng=np.random.default_rng(seed_for(config["seed"],s,"BOOT",0)),
            confidence=.975,evaluation_hash=ev["evaluation_hash"],return_bootstrap_indices=True)
        save_gzip(directory/"holdout"/f"{sid}.json.gz",result)
        for label,r in result["methods"].items():
            fit=frozen[label];rows.append({**s,**{k:v for k,v in r.items() if not isinstance(v,(dict,list,tuple,np.ndarray))},"label":label,"moment_set":fit.get("moment_set"),"covariance_method":fit.get("covariance_method"),
                "calibration_R":fit.get("calibration_R"),"batch":fit.get("batch",0),"evaluation_R":len(ev["X"]),"evaluation_hash":ev["evaluation_hash"]})
        for r in result["comparisons"]:comparisons.append({**s,**r})
        if s["tau"]==1.5 and s["b"]==1:
            chosen={label:fit for label,fit in frozen.items() if fit.get("covariance_method")=="RAW" and fit.get("calibration_R")==500 and fit.get("batch",0)==0 and fit.get("moment_set") in ("RE3","EXT5-C10")}
            left=next(k for k,f in chosen.items() if f["moment_set"]=="EXT5-C10");right=next(k for k,f in chosen.items() if f["moment_set"]=="RE3")
            main=evaluate_frozen_contrasts(chosen,ev["X"],np.array(refs[sid]["values"]),1.,n=s["n"],N3=ev["N3"],comparisons=[{"left":left,"right":right,"primary":True}],
                bootstrap_draws=config["bootstrap_draws"],rng=np.random.default_rng(seed_for(config["seed"],s,"BOOT",0)),confidence=config["primary_confidence"],evaluation_hash=ev["evaluation_hash"])
            save_gzip(directory/"primary"/f"{sid}.json.gz",main)
            primary.extend([{**s,**r} for r in main["comparisons"]])
    csv_rows(directory/"holdout_summary.csv",rows);csv_rows(directory/"paired_variance_comparisons.csv",comparisons);csv_rows(directory/"primary_comparisons.csv",primary)
    # Operational interpretation is stored in a report, never changes weights.
    from .stage4_s1_scores import complete_b_variance
    for sid,p in plan.items():
        s=p["scenario"]
        if not 0<s["b"]<((s["n"]-1)*(s["n"]-2)//2):continue
        selected=[r for r in rows if r["id"]==sid and r["batch"]==0 and r["calibration_R"]>=100]
        for cov,name in sorted(set((r["covariance_method"],r["moment_set"]) for r in selected)):
            z=[r for r in selected if r["covariance_method"]==cov and r["moment_set"]==name]
            if len(z)==3 and all(r.get("variance_ci_high") is not None and r["variance_ci_high"]<.8*complete_b_variance(s["n"],s["b"]) for r in z):
                severe.append({"scenario":s,"covariance_method":cov,"moment_set":name,"reason":"all_R_ge_100_eval_upper_below_0.8_complete_variance"})
    insertion=json.loads((B/"insertion_audit.json").read_text())
    derivative_flags=[]
    for component in (7,8):
        for b in (0.,1.):
            zz=[v for v in insertion.values() if v["scenario"]["tau"]==1.5 and v["scenario"]["b"]==b]
            if len(zz)==2 and all(v["z"][component] is not None and abs(v["z"][component])>6 and
                abs(v["mean"][component]-v["analytic"][component])>.5*abs(v["analytic"][component]) for v in zz):
                derivative_flags.append({"component":component,"b":b,"reason":"both_n_forced_insertion_relative_gt_half_and_gt_6_MCSE"})
    supported=[r for r in primary if r.get("variance_ratio") is not None and r["variance_ratio"]<=config["primary_ratio_max"] and
        r.get("ratio_ci_high") is not None and r["ratio_ci_high"]<1]
    summary={"status":"completed","scenarios":len(plan),"unique_evaluation_graphs":unique_eval,"calibration_weights_retrained_on_evaluation":False,
        "bootstrap_draws":config["bootstrap_draws"],"primary_confidence":config["primary_confidence"],"methods_evaluated":len(rows),"paired_comparisons":len(comparisons),
        "primary_comparisons":primary,"operational_severe_variance_flags":severe,"operational_derivative_flags":derivative_flags,
        "gate_B_eligible_for_S1e":not severe and not derivative_flags and len(plan)==12 and complete,
        "gate_C_primary_support_scenes":[r["id"] for r in supported],"gate_C_requires_further_repeat_and_alarm_review":True,
        "S2_automatically_authorized":False}
    write_json(directory/"holdout_decision_inputs.json",summary)
    return summary
