"""Explicit S2r stage entry point; never dispatches later stages automatically."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from ihr.stage4_s2r_experiments import run_historical, run_technical

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument("--baseline-root",type=Path,required=True)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--stage",choices=["R1","R2"],default="R2")
    args=parser.parse_args()
    if args.stage=="R1":
        directory,summary=run_technical(args.root,args.baseline_root,args.config)
        print(directory,summary["primary_path"],flush=True)
    else:
        directory,gate=run_historical(args.root,args.baseline_root,args.config,stage=args.stage)
        print(directory,gate["status"],flush=True)
