"""Supplementary Figure S5: held-out effective-resolution ROC-AUC.

Directly reads the original local heldout_auc_summary.csv and paired bootstrap
CSV; never hardcodes measurements or recomputes uncertainty.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REGIMES = {
    "standard": ("Standard", "C0"),
    "compression_aware": ("Compression-aware", "C1"),
    "compression_resolution_aware": ("Compression+resolution-aware", "C2"),
}
CONDITIONS = {("c23", 192): (0.97244,0.96449,0.98324),
              ("c23", 136): (0.90989,0.91490,0.98085),
              ("c40", 192): (0.83768,0.93924,0.94593),
              ("c40", 136): (0.79910,0.92709,0.94389)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary", type=Path, default=Path("results/revision_2026/heldout_resolution/analysis/heldout_auc_summary.csv"))
    p.add_argument("--bootstrap", type=Path, default=Path("results/revision_2026/heldout_resolution/analysis/heldout_auc_paired_bootstrap.csv"))
    p.add_argument("--output-dir", type=Path, default=Path("results/revision_2026/heldout_resolution/figures_s5_v1"))
    args=p.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    d=pd.read_csv(args.summary)
    b=pd.read_csv(args.bootstrap)
    required={"compression","resolution","regime","videos","auc_mean","auc_sd","seed_42","seed_123","seed_2026"}
    needed={"compression","resolution","comparison","delta_auc","ci_95_low","ci_95_high","resamples","bootstrap_seed","uncertainty"}
    if not required.issubset(d.columns) or not needed.issubset(b.columns):
        raise ValueError("Input CSV columns do not match expected schemas")
    d["resolution"]=pd.to_numeric(d["resolution"]).astype(int)
    b["resolution"]=pd.to_numeric(b["resolution"]).astype(int)
    keys=set(zip(d.compression,d.resolution,d.regime))
    expected={(comp,res,reg) for comp,res in CONDITIONS for reg in REGIMES}
    if len(d)!=12 or len(keys)!=12 or keys!=expected:
        raise ValueError("Expected exactly 12 distinct held-out AUC condition rows")
    if len(b)!=8 or b.duplicated(["compression","resolution","comparison"]).any():
        raise ValueError("Expected exactly eight distinct paired-bootstrap contrasts")
    d=d.set_index(["compression","resolution","regime"])
    for (comp,res), values in CONDITIONS.items():
        for (reg,_), expected_value in zip(REGIMES.items(),values):
            row=d.loc[(comp,res,reg)]
            if abs(float(row.auc_mean)-expected_value)>0.000011:
                raise ValueError(f"Result mismatch vs Table S4: {comp}@{res} {reg}")
            if int(row.videos)!=700:
                raise ValueError("Expected 700 test videos per condition")
            seeds=np.array([row.seed_42,row.seed_123,row.seed_2026],float)
            if not np.isclose(seeds.mean(),row.auc_mean,atol=1e-6):
                raise ValueError("Three-seed average inconsistent with auc_mean")
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.5),sharex=True,sharey=True)
    for ax,comp,title in zip(axes,("c23","c40"),("(a) c23","(b) c40")):
        for regime,(label,color) in REGIMES.items():
            y=[float(d.loc[(comp,res,regime),"auc_mean"]) for res in (192,136)]
            ax.plot([192,136],y,marker="o",linewidth=1.8,markersize=5,color=color,label=label)
        ax.set_xticks([192,136])
        ax.set_xlim(205,123)
        ax.set_ylim(.75,1.005)
        ax.set_xlabel("Held-out effective face resolution (pixels)")
        ax.set_title(title)
        ax.grid(True,alpha=.25)
    axes[0].set_ylabel("Video-level ROC-AUC")
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,-.005),ncol=3,frameon=True,fontsize=9)
    fig.text(.5,.095,"Previously unseen simulated resolutions; three-seed means, not native low-resolution recordings.",
             ha="center",fontsize=8.5)
    fig.tight_layout(rect=(0,.17,1,1))
    args.output_dir.mkdir(parents=True)
    for ext in ("png","pdf"):
        fig.savefig(args.output_dir/f"figure_S5_heldout_resolution.{ext}",dpi=300,bbox_inches="tight")
    plt.close(fig)
    print("Validated 12 AUC rows against Table S4 and eight paired-bootstrap contrasts.")
    for (comp,res), vals in CONDITIONS.items():
        match=b[(b.compression==comp)&(b.resolution==res)&(b.comparison=="compression_resolution_aware_vs_standard")]
        if len(match)!=1:
            raise ValueError(f"Missing paired contrast for {comp}@{res}")
        row=match.iloc[0]
        expected_delta=vals[2]-vals[0]
        if not np.isclose(row.delta_auc,expected_delta,atol=2e-5):
            raise ValueError(f"Paired-contrast mean mismatch for {comp}@{res}")
        print(f"{comp}@{res}: combined−standard {row.delta_auc:+.5f}, 95% pointwise CI [{row.ci_95_low:.5f}, {row.ci_95_high:.5f}]")
    print(f"Generated PNG + PDF in {args.output_dir}; no original result modified.")

if __name__=="__main__":
    main()
