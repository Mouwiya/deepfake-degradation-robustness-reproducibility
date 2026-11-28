"""Figure S6: independent H.264 CRF-32 re-encoding sensitivity analysis.

Plots original aggregate CSVs; intervals are paired video bootstrap conditional
on nine frozen checkpoints, and do not measure retraining variability.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REGIMES = ("standard", "compression_aware", "compression_resolution_aware")
LABELS = ("Standard", "Compression-aware", "Compression+resolution-aware")
COLORS = ("C0", "C1", "C2")
COMPARE = ("compression_aware minus standard", "compression_resolution_aware minus standard")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary",type=Path,default=Path("results/revision_2026/compression_analysis/regime_summary.csv"))
    p.add_argument("--bootstrap",type=Path,default=Path("results/revision_2026/compression_analysis/paired_bootstrap.csv"))
    p.add_argument("--output-dir",type=Path,default=Path("results/revision_2026/compression_analysis/figures_s6_v1"))
    a=p.parse_args()
    if a.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing directory: {a.output_dir}")
    s=pd.read_csv(a.summary)
    b=pd.read_csv(a.bootstrap)
    expected_s={"regime","n_seeds","reference_auc_mean","reference_auc_sd",
                "crf32_auc_mean","crf32_auc_sd","change_mean","change_sd"}
    expected_b={"comparison","measure","difference","ci_lower","ci_upper","bootstrap_replicates"}
    if not expected_s.issubset(s.columns) or not expected_b.issubset(b.columns):
        raise ValueError("Unexpected source CSV schema")
    if len(s)!=3 or s.regime.duplicated().any() or set(s.regime)!=set(REGIMES):
        raise ValueError("Expected precisely 3 regimes in summary")
    if len(b)!=6 or b.duplicated(["comparison","measure"]).any():
        raise ValueError("Expected precisely 6 paired bootstrap rows")
    if set(zip(b.comparison,b.measure))!={(c,m) for c in COMPARE for m in ("reference","crf32","change")}:
        raise ValueError("Paired bootstrap comparison set mismatch")
    if not (s.n_seeds==3).all() or not (b.bootstrap_replicates==2000).all():
        raise ValueError("Unexpected number of training seeds or bootstrap resamples")
    for col in ("reference_auc_mean","crf32_auc_mean"):
        if not s[col].between(0,1).all():
            raise ValueError(f"Out-of-range AUC in {col}")
    if not np.isfinite(s.select_dtypes(include="number").to_numpy()).all() or not np.isfinite(b.select_dtypes(include="number").to_numpy()).all():
        raise ValueError("Nonfinite numerical measurements")
    if not np.allclose(s.change_mean,s.crf32_auc_mean-s.reference_auc_mean,atol=1e-6):
        raise ValueError("Inconsistent within-regime CRF32 changes")
    for comparison in COMPARE:
        regime=comparison.split(" minus ")[0]
        for measure,col in (("reference","reference_auc_mean"),("crf32","crf32_auc_mean"),("change","change_mean")):
            observed=b[(b.comparison==comparison)&(b.measure==measure)].iloc[0]
            expected=float(s.set_index("regime").loc[regime,col]-s.set_index("regime").loc["standard",col])
            if not np.isclose(observed.difference,expected,atol=2e-6):
                raise ValueError(f"Mismatch in paired comparison {comparison} {measure}")
            if not (observed.ci_lower <= observed.ci_upper):
                raise ValueError("Invalid CI bounds")

    d=s.set_index("regime").loc[list(REGIMES)]
    fig,(ax1,ax2)=plt.subplots(1,2,figsize=(11,4.8))
    x=np.arange(3)
    w=.29
    ax1.bar(x-w/2,d.reference_auc_mean,width=w,color="0.65",label="Matched c23 reference")
    ax1.bar(x+w/2,d.crf32_auc_mean,width=w,color=COLORS,label=None)
    # explicitly draw individually colored CRF32 bars to match regime palette
    for bar,color in zip(ax1.patches[3:],COLORS):
        bar.set_facecolor(color)
    ax1.set_xticks(x,("Standard","Comp.-aware","Comp.+res.-aware"))
    ax1.set_ylim(.90,1.005)
    ax1.set_ylabel("Video-level ROC-AUC")
    ax1.set_title("(a) Reference versus CRF-32")
    ax1.grid(axis="y",alpha=.25)
    ax1.set_axisbelow(True)
    from matplotlib.patches import Patch
    ax1.legend(handles=[Patch(facecolor="0.65",label="c23 reference"),
                        Patch(facecolor="0.55",edgecolor="black",label="CRF-32 (regime colors)")],
               loc="lower left",fontsize=8)

    sel=b[(b.measure=="crf32")].set_index("comparison").loc[list(COMPARE)]
    offsets=np.arange(2)
    for j,comp in enumerate(COMPARE):
        row=sel.loc[comp]
        ci=np.array([[row.difference-row.ci_lower],[row.ci_upper-row.difference]],dtype=float)
        if (ci<0).any():
            raise ValueError("Point estimate outside its interval")
        ax2.errorbar(row.difference,j,xerr=ci,fmt="o",color=COLORS[j+1],
                     capsize=5,markersize=7,linewidth=1.7)
    ax2.axvline(0,color="0.4",linestyle=":",linewidth=1.5)
    ax2.set_yticks(offsets,("Comp.-aware − Standard","Comp.+res.-aware − Standard"))
    ax2.set_ylim(-.6,1.6)
    ax2.invert_yaxis()
    ax2.set_xlabel("Paired CRF-32 ROC-AUC difference")
    ax2.set_title("(b) Between-regime CRF-32 contrast")
    ax2.grid(axis="x",alpha=.25)
    ax2.set_axisbelow(True)
    fig.text(.5,.025,"95% pointwise paired-video bootstrap intervals (2,000 resamples); conditional on fixed checkpoints.",
             ha="center",fontsize=8.5)
    fig.tight_layout(rect=(0,.09,1,1))
    a.output_dir.mkdir(parents=True)
    for ext in ("png","pdf"):
        fig.savefig(a.output_dir/f"figure_S6_crf32_sensitivity.{ext}",dpi=300,bbox_inches="tight")
    plt.close(fig)
    for regime in REGIMES:
        row=d.loc[regime]
        print(f"{regime}: reference={row.reference_auc_mean:.5f}, CRF-32={row.crf32_auc_mean:.5f}, change={row.change_mean:+.5f}")
    for comp in COMPARE:
        row=sel.loc[comp]
        print(f"{comp}: CRF-32 difference={row.difference:+.5f}, 95% CI=[{row.ci_lower:+.5f}, {row.ci_upper:+.5f}]")
    print(f"Saved S6 PNG and PDF: {a.output_dir}")
    print("No source files, manuscript documents, or previously generated results were changed.")

if __name__=="__main__":
    main()
