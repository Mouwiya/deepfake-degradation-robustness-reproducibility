"""Reproducible supplementary Figure S4 from the retained manipulation results.

Uses original 72-condition CSV; no generated graphics or manually entered measurements.
Descriptive three-seed means only, no significance claims about subgroup differences.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MANIPS = ('Deepfakes', 'Face2Face', 'FaceSwap', 'NeuralTextures')
REGIMES = ('Standard', 'Compression-aware', 'Compression+resolution-aware')
COLORS = {'Standard':'C0', 'Compression-aware':'C1', 'Compression+resolution-aware':'C2'}

def read_results(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    needed = {'experiment','manipulation','compression','resolution','roc_auc'}
    if not needed.issubset(data.columns):
        raise ValueError(f'Missing columns: {sorted(needed-set(data.columns))}')
    values = data['roc_auc'].astype(str).str.split('±', n=1, expand=True)
    if values.shape[1] != 2:
        raise ValueError('Expected ROC-AUC entries of the form mean ± sample SD')
    data['mean'] = pd.to_numeric(values[0].str.strip(), errors='raise')
    data['sd'] = pd.to_numeric(values[1].str.strip(), errors='raise')
    data['resolution'] = pd.to_numeric(data['resolution'], errors='raise').astype(int)
    if len(data) != 72 or data.duplicated(['experiment','manipulation','compression','resolution']).any():
        raise ValueError('Expected exactly 72 unique condition records')
    expected = {(reg,m,c,res) for reg in REGIMES for m in MANIPS for c in ('c23','c40') for res in (112,160,224)}
    observed = set(zip(data.experiment,data.manipulation,data.compression,data.resolution))
    if observed != expected:
        raise ValueError(f'Condition grid mismatch: missing={expected-observed}, extra={observed-expected}')
    if not data['mean'].between(0,1).all() or not data['sd'].between(0,1).all():
        raise ValueError('Out-of-range mean or SD')
    return data.set_index(['experiment','manipulation','compression','resolution'])

def get(d, regime, manipulation, compression, resolution):
    return float(d.loc[(regime, manipulation, compression, resolution), 'mean'])

def plot(d, output: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.1))
    x=np.arange(len(MANIPS))
    width=0.19
    series=(('Standard','c23',224,'Standard c23@224','C0'),
            ('Standard','c40',112,'Standard c40@112','C0'),
            ('Compression-aware','c40',112,'Compression-aware c40@112','C1'),
            ('Compression+resolution-aware','c40',112,'Comp.+res.-aware c40@112','C2'))
    for i, (reg,comp,res,label,color) in enumerate(series):
        val=[get(d,reg,m,comp,res) for m in MANIPS]
        ax1.bar(x+(i-1.5)*width,val,width,label=label,color=color,
                alpha=(0.43 if i==1 else 1.0))
    ax1.set_title('(a) Manipulation-specific ROC-AUC')
    ax1.set_ylabel('Video-level ROC-AUC')
    ax1.set_ylim(.5, 1.02)
    ax1.set_xticks(x,MANIPS,rotation=12)
    ax1.grid(axis='y',alpha=.25)
    ax1.set_axisbelow(True)
    for i,reg in enumerate(REGIMES[1:]):
        val=[get(d,reg,m,'c40',112)-get(d,'Standard',m,'c40',112) for m in MANIPS]
        ax2.bar(x+(i-.5)*.29,val,.29,color=COLORS[reg],label=reg+' − Standard')
    ax2.axhline(0,color='0.3',linewidth=1)
    ax2.set_title('(b) Gain over Standard at c40@112')
    ax2.set_ylabel('ROC-AUC difference')
    ax2.set_xticks(x,MANIPS,rotation=12)
    ax2.grid(axis='y',alpha=.25)
    ax2.set_axisbelow(True)
    ax2.legend(loc='upper left',fontsize=8)
    ax1.legend(loc='lower left',fontsize=7.5)
    fig.text(.5,.02,'Source: 72-condition manipulation grid; bars use three-seed mean ROC-AUC (no inferential subgroup claims).',
             ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.075,1,1))
    for ext in ('png','pdf'):
        fig.savefig(output/f'figure_S4_manipulation_robustness.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=Path('results/tables/table4_manipulation_results.csv'))
    parser.add_argument('--output-dir',type=Path,default=Path('results/revision_2026/manipulation_figures_v1'))
    args=parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f'Refusing to overwrite {args.output_dir}')
    data=read_results(args.source)
    args.output_dir.mkdir(parents=True)
    plot(data,args.output_dir)
    for m in MANIPS:
        s=get(data,'Standard',m,'c40',112)
        c=get(data,'Compression-aware',m,'c40',112)
        r=get(data,'Compression+resolution-aware',m,'c40',112)
        print(f'{m}: Standard={s:.4f}, Compression-aware={c:.4f}, Combined={r:.4f}; gains={c-s:+.4f}, {r-s:+.4f}')
    print(f'Generated S4 as PNG and PDF from {args.source}; outputs in {args.output_dir}')

if __name__=='__main__':
    main()
