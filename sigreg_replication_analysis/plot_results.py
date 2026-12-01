"""Regenerate seed-level comparisons and figures from the archived results."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from verify_results import ROOT, SEEDS, CONDITIONS, verify, compare_reference

LABELS = ['MLM only', 'Unit 0.1', 'Scaled 0.0004', 'Scaled 0.1']
COLORS = ['#777777', '#4477AA', '#CC6677', '#228833']


def main():
    geo, mlm, lang = verify()
    d = ROOT/'derived'; d.mkdir(exist_ok=True)
    f = ROOT/'figures'; f.mkdir(exist_ok=True)
    merged = geo.merge(mlm, on=['seed','condition','step'], validate='many_to_one')
    merged.to_csv(d/'validation_by_seed.csv',index=False)
    lang.to_csv(d/'validation_by_language.csv',index=False)
    metrics = ['bidirectional_r1','bidirectional_r5','erank_en','erank_other','paired_cosine','validation_mlm_loss']
    agg = merged.groupby(['condition','step','layer'])[metrics].agg(['mean','std'])
    agg.columns = ['_'.join(c) for c in agg.columns]
    agg.reset_index().to_csv(d/'validation_across_seeds.csv',index=False)
    end = merged.query('step == 100 and layer == 12')
    pivot = end.pivot(index='seed', columns='condition',values='bidirectional_r1')
    paired = (pivot.scaled_same_l12-pivot.unit_l12)*100
    paired.rename('r1_difference_pp').to_csv(d/'paired_retrieval_difference.csv')
    compare_reference().to_csv(d/'same_seed_trace_comparison.csv',index=False)
    print(f'Paired R@1 difference: {paired.mean():.4f} +/- {paired.std(ddof=1):.4f} percentage points (mean +/- sample SD).')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'medium'})
    fig, axes = plt.subplots(2,2,figsize=(10.5,7.6),layout='constrained')
    for ax, metric, title, factor in zip(axes.flat, ['bidirectional_r1','erank_en','validation_mlm_loss','erank_en'], ['(a) L12 retrieval R@1 (%)','(b) L12 English effective rank','(c) Validation MLM loss','(d) L9 English effective rank'], [100,1,1,1]):
        layer = 9 if title.startswith('(d)') else 12
        src = merged[merged.layer == layer]
        for condition,label,color in zip(CONDITIONS,LABELS,COLORS):
            g=src[src.condition==condition].pivot(index='step',columns='seed',values=metric)*factor
            for seed in SEEDS:
                ax.plot(g.index,g[seed],color=color,alpha=.24,lw=1)
            ax.plot(g.index,g.mean(axis=1),label=label,color=color,lw=2,marker='o',ms=4)
        ax.set_title(title,loc='left');ax.set_xlabel('Successful optimizer updates');ax.set_xticks([0,25,50,100]);ax.grid(axis='y',alpha=.18)
    axes[0,0].legend(frameon=False,fontsize=9,ncol=2,loc='best')
    fig.suptitle('SIGReg continued-training replication\nThree seeds; bold lines show means, faint lines show individual runs',fontsize=14)
    fig.savefig(f/'validation_trajectories.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.8,4.6),layout='constrained')
    for i,(cond,label,color) in enumerate(zip(CONDITIONS,LABELS,COLORS)):
        vals=pivot[cond].reindex(SEEDS)*100
        ax.scatter(np.full(3,i)+np.array([-.08,0,.08]),vals,c=color,s=50,zorder=3)
        ax.errorbar(i,vals.mean(),yerr=vals.std(ddof=1),fmt='_',markersize=18,color='black',capsize=5,lw=1.5,zorder=4)
    for j,seed in enumerate(SEEDS):
        ax.plot(np.arange(4)+[-.08,0,.08][j],pivot.loc[seed,list(CONDITIONS)]*100,color='#AAAAAA',lw=.8,zorder=1)
    baseline=merged.query('step==0 and layer==12').bidirectional_r1.mean()*100
    ax.axhline(baseline,ls='--',lw=1,color='#666666',label='Starting checkpoint')
    ax.set_xticks(range(4),LABELS);ax.set_ylabel('Bidirectional R@1 (%)');ax.set_title('L12 retrieval after 100 updates\nIndividual seeds and mean ± sample SD',loc='left');ax.grid(axis='y',alpha=.18);ax.legend(frameon=False)
    fig.savefig(f/'retrieval_by_seed.png',dpi=180);plt.close(fig)


if __name__=='__main__':
    main()
