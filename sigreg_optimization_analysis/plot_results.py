"""Plot aggregate training-mode results from the archived direction export."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
s=pd.read_csv(root/'results/direction/summary.csv').query("block == 0 and run_mode == 'train'").set_index('model').loc[['xlm-r','sigreg_e4','sigreg_e10']]
labels=['XLM-R','SIGReg E4','SIGReg E10']; x=np.arange(3); w=.24
fig,ax=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
for i,(column,label,color) in enumerate([('mean_unit_to_mlm','Unit, 0.1','#6b7280'),('fixed_0004_to_mlm','Rescaled, 0.0004','#138a83'),('mean_scaled_to_mlm','Rescaled, 0.1','#3267a8')]):
    ax[0].bar(x+(i-1)*w,s[column],w,label=label,color=color)
ax[0].set_yscale('log'); ax[0].axhline(1,color='black',linestyle=':',linewidth=1)
ax[0].set_ylabel('Weighted SIGReg / MLM gradient norm');ax[0].set_title('A. Gradient balance');ax[0].legend(fontsize=8,loc='upper left')
ax[1].bar(x-w/2,s.mean_cosine,w,label='Cosine',color='#3267a8');ax[1].bar(x+w/2,s.mean_direction_residual,w,label='Scalar-fit residual',color='#138a83')
ax[1].set_ylim(0,1.12);ax[1].set_ylabel('Mean batch statistic');ax[1].set_title('B. Gradient direction');ax[1].legend(fontsize=8,loc='upper right')
for a in ax:
    a.set_xticks(x,labels);a.spines[['top','right']].set_visible(False);a.grid(axis='y',alpha=.15);a.set_axisbelow(True)
fig.suptitle('All transformer blocks, dropout enabled (10 batches per model)',fontsize=11)
(root/'figures').mkdir(exist_ok=True)
fig.savefig(root/'figures/gradient_summary.png',dpi=240)
