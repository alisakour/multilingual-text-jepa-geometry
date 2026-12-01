"""Regenerate the comparison tables and figure from the archived validation rows."""
from verify_results import ROOT, csv, verify
import pandas as pd
import matplotlib.pyplot as plt

ORDER=['mlm_only','unit_l12','scaled_match_l12','scaled_same_l12_recovery']
LABELS=['MLM only','Unit, 0.1','Rescaled, 0.0004','Rescaled, 0.1 (retry)']

def main():
    verify()
    v=pd.concat([csv('pilot','validation').query('condition != "scaled_same_l12"'),csv('recovery','validation')],ignore_index=True)
    v['bidirectional_r1']=(v.r1_en_other+v.r1_other_en)/2
    v['bidirectional_r5']=(v.r5_en_other+v.r5_other_en)/2
    metrics=['bidirectional_r1','bidirectional_r5','erank_en','erank_other','paired_cosine']
    g=v.groupby(['condition','step','layer'])[metrics].mean().reset_index()
    m=v.query('layer==12').groupby(['condition','step'])[['mlm_nll','masked_tokens']].sum().reset_index()
    m['validation_mlm_loss']=m.mlm_nll/m.masked_tokens
    g=g.merge(m[['condition','step','validation_mlm_loss']],on=['condition','step'])
    (ROOT/'derived').mkdir(exist_ok=True);(ROOT/'figures').mkdir(exist_ok=True)
    g.to_csv(ROOT/'derived'/'validation_comparison.csv',index=False)
    v.query('step==100 and layer==12')[['condition','pair']+metrics].to_csv(ROOT/'derived'/'language_comparison.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(12,3.7),layout='constrained')
    for c,label in zip(ORDER,LABELS):
        x=g[(g.condition==c)&(g.layer==12)].sort_values('step')
        for ax,col,title in zip(axes,['bidirectional_r1','erank_en','validation_mlm_loss'],['Bidirectional R@1 (%)','English effective rank','Validation MLM loss']):
            y=x[col]*100 if col=='bidirectional_r1' else x[col]
            ax.plot(x.step,y,marker='o',label=label);ax.set_title(title);ax.set_xlabel('Successful updates');ax.set_xticks([0,25,50,100]);ax.grid(alpha=.2)
    axes[0].legend(fontsize=7,loc='best');fig.suptitle('L12 continued-training pilot (one seed)')
    fig.savefig(ROOT/'figures'/'training_comparison.png',dpi=180);plt.close(fig)
    print(g.query('step==100 and layer==12').set_index('condition').loc[ORDER].round(6).to_string())

if __name__=='__main__':main()
