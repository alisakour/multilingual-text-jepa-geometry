"""Render grouped layer profiles and paired contrasts from verified CSVs."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'figures'; OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','Times New Roman','DejaVu Serif'],'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':0.65,'xtick.major.width':0.65,'ytick.major.width':0.65,'xtick.major.size':3,'ytick.major.size':3,'svg.fonttype':'path','axes.labelsize':9,'legend.fontsize':8,'figure.dpi':150})
GROUPS=[('Primary checkpoints',[('l12_mlm_only','MLM only'),('l12_mlm_mse_sigreg','L12 MLM + MSE + SIGReg'),('l9_mlm_mse_sigreg','L9 MLM + MSE + SIGReg')]),('Complementary checkpoints',[('l12_mlm_mse','L12 MLM + MSE'),('l12_mlm_sigreg','L12 MLM + SIGReg'),('l12_mlm_infonce','L12 MLM + InfoNCE'),('l9_mlm_mse','L9 MLM + MSE'),('l12_mse_sigreg_nomlm','L12 MSE + SIGReg (no MLM)')]),('Public baselines',[('xlmr_base','XLM-R base'),('me5_base','mE5 base'),('labse','LaBSE'),('infonce_01_e4','InfoNCE'),('sigreg_01_e4','SIGReg')])]
COLORS=['#252525','#315B83','#A04B35','#39776B','#80648C']
STYLES=['-','--','-.',':',(0,(5,2,1,2))]
MARKERS=['o','s','^','D','v']
d=pd.read_csv(ROOT/'all_layers.csv')
def save(fig,name):
 for ext in ['svg','png']:
  fig.savefig(OUT/f'{name}.{ext}',dpi=600,facecolor='white')
 plt.close(fig)
def profiles(metric,ylabel,name,protocol,pooling):
 s=d[(d.protocol==protocol)&(d.pooling==pooling)]
 fig,axs=plt.subplots(1,3,figsize=(7.2,3.25),sharey=True)
 for i,(ax,(title,items)) in enumerate(zip(axs,GROUPS)):
  for j,(key,label) in enumerate(items):
   g=s[s.checkpoint==key].sort_values('layer')
   assert len(g)==12, (key,len(g))
   ax.plot(g.layer,g[metric],label=label,color=COLORS[j],ls=STYLES[j],marker=MARKERS[j],ms=2.6,lw=1.05,markeredgewidth=.55,markerfacecolor='white')
  ax.set_title(f'({chr(97+i)}) '+['Primary','Complementary','Public baselines'][i],loc='left',fontsize=10,pad=8)
  ax.set_xticks([1,3,6,9,12]);ax.set_xlim(.7,12.3);ax.set_xlabel('Encoder layer',labelpad=4)
  ax.grid(axis='y',color='#e5e5e5',linewidth=.45);ax.set_axisbelow(True)
  ax.legend(loc='upper left',bbox_to_anchor=(-.015,-.27),frameon=False,handlelength=2.4,handletextpad=.55,borderaxespad=0,labelspacing=.36)
 axs[0].set_ylabel(ylabel,labelpad=5)
 fig.subplots_adjust(left=.105,right=.985,bottom=.37,top=.91,wspace=.18)
 save(fig,name)
for protocol in ['raw','centered']:
 for pooling in ['cls','mean']:profiles('zero_shot_macro_f1','Zero-shot macro-F1 (%)',f'{protocol}_{pooling}',protocol,pooling)
profiles('centroid_offset_l2','Centroid offset (L2)', 'centered_mean_centroid_offset','centered','mean')
c=pd.read_csv(ROOT/'paired_contrasts.csv'); names={k:v for _,items in GROUPS for k,v in items}; labels=[]
for t in c.contrast:
 for k,v in sorted(names.items(),key=lambda x:-len(x[0])):t=t.replace(k,v)
 labels.append(t.replace('L12 minus L10','L12 vs. L10').replace('vs MLM','vs. MLM only').replace('vs InfoNCE','vs. InfoNCE'))
fig,ax=plt.subplots(figsize=(7.2,4.0)); y=np.arange(len(c));ax.axvline(0,color='#777777',lw=.7,ls='--');ax.errorbar(c.delta_pp,y,xerr=[c.delta_pp-c.ci_low,c.ci_high-c.delta_pp],fmt='o',color='#315B83',capsize=2,ms=3,lw=.9);ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlabel('Macro-F1 difference (percentage points)');ax.grid(axis='x',color='#e5e5e5',linewidth=.45);ax.set_axisbelow(True);ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0,pad=5);fig.subplots_adjust(left=.48,right=.98,top=.97,bottom=.17);fig.text(.98,.025,'95% paired bootstrap intervals (unadjusted)',ha='right',fontsize=8);save(fig,'paired_contrasts')
