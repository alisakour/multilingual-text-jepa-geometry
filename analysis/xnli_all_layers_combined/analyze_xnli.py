import pandas as pd, numpy as np, zipfile, json, hashlib, sys
from pathlib import Path
import matplotlib.pyplot as plt
out=Path(__file__).parent
paths=list(map(Path,sys.argv[1:])); assert len(paths)==3
frames=[]; ref=None; labels=None; arrays={}; audit=[]
keys=['checkpoint','protocol','pooling','layer']
for p in paths:
 with zipfile.ZipFile(p) as z:
  assert z.testzip() is None
  m=json.load(z.open('metadata.json'))['feature_identity']; identity={k:m[k] for k in ['dataset_hashes','mnli_revision','xnli_revision']}; assert ref is None or ref==identity; ref=identity
  d=pd.read_csv(z.open('layer_summary.csv')); d['role']=m['role']; frames.append(d)
  pred=pd.read_csv(z.open('predictions.csv'),dtype={'checkpoint':'category','protocol':'category','pooling':'category','layer':'int8','language':'category','id':'category','label':'int8','prediction':'int8'})
  for k,g in pred.groupby(keys,observed=True,sort=False):
   assert k not in arrays
   g=g.sort_values(['id','language']); assert len(g)==20040
   ids=g.id.to_numpy().reshape(-1,4); assert (ids==ids[:,0,None]).all() and len(np.unique(ids[:,0]))==5010
   langs=g.language.cat.codes.to_numpy().reshape(-1,4); assert list(g.language.cat.categories)==['ar','en','fr','zh'] and (langs==np.arange(4)).all()
   y=pd.DataFrame(g.label.to_numpy().reshape(-1,4),index=ids[:,0],columns=['ar','en','fr','zh']); assert (y.to_numpy()==y.to_numpy()[:,0,None]).all()
   if labels is None: labels=y
   else: assert labels.equals(y)
   arrays[k]=g.prediction.to_numpy().reshape(-1,4)
  audit.append(dict(role=m['role'],file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),predictions=len(pred),configurations=len(d)))
d=pd.concat(frames,ignore_index=True); assert len(d)==len(arrays)==626 and not d.duplicated(keys).any()
y=labels.to_numpy(); target=[i for i,l in enumerate(labels.columns) if l!='en']; en=list(labels.columns).index('en')
def f1(c):
 diag=np.diagonal(c,axis1=-2,axis2=-1); den=c.sum(-1)+c.sum(-2); return np.divide(2*diag,den,out=np.zeros_like(diag,dtype=float),where=den!=0).mean(-1)*100
def conf(a): return np.stack([np.bincount(y[:,i]*3+a[:,i],minlength=9).reshape(3,3) for i in range(4)])
for r in d.itertuples():
 a=arrays[(r.checkpoint,r.protocol,r.pooling,r.layer)]; f=f1(conf(a)); assert abs(f[target].mean()-r.zero_shot_macro_f1)<1e-8 and abs(f[en]-r.english_macro_f1)<1e-8; assert abs((a[:,target]==y[:,target]).mean()*100-r.zero_shot_accuracy)<1e-8
print('verified',len(d),sum(x['predictions'] for x in audit))
d.to_csv(out/'all_layers.csv',index=False)
peak=d.loc[d.groupby(['checkpoint','protocol','pooling']).zero_shot_macro_f1.idxmax()].copy(); peak.to_csv(out/'observed_peaks.csv',index=False)
s=d.query("protocol=='centered' and pooling=='mean'"); tab=s.pivot(index='checkpoint',columns='layer',values='zero_shot_macro_f1'); table=tab[[7,9,10,12]].copy(); table['peak_layer']=tab.idxmax(axis=1); table['peak_f1']=tab.max(axis=1); table['L10_to_L12']=tab[12]-tab[10]; table.to_csv(out/'centered_mean_table.csv'); print(table.round(2).to_string())
# shared bootstrap counts for aligned IDs, same across all contrasts
rng=np.random.default_rng(42); n=len(y); weights=np.stack([np.bincount(rng.integers(n,size=n),minlength=n) for _ in range(1000)]).astype(np.float32)
cache={}
def boot(k):
 if k not in cache:
  a=arrays[k]; codes=np.concatenate([np.eye(9,dtype=np.float32)[y[:,i]*3+a[:,i]] for i in target],axis=1); c=(weights@codes).reshape(-1,3,3,3); cache[k]=f1(c).mean(axis=1)
 return cache[k]
contr=[]
def contrast(name,terms):
 b=sum(w*boot(k) for w,k in terms); obs=sum(w*f1(conf(arrays[k]))[target].mean() for w,k in terms); lo,hi=np.percentile(b,[2.5,97.5]); contr.append(dict(contrast=name,delta_pp=obs,ci_low=lo,ci_high=hi))
def k(c,l,p='mean'):return (c,'centered',p,l)
for c in ['l12_mlm_mse_sigreg','l9_mlm_mse_sigreg']:
 for l in [7,12]:contrast(f'{c} vs MLM L{l}',[(1,k(c,l)),(-1,k('l12_mlm_only',l))])
for l in [9,12]:contrast(f'SIGReg vs InfoNCE L{l}',[(1,k('sigreg_01_e4',l)),(-1,k('infonce_01_e4',l))])
for c in ['infonce_01_e4','sigreg_01_e4','labse','l12_mlm_mse','l12_mlm_infonce','l9_mlm_mse','l12_mse_sigreg_nomlm']:
 contrast(f'{c} L12 minus L10',[(1,k(c,12)),(-1,k(c,10))])
contrast('L9 MSE vs L12 MSE at L12',[(1,k('l9_mlm_mse',12)),(-1,k('l12_mlm_mse',12))]); pd.DataFrame(contr).to_csv(out/'paired_contrasts.csv',index=False);print(pd.DataFrame(contr).round(2).to_string(index=False))
for (protocol,pooling),g in d.groupby(['protocol','pooling']):
 fig,ax=plt.subplots(figsize=(10,6));
 for c,h in g.groupby('checkpoint'):ax.plot(h.layer,h.zero_shot_macro_f1,marker='.',label=c)
 ax.set(xlabel='Encoder layer',ylabel='Zero-shot macro-F1 (%)',xticks=range(1,13));ax.legend(fontsize=7,bbox_to_anchor=(1.02,1),loc='upper left');fig.tight_layout();fig.savefig(out/f'{protocol}_{pooling}.svg');plt.close(fig)
(out/'audit.json').write_text(json.dumps(dict(archives=audit,dataset_identity=ref,verified_configurations=len(d),bootstrap_resamples=1000,seed=42),indent=2))
