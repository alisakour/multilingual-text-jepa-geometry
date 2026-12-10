"""Verify and consolidate archived MASSIVE probes; no encoder inference or fitting."""
from pathlib import Path
import hashlib, json, zipfile
import numpy as np
import pandas as pd
from numba import njit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parent
ARCH=ROOT/'archives'
KEY=['checkpoint','protocol','pooling','layer']
LANGS=['en','ar','zh','fr']
MODELS=['starting_checkpoint','mlm_only','mlm_mse','mlm_sigreg','mlm_infonce','mlm_mse_sigreg']
NAMES=['XLM-R base','MLM','MLM + MSE','MLM + SIGReg','MLM + InfoNCE','MLM + MSE + SIGReg']
BASE,MLM=MODELS[:2]
SEED=42; B=2000

def load(name):
    p=ARCH/name
    with zipfile.ZipFile(p) as z:
        assert z.testzip() is None
        tables={Path(n).stem:pd.read_csv(z.open(n)) for n in z.namelist() if n.endswith('.csv')}
        meta=json.loads(z.read('metadata.json'))
    return tables,meta

def f1(y,p,k):
    t=np.bincount(y,minlength=k+1)[:k]; q=np.bincount(p,minlength=k+1)[:k]
    tp=np.bincount(y[y==p],minlength=k+1)[:k]
    return 100*np.divide(2*tp,t+q,out=np.zeros(k),where=t+q>0).mean()

@njit(cache=False)
def bootstrap(y,p,draws,k):
    out=np.empty(len(draws))
    for b in range(len(draws)):
        t=np.zeros(k+1,np.int32); q=np.zeros(k+1,np.int32); tp=np.zeros(k+1,np.int32)
        for j in draws[b]:
            a=y[j]; c=p[j]; t[a]+=1; q[c]+=1
            if a==c: tp[a]+=1
        total=0.
        for a in range(k):
            if t[a]+q[a]>0: total+=2.*tp[a]/(t[a]+q[a])
        out[b]=100.*total/k
    return out

new_names=['translation_view_massive_all_layers_primary_results.zip','translation_view_massive_all_layers_complementary_results.zip']
old_names=['translation_view_massive_primary_results.zip','ali_translation_view_massive_results.zip']
manifest=json.loads((ROOT/'archive_sha256.json').read_text())
assert set(manifest)==set(new_names+old_names), 'Unexpected archive manifest entries'
for name,expected in manifest.items():
    actual=hashlib.sha256((ARCH/name).read_bytes()).hexdigest()
    assert actual==expected, f'Archive checksum mismatch: {name}'
print('PASS: four archive SHA-256 checksums',flush=True)
new=[load(n) for n in new_names]; old=[load(n) for n in old_names]
for (a,m),(o,om) in zip(new,old):
    fi=m['feature_identity']; oi=om['feature_identity']
    assert all(oi['encoder_hashes'][k]==v for k,v in fi['encoder_hashes'].items())
    assert fi['dataset_sha256']==oi['dataset_sha256']
    pd.testing.assert_frame_equal(a['split_audit'],o['split_audit'])
    assert set(a['predictions'].layer)==set(range(1,13))
    assert len(a['predictions'])==1713024 and len(a['scores'])==576 and len(a['dev_tuning'])==720
    assert len(a['geometry_by_language'])==1008 and len(a['cross_lingual_geometry'])==144
assert new[0][1]['feature_identity']['split_hashes']==new[1][1]['feature_identity']['split_hashes']
pd.testing.assert_frame_equal(new[0][0]['split_audit'],new[1][0]['split_audit'])
for k in ['sklearn','numpy','scipy','python','threads','solver','max_iter','tol','random_state','C','selection']:
    assert new[0][1][k]==new[1][1][k],k
for k in ['tokenizer_class','tokenizer_is_fast','torch','transformers','gpu','batch_size','max_length','precision','layers','pooling','start']:
    assert new[0][1]['feature_identity'][k]==new[1][1]['feature_identity'][k],k
combined={k:pd.concat([a[k] for a,m in new],ignore_index=True) for k in ['scores','dev_tuning','geometry_by_language','cross_lingual_geometry','zero_shot_summary']}
scores=combined['scores']; tune=combined['dev_tuning']; geo=combined['geometry_by_language']; cg=combined['cross_lingual_geometry']; zs=combined['zero_shot_summary']
assert not scores.duplicated(KEY+['language']).any(); assert not tune.duplicated(KEY+['C']).any()
assert len(tune)==1440 and tune.converged.all()
selected_score_index=scores.set_index(KEY).sort_index()
for key,g in tune.groupby(KEY):
    assert set(g.C)=={.1,1.,10.,100.,1000.}
    winner=g.sort_values(['macro_f1','C'],ascending=[False,True]).iloc[0]
    assert g.selected.sum()==1 and winner.selected
    assert g.selected_upper_boundary.eq(winner.C==1000).all()
    assert selected_score_index.loc[key].C.eq(winner.C).all()
print('PASS: 1,440 candidates; 288 selected classifiers; all converged',flush=True)
ref=None; encoded={}; scoreidx=scores.set_index(KEY+['language'])
for a,m in new:
    for key,g in a['predictions'].groupby(KEY+['language'],sort=False):
        g=g.sort_values('id'); assert len(g)==2974 and g.id.is_unique
        if ref is None:
            ref=g[['id','intent']].reset_index(drop=True); labels=sorted(ref.intent.unique()); k=len(labels); assert k==59
            lookup={s:i for i,s in enumerate(labels)}; y=ref.intent.map(lookup).to_numpy(np.int32)
        pd.testing.assert_frame_equal(g[['id','intent']].reset_index(drop=True),ref)
        p=g.prediction.map(lookup).fillna(k).to_numpy(np.int32)
        r=scoreidx.loc[key]; acc=100*(y==p).mean(); mf=f1(y,p,k)
        np.testing.assert_allclose([acc,mf],[r.accuracy,r.macro_f1],atol=1e-9,rtol=0)
        encoded[key]=p
assert len(encoded)==1152
recalc=scores[scores.language!='en'].groupby(KEY)[['accuracy','macro_f1']].mean().sort_index()
np.testing.assert_allclose(recalc,zs.set_index(KEY)[['accuracy','macro_f1']].sort_index(),atol=1e-9,rtol=0)
print('PASS: 3,426,048 predictions; 1,152 language scores; 288 zero-shot summaries',flush=True)
# Geometry arithmetic and aggregation, not recomputation from feature arrays.
assert len(geo)==2016 and len(cg)==288
np.testing.assert_allclose(geo.intent_margin,geo.same_intent_distinct_cos-geo.different_intent_cos,atol=1e-8,rtol=0)
np.testing.assert_allclose(geo.centroid_margin,geo.centroid_same_cos-geo.centroid_other_cos,atol=1e-8,rtol=0)
cols=['intent_margin','centroid_margin','centroid_offset_l2','global_centroid_offset_l2']
np.testing.assert_allclose(geo[geo.comparison=='english_to_target'].groupby(KEY)[cols].mean().sort_index(),cg.set_index(KEY)[cols].sort_index(),atol=1e-9,rtol=0)
print('PASS: geometry margin arithmetic and target-language aggregation',flush=True)
# Audit exact overlapping predictions and scores against the previous archives.
comparisons=[]
for (a,m),(o,om) in zip(new,old):
    merge=a['predictions'].query('layer in [9,12]').merge(o['predictions'],on=KEY+['language','id','intent'],suffixes=('_new','_old'),validate='one_to_one')
    assert len(merge)==285504
    merge['match']=merge.prediction_new==merge.prediction_old
    agree=merge.groupby(KEY+['language']).match.agg(['sum','size']).reset_index().rename(columns={'sum':'identical_predictions','size':'n_predictions'})
    s=a['scores'].merge(o['scores'],on=KEY+['language'],suffixes=('_new','_old'),validate='one_to_one')
    assert len(s)==96
    s=s.merge(agree,on=KEY+['language'],validate='one_to_one')
    s['macro_f1_delta_pp']=s.macro_f1_new-s.macro_f1_old; s['accuracy_delta_pp']=s.accuracy_new-s.accuracy_old
    assert s.C_new.eq(s.C_old).all()
    comparisons.append(s)
    print('Overlap',m['feature_identity']['role'],int(s.identical_predictions.sum()),'/',int(s.n_predictions.sum()),flush=True)
pd.concat(comparisons,ignore_index=True).to_csv(ROOT/'l9_l12_reproduction.csv',index=False)
joined=zs.rename(columns={'macro_f1':'zero_shot_macro_f1','accuracy':'zero_shot_accuracy'}).merge(scores.query("language=='en'")[KEY+['macro_f1','accuracy','C']].rename(columns={'macro_f1':'english_macro_f1','accuracy':'english_accuracy'}),on=KEY,validate='one_to_one').merge(cg,on=KEY,validate='one_to_one')
joined['english_minus_zero_shot_f1']=joined.english_macro_f1-joined.zero_shot_macro_f1
for metric in ['zero_shot_macro_f1','english_macro_f1','intent_margin','centroid_margin','centroid_offset_l2']:
    for reference,name in [(BASE,'base'),(MLM,'mlm')]:
        r=joined[joined.checkpoint==reference].set_index(KEY[1:])[metric]
        joined[f'{metric}_delta_vs_{name}']=joined[metric]-joined.set_index(KEY[1:]).index.map(r)
joined.to_csv(ROOT/'layer_summary.csv',index=False)
for name in ['scores','dev_tuning','geometry_by_language']:
    combined[name].to_csv(ROOT/(name+'.csv'),index=False)
peaks=joined.loc[joined.groupby(KEY[:3]).zero_shot_macro_f1.idxmax(),KEY+['zero_shot_macro_f1','english_macro_f1']]
peaks.to_csv(ROOT/'observed_test_peaks.csv',index=False)
# Exploratory paired contrasts, centered mean only. Same ID draws across languages and models.
rng=np.random.default_rng(SEED); draws=rng.integers(0,len(y),size=(B,len(y)),dtype=np.int32)
boot={}; point={}
for model in MODELS:
    for layer in [6,7,9,10,12]:
        arr=[]; val=[]
        for lang in LANGS[1:]:
            p=encoded[(model,'centered','mean',layer,lang)]; arr.append(bootstrap(y,p,draws,k)); val.append(f1(y,p,k))
        boot[(model,layer)]=np.mean(arr,axis=0); point[(model,layer)]=np.mean(val)
rows=[]
def contrast(name,model,terms):
    d=sum(w*boot[key] for key,w in terms); p=sum(w*point[key] for key,w in terms)
    lo,hi=np.quantile(d,[.025,.975]); rows.append(dict(contrast=name,checkpoint=model,estimate_pp=p,ci95_low_pp=lo,ci95_high_pp=hi,resamples=B,seed=SEED))
for model in MODELS[1:]:
    for l in [6,7,9,10,12]:
        contrast(f'L{l} vs base',model,[((model,l),1),((BASE,l),-1)])
        if model!=MLM: contrast(f'L{l} vs MLM',model,[((model,l),1),((MLM,l),-1)])
    contrast('L10-L9 change relative to base',model,[((model,10),1),((model,9),-1),((BASE,10),-1),((BASE,9),1)])
for model in MODELS:
    for l in [6,7]: contrast(f'L{l} minus L12',model,[((model,l),1),((model,12),-1)])
pd.DataFrame(rows).to_csv(ROOT/'paired_bootstrap_contrasts.csv',index=False)
print('PASS: focused paired bootstrap',len(rows),'contrasts',flush=True)
# Correlations are descriptive, across dependent layers within a checkpoint and protocol.
cor=[]
for key,g in joined.groupby(KEY[:3]):
    for c in cols:
        r=spearmanr(g[c],g.zero_shot_macro_f1).statistic
        cor.append(dict(zip(KEY[:3],key),metric=c,spearman_rho=r,n_layers=len(g)))
pd.DataFrame(cor).to_csv(ROOT/'geometry_correlations.csv',index=False)
colors=['#252525','#0072B2','#D55E00','#009E73','#CC79A7','#E69F00']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
def plot_panel(ax,pool,protocol,metric,title):
    for model,name,color in zip(MODELS,NAMES,colors):
        g=joined.query('checkpoint==@model and pooling==@pool and protocol==@protocol').sort_values('layer')
        ax.plot(g.layer,g[metric],label=name,color=color,linewidth=1.7,marker='o',markersize=3,linestyle='--' if model==BASE else '-')
    ax.set(title=title,xticks=range(1,13),xlabel='Encoder layer'); ax.grid(axis='y',alpha=.22)
    ax.set_ylabel('Macro-F1 (%)' if 'f1' in metric else 'Cosine margin')
def save(fig,name):
    for ext in ['png','svg']: fig.savefig(ROOT/'figures'/f'{name}.{ext}',dpi=240,bbox_inches='tight')
    plt.close(fig)
fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
for ax,(pool,prot) in zip(axes.flat,[('mean','raw'),('mean','centered'),('cls','raw'),('cls','centered')]): plot_panel(ax,pool,prot,'zero_shot_macro_f1',f'{pool.upper()}, {prot}')
axes[0,0].legend(fontsize=8,loc='best'); save(fig,'zero_shot_by_layer')
fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
plot_panel(axes[0],'mean','centered','english_macro_f1','English'); plot_panel(axes[1],'mean','centered','zero_shot_macro_f1','Zero-shot (AR, ZH, FR)'); axes[0].legend(fontsize=7,loc='best'); save(fig,'english_and_transfer')
fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
for row,pool in enumerate(['mean','cls']):
    plot_panel(axes[row,0],pool,'centered','intent_margin',f'{pool.upper()}, centered: intent margin'); plot_panel(axes[row,1],pool,'centered','zero_shot_macro_f1',f'{pool.upper()}, centered: transfer')
axes[0,0].legend(fontsize=7,loc='best'); save(fig,'geometry_and_transfer')
print('PASS: figures written; original archive manifest preserved',flush=True)
