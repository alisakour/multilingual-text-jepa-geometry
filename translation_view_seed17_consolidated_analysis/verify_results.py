"""Recompute archived training summaries, MASSIVE scores, and paired intervals."""
from pathlib import Path
from zipfile import ZipFile
import hashlib, json
from itertools import product
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parent
KEY = ['checkpoint', 'protocol', 'pooling', 'layer']
LANG = ['ar', 'zh', 'fr']
MODELS = ['starting_checkpoint', 'mlm_only', 'mlm_mse_sigreg', 'mlm_mse', 'mlm_sigreg', 'mlm_infonce']
GRID = [0.1, 1., 10., 100., 1000.]
N = 2974
B = 2000

def sha(b): return hashlib.sha256(b).hexdigest()
def load(z, n): return json.loads(z.read(n))
def csv(z, n): return pd.read_csv(z.open(n))
def same(a,b): np.testing.assert_allclose(a,b,rtol=0,atol=1e-9)
def save(name, frame):
    path = ROOT / name
    if path.exists():
        pd.testing.assert_frame_equal(pd.read_csv(path), frame.reset_index(drop=True), check_dtype=False, rtol=1e-9, atol=1e-8)
    else:
        frame.to_csv(path,index=False,float_format='%.12g')

names=['translation_view_massive_primary_results.zip','ali_translation_view_massive_results.zip','translation_view_training_audit.zip','ali_translation_view_training_logs.zip']
a,b,t,u=[ZipFile(ROOT/n) for n in names]
for z in (a,b,t,u): assert z.testzip() is None
ma,mb=[load(z,'metadata.json') for z in (a,b)]
fa,fb=[m['feature_identity'] for m in (ma,mb)]
for k in ['run_id','eval_id','dataset_sha256','start','tokenizer_class','tokenizer_is_fast','torch','transformers','gpu','batch_size','max_length','precision','layers','pooling']:
    assert fa[k]==fb[k], k
for k in ['sklearn','numpy','scipy','threads','solver','max_iter','tol','random_state','C','selection']:
    assert ma[k]==mb[k], k
pd.testing.assert_frame_equal(csv(a,'split_audit.csv'),csv(b,'split_audit.csv'))
assert fa['split_hashes']!=fb['split_hashes']
assert fb['split_hashes']==csv(b,'split_audit.csv').set_index('split').id_sha256.to_dict()
assert t.read('calibration.json')==u.read('calibration.json')
assert sha(t.read('calibration.json'))==fa['training']['calibration_sha256']==fb['training']['calibration_sha256']
assert fa['encoder_hashes']['starting_checkpoint']==fb['encoder_hashes']['starting_checkpoint']==fa['start']['expected_sha256']
geo=[]; grad=[]; val=[]; steps=[]; identities=set(); ref=None; initial_ref=None
for m in MODELS[1:]:
    z,f,prefix=(t,fa,'') if m in MODELS[1:3] else (u,fb,'conditions/')
    path=prefix+m+'/'
    c=load(z,path+'complete.json'); h=load(z,path+'history.json'); g=load(z,path+'gradient_diagnostics.json'); init=load(z,path+'initial.json')
    identities.add(c['identity']); assert c['updates']==len(h)==100
    assert c['encoder_sha256']==f['encoder_hashes'][m]==f['training']['conditions'][m]['encoder_sha256']
    for name in ['history','gradient_diagnostics']:
        digest=sha(z.read(path+name+'.json')); assert digest==c[name+'_sha256']
        if name+'_sha256' in f['training']['conditions'][m]: assert digest==f['training']['conditions'][m][name+'_sha256']
    batch=[tuple(row[k] for k in ['step','pair','mask_seed','projection_seed','dropout_seed']) for row in h]
    assert [x[0] for x in batch]==list(range(1,101))
    if ref is None: ref=batch
    else: assert ref==batch
    init_comp=[{k:v for k,v in row.items() if k!='condition'} for row in init]
    if initial_ref is None: initial_ref=init_comp
    else: assert init_comp==initial_ref
    assert [row['step'] for row in g]==[1,*range(10,101,10)]
    for row in g:
        assert row['valid'] and row['weighted_aux_to_mlm']==h[row['step']-1]['gradient_diagnostics']['weighted_aux_to_mlm']
        for obj,ratio in row['weighted_aux_to_mlm'].items():
            same(ratio,row['weighted_aux_norms'][obj]/row['mlm_norm'])
            grad.append({'checkpoint':m,'step':row['step'],'pair':row['pair'],'objective':obj,'ratio':ratio})
    for row in h:
        steps.append({'checkpoint':m,**{k:row[k] for k in ['step','pair','mlm','prediction','sigreg','infonce','total','preclip_norm','retries']}})
    for s,rows in [(0,init)]+[(row['step'],row['validation']) for row in h if 'validation' in row]:
        assert len(rows)==15
        for row in rows: val.append(dict(row,checkpoint=m))
        for l in [4,9,12]:
            v=pd.DataFrame([row for row in rows if row['layer']==l]); assert len(v)==5 and (v.n_pairs==128).all()
            geo.append({'checkpoint':m,'step':s,'layer':l,'cls_r1_pct':50*(v.r1_en_other+v.r1_other_en).mean(),'cls_erank_en':v.erank_en.mean(),'cls_erank_other':v.erank_other.mean(),'cls_paired_cosine':v.paired_cosine.mean(),'validation_mlm_loss':v.mlm_nll.sum()/v.masked_tokens.sum()})
assert len(identities)==1
geo=pd.DataFrame(geo).sort_values(['checkpoint','step','layer']).reset_index(drop=True)
assert len(geo)==60
# Verify retrieval/rank summaries; Ali used unweighted MLM loss, so compare those separately.
for z,n,cols in [(t,'geometry_summary.csv',{'r1_pct':'cls_r1_pct','english_effective_rank':'cls_erank_en','mlm_loss':'validation_mlm_loss'}),(u,'ali_geometry_summary.csv',{'bi_r1_pct':'cls_r1_pct','erank_en':'cls_erank_en','erank_other':'cls_erank_other','paired_cosine':'cls_paired_cosine'})]:
    s=csv(z,n).rename(columns={'condition':'checkpoint',**cols}); j=s.merge(geo,on=['checkpoint','step','layer'],suffixes=('_saved','_calc'),validate='one_to_one'); assert len(j)==len(s)
    for k in cols.values(): same(j[k+'_saved'],j[k+'_calc'])
val=pd.DataFrame(val)
s=csv(u,'ali_geometry_summary.csv').rename(columns={'condition':'checkpoint'}); v=val.groupby(['checkpoint','step','layer']).mlm_loss.mean().reset_index(); j=s.merge(v,on=['checkpoint','step','layer'],suffixes=('_saved','_calc')); same(j.mlm_loss_saved,j.mlm_loss_calc)
grad=pd.DataFrame(grad); gs=grad.groupby(['checkpoint','objective']).ratio.agg(['count','median','min','max']).reset_index(); gs['n_above_0_1']=grad.groupby(['checkpoint','objective']).ratio.apply(lambda x:(x>0.1).sum()).to_numpy()
save('training_geometry.csv',geo); save('training_validation_pairs.csv',val); save('training_updates.csv',pd.DataFrame(steps)); save('gradient_ratios.csv',grad); save('gradient_summary.csv',gs)
# Recalculate every saved test metric and verify development-score selection.
scores,dev,pred,zero=[pd.concat([csv(a,n),csv(b,n)],ignore_index=True) for n in ['scores.csv','dev_tuning.csv','predictions.csv','zero_shot_summary.csv']]
expected=set(product(MODELS,['raw','centered'],['cls','mean'],[9,12]))
for x in [scores,dev,pred,zero]: assert set(x[KEY].itertuples(index=False,name=None))==expected
assert (len(scores),len(dev),len(pred),len(zero))==(192,240,571008,48)
assert not pred.duplicated(KEY+['language','id']).any()
assert not scores.duplicated(KEY+['language']).any()
assert not zero.duplicated(KEY).any()
assert set(pred.language)=={'en',*LANG}
refs={}; diagnostics=[]; results=[]
for key,p in pred.groupby(KEY+['language']):
    p=p.sort_values('id'); assert len(p)==N and p.id.nunique()==N
    y=p.set_index('id').intent
    if not refs: refs['all']=y
    else: pd.testing.assert_series_equal(refs['all'],y)
    counts=p.prediction.value_counts(); top=counts.index[0]
    diagnostics.append(dict(zip(KEY+['language'],key),n_predicted_intents=len(counts),most_frequent_prediction=top,most_frequent_prediction_pct=100*counts.iloc[0]/N))
    results.append(dict(zip(KEY+['language'],key),accuracy=100*accuracy_score(p.intent,p.prediction),macro_f1=100*f1_score(p.intent,p.prediction,labels=sorted(p.intent.unique()),average='macro',zero_division=0)))
res=pd.DataFrame(results); j=scores.merge(res,on=KEY+['language'],suffixes=('_saved','_calc'),validate='one_to_one'); assert len(j)==192
for k in ['accuracy','macro_f1']: same(j[k+'_saved'],j[k+'_calc'])
for key,d in dev.groupby(KEY):
    assert sorted(d.C)==GRID and d.converged.all() and d.selected.sum()==1
    best=d.sort_values(['macro_f1','C'],ascending=[False,True]).iloc[0]; assert best.selected
    sel=scores
    for k,v in zip(KEY,key): sel=sel[sel[k]==v]
    assert len(sel)==4 and (sel.C==best.C).all()
calc=res[res.language.isin(LANG)].groupby(KEY)[['accuracy','macro_f1']].mean().reset_index(); j=zero.merge(calc,on=KEY,suffixes=('_saved','_calc'),validate='one_to_one'); assert len(j)==48
for k in ['accuracy','macro_f1']: same(j[k+'_saved'],j[k+'_calc'])
for z in [a,b]:
    lens=csv(z,'length_audit.csv'); assert len(lens)==18 and (lens.n_over_128==0).all()
base=geo[(geo.checkpoint=='mlm_only') & (geo.step==0)].assign(checkpoint='starting_checkpoint')
final=pd.concat([base,geo[geo.step==100]]); paired=calc.merge(final,on=['checkpoint','layer'],validate='many_to_one')
save('paired_geometry_massive.csv',paired); save('language_scores.csv',res); save('prediction_diagnostics.csv',pd.DataFrame(diagnostics))
# Paired nonparametric bootstrap of test IDs, preserving translations across languages.
# 2,000 draws; fixed test label set (59), macro-F1 averaged across languages.
labels=sorted(refs['all'].unique()); assert len(labels)==59
label_index={v:i for i,v in enumerate(labels)}; y=refs['all'].map(label_index).to_numpy(); K=len(labels)
rng=np.random.default_rng(42)
weights=np.stack([np.bincount(rng.integers(N,size=N),minlength=N) for _ in range(B)]).astype(np.int16)
true_counts=weights@np.eye(K,dtype=np.int16)[y]
boot={}; intervals=[]
for key,p in pred[pred.language.isin(LANG)].groupby(KEY):
    arr=[]; acc=[]
    for l in LANG:
        q=p[p.language==l].sort_values('id').prediction.map(label_index).fillna(K).to_numpy(dtype=int)
        hit=q==y; valid=q<K
        mat=csr_matrix((np.ones(valid.sum(),dtype=np.int16),(q[valid],np.where(valid)[0])),shape=(K,N)); pc=(mat@weights.T).T
        mat=csr_matrix((np.ones(hit.sum(),dtype=np.int16),(y[hit],np.where(hit)[0])),shape=(K,N)); tp=(mat@weights.T).T
        denom=true_counts+pc; f=np.divide(2.*tp,denom,out=np.zeros_like(denom,dtype=float),where=denom!=0).mean(axis=1)*100
        arr.append(f); acc.append(tp.sum(axis=1)/N*100)
    boot[key]=(np.mean(acc,axis=0),np.mean(arr,axis=0))
for row in calc.itertuples(index=False):
    for base in ['starting_checkpoint','mlm_only']:
        if row.checkpoint==base: continue
        key=(row.checkpoint,row.protocol,row.pooling,row.layer); bk=(base,*key[1:]); base_row=calc.set_index(KEY).loc[bk]
        out=dict(zip(KEY,key),reference=base)
        for i,metric in enumerate(['accuracy','macro_f1']):
            d=boot[key][i]-boot[bk][i]; low,high=np.quantile(d,[.025,.975]); out.update({metric+'_delta_pp':getattr(row,metric)-base_row[metric],metric+'_ci_low_pp':low,metric+'_ci_high_pp':high})
        intervals.append(out|{'bootstrap_resamples':B,'bootstrap_seed':42})
save('paired_bootstrap_contrasts.csv',pd.DataFrame(intervals))
print('PASS: four archives; five training histories and encoder identity records; 500 updates; 60 geometry rows')
print('PASS: 571008 predictions; 192 language scores; 48 zero-shot summaries; shared test IDs and labels')
print(f'PASS: 240 recorded converged candidates; 48 selections; {int((dev.selected & (dev.C==1000)).sum())} at C=1000')
print(f'PASS: {len(intervals)} paired contrasts; {B} resamples, seed 42')
print('NOTE: feature_identity split hashes differ; exported split audits match; train/dev feature identity not independently verified.')
print('NOTE: geometry derived from saved validation records; no model inference, refitting or independent dev-score computation.')
for n in names: print(sha((ROOT/n).read_bytes()),n)
