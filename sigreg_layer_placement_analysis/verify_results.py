"""Audit archived numerical data; does not train models or evaluate MASSIVE."""
import hashlib, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
A=ROOT/'ablation/sigreg_layer_ablation_seed_17_results.zip'
R=ROOT/'robustness/sigreg_layer_calibration_robustness_results.zip'
C=ROOT/'calibration/sigreg_layer_calibration_results.zip'
P=ROOT/'sigreg_replication_seed_17_results.zip'
def sha(b):return hashlib.sha256(b).hexdigest()
def read(z,n):return pd.read_csv(z.open(n))
for f in (A,R,C,P):
 with zipfile.ZipFile(f) as z:assert z.testzip() is None
with zipfile.ZipFile(A) as z,zipfile.ZipFile(R) as r,zipfile.ZipFile(C) as c,zipfile.ZipFile(P) as p:
 m=json.loads(z.read('metadata.json')); prior=json.loads(p.read('metadata.json')); a=read(z,'attempts.csv'); v=read(z,'validation.csv'); status=read(z,'conditions.csv'); coeff=read(r,'coefficients.csv'); check=read(r,'fresh_check_matching.csv'); replay=read(r,'replay_comparison.csv')
 assert sha(R.read_bytes())==m['calibration']['archive_sha256'];assert sha(r.read('coefficients.csv'))==m['calibration']['coefficients_sha256']
 assert len(status)==7 and status.status.eq('completed').all()
 expected_conditions = {row[0] for row in m['conditions']}
 assert set(status.condition)==expected_conditions and status.condition.is_unique
 assert status.updates.eq(100).all() and status.training_complete.all()
 good=a[a.update_applied].copy()
 assert len(good)==700 and len(a)==703 and set(good.condition)==expected_conditions
 assert a.loc[~a.update_applied,'event'].eq('amp_overflow_retry').all()
 assert good.gradient_status.eq('finite').all()
 assert good.loc[good.regularization_layer.eq(9),'weighted_sigreg_upper_l2'].eq(0).all()
 assert all(sorted(t.step)==list(range(1,101)) for _,t in good.groupby('condition'))
 keys=['condition','step','pair','layer']
 expected_index=pd.MultiIndex.from_product([sorted(expected_conditions),m['evaluation_steps'],m['pairs'],[4,9,12]],names=keys)
 assert len(v)==420 and not v.duplicated(keys).any()
 assert v.set_index(keys).index.sort_values().equals(expected_index.sort_values())
 assert v.n_pairs.eq(m['validation_pairs_per_language_pair']).all()
 assert v.groupby(['condition','step','pair'])[['mlm_nll','masked_tokens']].nunique().eq(1).all().all()
 assert good.clip_active.all();assert len(replay)==40 and replay[['loss_close','shared_norm_close','upper_norm_close']].all().all()
 assert len(read(c,'gradient_norms.csv'))==300 and len(read(r,'gradient_norms.csv'))==760
 selected=coeff[(coeff.fit_precision=='fp16')&(coeff.estimator=='mean')&(coeff.scheme=='within_normalization')&(coeff.layer==9)]
 for mode in ('unit','scaled'):
  x=selected.loc[selected['mode']==mode,'lambda_alignment'].item();assert np.isclose(x,m['calibration']['coefficients'][mode])
 v['r1']=0.5*(v.r1_en_other+v.r1_other_en)
 g=v.groupby(['condition','step','layer'])[['r1','erank_en','erank_other']].mean().reset_index()
 saved=read(z,'validation_geometry_summary.csv')
 j=g.merge(saved,on=['condition','step','layer'],validate='one_to_one',suffixes=('_recomputed','_saved'))
 assert len(j)==len(saved)==len(g)==84 and np.allclose(j.r1,j.bidirectional_r1)
 for column in ('erank_en','erank_other'):
  assert np.allclose(j[column+'_recomputed'],j[column+'_saved'])
 ml=v[v.layer==9].groupby(['condition','step'])[['mlm_nll','masked_tokens']].sum();ml['mlm_loss']=ml.mlm_nll/ml.masked_tokens
 saved_mlm=read(z,'validation_mlm_summary.csv')
 j=ml.reset_index().merge(saved_mlm,on=['condition','step'],validate='one_to_one')
 assert len(j)==len(ml)==len(saved_mlm)==28
 assert np.allclose(j.mlm_loss,j.validation_mlm_loss)
 final=g[g.step==100].pivot(index='condition',columns='layer',values=['r1','erank_en']);summary=pd.DataFrame({'l9_r1_pct':100*final['r1'][9],'l12_r1_pct':100*final['r1'][12],'l9_en_erank':final['erank_en'][9],'l12_en_erank':final['erank_en'][12]});summary['validation_mlm_loss']=ml.xs(100,level='step').mlm_loss;summary['mean_shared_ratio']=good.groupby('condition').weighted_sigreg_to_mlm_shared.mean();summary['mean_preclip_norm']=good.groupby('condition').preclip_grad_l2.mean();summary.to_csv(ROOT/'final_metrics.csv')
 earlier=read(p,'validation_geometry_summary.csv');old=earlier.query("condition=='scaled_same_l12' and step==100 and layer==12").bidirectional_r1.item();new=summary.loc['scaled_l12_fixed','l12_r1_pct']/100
 matching=check.query("fit_precision=='fp16' and estimator=='mean' and precision=='fp16'").set_index('mode').l9_l12_mean_ratio.to_dict()
 report={'archive_sha256':{f.name:sha(f.read_bytes()) for f in (A,R,C,P)},'conditions_completed':len(status),'successful_updates':len(good),'attempts':len(a),'validation_rows':len(v),'replay_checks_passed':len(replay),'initial_calibration_rows':len(read(c,'gradient_norms.csv')),'robustness_calibration_rows':len(read(r,'gradient_norms.csv')),'fresh_fp16_l9_l12_ratio':matching,'scaled_l12_prior_r1_pct':100*old,'scaled_l12_current_r1_pct':100*new,'scaled_l12_difference_pp':100*(new-old),'same_start_weight_hash':m['weight_sha256']==prior.get('weight_sha256'),'same_train_sample_hash':m['train_sha256']==prior.get('train_sha256'),'same_validation_sample_hash':m['validation_sha256']==prior.get('validation_sha256'),'massive_results':'not available; not run in this audit','checkpoint_weights':'not included'}
 (ROOT/'verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2));print(summary.round(4).to_string())
