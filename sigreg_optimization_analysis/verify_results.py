"""Recalculate exported statistics without model inference."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent

def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-7, atol=1e-10)

def table(actual, expected, keys):
    a = actual.sort_values(keys).reset_index(drop=True)
    b = expected.sort_values(keys).reset_index(drop=True)
    assert set(a.columns) == set(b.columns)
    pd.testing.assert_frame_equal(a[b.columns], b, check_dtype=False, check_names=False, rtol=1e-7, atol=1e-10)

def load(stage, count, keys):
    path = ROOT / 'results' / stage
    m = pd.read_csv(path / 'batch_metrics.csv')
    assert len(m) == count and not m.duplicated(keys).any()
    assert np.isfinite(m.select_dtypes('number')).all().all()
    return path, m, json.loads((path / 'metadata.json').read_text())

def aggregate(m, keys, norms, dots):
    rows = m[m.block != 0].copy()
    for c in norms:
        rows[c] = rows[c] ** 2
    sums = rows.groupby(keys)[norms + dots].sum().reset_index()
    for c in norms:
        sums[c] = np.sqrt(sums[c])
    table(m[m.block == 0][keys + norms + dots], sums, keys)

def sweep(m, keys, ratios, coefficients, quartiles=False):
    rows = pd.concat([m.assign(coefficient=c, ratio=m[ratios] * c / 0.1) for c in coefficients])
    agg = dict(count='count', mean='mean', median='median', minimum='min', maximum='max', fraction_above_one=lambda x:(x>1).mean())
    if quartiles:
        agg.update(q25=lambda x:x.quantile(.25), q75=lambda x:x.quantile(.75))
    return rows.groupby(keys+['coefficient']).ratio.agg(**agg).reset_index()

for stage, count, cond in [('pilot',60,'mode'),('balance',520,'condition')]:
    keys = ['pair','batch','block'] + (['run_mode'] if stage=='balance' else [])
    p,m,meta=load(stage,count,keys+[cond])
    close(m.sigreg_to_mlm_ratio,m.weighted_sigreg_grad_l2/m.mlm_grad_l2)
    assert (m[['weighted_sigreg_grad_l2','mlm_grad_l2']]>0).all().all()
    assert m.gradient_cosine.abs().max() <= 1.000001
    w=m.pivot(index=keys,columns=cond,values='weighted_sigreg_grad_l2').reset_index()
    w['scaled_to_unit_ratio']=w.scaled_unit/w.unit
    table(pd.read_csv(p/'paired_ratios.csv'),w,keys)
    assert (w.scaled_to_unit_ratio>1).all()
    if stage=='balance':
        balance=m.copy(); balance_meta=meta
        close(m.gradient_cosine,m.gradient_dot/(m.mlm_grad_l2*m.weighted_sigreg_grad_l2))
        aggregate(m,['pair','batch','run_mode','condition'],['mlm_grad_l2','weighted_sigreg_grad_l2'],['gradient_dot'])
        table(pd.read_csv(p/'coefficient_summary.csv'),sweep(m,['run_mode','block','condition'],'sigreg_to_mlm_ratio',meta['coefficients'],True),['run_mode','block','condition','coefficient'])
    print(stage, 'verified:',len(m),'records')

keys=['model','pair','batch','run_mode','block']
p,m,meta=load('direction',780,keys)
norms=['mlm_grad_l2','unit_grad_l2','scaled_grad_l2']; dots=['mlm_unit_dot','mlm_scaled_dot','unit_scaled_dot']
assert (m[norms]>0).all().all()
aggregate(m,keys[:-1],norms,dots)
a,b,c=(m[x] for x in norms)
close(m.unit_to_mlm,b/a);close(m.scaled_to_mlm,c/a);close(m.scaled_to_unit,c/b)
close(m.mlm_unit_cosine,m.mlm_unit_dot/(a*b));close(m.mlm_scaled_cosine,m.mlm_scaled_dot/(a*c))
cos=(m.unit_scaled_dot/(b*c)).clip(-1,1)
close(m.unit_scaled_cosine,cos)
close(m.nonnegative_scalar_fit,(m.unit_scaled_dot/b**2).clip(lower=0))
close(m.relative_direction_residual,np.sqrt((1-cos.clip(lower=0)**2).clip(lower=0)))
assert (m.scaled_to_unit>1).all()
group=['model','run_mode','block']
s=m.groupby(group).agg(count=('unit_scaled_cosine','size'),mean_cosine=('unit_scaled_cosine','mean'),median_cosine=('unit_scaled_cosine','median'),min_cosine=('unit_scaled_cosine','min'),max_cosine=('unit_scaled_cosine','max'),mean_direction_residual=('relative_direction_residual','mean'),mean_scaled_to_unit=('scaled_to_unit','mean'),mean_unit_to_mlm=('unit_to_mlm','mean'),mean_scaled_to_mlm=('scaled_to_mlm','mean')).reset_index()
s['match_lambda_all']=.1*s.mean_unit_to_mlm/s.mean_scaled_to_mlm
s['fixed_0004_to_mlm']=.004*s.mean_scaled_to_mlm
table(pd.read_csv(p/'summary.csv'),s,group)
cal=[]
for key,g in m.groupby(group):
    a,b=g[g.batch==0],g[g.batch==1]
    assert len(a)==len(b)==5
    lam=.1*a.unit_to_mlm.mean()/a.scaled_to_mlm.mean()
    cal.append(dict(zip(group,key),calibration_count=len(a),check_count=len(b),match_lambda_calibration=lam,calibration_original_ratio=a.unit_to_mlm.mean(),check_original_ratio=b.unit_to_mlm.mean(),check_calibrated_ratio=b.scaled_to_mlm.mean()*lam/.1,check_fixed_0004_ratio=b.scaled_to_mlm.mean()*.004))
table(pd.read_csv(p/'calibration_check.csv'),pd.DataFrame(cal),group)
table(pd.read_csv(p/'coefficient_summary.csv'),sweep(m,group,'scaled_to_mlm',meta['coefficients']),group+['coefficient'])
assert meta['sample_sha256']==balance_meta['sample_sha256']
assert meta['sample_records']==balance_meta['sample_records']
assert meta['dataset_revision']==balance_meta['dataset_revision']
for name, cfg in meta['models'].items():
    if cfg['expected_sha256']:
        assert cfg['expected_sha256']==meta['loaded_models'][name]['weight_sha256']
assert meta['models']['sigreg_e4']['expected_sha256']==balance_meta['verified_weight_sha256']
rep=[]
for mode in ('eval','train'):
    for condition,col in [('unit','unit_to_mlm'),('scaled_unit','scaled_to_mlm')]:
        previous=balance[(balance.run_mode==mode)&(balance.block==0)&(balance.condition==condition)].sigreg_to_mlm_ratio.mean()
        current=m[(m.model=='sigreg_e4')&(m.run_mode==mode)&(m.block==0)][col].mean()
        rep.append(dict(run_mode=mode,condition=condition,previous=previous,current=current,relative_difference=abs(current-previous)/abs(previous)))
        assert abs(current-previous)/abs(previous)<.02
table(pd.read_csv(p/'epoch4_reproduction.csv'),pd.DataFrame(rep),['run_mode','condition'])
print('direction verified:',len(m),'records; summaries, coefficient fits and epoch-4 reproduction checked')
for line in (ROOT/'result_sha256.txt').read_text().splitlines():
    digest,name=line.split('  ',1)
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest, name
print('All archived result hashes match.')
