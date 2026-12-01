"""Verify archived files and recompute exported summaries without GPU training."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SEEDS = (17, 29, 20261130)
CONDITIONS = ('mlm_only', 'unit_l12', 'scaled_matched_l12', 'scaled_same_l12')
METRICS = ['r1_en_other', 'r1_other_en', 'r5_en_other', 'r5_other_en',
           'paired_cosine', 'erank_en', 'erank_other']


def check_equal(a, b, keys):
    a = a.sort_values(keys).reset_index(drop=True)
    b = b.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(a[b.columns], b, check_dtype=False,
                                  rtol=1e-8, atol=1e-10)


def verify():
    for line in (ROOT / 'sha256.txt').read_text().splitlines():
        digest, name = line.split('  ', 1)
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    metas, all_geo, all_mlm, all_lang = [], [], [], []
    total_attempts = 0
    for seed in SEEDS:
        path = ROOT / 'results' / f'seed_{seed}'
        m = json.loads((path / 'metadata.json').read_text())
        metas.append(m)
        a, c, v, g, l, s = [pd.read_csv(path / f'{name}.csv') for name in
            ('attempts', 'conditions', 'validation', 'validation_geometry_summary',
             'validation_mlm_summary', 'summary')]
        total_attempts += len(a)
        assert m['run_seed'] == seed and m['fixed_validation_verified'] and m['all_conditions_complete']
        assert m['weight_sha256'] == m['start']['expected_sha256']
        assert set(c.condition) == set(CONDITIONS) and c.condition.is_unique
        assert set(a.seed) == {seed} and (c.status == 'completed').all()
        assert not a.duplicated(['condition', 'step', 'retry']).any()
        assert len(a) == (401 if seed == 20261130 else 400)
        good = a[a.update_applied].copy()
        assert len(good) == 400 and (good.gradient_status == 'finite').all()
        assert (good.nonfinite_gradient_elements == 0).all()
        assert np.isfinite(good[['mlm_loss', 'sigreg_loss', 'preclip_grad_l2', 'block4_update_l2', 'block12_update_l2']]).all().all()
        np.testing.assert_allclose(a.total_loss, a.mlm_loss + a.lambda_alignment * a.sigreg_loss, rtol=1e-6)
        np.testing.assert_allclose(good.clip_factor, np.minimum(1, m['clip'] / (good.preclip_grad_l2 + 1e-6)), rtol=1e-6)
        assert (good.clip_active == (good.preclip_grad_l2 > m['clip'])).all()
        plan = pd.DataFrame(m['batch_plan'])
        for name, norm, coefficient in m['conditions']:
            x = a[a.condition == name].sort_values(['step', 'retry'])
            y = good[good.condition == name].sort_values('step')
            status = c.set_index('condition').loc[name]
            assert len(x) == status.attempts and len(y) == status.updates == 100
            assert y.step.tolist() == list(range(1, 101))
            assert (x.normalization == norm).all() and (x.lambda_alignment == coefficient).all()
            for col in ['pair', 'mask_seed', 'projection_seed', 'dropout_seed']:
                assert x[col].tolist() == plan.iloc[x.step.to_numpy() - 1][col].tolist(), (seed, name, col)
        failed = a[~a.update_applied]
        if seed == 20261130:
            f = failed.iloc[0]
            assert len(failed) == 1 and f.condition == 'scaled_same_l12' and f.step == 24
            assert f.event == 'amp_overflow_retry' and f.amp_scale_before == 1024 and f.amp_scale_after == 512
            retry = good[(good.condition == f.condition) & (good.step == f.step)].iloc[0]
            assert retry.retry == 1 and retry.amp_scale_before == 512
        else:
            assert failed.empty
        recalculated = good.groupby('condition').agg(updates=('step', 'size'), mean_mlm_loss=('mlm_loss', 'mean'), mean_preclip_norm=('preclip_grad_l2', 'mean'), clipping_fraction=('clip_active', 'mean'), mean_block12_update=('block12_update_l2', 'mean'), mean_block4_update=('block4_update_l2', 'mean'), mean_seconds=('seconds', 'mean'), max_allocated_gib=('peak_allocated_gib', 'max'), max_reserved_gib=('peak_reserved_gib', 'max')).reset_index()
        check_equal(recalculated, s, ['condition'])
        assert len(v) == 240 and not v.duplicated(['condition','step','layer','pair']).any()
        assert set(v.step) == {0,25,50,100} and set(v.layer) == {4,9,12}
        assert set(v.pair) == set(m['pairs']) and (v.n_pairs == 128).all()
        assert set(v.condition) == set(CONDITIONS)
        assert np.isfinite(v[METRICS + ['mlm_nll','mlm_loss']]).all().all()
        np.testing.assert_allclose(v.mlm_loss, v.mlm_nll / v.masked_tokens)
        keys = ['condition','step','layer']
        geo = v.groupby(keys)[METRICS].mean().reset_index()
        geo['bidirectional_r1'] = (geo.r1_en_other + geo.r1_other_en)/2
        geo['bidirectional_r5'] = (geo.r5_en_other + geo.r5_other_en)/2
        check_equal(geo, g, keys)
        # MLM is repeated for each layer; require identical copies and count only once.
        for _, group in v.groupby(['condition','step','pair']):
            assert len(group) == 3 and group[['masked_tokens','mlm_nll','mlm_loss']].drop_duplicates().shape[0] == 1
        mlm = v[v.layer == 12].groupby(['condition','step'])[['mlm_nll','masked_tokens']].sum().reset_index()
        mlm['validation_mlm_loss'] = mlm.mlm_nll / mlm.masked_tokens
        check_equal(mlm, l, ['condition','step'])
        lang = v.copy(); lang['bidirectional_r1'] = (lang.r1_en_other+lang.r1_other_en)/2; lang['bidirectional_r5'] = (lang.r5_en_other+lang.r5_other_en)/2
        all_geo.append(geo.assign(seed=seed)); all_mlm.append(mlm.assign(seed=seed)); all_lang.append(lang.assign(seed=seed))
        print(f'Seed {seed}: 400 updates, {len(a)} attempts, validation and training summaries verified.')
    for k in ['start','dataset_revision','upstream_revision','weight_sha256','validation_sha256','validation_mask_seeds','conditions','precision','optimizer','lr','weight_decay','clip','max_length','directions','integration_points','t_max','evaluation_steps','pairs_per_batch','target_successful_updates']:
        assert all(m[k] == metas[0][k] for m in metas), k
    assert len({m['train_sha256'] for m in metas}) == 3 and total_attempts == 1201
    geo = pd.concat(all_geo, ignore_index=True)
    mlm = pd.concat(all_mlm, ignore_index=True)
    lang = pd.concat(all_lang, ignore_index=True)
    return geo, mlm, lang


def compare_reference():
    old = pd.read_csv(ROOT/'reference/attempts.csv')
    new = pd.read_csv(ROOT/'results/seed_20261130/attempts.csv').query("condition == 'scaled_same_l12'")
    oldmeta = json.loads((ROOT/'reference/metadata.json').read_text())
    newmeta = json.loads((ROOT/'results/seed_20261130/metadata.json').read_text())
    for k in ['batch_plan','validation_mask_seeds','train_sha256','validation_sha256','weight_sha256','dataset_revision','start','precision','lr','weight_decay','clip']:
        assert oldmeta[k] == newmeta[k], k
    keys=['step','retry']; cols=['mlm_loss','sigreg_loss','preclip_grad_l2','block12_update_l2']
    t=old[keys+cols].merge(new[keys+cols],on=keys,suffixes=('_pilot','_replication'),validate='one_to_one')
    assert len(t)==101
    for k in cols:
        t[k+'_match']=np.isclose(t[k+'_pilot'],t[k+'_replication'],rtol=1e-6,atol=1e-7,equal_nan=True)
    assert t.loc[t.step<=30,[k+'_match' for k in cols]].all().all()
    assert not t.loc[t.step==31,'mlm_loss_match'].all()
    return t


if __name__ == '__main__':
    verify(); compare_reference()
    print('All archive, provenance, summary and reference-trace checks passed. No GPU rerun performed.')
