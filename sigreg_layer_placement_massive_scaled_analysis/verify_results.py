"""Verify archived scaled numerical results and join all 7 conditions to MASSIVE scores."""
from pathlib import Path
import hashlib
import itertools
import json
import zipfile
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent
UNIT = ROOT.parent / 'sigreg_layer_placement_massive_unit_analysis'
T = ROOT / 'training_results.zip'
M = ROOT / 'sigreg_layer_ablation_seed_17_massive_rerun_results.zip'
O = UNIT / 'pr11_reference_results.zip'
U = UNIT / 'sigreg_layer_ablation_seed_17_massive_rerun_results.zip'

def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-8)

def coverage(df, keys, values):
    expected = set(itertools.product(*values))
    actual = set(df[keys].itertuples(index=False, name=None))
    assert not df.duplicated(keys).any() and actual == expected, keys

with zipfile.ZipFile(T) as t, zipfile.ZipFile(M) as m, zipfile.ZipFile(U) as u:
    assert t.testzip() is None and m.testzip() is None and u.testzip() is None
    tm, mm = (json.load(z.open('metadata.json')) for z in (t, m))
    fi = mm['feature_identity']
    for k in ['run_id', 'role', 'start']:
        assert tm[k] == fi[k], k
    assert tm['role'] == 'scaled' and tm['workflow_version'] == fi['workflow']
    assert tm['weight_sha256'] == fi['encoder_hashes']['starting_checkpoint']
    def read(z, n): return pd.read_csv(z.open(n + '.csv'))
    c, a, v, g, ml, comp = [read(t, n) for n in ['conditions', 'attempts', 'validation', 'validation_geometry_summary', 'validation_mlm_summary', 'pr11_geometry_comparison']]
    models = ['scaled_l9_matched', 'scaled_l9_fixed', 'scaled_l12_fixed']
    all_models = ['starting_checkpoint'] + models
    assert set(c.condition) == set(models) and len(c) == 3
    assert (c.status == 'completed').all() and c.training_complete.all() and (c.updates == 100).all()
    assert dict(zip(c.condition, c.encoder_sha256)) == {k: fi['encoder_hashes'][k] for k in models}
    assert tm['all_conditions_complete'] and tm['fixed_validation_verified']
    applied = a[a.update_applied == True].copy()
    retries = a[a.update_applied == False].copy()
    assert len(applied) == 300 and applied.clip_active.all() and applied.event.eq('update').all()
    assert applied.gradient_status.eq('finite').all() and applied.nonfinite_gradient_elements.eq(0).all()
    assert retries.event.eq('amp_overflow_retry').all()
    assert c.loc[c.condition == "scaled_l9_matched", "passed_five_step_gate"].all()
    settings = ['condition', 'normalization', 'regularization_layer', 'lambda_alignment']
    expected = pd.DataFrame(tm['conditions'], columns=settings).sort_values('condition').reset_index(drop=True)
    pd.testing.assert_frame_equal(c[settings].sort_values('condition').reset_index(drop=True), expected, check_dtype=False)
    coverage(applied, ['condition', 'step'], [models, range(1, 101)])
    assert (applied.loc[applied.regularization_layer == 9, 'weighted_sigreg_upper_l2'] == 0).all()
    coverage(v, ['condition', 'step', 'pair', 'layer'], [models, [0, 25, 50, 100], tm['pairs'], [4, 9, 12]])
    assert (v.n_pairs == 128).all()
    gc_cols = ['r1_en_other', 'r1_other_en', 'r5_en_other', 'r5_other_en', 'paired_cosine', 'erank_en', 'erank_other']
    key = ['condition', 'step', 'layer']
    calc = v.groupby(key)[gc_cols].mean().reset_index()
    calc['bidirectional_r1'] = (calc.r1_en_other + calc.r1_other_en) / 2
    calc['bidirectional_r5'] = (calc.r5_en_other + calc.r5_other_en) / 2
    coverage(g, key, [models, [0, 25, 50, 100], [4, 9, 12]])
    close(calc.sort_values(key).set_index(key), g.sort_values(key).set_index(key)[calc.columns[3:]])
    calcml = v.drop_duplicates(['condition', 'step', 'pair']).groupby(['condition', 'step'])[['mlm_nll', 'masked_tokens']].sum()
    calcml['validation_mlm_loss'] = calcml.mlm_nll / calcml.masked_tokens
    close(calcml, ml.set_index(['condition', 'step']).sort_index()[calcml.columns])

    p, s, d, z = [read(m, n) for n in ['predictions', 'scores', 'dev_tuning', 'zero_shot_summary']]
    p['id'] = p['id'].astype(str)
    u_preds = read(u, 'predictions'); u_preds['id'] = u_preds['id'].astype(str)
    keys = ['checkpoint', 'protocol', 'pooling', 'layer']; langs = ['en', 'ar', 'zh', 'fr']; vals = [all_models, ['raw', 'centered'], ['cls', 'mean'], [9, 12]]
    coverage(s, keys + ['language'], vals + [langs]); coverage(d, keys + ['C'], vals + [mm['C']]); coverage(z, keys, vals)
    assert d.converged.all() and d.all_candidates_converged.all()
    lengths = read(m, 'length_audit'); splits = read(m, 'split_audit')
    assert len(lengths) == 24 and lengths.n_over_128.eq(0).all()
    assert splits.set_index('split').n.to_dict() == {'train': 11514, 'dev': 2033, 'test': 2974}
    groups = p.groupby(keys + ['language']); assert groups.ngroups == 128
    rows = []
    for k, q in groups:
        q = q.sort_values('id'); assert len(q) == 2974
        rows.append((*k, len(q), 100 * accuracy_score(q.intent, q.prediction), 100 * f1_score(q.intent, q.prediction, labels=sorted(set(q.intent)), average='macro', zero_division=0)))
    sc = pd.DataFrame(rows, columns=keys + ['language', 'n', 'accuracy', 'macro_f1']).set_index(keys + ['language']).sort_index()
    close(sc, s.set_index(keys + ['language']).sort_index()[sc.columns])
    zs = sc.reset_index().query("language != 'en'").groupby(keys)[['accuracy', 'macro_f1']].mean()
    close(zs, z.set_index(keys).sort_index()[zs.columns])

    endpoint = g.query('step == 100 and layer in [9, 12]').copy()
    start = g.query("condition == 'scaled_l9_matched' and step == 0 and layer in [9, 12]").copy(); start['condition'] = 'starting_checkpoint'
    endpoint = pd.concat([start, endpoint]).rename(columns={'condition': 'checkpoint'})
    endpoint['r1_pct'] = 100 * endpoint.bidirectional_r1
    paired = z.merge(endpoint[['checkpoint', 'layer', 'step', 'r1_pct', 'erank_en', 'erank_other', 'paired_cosine']], on=['checkpoint', 'layer'], validate='many_to_one')
    paired = paired.merge(ml.rename(columns={'condition': 'checkpoint'})[['checkpoint', 'step', 'validation_mlm_loss']], on=['checkpoint', 'step'], how='left')
    paired.loc[paired.checkpoint == 'starting_checkpoint', 'validation_mlm_loss'] = ml.query('step == 0').validation_mlm_loss.iloc[0]
    assert len(paired) == 32 and not paired.isna().any().any()

    with zipfile.ZipFile(O) as original:
        assert original.testzip() is None
        om = json.load(original.open('metadata.json'))
        match_keys = ['weight_sha256', 'train_sha256', 'validation_sha256', 'batch_plan', 'sample_records', 'validation_mask_seeds', 'calibration', 'lr', 'clip', 'precision', 'run_seed', 'start', 'dataset', 'dataset_revision', 'upstream_revision', 'pairs', 'pairs_per_batch', 'batches_per_pair_sampled', 'max_length', 'directions', 'integration_points', 't_max', 'target_successful_updates', 'max_total_attempts', 'max_retries_per_batch', 'weight_decay', 'optimizer', 'schedule', 'update_blocks', 'validation_pairs_per_language_pair', 'evaluation_steps', 'validation_seed', 'gate_updates', 'shared_blocks', 'gradient_instrumentation']
        assert all(tm[k] == om[k] for k in match_keys)
        batch_keys = ['condition', 'step']; batch_fields = ['pair', 'mask_seed', 'projection_seed', 'dropout_seed', 'masked_tokens']
        old_attempts = read(original, 'attempts').query('condition in @models and update_applied == True')
        pd.testing.assert_frame_equal(applied.set_index(batch_keys)[batch_fields].sort_index(), old_attempts.set_index(batch_keys)[batch_fields].sort_index())
        og = read(original, 'validation_geometry_summary').query('step == 100')
        for layer in [9, 12]:
            old = og.query('layer == @layer').set_index('condition').loc[comp.condition]
            close(old.bidirectional_r1 * 100, comp[f'pr11_l{layer}_r1_pct'])
            close(old.erank_en, comp[f'pr11_l{layer}_en_erank'])
            close(comp[f'l{layer}_r1_pct'] - comp[f'pr11_l{layer}_r1_pct'], comp[f'delta_l{layer}_r1_pct'])
            close(comp[f'l{layer}_en_erank'] - comp[f'pr11_l{layer}_en_erank'], comp[f'delta_l{layer}_en_erank'])

    paired_fmt = paired.rename(columns={'r1_pct': 'cls_r1_pct', 'erank_en': 'cls_erank_en', 'erank_other': 'cls_erank_other', 'paired_cosine': 'cls_paired_cosine'}).sort_values(keys)
    paired_fmt.to_csv(ROOT / 'paired_geometry_massive.csv', index=False, float_format='%.10g')
    unit_paired = pd.read_csv(UNIT / 'paired_geometry_massive.csv')
    all_paired = pd.concat([unit_paired, paired_fmt.query("checkpoint != 'starting_checkpoint'")], ignore_index=True)
    all_paired.to_csv(ROOT / 'paired_geometry_massive_all7.csv', index=False, float_format='%.10g')

    mlm_q = u_preds.query("checkpoint == 'mlm_only' and pooling == 'cls' and layer == 12 and language != 'en'").copy()
    sc_q = p.query("checkpoint != 'starting_checkpoint' and pooling == 'cls' and layer == 12 and language != 'en'").copy()
    q = pd.concat([mlm_q, sc_q], ignore_index=True)
    q['correct'] = q.intent.eq(q.prediction).astype(float)
    item = q.groupby(['protocol', 'checkpoint', 'id']).correct.agg(['mean', 'count'])
    assert item['count'].eq(3).all()
    all_zs_idx = all_paired.set_index(keys)
    contrasts = []
    for protocol in ['raw', 'centered']:
        correct = item.loc[protocol]['mean'].unstack('checkpoint').sort_index()
        diff = 100 * (correct[models].to_numpy() - correct[['mlm_only']].to_numpy())
        rng = np.random.default_rng(42)
        draws = np.concatenate([diff[rng.integers(0, len(diff), size=(100, len(diff)))].mean(axis=1) for _ in range(100)])
        lo, hi = np.quantile(draws, [.025, .975], axis=0)
        for j, model in enumerate(models):
            acc_delta = all_zs_idx.loc[(model, protocol, 'cls', 12), 'accuracy'] - all_zs_idx.loc[('mlm_only', protocol, 'cls', 12), 'accuracy']
            f1_delta = all_zs_idx.loc[(model, protocol, 'cls', 12), 'macro_f1'] - all_zs_idx.loc[('mlm_only', protocol, 'cls', 12), 'macro_f1']
            close(diff[:, j].mean(), acc_delta)
            contrasts.append(dict(checkpoint=model, protocol=protocol, accuracy_delta_pp=acc_delta, macro_f1_delta_pp=f1_delta, accuracy_ci_low_pp=lo[j], accuracy_ci_high_pp=hi[j], bootstrap_resamples=10000, bootstrap_seed=42))
    sc_contrasts_df = pd.DataFrame(contrasts)
    sc_contrasts_df.to_csv(ROOT / 'l12_cls_contrasts.csv', index=False, float_format='%.10g')
    all_contrasts = pd.concat([pd.read_csv(UNIT / 'l12_cls_contrasts.csv'), sc_contrasts_df], ignore_index=True)
    all_contrasts.to_csv(ROOT / 'l12_cls_contrasts_all6.csv', index=False, float_format='%.10g')

    info = {
        'run_id': tm['run_id'], 'role': tm['role'],
        'input_sha256': {p_f.name: hashlib.sha256(p_f.read_bytes()).hexdigest() for p_f in [T, M, O]},
        'pr11_reference_metadata_keys_matched': len(match_keys), 'encoder_hashes_matched': 4,
        'training_updates': len(applied), 'overflow_retries': len(retries), 'validation_rows': len(v),
        'classifier_candidates': len(d), 'prediction_rows': len(p), 'language_scores': len(s),
        'zero_shot_summaries': len(z), 'paired_rows': len(paired), 'all7_paired_rows': len(all_paired),
        'selected_upper_boundary': int(d.loc[d.selected, 'selected_upper_boundary'].sum()),
        'matched_original_batch_records': len(applied), 'length_audit_rows': len(lengths),
        'paired_bootstrap_contrasts': len(contrasts), 'all6_bootstrap_contrasts': len(all_contrasts),
        'scope': 'Archived numerical checks only; encoder files and feature arrays not included.'
    }
    (ROOT / 'verification.json').write_text(json.dumps(info, indent=2) + '\n')
    (ROOT / 'verification_log.txt').write_text(json.dumps(info, indent=2) + '\n')
    print(json.dumps(info, indent=2))
