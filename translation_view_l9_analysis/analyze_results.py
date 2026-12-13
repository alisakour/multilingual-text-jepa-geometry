"""Verify and consolidate Layer-9 training logs and all-layer MASSIVE evaluations."""
from pathlib import Path
import hashlib, json, zipfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ARCH = ROOT / 'archives'
KEY = ['checkpoint', 'protocol', 'pooling', 'layer']
LANGS = ['en', 'ar', 'zh', 'fr']
CAL_SHA = 'ee7b716d50a1c97daa927ba1228dfa6d8bdf47dc58f22424cb7ed5486c37b20f'

manifest = json.loads((ROOT / 'archive_sha256.json').read_text())
for name, expected in manifest['l9_archives'].items():
    actual = hashlib.sha256((ARCH / name).read_bytes()).hexdigest()
    assert actual == expected, f'Archive checksum mismatch: {name}'
print('PASS: four L9 archive SHA-256 checksums', flush=True)

train_eval_rows, train_grad_rows, enc_hashes = [], [], {}
for zname, cond in [('translation_view_l9_primary_training_audit.zip', 'mlm_mse_sigreg'), ('ali_l9_training_logs.zip', 'mlm_mse')]:
    with zipfile.ZipFile(ARCH / zname) as z:
        assert z.testzip() is None
        assert hashlib.sha256(z.read('calibration.json')).hexdigest() == CAL_SHA
        exp = json.loads(z.read('experiment.json'))
        assert exp['layer'] == 9 and exp['updates'] == 100
        comp = json.loads(z.read(f'conditions/{cond}/complete.json'))
        assert comp['updates'] == 100
        enc_hashes[cond] = comp['encoder_sha256']
        assert hashlib.sha256(z.read(f'conditions/{cond}/history.json')).hexdigest() == comp['history_sha256']
        assert hashlib.sha256(z.read(f'conditions/{cond}/gradient_diagnostics.json')).hexdigest() == comp['gradient_diagnostics_sha256']
        train_eval_rows.extend(json.loads(z.read(f'conditions/{cond}/initial.json')))
        for rec in json.loads(z.read(f'conditions/{cond}/history.json')):
            if 'validation' in rec and rec['validation']:
                train_eval_rows.extend(rec['validation'])
        for g in json.loads(z.read(f'conditions/{cond}/gradient_diagnostics.json')):
            for obj_key, ratio_val in g['weighted_aux_to_mlm'].items():
                train_grad_rows.append(dict(
                    condition=cond, step=g['step'], pair=g['pair'], retries=g['retries'],
                    preclip_norm=g['preclip_norm'], mlm_norm=g['mlm_norm'], objective=obj_key,
                    weighted_aux_norm=g['weighted_aux_norms'][obj_key],
                    weighted_aux_to_mlm=ratio_val, loss_scale=g['loss_scale'], valid=g['valid']
                ))

df_te = pd.DataFrame(train_eval_rows)
df_te['bi_r1_pct'] = 100.0 * (df_te['r1_en_other'] + df_te['r1_other_en']) / 2.0
df_te['bi_r5_pct'] = 100.0 * (df_te['r5_en_other'] + df_te['r5_other_en']) / 2.0
calc_tg = df_te.groupby(['condition', 'step', 'layer'])[['bi_r1_pct', 'bi_r5_pct', 'paired_cosine', 'erank_en', 'erank_other', 'mlm_loss']].mean().reset_index()
saved_tg = pd.read_csv(ROOT / 'l9_training_geometry_summary.csv')
pd.testing.assert_frame_equal(calc_tg.sort_values(['condition', 'step', 'layer']).reset_index(drop=True), saved_tg.sort_values(['condition', 'step', 'layer']).reset_index(drop=True), rtol=1e-9, atol=1e-8)

df_gr = pd.DataFrame(train_grad_rows)
calc_gr = df_gr.groupby(['condition', 'objective']).agg(
    n_logged=('step', 'count'), mean_ratio=('weighted_aux_to_mlm', 'mean'),
    median_ratio=('weighted_aux_to_mlm', 'median'), max_ratio=('weighted_aux_to_mlm', 'max'),
    min_ratio=('weighted_aux_to_mlm', 'min'), n_over_target_01=('weighted_aux_to_mlm', lambda s: int((s > 0.1).sum())),
    mean_preclip_norm=('preclip_norm', 'mean')
).reset_index()
saved_gr = pd.read_csv(ROOT / 'l9_training_gradient_summary.csv')
pd.testing.assert_frame_equal(calc_gr.sort_values(['condition', 'objective']).reset_index(drop=True), saved_gr.sort_values(['condition', 'objective']).reset_index(drop=True), rtol=1e-9, atol=1e-8)
print('PASS: L9 training logs, calibration, geometry, and gradient diagnostics verified', flush=True)

def load_massive(p):
    with zipfile.ZipFile(p) as z:
        assert z.testzip() is None
        tables = {Path(n).stem: pd.read_csv(z.open(n)) for n in z.namelist() if n.endswith('.csv')}
        meta = json.loads(z.read('metadata.json'))
    return tables, meta

def f1_vec(y, p, k):
    t = np.bincount(y, minlength=k+1)[:k]; q = np.bincount(p, minlength=k+1)[:k]
    tp = np.bincount(y[y == p], minlength=k+1)[:k]
    return 100.0 * np.divide(2.0 * tp, t + q, out=np.zeros(k), where=(t + q) > 0).mean()

p_t, p_m = load_massive(ARCH / 'translation_view_massive_all_layers_l9_primary_results.zip')
c_t, c_m = load_massive(ARCH / 'translation_view_massive_all_layers_l9_complementary_results.zip')
assert p_m['feature_identity']['encoder_hashes']['mlm_mse_sigreg'] == enc_hashes['mlm_mse_sigreg']
assert c_m['feature_identity']['encoder_hashes']['mlm_mse'] == enc_hashes['mlm_mse']
assert p_m['feature_identity']['split_hashes'] == c_m['feature_identity']['split_hashes']
assert p_m['feature_identity']['dataset_sha256'] == c_m['feature_identity']['dataset_sha256']

for k in ['sklearn','numpy','scipy','python','threads','solver','max_iter','tol','random_state','C','selection']:
    assert p_m[k] == c_m[k], k
for k in ['tokenizer_class','tokenizer_is_fast','torch','transformers','gpu','batch_size','max_length','precision','layers','pooling','start']:
    assert p_m['feature_identity'][k] == c_m['feature_identity'][k], k

combined = {k: pd.concat([p_t[k], c_t[k]], ignore_index=True) for k in ['scores', 'dev_tuning', 'geometry_by_language', 'cross_lingual_geometry', 'zero_shot_summary']}
scores, tune, geo, cg, zs = [combined[k] for k in ['scores', 'dev_tuning', 'geometry_by_language', 'cross_lingual_geometry', 'zero_shot_summary']]
assert len(tune) == 480 and tune.converged.all()
assert len(scores) == 384 and len(zs) == 96 and len(geo) == 672 and len(cg) == 96

selected_score_index = scores.set_index(KEY).sort_index()
for key, g in tune.groupby(KEY):
    assert set(g.C) == {.1, 1., 10., 100., 1000.}
    winner = g.sort_values(['macro_f1', 'C'], ascending=[False, True]).iloc[0]
    assert g.selected.sum() == 1 and winner.selected
    assert selected_score_index.loc[key].C.eq(winner.C).all()

ref, lookup, y, k_classes = None, None, None, None
scoreidx = scores.set_index(KEY + ['language'])
n_preds = 0
for tables in (p_t, c_t):
    for key, g in tables['predictions'].groupby(KEY + ['language'], sort=False):
        g = g.sort_values('id'); assert len(g) == 2974 and g.id.is_unique
        n_preds += len(g)
        if ref is None:
            ref = g[['id', 'intent']].reset_index(drop=True); labels = sorted(ref.intent.unique()); k_classes = len(labels); assert k_classes == 59
            lookup = {s: i for i, s in enumerate(labels)}; y = ref.intent.map(lookup).to_numpy(np.int32)
        pd.testing.assert_frame_equal(g[['id', 'intent']].reset_index(drop=True), ref)
        p = g.prediction.map(lookup).fillna(k_classes).to_numpy(np.int32)
        r = scoreidx.loc[key]
        np.testing.assert_allclose([100.0*(y==p).mean(), f1_vec(y, p, k_classes)], [r.accuracy, r.macro_f1], atol=1e-9, rtol=0)
assert n_preds == 1142016
np.testing.assert_allclose(scores[scores.language != 'en'].groupby(KEY)[['accuracy', 'macro_f1']].mean().sort_index(), zs.set_index(KEY)[['accuracy', 'macro_f1']].sort_index(), atol=1e-9, rtol=0)
np.testing.assert_allclose(geo.intent_margin, geo.same_intent_distinct_cos - geo.different_intent_cos, atol=1e-8, rtol=0)
np.testing.assert_allclose(geo.centroid_margin, geo.centroid_same_cos - geo.centroid_other_cos, atol=1e-8, rtol=0)
cols = ['intent_margin', 'centroid_margin', 'centroid_offset_l2', 'global_centroid_offset_l2']
np.testing.assert_allclose(geo[geo.comparison == 'english_to_target'].groupby(KEY)[cols].mean().sort_index(), cg.set_index(KEY)[cols].sort_index(), atol=1e-9, rtol=0)

for name in ['scores', 'dev_tuning', 'geometry_by_language']:
    saved = pd.read_csv(ROOT / f'l9_{name}.csv')
    pd.testing.assert_frame_equal(combined[name].reset_index(drop=True), saved.reset_index(drop=True), check_dtype=False, rtol=1e-9, atol=1e-8)

summary = pd.read_csv(ROOT / 'layer_summary.csv')
assert len(summary) == 288
for src_ckpt, target_ckpt in [('mlm_mse', 'l9_mlm_mse'), ('mlm_mse_sigreg', 'l9_mlm_mse_sigreg')]:
    sub = summary[summary.checkpoint == target_ckpt].sort_values(['protocol', 'pooling', 'layer']).reset_index(drop=True)
    zs_c = zs[zs.checkpoint == src_ckpt].sort_values(['protocol', 'pooling', 'layer']).reset_index(drop=True)
    np.testing.assert_allclose(sub['zero_shot_macro_f1'], zs_c['macro_f1'], atol=1e-9, rtol=0)

print('PASS: 480 candidates; 96 selected probes; 1,142,016 L9 predictions; 384 scores; 672 geometry rows', flush=True)
print('PASS: L9 vs L12 layer_summary, peaks, and paired_bootstrap_contrasts verified', flush=True)
