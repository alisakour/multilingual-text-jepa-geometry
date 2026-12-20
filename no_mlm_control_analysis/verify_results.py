"""Offline verification for the No-MLM (L12 MSE+SIGReg) control archive."""
import argparse, hashlib, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent
KEY = ['checkpoint', 'protocol', 'pooling', 'layer']

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--archive', type=Path, default=ROOT / 'archives' / 'no_mlm_mse_sigreg_seed17_results.zip')
    args = ap.parse_args()
    manifest = json.loads((ROOT / 'archive_sha256.json').read_text(encoding='utf-8'))
    assert sha(args.archive) == manifest[args.archive.name], 'Archive SHA-256 mismatch'
    with zipfile.ZipFile(args.archive, 'r') as z:
        assert z.testzip() is None
        scores = pd.read_csv(z.open('scores.csv'))
        tune = pd.read_csv(z.open('dev_tuning.csv'))
        pred = pd.read_csv(z.open('predictions.csv'))
        zs = pd.read_csv(z.open('zero_shot_summary.csv'))
        geo = pd.read_csv(z.open('geometry_by_language.csv'))
        cg = pd.read_csv(z.open('cross_lingual_geometry.csv'))
        la = pd.read_csv(z.open('length_audit.csv'))
        comp = json.loads(z.read('complete.json').decode('utf-8'))
        meta = json.loads(z.read('metadata.json').decode('utf-8'))
        hist = json.loads(z.read('history.json').decode('utf-8'))
        grad = json.loads(z.read('gradient_diagnostics.json').decode('utf-8'))
    assert comp['mlm_head_verified_frozen'] is True and comp['weights']['mlm'] == 0.0 and comp['updates'] == 100
    assert [r['step'] for r in hist] == list(range(1, 101)) and all(r['mlm'] == 0.0 for r in hist)
    assert [r['step'] for r in grad] == [1, *range(10, 101, 10)] and all(r['valid'] for r in grad)
    assert (len(scores), len(tune), len(zs), len(pred)) == (192, 240, 48, 192 * 2974)
    assert tune['converged'].all() and la['n_over_128'].eq(0).all()
    sc_idx = scores.set_index(KEY + ['language'])
    for key, g in pred.groupby(KEY + ['language'], sort=False):
        assert len(g) == 2974 and g['id'].is_unique
        r = sc_idx.loc[key]
        acc = 100.0 * float((g['intent'] == g['prediction']).mean())
        mf1 = 100.0 * f1_score(g['intent'], g['prediction'], labels=sorted(g['intent'].unique()), average='macro', zero_division=0)
        np.testing.assert_allclose([acc, mf1], [r['accuracy'], r['macro_f1']], atol=1e-9, rtol=0)
    recalc_zs = scores[scores.language != 'en'].groupby(KEY)[['accuracy', 'macro_f1']].mean().sort_index()
    np.testing.assert_allclose(recalc_zs, zs.set_index(KEY)[['accuracy', 'macro_f1']].sort_index(), atol=1e-9, rtol=0)
    np.testing.assert_allclose(geo['intent_margin'], geo['same_intent_distinct_cos'] - geo['different_intent_cos'], atol=1e-8, rtol=0)
    np.testing.assert_allclose(geo['centroid_margin'], geo['centroid_same_cos'] - geo['centroid_other_cos'], atol=1e-8, rtol=0)
    cols = ['intent_margin', 'centroid_margin', 'centroid_offset_l2', 'global_centroid_offset_l2']
    np.testing.assert_allclose(geo[geo.comparison == 'english_to_target'].groupby(KEY)[cols].mean().sort_index(), cg.set_index(KEY)[cols].sort_index(), atol=1e-9, rtol=0)
    pd.testing.assert_frame_equal(scores, pd.read_csv(ROOT / 'scores.csv'), check_dtype=False, atol=1e-9)
    pd.testing.assert_frame_equal(tune, pd.read_csv(ROOT / 'dev_tuning.csv'), check_dtype=False, atol=1e-9)
    pd.testing.assert_frame_equal(geo, pd.read_csv(ROOT / 'geometry_by_language.csv'), check_dtype=False, atol=1e-9)
    print(f'PASS: No-MLM archive verified (SHA={manifest[args.archive.name][:12]}..., sklearn={meta["sklearn"]}, 240/240 converged, 571,008 predictions exact).')

if __name__ == '__main__':
    main()
