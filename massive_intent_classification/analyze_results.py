"""Verify saved MASSIVE probe results and compute paired accuracy intervals."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent
KEYS = ['checkpoint', 'protocol', 'pooling', 'layer', 'language']
RUNS = ('jepa', 'baseline')


def load_results():
    scores, predictions, tuning, geometry, splits = [], [], [], [], []
    for name in RUNS:
        run = ROOT / 'results' / name
        def read(name):
            return pd.read_csv(run / name)

        saved = read('scores.csv')
        scores.append(saved)
        splits.append(read('split_audit.csv'))
        for model in sorted(saved.checkpoint.unique()):
            predictions.append(read(f'{model}/predictions.csv'))
            trials = read(f'{model}/dev_tuning.csv')
            tuning.append(trials)
            checks = read(f'{model}/geometry_reproduction.csv')
            geometry.append(checks)
            lengths = read(f'{model}/length_audit.csv')
            loading = json.loads((run / f'{model}/loading.json').read_text())
            assert not any(loading[k] for k in (
                'missing_keys', 'mismatched_keys', 'error_msgs'
            ))
            assert checks.passes.all() and lengths.n_over_128.eq(0).all()
            for _, group in trials.groupby(KEYS[:-1]):
                best = group[group.converged].sort_values(
                    ['macro_f1', 'C'], ascending=[False, True]
                ).iloc[0]
                assert group.selected.sum() == 1 and best.selected
            pd.testing.assert_frame_equal(
                saved[saved.checkpoint == model].reset_index(drop=True),
                read(f'{model}/scores.csv'),
            )
    pd.testing.assert_frame_equal(*splits)
    return tuple(pd.concat(x, ignore_index=True) for x in (
        scores, predictions, tuning, geometry
    ))


def verify_scores(scores, predictions, tuning, geometry):
    assert (len(scores), len(predictions), len(tuning), len(geometry)) == (
        132, 392568, 165, 48
    )
    assert not predictions.duplicated(KEYS + ['id']).any()
    assert not scores.duplicated(KEYS).any()
    assert predictions.groupby('id').intent.nunique().eq(1).all()
    ids = sorted(predictions.id.unique())
    assert len(ids) == 2974
    indexed = scores.set_index(KEYS)
    selected = tuning[tuning.selected].set_index(KEYS[:-1])
    groups = predictions.groupby(KEYS)
    assert set(groups.groups) == set(indexed.index)
    for key, group in groups:
        row = indexed.loc[key]
        assert sorted(group.id) == ids and row.n == len(group) == 2974
        assert row.C == selected.loc[key[:-1], 'C']
        accuracy = 100 * (group.intent == group.prediction).mean()
        macro_f1 = 100 * f1_score(
            group.intent, group.prediction,
            labels=sorted(group.intent.unique()), average='macro', zero_division=0,
        )
        assert abs(row.accuracy - accuracy) < 1e-9
        assert abs(row.macro_f1 - macro_f1) < 1e-9
    print(f'Verified {len(predictions):,} predictions and {len(scores)} score records.')
    print(f'Converged trials: {tuning.converged.sum()}/{len(tuning)}')
    print('Upper C boundary by protocol:')
    print(selected.groupby(level='protocol').selected_upper_boundary.agg(['sum', 'count']))
    print('Maximum geometry reproduction errors:')
    print(geometry.filter(regex='_error$').abs().max())
    return ids


def paired_intervals(scores, predictions, ids):
    # Resample utterance IDs jointly across the three non-English translations.
    non_english = predictions[predictions.language != 'en'].copy()
    non_english['correct'] = (non_english.intent == non_english.prediction).astype(float)
    groups = non_english.groupby(KEYS[:-1] + ['id'])
    assert groups.size().eq(3).all()
    accuracy = groups.correct.mean().unstack('id').sort_index(axis=1)
    assert accuracy.shape == (33, 2974)
    contrasts, vectors = [], []
    for protocol in ('raw', 'centered'):
        for model in sorted(scores.checkpoint.unique()):
            for pool in ('cls', 'mean'):
                diff = accuracy.loc[(model, protocol, pool, 12)] - accuracy.loc[
                    (model, protocol, pool, 9)
                ]
                contrasts.append(dict(
                    protocol=protocol, contrast='L12 minus L9',
                    checkpoint=model, pooling=pool,
                ))
                vectors.append(diff.to_numpy() * 100)
        for pool in ('cls', 'mean'):
            diff = accuracy.loc[('sigreg_01_e4', protocol, pool, 12)] - accuracy.loc[
                ('infonce_01_e4', protocol, pool, 12)
            ]
            contrasts.append(dict(
                protocol=protocol, contrast='SIGReg minus InfoNCE at L12',
                checkpoint='sigreg_01_e4 vs infonce_01_e4', pooling=pool,
            ))
            vectors.append(diff.to_numpy() * 100)
    vectors = np.array(vectors)
    rng = np.random.default_rng(42)
    samples = []
    for _ in range(100):
        indices = rng.integers(0, len(ids), size=(100, len(ids)))
        samples.append(vectors[:, indices].mean(axis=-1))
    bootstrap = np.concatenate(samples, axis=1)
    intervals = np.quantile(bootstrap, [.025, .975], axis=1)
    for i, contrast in enumerate(contrasts):
        contrast.update(
            accuracy_difference_pp=vectors[i].mean(),
            ci95_low=intervals[0, i], ci95_high=intervals[1, i],
        )
    return pd.DataFrame(contrasts)


def main():
    scores, predictions, tuning, geometry = load_results()
    ids = verify_scores(scores, predictions, tuning, geometry)
    summary = scores[scores.language != 'en'].groupby(KEYS[:-1])[
        ['accuracy', 'macro_f1']
    ].mean().reset_index()
    contrasts = paired_intervals(scores, predictions, ids)
    summary.to_csv(ROOT / 'zero_shot_summary.csv', index=False)
    contrasts.to_csv(ROOT / 'paired_accuracy_contrasts.csv', index=False)
    print(summary.round(4).to_string(index=False))
    print(contrasts.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
