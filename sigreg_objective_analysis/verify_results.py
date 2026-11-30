"""Check exported frozen-checkpoint diagnostics without downloading models."""
import json
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent / 'results'
meta = json.loads((root / 'metadata.json').read_text())
m = pd.read_csv(root / 'batch_metrics.csv')
g = pd.read_csv(root / 'geometry.csv')
r = pd.read_csv(root / 'gradient_ratios.csv')
keys = ['model', 'pair', 'layer', 'batch']
expected = set(product(meta['models'], meta['pairs'], meta['layers'],
                       range(meta['pairs_per_language_pair']//meta['batch_size_per_language'])))
assert len(expected) == 480
assert len(m) == 3*len(expected) and len(r) == len(expected)
assert not m.duplicated(keys+['mode']).any() and not r.duplicated(keys).any()
assert set(m['mode']) == {'raw','unit','scaled_unit'}
assert set(m[keys].itertuples(index=False,name=None)) == expected
assert set(r[keys].itertuples(index=False,name=None)) == expected
assert len(g) == 60 and not g.duplicated(keys[:3]).any()
assert set(g[keys[:3]].itertuples(index=False,name=None)) == {x[:3] for x in expected}
for df in (m,g,r):
    assert np.isfinite(df.select_dtypes(include='number')).all().all()
w = m.pivot(index=keys,columns='mode',values=['gradient_l2','projection_sd','loss'])
ratios = w['gradient_l2']['scaled_unit']/w['gradient_l2']['unit']
reported = r.set_index(keys).loc[ratios.index]
for mode in ('raw','unit','scaled_unit'):
    np.testing.assert_allclose(reported[mode],w['gradient_l2'][mode],rtol=1e-12,atol=1e-14)
np.testing.assert_allclose(ratios,reported['scaled_to_unit_ratio'],rtol=1e-12)
np.testing.assert_allclose(w['projection_sd']['scaled_unit']/w['projection_sd']['unit'],np.sqrt(768),rtol=1e-5)
assert (ratios > 1).all()
assert (w['loss']['scaled_unit'] > w['loss']['unit']).all()
assert meta['expected_weights_sha256'] == meta['verified_weights_sha256']
assert all(len(ids)==128 and len(set(ids))==128 for ids in meta['sample_row_ids'].values())
print('PASS: 1,440 measurements, 480 paired ratios, 60 geometry rows')
print('PASS: paired scale, loss and gradient checks; recorded checkpoint hashes agree')
print(ratios.groupby(['model','layer']).agg(['mean','min','max','count']).round(4).to_string())
