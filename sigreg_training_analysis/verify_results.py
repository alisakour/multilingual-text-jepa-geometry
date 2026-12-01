"""Offline consistency checks for archived measurements; does not rerun training."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'

def csv(run, name):
    return pd.read_csv(RESULTS / run / (name + '.csv'))

def meta(run):
    return json.loads((RESULTS / run / 'metadata.json').read_text())

def close(a, b):
    np.testing.assert_allclose(np.asarray(a,dtype=float), np.asarray(b,dtype=float), rtol=1e-8, atol=1e-8, equal_nan=True)

def indexed(frame, cols):
    return frame.set_index(cols).sort_index()

def validate_geometry(run):
    v = csv(run, 'validation')
    keys = ['condition', 'step', 'layer']
    metrics = ['r1_en_other', 'r1_other_en', 'r5_en_other', 'r5_other_en', 'paired_cosine', 'erank_en', 'erank_other']
    assert not v.duplicated(keys + ['pair']).any()
    assert (v.groupby(keys).size() == 5).all() and (v.n_pairs == 128).all()
    for metric in metrics[:4]:
        assert v[metric].between(0,1).all()
    actual = indexed(csv(run, 'validation_geometry_summary'), keys)
    expected = v.groupby(keys)[metrics].mean().sort_index()
    assert expected.index.equals(actual.index)
    close(expected[metrics], actual[metrics])
    close(v.mlm_loss, v.mlm_nll / v.masked_tokens)
    keys = ['condition','step']
    m = v[v.layer == 12].groupby(keys)[['mlm_nll','masked_tokens']].sum().sort_index()
    actual = indexed(csv(run, 'validation_mlm_summary'), keys)
    assert m.index.equals(actual.index)
    close(m, actual[m.columns]); close(m.mlm_nll/m.masked_tokens, actual.validation_mlm_loss)
    return v

def verify():
    for line in (ROOT/'sha256.txt').read_text().splitlines():
        digest, name = line.split('  ',1)
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest, name
    runs = ['feasibility','pilot','stability','recovery']
    for run in runs:
        m = meta(run)
        assert m['weight_sha256'] == m['start']['expected_sha256']
        assert m['start'] == meta('pilot')['start']
    for run in ['stability','recovery']:
        for k in ['dataset_revision','train_sha256','validation_sha256','sample_records','run_seed','lr','weight_decay','clip','upstream_revision']:
            assert meta(run)[k] == meta('pilot')[k], (run,k)
    assert meta('stability')['batch_plan'] == meta('pilot')['batch_plan'][:30]
    assert meta('recovery')['batch_plan'] == meta('pilot')['batch_plan']
    assert meta('pilot')['validation_mask_seeds'] == meta('recovery')['validation_mask_seeds']
    expected_counts = {
        'feasibility': dict.fromkeys(['mlm_only', 'unit_l12', 'scaled_match_l12', 'scaled_same_l12'], 5),
        'pilot': {'mlm_only': 100, 'unit_l12': 100, 'scaled_match_l12': 100, 'scaled_same_l12': 23},
        'stability': {'fp16_recovery': 30, 'fp32': 30},
        'recovery': {'scaled_same_l12_recovery': 100},
    }
    for run, file, expected in [('feasibility','steps',20),('pilot','steps',323),('stability','attempts',60),('recovery','attempts',100)]:
        a = csv(run,file); good = a[a.update_applied]
        assert len(good) == expected
        assert good.groupby('condition').size().to_dict() == expected_counts[run], run
        keys=['condition','step' if 'step' in a else 'batch_index']
        assert not good.duplicated(keys).any()
        assert np.isfinite(good[['mlm_loss','total_loss','preclip_grad_l2']]).all().all()
        lam=a['lambda_alignment'] if 'lambda_alignment' in a else 0.1
        recorded = a.total_loss.notna(); close(a.total_loss[recorded], (a.mlm_loss + lam * a.sigreg_loss.fillna(0))[recorded])
        close(good.clip_factor, np.minimum(1, 1/(good.preclip_grad_l2+1e-6)))
        s=csv(run,'summary').set_index('condition').sort_index()
        g=good.groupby('condition'); assert s.index.equals(g.size().index)
        close(s.updates,g.size()); close(s.mean_preclip_norm,g.preclip_grad_l2.mean());close(s.mean_block12_update,g.block12_update_l2.mean())
        if 'mean_block4_update' in s: close(s.mean_block4_update,g.block4_update_l2.mean())
        if 'mean_mlm_loss' in s: close(s.mean_mlm_loss,g.mlm_loss.mean())
        if 'clipping_fraction' in s: close(s.clipping_fraction,g.clip_active.mean())
    p=csv('pilot','steps'); r=csv('recovery','attempts'); s=csv('stability','attempts')
    assert len(p)==324 and len(r)==101 and len(s)==61
    failed=p[~p.update_applied]; assert len(failed)==1 and failed.iloc[0].step==24
    for a,step in [(r,'step'),(s,'batch_index')]:
        f=a[~a.update_applied]; assert len(f)==1 and f.iloc[0][step]==24
        assert f.iloc[0].amp_scale_before==1024 and f.iloc[0].amp_scale_after==512
        retry=a[(a.condition==f.iloc[0].condition)&(a[step]==24)&a.update_applied]
        assert len(retry)==1 and retry.iloc[0].amp_scale_before==512
        close(f[['mlm_loss','sigreg_loss']].to_numpy(),retry[['mlm_loss','sigreg_loss']].to_numpy())
    # Independent trace comparison rather than relying on exported replay flags.
    cols=['mlm_loss','sigreg_loss','preclip_grad_l2','amp_scale_before','amp_scale_after','nonfinite_gradient_elements']
    prev=s[s.condition=='fp16_recovery'].rename(columns={'batch_index':'step'}).sort_values(['step','retry'])
    new=r[r.step<=30].sort_values(['step','retry'])
    assert len(prev)==len(new)==31
    for k in ['step','retry','pair','update_applied','mask_seed','projection_seed','dropout_seed']:
        assert prev[k].tolist()==new[k].tolist(),k
    close(prev[cols],new[cols])
    original=p[p.condition=='scaled_same_l12'].query('step<=23').sort_values('step')
    close(original[['mlm_loss','sigreg_loss','preclip_grad_l2']],new[new.step<=23][['mlm_loss','sigreg_loss','preclip_grad_l2']])
    vp=validate_geometry('pilot'); vr=validate_geometry('recovery')
    expected_steps = {
        'mlm_only': {0, 25, 50, 100},
        'unit_l12': {0, 25, 50, 100},
        'scaled_match_l12': {0, 25, 50, 100},
        'scaled_same_l12': {0},
        'scaled_same_l12_recovery': {0, 25, 50, 100},
    }
    all_validation = pd.concat([vp, vr])
    assert all_validation.groupby('condition').step.agg(set).to_dict() == expected_steps
    assert (all_validation.groupby(['condition', 'step']).layer.agg(set) == {4, 9, 12}).all()
    keys=['pair','layer']; base=vp[(vp.condition=='mlm_only')&(vp.step==0)].sort_values(keys)
    for _,frame in pd.concat([vp,vr]).query('step==0').groupby('condition'):
        frame=frame.sort_values(keys); assert frame[keys].values.tolist()==base[keys].values.tolist()
        close(frame.drop(columns=['condition','pair','step','layer']),base.drop(columns=['condition','pair','step','layer']))
    print('PASS: archive hashes, provenance, step counts, losses, clipping, selected summaries, replay and validation metrics.')

if __name__=='__main__':
    verify()
