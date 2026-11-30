"""Measure effective rank under the matched template partition controls."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
from pathlib import Path
import json, shutil, sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_partition_control as partition

OUT=ROOT / "reproduced" / "partition"
KEYS=['checkpoint','seed','condition','complement','pooling','layer','language_pair']
RKEY=['checkpoint','seed','condition','complement','pooling','layer','language']

def rank(z):
    z=np.array(z,dtype=np.float64,copy=True)
    z-=z.mean(axis=0,keepdims=True)
    s=np.linalg.svd(z,compute_uv=False)
    p=s/(s.sum()+1e-12)
    p=p[p>1e-12]
    return float(np.exp(-np.sum(p*np.log(p))))

def score_rank(reps, relations, name, neighbors, overlap):
    rows=[]; ranks=[]
    for pool in partition.POOLS:
        for layer in partition.LAYERS:
            key=(pool,layer); cache={}
            def get(lang,a):
                ck=(lang,a.tobytes())
                if ck not in cache:
                    z=partition.select(reps[lang,'fixed_a'][key],reps[lang,'fixed_b'][key],a)
                    cache[ck]=(neighbors(z),rank(z))
                return cache[ck]
            def measure(seed,mode,comp,bylang):
                measured={l:get(l,bylang[l]) for l in partition.LANGS}
                for l,(nn,r) in measured.items():
                    ranks.append(dict(checkpoint=name,seed=seed,condition=mode,complement=comp,pooling=pool,layer=layer,language=l,effective_rank=r))
                    if l!='en':
                        rows.append(dict(checkpoint=name,seed=seed,condition=mode,complement=comp,pooling=pool,layer=layer,language_pair=l.upper()+'-EN',knn_pct=overlap(nn,measured['en'][0])))
            for v,mode in enumerate(('fixed_a','fixed_b')):
                measure(-1,mode,0,{l:np.full(len(relations),v,dtype=np.int8) for l in partition.LANGS})
            for seed in partition.SEEDS:
                for mode,bylang in partition.assignments(relations,seed).items():
                    for comp in (0,1):
                        measure(seed,mode,comp,{l:a^comp for l,a in bylang.items()})
            print(f'{name} {pool} L{layer}: {len(cache)} distinct spectra',flush=True)
    # Reuse the original audit construction, without recalculating overlap.
    audit=[]
    for seed in partition.SEEDS:
        for mode,bylang in partition.assignments(relations,seed).items():
            for l in partition.LANGS[1:]:
                for rel in sorted(set(relations)):
                    mask=relations==rel
                    audit.append(dict(checkpoint=name,seed=seed,condition=mode,language=l,relation=rel,n=int(mask.sum()),n_template_b_en=int(bylang['en'][mask].sum()),n_template_b_src=int(bylang[l][mask].sum()),agreement=float((bylang[l][mask]==bylang['en'][mask]).mean())))
    rr=pd.DataFrame(ranks)
    assert len(rr)==512 and not rr.duplicated(RKEY).any()
    OUT.mkdir(exist_ok=True)
    rr.to_csv(OUT/f'{name}_rank_metrics.csv',index=False)
    return pd.DataFrame(rows),pd.DataFrame(audit)

def check_and_summarize():
    m=pd.read_csv(OUT/'metrics.csv'); ref=pd.read_csv(ROOT/'results'/'partition'/'metrics.csv')
    a=m.merge(ref,on=KEYS,suffixes=('_new','_archived'),validate='one_to_one')
    assert len(a)==len(m)==len(ref)==768
    a['error_pp']=a.knn_pct_new-a.knn_pct_archived
    a['passes']=a.error_pp.abs()<=0.1
    a.to_csv(OUT/'partition_reproduction.csv',index=False)
    assert a.passes.all(), 'Partition reproduction failed'
    r=pd.concat([pd.read_csv(OUT/f'{name}_rank_metrics.csv') for name in partition.SELECTED],ignore_index=True)
    assert len(r)==1024 and not r.duplicated(RKEY).any() and np.isfinite(r.effective_rank).all()
    r.to_csv(OUT/'rank_metrics.csv',index=False)
    # Compare the fixed and seed-42 shared spectra to the initial pilot.
    p=pd.read_csv(ROOT/'results'/'pilot'/'metrics.csv');p=p[p.condition!='original'].copy()
    p=p.melt(id_vars=['checkpoint','condition','pooling','layer','language_pair'],value_vars=['rank_src','rank_en'],var_name='side',value_name='archived_rank')
    p['language']=np.where(p.side=='rank_en','en',p.language_pair.str[:2].str.lower())
    pk=['checkpoint','condition','pooling','layer','language']
    assert p.groupby(pk).archived_rank.nunique().max()==1
    p=p[pk+['archived_rank']].drop_duplicates()
    q=r[(r.seed==-1)|((r.seed==42)&(r.condition=='shared'))].copy()
    q.loc[q.condition=='shared','condition']=q.loc[q.condition=='shared','complement'].map({0:'mixed_a',1:'mixed_b'})
    c=q.merge(p,on=pk,validate='one_to_one')
    assert len(c)==len(p)==len(q)==128
    c['relative_error']=(c.effective_rank-c.archived_rank)/c.archived_rank
    c['passes']=c.relative_error.abs()<=0.005
    c.to_csv(OUT/'rank_reproduction.csv',index=False)
    assert c.passes.all(), 'Pilot rank reproduction failed'
    # Swapping source assignments only exchanges complementary runs.
    ix=['checkpoint','seed','pooling','layer','language']
    mix=r[r.seed!=-1].groupby(ix+['condition'],as_index=False).effective_rank.mean()
    w=mix.pivot(index=ix,columns='condition',values='effective_rank').reset_index()
    w['shared_minus_swapped']=w.shared-w.swapped
    w['shared_minus_independent']=w.shared-w.independent
    assert np.allclose(w.shared,w.swapped,rtol=0,atol=1e-9)
    en=w[w.language=='en'];assert np.allclose(en.shared,en.independent,rtol=0,atol=1e-9)
    w.to_csv(OUT/'rank_assignment_contrasts.csv',index=False)
    # Fixed and mixed conditions averaged within checkpoint/language/layer.
    fixed=r[r.seed==-1].groupby(['checkpoint','pooling','layer','language'],as_index=False).effective_rank.mean().assign(condition='fixed')
    summary=pd.concat([fixed,mix.groupby(['checkpoint','pooling','layer','language','condition'],as_index=False).effective_rank.mean()],ignore_index=True)
    summary=summary.pivot(index=['checkpoint','pooling','language','condition'],columns='layer',values='effective_rank').reset_index().rename(columns={9:'rank_l9',12:'rank_l12'})
    summary['rank_shift']=summary.rank_l12-summary.rank_l9
    summary.to_csv(OUT/'rank_summary.csv',index=False)
    (OUT/'rank_protocol.json').write_text(json.dumps({'definition':'exp(entropy of normalized singular values of centered float64 representations)','assignment_seeds':list(partition.SEEDS),'n_facts':858,'rank_records':len(r),'partition_overlap_checks':len(a),'pilot_rank_checks':len(c),'shared_swapped_max_abs_rank_difference':float(w.shared_minus_swapped.abs().max()),'note':'Rank is a monolingual statistic. Complement averaging makes shared and swapped ranks identical by construction. Seeds are assignments, not training replicates.'},indent=2))
    shutil.make_archive(str(OUT.parent/'jepa_template_rank_results'),'zip',OUT)
    print('Verified 768 overlap rows and 128 pilot rank rows. Saved 1024 rank records.',flush=True)

if __name__=='__main__':
    if OUT.exists():
        raise FileExistsError(f'Partition output already exists: {OUT}')
    partition.score=score_rank
    partition.run()
    check_and_summarize()
