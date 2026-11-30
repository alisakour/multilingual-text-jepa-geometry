"""Frozen English-trained linear probes for MASSIVE v1.1."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
import argparse, gc, hashlib, json, shutil, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import normalize
from sklearn.exceptions import ConvergenceWarning

ROOT=Path(__file__).resolve().parent
LANGS=('en','ar','zh','fr')
LAYERS=(9,12)
POOLS=('cls','mean')
COUNTS={'train':11514,'dev':2033,'test':2974}
MODELS=('infonce_01_e4','sigreg_01_e4','xlmr_base','me5_base')
CS=(0.1,1.0,10.0,100.0,1000.0)


def audit_splits(splits, counts=COUNTS):
    rows=[]; seen=set()
    labels=set(splits['train'].intent)
    for split in ('train','dev','test'):
        df=splits[split]
        ids=set(df.id.astype(str))
        if len(df)!=counts[split] or len(ids)!=len(df) or seen & ids:
            raise ValueError(f'Invalid size, duplicated IDs or split overlap: {split}')
        seen |= ids
        if not set(df.intent)<=labels or df.intent.isna().any():
            raise ValueError(f'Unknown or missing intent: {split}')
        for lang in LANGS:
            col=df[f'stmt_{lang}']
            if col.isna().any() or (col.str.strip()=='').any():
                raise ValueError(f'Missing utterance: {split}/{lang}')
        rows.append(dict(split=split,n=len(df),n_intents=df.intent.nunique(),id_sha256=hashlib.sha256('\n'.join(df.id.astype(str)).encode()).hexdigest()))
    return pd.DataFrame(rows)


def metrics(y,p,labels):
    return dict(accuracy=100*accuracy_score(y,p),macro_f1=100*f1_score(y,p,labels=labels,average='macro',zero_division=0))


def preprocess(train,dev,tests,centered=False):
    center=train.mean(axis=0,dtype=np.float64).astype(train.dtype) if centered else None
    def transform(x):
        return normalize(x if center is None else x-center)
    return transform(train),transform(dev),{l:transform(x) for l,x in tests.items()}


def fit_probe(train,dev,y_train,y_dev):
    labels=sorted(set(y_dev)); trials=[]; best=None; best_score=-np.inf
    for c in CS:
        clf=LogisticRegression(C=c,solver='lbfgs',max_iter=3000,tol=1e-4,random_state=42)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always',ConvergenceWarning)
            clf.fit(train,y_train)
        converged=not any(issubclass(w.category,ConvergenceWarning) for w in caught)
        m=metrics(y_dev,clf.predict(dev),labels)
        trials.append(dict(C=c,**m,n_iter=int(np.max(clf.n_iter_)),converged=converged))
        if converged and m['macro_f1']>best_score:
            best_score=m['macro_f1']; best=clf
    if best is None:raise RuntimeError('No converged regularization candidate')
    return best,trials


def score_probe(train,dev,tests,splits,checkpoint,pooling,layer,protocol):
    y_train=splits['train'].intent.to_numpy();y_dev=splits['dev'].intent.to_numpy();y=splits['test'].intent.to_numpy()
    train,dev,tests=preprocess(train,dev,tests,centered=protocol=='centered')
    clf,trials=fit_probe(train,dev,y_train,y_dev)
    key=dict(checkpoint=checkpoint,protocol=protocol,pooling=pooling,layer=layer)
    tuning=[dict(**key,**t,selected=t['C']==clf.C,selected_upper_boundary=clf.C==max(CS),all_candidates_converged=all(t0['converged'] for t0 in trials)) for t in trials]
    pred=[]; scores=[]
    for lang,x in tests.items():
        p=clf.predict(x)
        scores.append(dict(**key,language=lang,n=len(y),C=clf.C,**metrics(y,p,sorted(set(y)))))
        pred.extend(dict(**key,language=lang,id=str(uid),intent=truth,prediction=guess) for uid,truth,guess in zip(splits['test'].id,y,p))
    return scores,tuning,pred


def shifts(scores):
    base=scores[scores.protocol.isin(['raw','centered'])]
    idx=['checkpoint','protocol','pooling','language']
    a=base[base.layer==9].set_index(idx); b=base[base.layer==12].set_index(idx)
    if set(a.index)!=set(b.index) or not a.index.is_unique or not b.index.is_unique:
        raise ValueError('Unmatched layer scores')
    out=a[['accuracy','macro_f1']].join(b[['accuracy','macro_f1']],lsuffix='_l9',rsuffix='_l12',validate='one_to_one')
    for k in ('accuracy','macro_f1'):out[k+'_shift_pp']=out[k+'_l12']-out[k+'_l9']
    return out.reset_index()


def run(args):
    import torch
    import sklearn, transformers
    from common_eval import (CHECKPOINT_SPECS,sha256_file,_load_model_clean,top_neighbors,mutual_knn_pct,effective_rank)
    from evaluate_massive import acquire_massive_dataframe, MASSIVE_TAR_SHA256
    from transformers import AutoTokenizer
    from huggingface_hub import snapshot_download
    if not torch.cuda.is_available():raise RuntimeError('Select a CUDA GPU runtime')
    torch.set_num_threads(2)
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    # Dataset acquisition uses the same official tarball and hash as the geometry study.
    splits={s:acquire_massive_dataframe(args.data,s) for s in COUNTS}
    audit=audit_splits(splits);print(audit.to_string(index=False),flush=True)
    audit.to_csv(out/'split_audit.csv',index=False)
    ref=pd.read_csv(ROOT/'geometry_reference.csv')
    specs={x['checkpoint']:x for x in CHECKPOINT_SPECS}
    def extract(model,tok,texts,keys,checkpoint,split,lang,protocol,audits):
        chunks={k:[] for k in keys};lengths=[]
        with torch.inference_mode():
            for i in range(0,len(texts),args.batch_size):
                batch=texts[i:i+args.batch_size]
                lens=[len(x) for x in tok(batch,truncation=False,add_special_tokens=True)['input_ids']]
                lengths.extend(lens)
                enc=tok(batch,padding=True,truncation=True,max_length=128,return_tensors='pt').to('cuda')
                hs=model(**enc,output_hidden_states=True).hidden_states
                mask=enc.attention_mask.unsqueeze(-1).float()
                for pool,layer in keys:
                    h=hs[layer].float(); v=h[:,0,:] if pool=='cls' else (h*mask).sum(1)/mask.sum(1).clamp(min=1)
                    chunks[pool,layer].append(v.cpu().numpy())
        audits.append(dict(checkpoint=checkpoint,split=split,language=lang,protocol=protocol,n=len(lengths),max_tokens=max(lengths),n_over_128=sum(n>128 for n in lengths)))
        return {k:np.concatenate(v) for k,v in chunks.items()}
    for name in args.models:
        dest=out/name
        if dest.exists():raise RuntimeError(f'Output already exists: {dest}. Use a fresh --out directory.')
        dest.mkdir();spec=specs[name];r=ref[ref.checkpoint==name]
        assert len(r)==12 and r.weights_sha256.nunique()==1
        snap=Path(snapshot_download(repo_id=spec['repo'],revision=spec['revision'],allow_patterns=['*.json','*.model','*.txt','model.safetensors']))
        weight_hash=sha256_file(snap/'model.safetensors')
        if weight_hash!=r.weights_sha256.iloc[0]:raise RuntimeError(f'Weight hash differs from archived geometry: {name}')
        if name.startswith(('infonce','sigreg')):
            cfg=json.loads((snap/'dual_objective_config.json').read_text())
            assert float(cfg['lambda_alignment'])==spec['lambda_metadata'] and cfg['alignment_loss_type']==name.split('_')[0]
        model,loading=_load_model_clean(snap)
        if any(loading.get(k) for k in ('missing_keys','mismatched_keys','error_msgs')):raise RuntimeError(str(loading))
        assert model.config.num_hidden_layers==12
        (dest/'loading.json').write_text(json.dumps(loading,default=str,indent=2))
        tok=AutoTokenizer.from_pretrained(snap,local_files_only=True,trust_remote_code=False)
        model=model.to('cuda').eval();audits=[];all_scores=[];all_tuning=[];all_pred=[];checks=[]
        for protocol in (('raw','e5_query') if name=='me5_base' else ('raw',)):
            keys=[(p,l) for p in POOLS for l in LAYERS] if protocol=='raw' else [('mean',12)]
            reps={}
            for split in COUNTS:
                for lang in (LANGS if split=='test' else ('en',)):
                    print(name,protocol,split,lang,flush=True)
                    texts=splits[split][f'stmt_{lang}'].tolist()
                    if protocol=='e5_query':texts=['query: '+s for s in texts]
                    reps[split,lang]=extract(model,tok,texts,keys,name,split,lang,protocol,audits)
            for pool,layer in keys:
                k=(pool,layer);tests={l:reps['test',l][k] for l in LANGS}
                if protocol=='raw':
                    nn={l:top_neighbors(v) for l,v in tests.items()}; ranks={l:effective_rank(v) for l,v in tests.items()}
                    for l in LANGS[1:]:
                        old=r[(r.pooling==pool)&(r.layer==layer)&(r.language_pair==l.upper()+'-EN')].iloc[0]
                        vals=dict(knn_pct=mutual_knn_pct(nn[l],nn['en']),rank_src=ranks[l],rank_en=ranks['en'])
                        row=dict(checkpoint=name,pooling=pool,layer=layer,language_pair=l.upper()+'-EN')
                        for metric,val in vals.items():row.update({metric:val,metric+'_reference':old[metric],metric+'_error':val-old[metric]})
                        row['passes']=all(abs(row[m+'_error'])<=0.1 for m in vals);checks.append(row)
                for probe_protocol in (('raw','centered') if protocol=='raw' else (protocol,)):
                    print('Fitting',name,pool,layer,probe_protocol,flush=True)
                    s,t,p=score_probe(reps['train','en'][k],reps['dev','en'][k],tests,splits,name,pool,layer,probe_protocol)
                    all_scores+=s;all_tuning+=t;all_pred+=p
            del reps
        del model,tok;gc.collect();torch.cuda.empty_cache()
        for filename,rows in [('scores',all_scores),('dev_tuning',all_tuning),('predictions',all_pred),('length_audit',audits),('geometry_reproduction',checks)]:pd.DataFrame(rows).to_csv(dest/(filename+'.csv'),index=False)
        assert len(checks)==12
        if not all(c['passes'] for c in checks):raise RuntimeError(f'Geometry reproduction exceeded tolerance for {name}; inspect {dest}')
        meta=dict(checkpoint=name,repo=spec['repo'],revision_requested=spec['revision'],revision_resolved=snap.name,weights_sha256=weight_hash,dataset_sha256=MASSIVE_TAR_SHA256,torch=torch.__version__,transformers=transformers.__version__,sklearn=sklearn.__version__,gpu=torch.cuda.get_device_name(0),batch_size=args.batch_size,max_length=128,regularization_grid=list(CS),probe_protocols=['raw','centered']+(['e5_query'] if name=='me5_base' else []),selection='English dev macro-F1 among converged candidates; ties favor smaller C',centering='English training feature mean only')
        (dest/'metadata.json').write_text(json.dumps(meta,indent=2))
        print('Completed',name,flush=True)
    scores=pd.concat([pd.read_csv(out/n/'scores.csv') for n in args.models],ignore_index=True)
    scores.to_csv(out/'scores.csv',index=False);d=shifts(scores);d.to_csv(out/'layer_shifts.csv',index=False)
    print(d.round(3).to_string(index=False),flush=True)
    shutil.make_archive(str(out.parent/(out.name+'_results')),'zip',out)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS[:2]));p.add_argument('--out',type=Path,default=ROOT/'massive_sensitivity');p.add_argument('--data',type=Path,default=ROOT/'data');p.add_argument('--batch-size',type=int,default=32)
    args=p.parse_args();assert len(set(args.models))==len(args.models) and args.batch_size>0
    run(args)
