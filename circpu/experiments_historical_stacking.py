"""Rerun the historical 5fold_CV/full-validation protocol for paired 6D vs 10D.

Calls the ORIGINAL train_one_fold without changing its training or RNG sequence.
A transparent evaluate wrapper records the probabilities already computed by
that function and saves the five states used in final test evaluation.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime,timezone
import inspect
import json
import os
from pathlib import Path
import traceback
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
import circpu.run as legacy
from circpu.experiments_snapshot_stacking import ROOT,DATASETS,STRUCTURE,logit,sha,write_json

OUT=ROOT/'outputs/historical_protocol_6d_10d_20261103'
HISTORY=ROOT/'result/CIRC-PU-transformer-reproduction-20261014'
VARIANTS=['mean_logit_structure_6d','snapshot_logits_structure_10d']
METRICS=['specificity','precision','sensitivity','mcc','accuracy','auc','aupr']


def historical_arguments():
    small=json.loads((HISTORY/'small/run_manifest.json').read_text(encoding='utf-8'))
    large=json.loads((HISTORY/'large/run_manifest.json').read_text(encoding='utf-8'))
    fields=['epochs','batch_size','lr','weight_decay','alignment_weight','pu_weight','patience',
        'seed','d_model','sequence_layers','graph_layers','sequence_encoder','model','split',
        'validation_fraction','use_structure_features','ensemble_size','add_word2vec',
        'stack_validation','eval_batch_size','circ_segment_length','circ_segments']
    assert all(small['arguments'][k]==large['arguments'][k] for k in fields)
    for filename,digest in small['source_sha256'].items():assert sha(ROOT/'circpu'/filename)==digest
    inputs=json.loads((HISTORY/'input_manifest.json').read_text(encoding='utf-8'))['data_sha256']
    for filename,digest in inputs.items():assert sha(ROOT/filename)==digest
    args={k:small['arguments'][k] for k in fields}
    assert args['split']=='fivefold' and args['stack_validation'] and args['ensemble_size']==5
    assert args['sequence_encoder']=='transformer' and args['d_model']==192
    return args,inputs,small['source_sha256']


def meta_features(p,z,variant):
    if p.ndim!=2 or p.shape[0]!=5 or z.shape!=(p.shape[1],5):raise ValueError('Invalid snapshot/structure shape')
    if variant==VARIANTS[0]:
        return np.column_stack([logit(p.mean(axis=0)),z]),['mean_probability_logit']+STRUCTURE
    if variant==VARIANTS[1]:
        return np.column_stack([logit(p).T,z]),[f'snapshot_rank{k}_logit' for k in range(1,6)]+STRUCTURE
    raise ValueError(variant)


def fit_variants(folder,result,recorded):
    with np.load(folder/'legacy/predictions.npz') as f:d={k:f[k].copy() for k in f.files}
    epochs=len(result['logs'])
    assert len(recorded)==epochs+5
    for record in recorded[:epochs]:
        np.testing.assert_array_equal(record['pairs'],d['validation_pairs'])
        np.testing.assert_array_equal(record['labels'],d['validation_labels'])
        assert record['role']=='validation'
    for record in recorded[epochs:]:
        np.testing.assert_array_equal(record['pairs'],d['test_pairs'])
        np.testing.assert_array_equal(record['labels'],d['test_labels'])
        assert record['role']=='test'
    vp=np.stack([recorded[e]['p'] for e in result['snapshot_epochs']])
    tp=np.stack([record['p'] for record in recorded[epochs:]])
    np.testing.assert_array_equal(vp.mean(axis=0),d['base_validation_probabilities'])
    np.testing.assert_array_equal(tp.mean(axis=0),d['base_test_probabilities'])
    predictions={};stackers={};metrics={}
    for variant in VARIANTS:
        vx,names=meta_features(vp,d['validation_structure'],variant)
        tx,tnames=meta_features(tp,d['test_structure'],variant);assert names==tnames
        lr=LogisticRegression(C=.5,class_weight='balanced',max_iter=2000,random_state=42+result['fold'])
        lr.fit(vx,d['validation_labels'])
        assert lr.n_iter_.max()<lr.max_iter
        vprob=lr.predict_proba(vx)[:,1];tprob=lr.predict_proba(tx)[:,1]
        predictions[variant+'_validation']=vprob;predictions[variant+'_test']=tprob
        metrics[variant]={'test':legacy.compute_metrics(d['test_labels'],tprob),
                          'validation_fit':legacy.compute_metrics(d['validation_labels'],vprob),
                          'validation_shape':list(vx.shape),'test_shape':list(tx.shape)}
        stackers[variant]={'feature_order':names,'coef':lr.coef_.tolist(),'intercept':lr.intercept_.tolist(),
            'classes':lr.classes_.tolist(),'C':.5,'class_weight':'balanced','max_iter':2000,
            'n_iter':lr.n_iter_.tolist(),'fit_split':'entire original validation, same as historical protocol'}
        if variant==VARIANTS[0]:
            np.testing.assert_array_equal(vprob,d['validation_probabilities'])
            np.testing.assert_array_equal(tprob,d['test_probabilities'])
            for k,value in result['test'].items():assert abs(value-metrics[variant]['test'][k])<1e-12
    np.savez_compressed(folder/'predictions.npz',
        **{k:d[k] for k in ['validation_pairs','validation_labels','test_pairs','test_labels','validation_structure','test_structure']},
        snapshot_validation_probabilities=vp,snapshot_test_probabilities=tp,
        snapshot_epochs=np.asarray(result['snapshot_epochs']),**predictions)
    write_json(folder/'stackers.json',stackers)
    return metrics


def train_one(dataset,fold,output,device,settings,inputs,sources):
    folder=output/'results'/dataset/f'fold{fold}';folder.mkdir(parents=True,exist_ok=True)
    target=folder/'result.json'
    if target.exists():
        old=json.loads(target.read_text(encoding='utf-8'))
        assert old['settings']==settings and old['script_sha256']==sha(Path(__file__))
        print('REUSE_HISTORICAL_PAIR',dataset,fold,flush=True);return old
    records=[];signatures={};authentic_evaluate=legacy.evaluate
    weights=folder/'snapshots';weights.mkdir(exist_ok=True)
    def recording_evaluate(*args,**kwargs):
        measured,labels,p=authentic_evaluate(*args,**kwargs)
        model,mir,circ,target_tensor=args[:4]
        signature=(mir.data_ptr(),circ.data_ptr(),target_tensor.data_ptr())
        if not signatures:signatures['validation']=signature
        role='validation' if signature==signatures['validation'] else 'test'
        if role=='test':
            if 'test' in signatures:assert signatures['test']==signature
            signatures['test']=signature
            rank=1+sum(r['role']=='test' for r in records)
            assert rank<=5
            state={name:value.detach().cpu().clone() for name,value in model.state_dict().items()}
            torch.save({'state_dict':state,'dataset':dataset,'fold':fold,'rank':rank,
                'settings':settings,'protocol':'historical full-validation selection and LR fitting'},
                weights/f'snapshot_rank{rank}.pt')
        records.append({'role':role,'pairs':np.column_stack([mir.cpu().numpy(),circ.cpu().numpy()]),
                        'labels':labels.copy(),'p':p.copy()})
        return measured,labels,p
    arguments={'dataset':dataset,'fold':fold,'root':ROOT,'device':torch.device(device),
        **{k:settings[k] for k in ['epochs','batch_size','weight_decay','alignment_weight','pu_weight','patience',
            'seed','d_model','sequence_layers','graph_layers','sequence_encoder','validation_fraction',
            'use_structure_features','ensemble_size','add_word2vec','stack_validation','eval_batch_size',
            'circ_segment_length','circ_segments']},
        'learning_rate':settings['lr'],'model_name':settings['model'],'split_name':settings['split'],
        'artifact_dir':folder/'legacy'}
    assert set(arguments)==set(inspect.signature(legacy.train_one_fold).parameters)
    write_json(folder/'manifest.json',{'dataset':dataset,'fold':fold,'settings':settings,
        'device':device,'pid':os.getpid(),'started_at_utc':datetime.now(timezone.utc).isoformat(),
        'legacy_sources_sha256':sources,'data_sha256':{k:v for k,v in inputs.items() if dataset in k},
        'validation_role':'same complete validation for snapshot selection and LR fitting',
        'capture':'records authentic evaluate outputs; no additional training or random draws',
        'torch':torch.__version__,'numpy':np.__version__,'torch_num_threads':torch.get_num_threads(),
        'script_sha256':sha(Path(__file__))})
    print('START_HISTORICAL_PAIR',dataset,fold,device,flush=True)
    try:
        legacy.evaluate=recording_evaluate
        raw=legacy.train_one_fold(**arguments)
    finally:
        legacy.evaluate=authentic_evaluate
    write_json(folder/'legacy_result.json',raw)
    metrics=fit_variants(folder,raw,records)
    result={'dataset':dataset,'fold':fold,'settings':settings,'variants':metrics,
        'script_sha256':sha(Path(__file__)),'legacy_sources_sha256':sources,
        'snapshot_epochs_zero_based':raw['snapshot_epochs'],'epochs_run':len(raw['logs']),
        'threshold':.5,'validation_role':raw['validation_role'],
        'completed_at_utc':datetime.now(timezone.utc).isoformat()}
    write_json(target,result)
    print('COMPLETE_HISTORICAL_PAIR',dataset,fold,
          {k:round(v['test']['mcc'],6) for k,v in metrics.items()},flush=True)
    del records
    torch.cuda.empty_cache()
    return result


def worker(args):
    torch.set_num_threads(4)
    settings,inputs,sources=historical_arguments()
    claims=args.output_dir/'claims';claims.mkdir(parents=True,exist_ok=True)
    # Largest jobs first; atomic per-job claims let two GPUs remain balanced.
    jobs=[(ds,f) for ds in ['CMI-20208','CMI-9589','CMI-9905'] for f in range(5)]
    for dataset,fold in jobs:
        if dataset not in args.datasets or fold not in args.folds:continue
        if (args.output_dir/'results'/dataset/f'fold{fold}'/'result.json').exists():continue
        claim=claims/f'{dataset}_fold{fold}.lock'
        try:
            with claim.open('x') as f:json.dump({'pid':os.getpid(),'device':args.device},f)
        except FileExistsError:continue
        try:train_one(dataset,fold,args.output_dir,args.device,settings,inputs,sources)
        except Exception:
            write_json(args.output_dir/f'error_{dataset}_fold{fold}.json',{'traceback':traceback.format_exc()})
            raise
        finally:claim.unlink(missing_ok=True)


def summarize(output,partial=False):
    results=[json.loads(p.read_text(encoding='utf-8')) for p in sorted((output/'results').glob('CMI-*/fold*/result.json'))]
    if not partial:assert {(r['dataset'],r['fold']) for r in results}=={(d,f) for d in DATASETS for f in range(5)}
    if not results:return
    rows=[];summary=[]
    for r in results:
        for variant in VARIANTS:
            rows.append({'dataset':r['dataset'],'fold':r['fold']+1,'variant':variant,**r['variants'][variant]['test']})
    for ds in DATASETS:
        for variant in VARIANTS:
            group=[r for r in rows if r['dataset']==ds and r['variant']==variant]
            if not group:continue
            row={'dataset':ds,'variant':variant,'n_folds':len(group)}
            for metric in METRICS:
                x=np.asarray([r[metric] for r in group]);row[metric+'_mean']=float(x.mean())
                row[metric+'_sd']=float(x.std(ddof=1)) if len(x)>1 else None
            summary.append(row)
    for name,items in [('per_fold_metrics.csv',rows),('summary.csv',summary)]:
        with (output/name).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
    write_json(output/'summary.json',summary)
    print('HISTORICAL_SUMMARY',len(results),'paired folds',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('task',choices=['worker','summarize','preflight'])
    p.add_argument('--device',default='cuda:0');p.add_argument('--output-dir',type=Path,default=OUT)
    p.add_argument('--datasets',nargs='+',choices=DATASETS,default=DATASETS)
    p.add_argument('--folds',nargs='+',type=int,choices=range(5),default=list(range(5)))
    p.add_argument('--allow-partial',action='store_true')
    args=p.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    if args.task=='worker':worker(args)
    elif args.task=='summarize':summarize(args.output_dir,args.allow_partial)
    else:
        settings,inputs,sources=historical_arguments()
        print(json.dumps({'status':'PASS','settings':settings,'input_files_verified':len(inputs),'sources_verified':sources},indent=2))


if __name__=='__main__':main()
