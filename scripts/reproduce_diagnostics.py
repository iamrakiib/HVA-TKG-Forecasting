#!/usr/bin/env python3
"""Recompute manuscript groups, transitions and case records; never invent scores.
Inputs must be from the SAME frozen forecaster, dataset, seed and adapter run.
NPZ files contain scores/triples/entity. NPY score matrices require paired query NPYs.
For inverse NPZ use canonical inverse triples (entity=object), or original triples
with entity=subject. All rows must follow the original test-file ordering.
"""
from __future__ import annotations
import argparse, bisect, csv, hashlib, json, sys
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'backbone_integrations/tirgn'))
from hva.history_utils import (augment_with_inverse, build_histories, read_stat,
    build_filter_map_from_triples, canonicalize_queries)
from hva.hva_model import HistoryValidityAdapter, apply_hva_batch


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def select_indices(n, budget=10000, seed=42):
    if not n<=budget<=2*n:raise ValueError('Budget must retain all original queries and at most all inverse queries')
    inv=np.sort(np.random.Generator(np.random.PCG64(seed)).choice(n,size=budget-n,replace=False))
    return np.r_[np.arange(n,dtype=np.int64),n+inv].astype(np.int64)


def inverse(q,nr):
    z=q[:,[2,1,0,3]].copy();z[:,1]+=nr;return z


def history_profile(hist,s,r,c,t):
    times=hist['sr'].get((s,r),{}).get(c,[])
    n=bisect.bisect_left(times,t)
    return n, (t-times[n-1] if n else None), times[:n]


def label(hist,q):
    s,r,o,t=map(int,q); n,age,_=history_profile(hist,s,r,o,t)
    if n: group='Repeat'
    else:
        near=(bisect.bisect_left(hist['so'].get(s,{}).get(o,[]),t)>0 or
              bisect.bisect_left(hist['ro'].get(r,{}).get(o,[]),t)>0)
        group='Near-repeat' if near else 'Novel'
    bucket='no_exact_history' if age is None else ('gap_1' if age<=1 else 'gap_2_3' if age<=3 else 'gap_4_10' if age<=10 else 'gap_11_30' if age<=30 else 'gap_31_plus')
    return group,bucket


def filtered_view(row,q,fmap):
    s,r,o,t=map(int,q); x=row.copy()
    for c in fmap.get((s,r,t),()):
        if c!=o:x[c]=-np.inf
    return x


def ranks(row,q,fmap):
    x=filtered_view(row,q,fmap);return int(1+np.count_nonzero(x>x[int(q[2])]))


def score_input(path,queries,expected,ne,nr):
    path=Path(path)
    if path.suffix=='.npz':
        with np.load(path,allow_pickle=False) as z:
            x=z['scores']; q=z['triples'];e=str(z['entity'].reshape(-1)[0]) if 'entity' in z else 'object'
        q=canonicalize_queries(q,e,nr)
    elif path.suffix=='.npy':
        if not queries:raise ValueError('Paired query NPY required for '+str(path))
        x=np.load(path,mmap_mode='r',allow_pickle=False);q=np.load(queries,allow_pickle=False)
    else:raise ValueError('Expected NPZ or NPY scores')
    if x.dtype!=np.float32 or x.shape!=(len(expected),ne):raise ValueError('Expected float32 scores [N,E] with full vocabulary')
    if not np.array_equal(q,expected):raise ValueError('Query IDs, directions, timestamps or row ordering differ from test-file order')
    return x


def csvout(path,rows):
    if not rows:return
    with open(path,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def case_records(base,final,selected,q,hist,fmap,meta,threshold=10,gated=None):
    # Report genuine gated changes, not a hand-entered approximation.
    b=filtered_view(base,q,fmap);f=filtered_view(final,q,fmap)
    # Deterministic display order only; reported ranks use strict greater.
    def top(x):return np.argsort(-x,kind='stable')[:min(5,np.isfinite(x).sum())]
    ids=set(map(int,top(b)))|set(map(int,top(f)))|{int(q[2])};selected=set(map(int,selected))
    s,r,o,t=map(int,q);records=[]
    for c in sorted(ids,key=lambda c:(int(np.sum(b>b[c]))+1,c)):
        n,age,times=history_profile(hist,s,r,c,t)
        records.append(dict(**meta,subject_id=s,relation_id=r,gold_id=o,timestamp=t,candidate_id=c,
            is_gold=int(c==o),selected_topk=int(c in selected),history_count=n,history_age=age,
            history_timestamps=json.dumps(times),stale_indicator=int(age is not None and age>threshold),
            base_score=float(base[c]),gated_residual=float(gated.get(c,0.0) if gated is not None else np.float64(final[c])-np.float64(base[c])),
            final_score=float(final[c]),base_rank=int(1+np.sum(b>b[c])),final_rank=int(1+np.sum(f>f[c]))))
    return records


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',default='ICEWS14',choices=['ICEWS14','ICEWS18','YAGO']);p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--backbone',required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--budget',type=int,default=10000);p.add_argument('--sampling-seed',type=int,default=42)
    p.add_argument('--original-only',action='store_true',help='Case extraction or primary object-only analysis; not the manuscript 10K population')
    p.add_argument('--group-only',action='store_true');p.add_argument('--base-original');p.add_argument('--queries-original');p.add_argument('--base-inverse');p.add_argument('--queries-inverse');p.add_argument('--checkpoint',type=Path)
    p.add_argument('--device',default='cpu');p.add_argument('--batch-size',type=int,default=128);p.add_argument('--topk',type=int,default=100)
    p.add_argument('--case-indices',type=int,nargs='*',default=[],help='Original test-file row indices; explicitly selected cases, not representative')
    p.add_argument('--case-query',type=int,nargs=4,action='append',default=[],metavar=('S','R','O','T'),help='Resolve exact original test quadruple, requiring a unique match')
    p.add_argument('--expect-groups',type=int,nargs=3,metavar=('REPEAT','NEAR','NOVEL'),help='Audit only; a mismatch is written and returns nonzero, never modified')
    a=p.parse_args();d=a.data_root/a.dataset;out=a.output.resolve()
    if out.exists() and any(out.iterdir()):raise FileExistsError('Use a fresh output directory')
    out.mkdir(parents=True,exist_ok=True)
    ne,nr=read_stat(str(d));sp={k:np.loadtxt(d/f'{k}.txt',dtype=np.int64,usecols=(0,1,2,3),ndmin=2) for k in ('train','valid','test')}
    allrows=np.concatenate(list(sp.values()));ts=np.unique(allrows[:,3]);
    if np.any(np.diff(ts)!=1):raise ValueError('Expected ordinal timestamps; normalize data and scores together')
    if np.any(allrows[:,:3]<0) or np.any(allrows[:,[0,2]]>=ne) or np.any(allrows[:,1]>=nr):raise ValueError('ID bounds violated')
    if not (sp['train'][:,3].max()<sp['valid'][:,3].min() and sp['valid'][:,3].max()<sp['test'][:,3].min()):raise ValueError('Invalid chronological split')
    q=sp['test'];n=len(q);iq=inverse(q,nr);pool=np.concatenate([q,iq]);indices=np.arange(n) if a.original_only else select_indices(n,a.budget,a.sampling_seed)
    for case in a.case_query:
        matches=np.flatnonzero(np.all(q==np.asarray(case),axis=1))
        if len(matches)!=1:raise ValueError(f'Case {case} has {len(matches)} matching test rows; use explicit row index if duplicated')
        a.case_indices.append(int(matches[0]))
    if any(i<0 or i>=n for i in a.case_indices):raise ValueError('Case indices must be original test-file rows')
    hist=build_histories(augment_with_inverse(np.concatenate([sp['train'],sp['valid']]),nr));fmap=build_filter_map_from_triples(augment_with_inverse(allrows,nr))
    labels=[label(hist,row) for row in pool];groups=('Repeat','Near-repeat','Novel');ages=('gap_1','gap_2_3','gap_4_10','gap_11_30','gap_31_plus','no_exact_history')
    np.save(out/'diagnostic_indices.npy',indices);np.save(out/'diagnostic_queries.npy',pool[indices]);
    counts={g:sum(labels[i][0]==g for i in indices) for g in groups}
    report=dict(dataset=a.dataset,backbone=a.backbone,seed=a.seed,sampling_seed=a.sampling_seed,rng='PCG64',numpy_version=np.__version__,torch_version=torch.__version__,population=len(indices),
        split_sha256={k:sha256(d/f'{k}.txt') for k in (*sp,'stat')},counts=counts,
        original_pool_counts={g:sum(z[0]==g for z in labels[:n]) for g in groups},inverse_pool_counts={g:sum(z[0]==g for z in labels[n:]) for g in groups},
        selection='original file order; original rows then sampled inverse rows',history='train+valid, inverse augmented, strict t_previous<t',rank='filtered strict greater',group_only=a.group_only)
    mismatch=False
    if a.expect_groups is not None:
        mismatch=list(counts.values())!=a.expect_groups;report['expected_counts_match']=not mismatch;report['expected_counts']=dict(zip(groups,a.expect_groups))
    rows=[dict(pool_index=int(i),test_file_index=int(i%n),direction='original' if i<n else 'inverse',subject_id=int(pool[i,0]),relation_id=int(pool[i,1]),gold_id=int(pool[i,2]),timestamp=int(pool[i,3]),group=labels[i][0],age_bucket=labels[i][1]) for i in indices]
    if not a.group_only:
        if not a.base_original or not a.checkpoint or (not a.original_only and not a.base_inverse):raise ValueError('Real original and inverse backbone scores and the actual trained adapter checkpoint required')
        original=score_input(a.base_original,a.queries_original,q,ne,nr);inv=None if a.original_only else score_input(a.base_inverse,a.queries_inverse,iq,ne,nr)
        dev=torch.device(a.device);model=HistoryValidityAdapter(2*nr,mode='exact_only',stale_threshold=10).to(dev)
        model.load_state_dict(torch.load(a.checkpoint,map_location=dev,weights_only=True),strict=True);model.eval()
        report.update(checkpoint_sha256=sha256(a.checkpoint),base_original_sha256=sha256(a.base_original),base_inverse_sha256=sha256(a.base_inverse) if a.base_inverse else None,device=str(dev),topk=a.topk,batch_size=a.batch_size)
        cases=[]
        with torch.inference_mode():
            for st in range(0,len(indices),a.batch_size):
                ids=indices[st:st+a.batch_size];qq=pool[ids];bs=np.stack([original[i] if i<n else inv[i-n] for i in ids]);
                if not np.isfinite(bs).all():raise ValueError('Nonfinite backbone scores')
                final,_,selected,delta=apply_hva_batch(model,torch.from_numpy(bs).to(dev),qq,hist,a.topk,dev);fs=final.cpu().numpy();selected=selected.cpu().numpy();delta=delta.cpu().numpy()
                for j,i in enumerate(ids):
                    br,hr=ranks(bs[j],qq[j],fmap),ranks(fs[j],qq[j],fmap);rows[st+j].update(base_rank=br,hva_rank=hr)
                    if i in a.case_indices:cases.extend(case_records(bs[j],fs[j],selected[j],qq[j],hist,fmap,dict(backbone=a.backbone,dataset=a.dataset,seed=a.seed,query_index=int(i)),gated=dict(zip(map(int,selected[j]),map(float,delta[j])))))
        br=np.array([r['base_rank'] for r in rows]);hr=np.array([r['hva_rank'] for r in rows]);bc=br==1;hc=hr==1
        report['transitions']={'incorrect_to_correct':int((~bc&hc).sum()),'correct_to_incorrect':int((bc&~hc).sum()),'correct_to_correct':int((bc&hc).sum()),'incorrect_to_incorrect':int((~bc&~hc).sum())}
        report.update(base_H1=float(bc.mean()),hva_H1=float(hc.mean()),delta_H1=float(hc.mean()-bc.mean()))
        for key,values,filename in [('group',groups,'diagnostic_groups.csv'),('age_bucket',ages,'history_age.csv')]:
            summary=[]
            for v in values:
                m=np.array([r[key]==v for r in rows]);nn=int(m.sum());summary.append(dict(group=v,count=nn,base_Hits_at_1=float(bc[m].mean()) if nn else None,hva_Hits_at_1=float(hc[m].mean()) if nn else None,delta_Hits_at_1=float(hc[m].mean()-bc[m].mean()) if nn else None))
            csvout(out/filename,[{'group':r['group'],'count':r['count'],'base_Hits@1':r['base_Hits_at_1'],'adjusted_Hits@1':r['hva_Hits_at_1'],'delta_Hits@1':r['delta_Hits_at_1']} for r in summary])
        csvout(out/'case_study_candidate_scores.csv',cases)
    csvout(out/'diagnostic_query_records.csv',rows);(out/'diagnostic_manifest.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
    if mismatch:raise SystemExit('Reported group counts do not match these inputs. Do not reuse manuscript figures until reconciled.')
if __name__=='__main__':main()
