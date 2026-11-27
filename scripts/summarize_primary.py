#!/usr/bin/env python3
"""Aggregate measured paired runs into primary metrics and paired significance.
Matrix runs are recomputed from supplied score dumps, not copied from a paper.
Native new-backbone records are read from actual pair_metrics.json files; their
reportability flags are preserved. Completeness and eligibility are separate.
"""
import argparse,csv,json,sys,itertools
from pathlib import Path
import numpy as np
from scipy.stats import t,ttest_rel,rankdata
from reproduce_diagnostics import ranks, sha256, score_input, inverse, build_filter_map_from_triples, augment_with_inverse, read_stat

SEEDS={0,99,12345,2026,3407}
BB={'tirgn','regcn','cygnet','cenet','temp','dimnet','counttrucola'}
DS={'ICEWS14','ICEWS18','YAGO'}
METRICS=('MRR','Hits@1','Hits@3','Hits@10')

def measure(x,q,fmap):
    if not np.isfinite(x).all():raise ValueError('Nonfinite score')
    r=np.array([ranks(row,quad,fmap) for row,quad in zip(x,q)])
    return dict(zip(METRICS,[float(np.mean(1/r)),*[float(np.mean(r<=k)) for k in (1,3,10)]]))

def paired_stats(d):
    n=len(d);m=float(np.mean(d));s=float(np.std(d,ddof=1));ci=float(t.ppf(.975,n-1)*s/np.sqrt(n))
    # Exact conditional sign permutation of the nonzero absolute-rank scores.
    nz=d[d!=0];rr=rankdata(np.abs(nz));observed=abs(float(np.sum(rr*np.sign(nz))))
    wp=float(np.mean([abs(float(np.dot(rr,signs)))>=observed-1e-12 for signs in itertools.product((-1,1),repeat=len(nz))]))
    return {'delta_mean':m,'delta_sd':s,'CI95_low':m-ci,'CI95_high':m+ci,'paired_t_p':float(ttest_rel(d,np.zeros(n)).pvalue) if s>0 else None,'wilcoxon_exact_sign_permutation_p':wp,'cohen_dz':m/s if s>0 else None,'positive':int(np.sum(d>0))}

def write(path,rows):
    if not rows:return
    with open(path,'w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path);p.add_argument('--matrix-root',type=Path);p.add_argument('--native-root',type=Path,action='append',default=[]);p.add_argument('--out',type=Path,required=True);p.add_argument('--require-complete',action='store_true');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    def add(b,ds,s,base,hva,eligible,source,route):
        if (b not in BB or ds not in DS or s not in SEEDS):raise ValueError('Invalid model/dataset/seed')
        for m in (base,hva):
            if any(not np.isfinite(m[k]) or not 0<=m[k]<=1 for k in METRICS):raise ValueError('Invalid metric')
            if not m['Hits@1']<=m['Hits@3']<=m['Hits@10']:raise ValueError('Invalid Hits ordering')
        rows.append(dict(backbone=b,dataset=ds,seed=s,route=route,eligibility=eligible,source=str(source),**{f'{prefix}_{k}':float(m[k]) for prefix,m in [('base',base),('hva',hva)] for k in METRICS}))
    if a.plan:
        if not a.matrix_root:raise ValueError('--matrix-root required for --plan')
        for j in json.loads(a.plan.read_text())['jobs']:
            b,ds,s=j['backbone'],j['dataset'],int(j['seed']);dd=Path(j['data_root'])/ds;ne,nr=read_stat(str(dd));sp={k:np.loadtxt(dd/f'{k}.txt',dtype=np.int64,ndmin=2,usecols=(0,1,2,3)) for k in ('train','valid','test')};q=sp['test'];fm=build_filter_map_from_triples(augment_with_inverse(np.concatenate(list(sp.values())),nr));dest=a.matrix_root/b/ds/str(s)/'exact_only'/'test_adjusted_scores.npz'
            # Matrix validator accepts arbitrary row order; use base order and ensure the exact same queries in adjusted dump.
            with np.load(j['test_dump'],allow_pickle=False) as z:base=z['scores'];qb=z['triples'];entity=str(z['entity'].reshape(-1)[0]) if 'entity' in z else 'object'
            from collections import Counter
            if entity not in ('object','tail','o') or Counter(map(tuple,qb))!=Counter(map(tuple,q)) or base.shape!=(len(q),ne):raise ValueError('Invalid original test population')
            with np.load(dest,allow_pickle=False) as z:hva=z['scores'];qa=z['triples']
            if not np.array_equal(qb,qa) or hva.shape!=base.shape:raise ValueError('Unpaired adjusted scores')
            for st in range(0,len(base),128):
                x=base[st:st+128];y=hva[st:st+128];changed=x!=y;k=min(100,x.shape[1]);cut=np.partition(x,-k,axis=1)[:,-k]
                if np.any(changed.sum(1)>k) or np.any(changed&(x<cut[:,None])):raise ValueError('Non-top-K adjustment found')
            add(b,ds,s,measure(base,qb,fm),measure(hva,qb,fm),'requires_author_run_provenance',dest,'frozen_npz_matrix')
    for root in a.native_root:
        for f in sorted(root.rglob('pair_metrics.json')):
            d=json.loads(f.read_text());
            if d.get('pilot'):raise ValueError(f'Pilot cannot enter primary aggregate: {f}')
            add(d['model'],d['dataset'],int(d['seed']),d['baseline'],d['hva'],'native_reportable_flag_true' if d.get('reportable') is True else 'native_reportable_flag_false_or_missing',f,'native_mmap')
    if not rows:raise ValueError('No actual paired outputs found')
    keys=[(r['backbone'],r['dataset'],r['seed']) for r in rows]
    if len(set(keys))!=len(keys):raise ValueError('Duplicate seed pair; select one recorded run route for each pair')
    if a.require_complete and set(keys)!={(b,d,s) for b in BB for d in DS for s in SEEDS}:raise ValueError('Expected 105 distinct paired seed records')
    write(a.out/'paired_seed_metrics.csv',rows);summary=[];stats=[]
    for b,ds in sorted({k[:2] for k in keys}):
        sub=[r for r in rows if r['backbone']==b and r['dataset']==ds];n=len(sub);meta=dict(backbone=b,dataset=ds,n_seeds=n,complete_five_seeds=int({r['seed'] for r in sub}==SEEDS),eligibility=';'.join(sorted({r['eligibility'] for r in sub})))
        item=meta.copy()
        for prefix in ('base','hva'):
            for k in METRICS:
                x=np.array([r[f'{prefix}_{k}'] for r in sub]);item[f'{prefix}_{k}_mean']=float(x.mean());item[f'{prefix}_{k}_sd']=float(x.std(ddof=1)) if n>1 else None
        summary.append(item)
        if n>=2:stats.append(dict(**meta,**paired_stats(np.array([r['hva_MRR']-r['base_MRR'] for r in sub]))))
    write(a.out/'primary_summary.csv',summary);write(a.out/'paired_statistics.csv',stats)
    print('Measured seed pairs:',len(rows),'groups:',len(summary),'; review eligibility and provenance before reporting.')
if __name__=='__main__':main()
