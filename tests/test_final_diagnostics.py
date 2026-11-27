import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from reproduce_diagnostics import select_indices,inverse,label,history_profile,ranks,case_records
from reproduce_diagnostics import build_histories,augment_with_inverse,build_filter_map_from_triples

def test_sampling():
 a=select_indices(7371,10000,42);assert len(a)==10000 and len(set(a))==10000
 assert np.array_equal(a[:7371],np.arange(7371));assert np.array_equal(a,select_indices(7371,10000,42));assert a.max()<14742

def test_history_exact_causality_and_inverse():
 h=build_histories(augment_with_inverse([(0,0,1,0),(0,0,1,1),(0,0,2,2),(3,0,4,1)],2))
 assert history_profile(h,0,0,1,2)==(2,1,[0,1]);assert history_profile(h,0,0,2,2)==(0,None,[])
 assert label(h,[0,0,1,2])[0]=='Repeat';assert label(h,[0,1,1,2])[0]=='Near-repeat';assert label(h,[0,1,2,2])[0]=='Novel'
 assert label(h,inverse(np.array([[0,0,1,2]]),2)[0])[0]=='Repeat'

def test_case_scores_and_ties():
 q=np.array([0,0,1,2]);h=build_histories([(0,0,0,0)]);f=build_filter_map_from_triples([q,(0,0,2,2)])
 b=np.array([.5,.5,1.,0.],np.float32);a=b.copy();a[0]=.3
 assert ranks(b,q,f)==1
 rows=case_records(b,a,[0],q,h,f,{'query_index':0});assert not any(x['candidate_id']==2 for x in rows)
 for x in rows:assert abs(x['base_score']+x['gated_residual']-x['final_score'])<1e-7
