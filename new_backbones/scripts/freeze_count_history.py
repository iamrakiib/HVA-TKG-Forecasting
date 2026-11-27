"""Protocol-only restriction for CountTRuCoLa.

Leave the rule model unchanged, but hide validation/test factual observations
from forecasting history and time-updated rule confidence during evaluation.
The target queries (head,relation,time) remain accessible; target objects do not.
"""
from collections import defaultdict


def freeze(rd, split):
    if split not in ('val','test'):raise ValueError(split)
    allowed=rd.train_data if split=='val' else __import__('numpy').concatenate([rd.train_data,rd.val_data])
    # Predictions may still be requested for every target query. Only lookup caches
    # and cumulative statistics used as forecasting evidence are restricted.
    result_a={};result_b={}
    for h,r,o,t in allowed:
        h,r,o,t=int(h),int(r),int(o),int(t)
        result_a.setdefault(h,{}).setdefault(r,{}).setdefault(o,[]).append(t)
        result_b.setdefault(h,{}).setdefault(o,{}).setdefault(r,set()).add(t)
    for inner in result_a.values():
        for cand in inner.values():
            for seq in cand.values():seq.sort()
    rd.all_head_rel_tail_t=result_a
    rd.all_head_tail_rel_ts=result_b
    for forbidden in (('val','test') if split=='val' else ('test',)):
        rd.head_tail_rel_t[forbidden]={}
        rd.head_tail_rel_ts[forbidden]={}
        rd.head_rel_tail_t[forbidden]={}
        rd.rel_head_tail_t[forbidden]={}
    # DO NOT clear head_rel_ts[split], head_rel_t[split] or test_data:
    # those identify evaluation queries but do not provide target entities.
    return {'split':split,'allowed_historical_records':len(allowed),
            'history_policy':'no target-split factual history; train only for val, train+valid for test'}
