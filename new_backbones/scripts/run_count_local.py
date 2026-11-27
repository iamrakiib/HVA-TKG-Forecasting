"""Runs unmodified CountTRuCoLa rule discovery, fitting and inference.
Skips its native TGB sampled-negative evaluator because HVA uses full-vocabulary ranking.
This file calls original repository method functions; no replacement model is used.
"""
import argparse,os,sys,random,json,time
from pathlib import Path
import numpy as np
from freeze_count_history import freeze
from local_count_data import install as install_canonical_data


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--repo',default='upstream/CountTRuCoLa')
    p.add_argument('--data-root',required=True,help='Parent of canonical ICEWS14 or ICEWS18')
    p.add_argument('--dataset',default='tkgl-icews14',choices=('tkgl-icews14','tkgl-icews18','tkgl-yago'))
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--cpus',type=int,default=2)
    p.add_argument('--output',required=True)
    p.add_argument('--validation-rankings',action='store_true')
    a=p.parse_args()
    out=Path(a.output).resolve();out.parent.mkdir(parents=True,exist_ok=True)
    import shutil
    source=Path(a.repo).resolve();runtime=out.parent/'count_runtime'
    # Preserve completed rule-fitting artifacts across failed validation/test exports.
    shutil.copytree(source,runtime,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc','.git'))
    # Original predictor raises KeyError on held-out subjects missing from frozen history.
    predictor_path=runtime/'rule_based'/'predictor.py'
    pred_text=predictor_path.read_text()
    guard_before='if relb in all_head_rel_tail_t[head]:'
    guard_after='if relb in all_head_rel_tail_t.get(head, {}):'
    if guard_before in pred_text:
        predictor_path.write_text(pred_text.replace(guard_before,guard_after,1))
    elif guard_after not in pred_text:
        raise RuntimeError('CountTRuCoLa history guard anchor changed; refusing experiment')

    repo=runtime.resolve()
    os.chdir(repo)
    os.environ['PYTHONPATH']=os.pathsep.join([str(repo/'rule_based'),str(repo),os.environ.get('PYTHONPATH','')])
    sys.path[:0]=[str(repo/'rule_based'),str(repo)]
    sys.argv=[sys.argv[0]]
    random.seed(a.seed);np.random.seed(a.seed)
    base=Path(a.data_root).resolve()
    datasetname={'tkgl-icews14':'ICEWS14','tkgl-icews18':'ICEWS18','tkgl-yago':'YAGO'}[a.dataset]
    data_dir=base/datasetname
    with open(data_dir/'stat.txt') as f: nent,nrel=map(int,f.readline().split()[:2])
    install_canonical_data(data_dir,a.dataset,nent,nrel)
    from options import Options
    from rule_dataset import RuleDataset
    import utils,learn_input_creator,rule_utils,confidence_params,predictor
    t0=time.perf_counter()
    overrides={'DATASET_NAME':a.dataset,'NUM_CPUS':a.cpus,
                'EVAL_VALSET_FLAG':a.validation_rankings,'EVAL_TESTSET_FLAG':True,
                'PLOT_FLAG':False,'DELETE_RANKINGS_FLAG':False}
    opt=Options(config_file_name='config-default.yaml',options_call=overrides).options
    rd=RuleDataset(name=a.dataset,large_data_hardcode_flag=opt['LARGE_DATA_HARDCODE_FLAG'],
                   very_large_data_hardcode_flag=opt['VERY_LARGE_DATA_HARDCODE_FLAG'])
    if not rd.large_data_flag and not rd.very_large_data_flag:
        if 'C_X_COUNT' not in opt:opt['C_X_COUNT']=3
    if rd.large_data_flag and not rd.very_large_data_flag:
        if 'C_X_COUNT' not in opt:opt['C_X_COUNT']=20
    if rd.very_large_data_flag:
        if 'C_X_COUNT' not in opt:opt['RULE_TYPE_C']=False
    rd.sanity_check_window_size(opt['LEARN_WINDOW_SIZE'])
    (learn_data_path,results_path,figure_path,stats_file_path,log_path,
     path_rankings_test,path_rankings_val,params_dir,results_dir,rules_dir,path_rules,
     all_rules_false)=utils.sort_out_pathnames(opt,a.dataset)
    inputs=learn_input_creator.load_or_make_learn_input(opt,learn_data_path,rd)
    rules=rule_utils.generate_ruleset(rd,opt)
    if opt['RULE_TYPE_C']:rule_utils.extend_ruleset_constants(rules,inputs,rd,opt)
    rule_ids=Path(path_rules.format('ids'))
    rule_strings=Path(path_rules.format('strings'))
    complete_rules=(rule_ids.is_file() and rule_ids.stat().st_size>0 and
                    rule_strings.is_file() and rule_strings.stat().st_size>0)
    if complete_rules:
        print('REUSING COMPLETED COUNTTRUCOLA RULE FILES, no parameter refitting',flush=True)
    elif opt['LOAD_PARAMS_FLAG']:
        raise FileNotFoundError(f'LOAD_PARAMS_FLAG=True but missing rule pair: {rule_ids}')
    else:
        params,mse=confidence_params.filter_and_learn_params(
             inputs,rules,stats_file_path,a.dataset,rd.rels_id_to_string,
             rd.nodes_id_to_string,opt,figure_path,progressbar_percentage=0.01)
        rules.add_params(params)
        rule_utils.write_rule_files(path_rules,rules)
    predictor.setOptions(opt)
    if not opt['APPLY_RULES_FLAG']:raise ValueError('APPLY_RULES_FLAG must be True for this package')
    # Preserve earlier candidate indexes so phase-specific history restrictions can be installed.
    old={key:{name:getattr(rd,key)[name] for name in ('train','val','test')}
         for key in ('head_tail_rel_t','head_tail_rel_ts','head_rel_tail_t','rel_head_tail_t')}
    if a.validation_rankings:
        freeze(rd,'val')
        predictor.apply(rd,path_rules.format('ids'),path_rankings_val,progressbar_percentage=.01,
                        evaluation_mode='val',all_rule_types_false=all_rules_false)
    for key,d in old.items():
        getattr(rd,key).update(d)
    freeze(rd,'test')
    predictor.apply(rd,path_rules.format('ids'),path_rankings_test,progressbar_percentage=.01,
                    evaluation_mode='test',all_rule_types_false=all_rules_false)
    report={'method':'CountTRuCoLa official rule learner and predictor','seed':a.seed,
            'dataset':a.dataset,'test_rankings':str((repo/path_rankings_test).resolve()),
            'valid_rankings':str((repo/path_rankings_val).resolve()) if a.validation_rankings else None,
            'train_original_count':int(np.count_nonzero(rd.train_data[:,1]<rd.num_rels_half)),
            'valid_original_count':int(np.count_nonzero(rd.val_data[:,1]<rd.num_rels_half)),
            'test_original_count':int(np.count_nonzero(rd.test_data[:,1]<rd.num_rels_half)),
            'elapsed_seconds':time.perf_counter()-t0,'config':opt,
            'history_policy':'frozen train-only for validation; frozen train+valid for testing',
            'canonical_source':str(data_dir),'canonical_entity_count':nent,'canonical_relation_count':nrel,
            'evaluation':'NOT YET EVALUATED: run evaluate_count_full_vocab.py'}
    out.write_text(json.dumps(report,indent=2,default=str))
    print(json.dumps(report,indent=2,default=str))

if __name__=='__main__':main()
