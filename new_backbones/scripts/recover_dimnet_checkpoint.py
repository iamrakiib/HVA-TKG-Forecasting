"""Regenerate canonical DiMNet seed-0 score dumps from a saved checkpoint.

Run from Google Colab in the SAME environment that trained DiMNet.
This script never calls the DiMNet optimizer or training loop.

Usage:
 python /content/recover_dimnet_seed0.py \
  --run-dir /content/hva_new_results/runs/ICEWS14/dimnet/seed_0 \
  --data-root /content/hva_new_results/data --seed 0
"""
import argparse
import json
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--dataset', choices=('ICEWS14', 'ICEWS18', 'YAGO'), default='ICEWS14')
    opts = parser.parse_args()

    run_dir = Path(opts.run_dir).resolve()
    src = run_dir / 'dimnet_runtime' / 'src'
    checkpoint_dir = run_dir / 'dimnet_runtime' / 'model' / opts.dataset
    data_dir = Path(opts.data_root).resolve() / opts.dataset
    dump_dir = run_dir / 'score_dumps'
    ckpts = sorted(checkpoint_dir.glob('*.pth'), key=lambda p: p.stat().st_mtime)
    if not ckpts:
        raise FileNotFoundError(f'No trained checkpoint under {checkpoint_dir}')
    if not (src/'model.py').exists() or not (src/'dimnet_export_adapter.py').exists():
        raise FileNotFoundError(f'Incomplete original runtime: {src}')
    for part in ['train.txt','valid.txt','test.txt','stat.txt']:
        if not (data_dir/part).exists():
            raise FileNotFoundError(f'Canonical data missing: {data_dir/part}')

    os.environ['WANDB_MODE'] = 'disabled'
    os.environ['HVA_DATA_DIR'] = str(data_dir)
    os.environ['HVA_EXPORT_DIR'] = str(dump_dir)
    os.environ['PYTHONHASHSEED'] = str(opts.seed)
    os.chdir(src)
    sys.path.insert(0,str(src))
    # config.py parses sys.argv on import; pass the same model architecture settings
    # used by run_dimnet_canonical.py, not this recovery script's own arguments.
    sys.argv = [str(src/'main.py'), '-d', opts.dataset,
                '--seed',str(opts.seed),'--history_len','10',
                '--num_head','4','--num_ly','3','--topk','50',
                '--decay','1e-4','--gpus','0']

    import torch
    import utils
    from config import args
    from model import DiMNet
    from dimnet_export_adapter import test_hva

    ckpt = ckpts[-1]
    # Only load a checkpoint created locally from the user's own training run.
    saved = torch.load(ckpt, map_location='cpu', weights_only=False)
    original_args = saved.get('args')
    if original_args is not None:
        for key in ('dataset','history_len','num_head','num_ly','topk','input_dim'):
            expected=getattr(original_args,key,None)
            actual=getattr(args,key,None)
            if expected is not None and expected != actual:
                raise ValueError(f'Checkpoint configuration mismatch: {key}: '
                                 f'checkpoint={expected!r} recovery={actual!r}')
    print('Recovering checkpoint:',ckpt.name,'best epoch:',saved.get('epoch'),flush=True)
    print('CUDA available:',torch.cuda.is_available(),flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU is required to efficiently recover DiMNet predictions')

    device=utils.get_device(args)
    # The official DiMNet loader reads ../../data relative to the model directory.
    # Its training entrypoint changes directory to model/ICEWS14 before loading.
    os.chdir(checkpoint_dir)
    data=utils.load_data(args.dataset)
    train_graphs, valid_graphs, test_graphs = utils.generate_graph_data(
        data,data.num_nodes,data.num_rels,False,device)
    H=int(args.history_len)
    valid_list=train_graphs[-H:]+valid_graphs
    test_list=valid_list[-H:]+test_graphs
    model=DiMNet(dim=args.input_dim, num_layer=args.num_ly,
                 num_relation=data.num_rels,num_node=data.num_nodes,
                 message_func=args.message_func,aggregate_func=args.aggregate_func,
                 short_cut=args.short_cut,layer_norm=args.layer_norm,
                 activation='rrelu',history_len=args.history_len,topk=args.topk,
                 input_dropout=args.input_dropout,hidden_dropout=args.hidden_dropout,
                 feat_dropout=args.feat_dropout,num_head=args.num_head).to(device)
    # test mode restores the best saved state and writes test_scores.npy.
    print('Exporting canonical test predictions ...',flush=True)
    test_hva(model,test_list,data.num_rels,data.num_nodes,
             mode='test',model_name=str(ckpt))
    # Model now contains the same restored best checkpoint.
    print('Exporting canonical validation predictions ...',flush=True)
    test_hva(model,valid_list,data.num_rels,data.num_nodes,mode='export_valid')

    import numpy as np
    expected=({'ICEWS14':{'valid':8514,'test':7371},
               'ICEWS18':{'valid':45995,'test':49545},
               'YAGO':{'valid':19523,'test':20026}})[opts.dataset]
    for split,n in expected.items():
        score_path=dump_dir/f'{split}_scores.npy'
        query_path=dump_dir/f'{split}_queries.npy'
        scores=np.load(score_path,mmap_mode='r')
        queries=np.load(query_path,mmap_mode='r')
        if scores.shape != (n,int(data.num_nodes)) or queries.shape!=(n,4):
            raise AssertionError(f'Export shape mismatch: {split} scores={scores.shape} queries={queries.shape}')
        if not np.isfinite(scores).all():
            raise ValueError(f'Nonfinite scores in {score_path}')
        print(f'OK {split}: {scores.shape} ({score_path.stat().st_size/1e6:.1f} MB)',flush=True)

    manifest={'dataset':opts.dataset,'seed':opts.seed,'best_epoch':int(saved['epoch']),
              'checkpoint':str(ckpt),'checkpoint_selection':'Original validation MRR',
              'evaluation':'canonical original-object frozen-history',
              'score_dumps':str(dump_dir),'recovered_from_existing_checkpoint':True}
    (run_dir/'baseline_manifest.json').write_text(json.dumps(manifest,indent=2))
    print('RECOVERY SUCCESS: scores exported, checkpoint preserved. No retraining performed.',flush=True)


if __name__=='__main__':
    main()
