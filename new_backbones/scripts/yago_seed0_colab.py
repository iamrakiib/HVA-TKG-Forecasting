"""Single-seed YAGO orchestration with conservative, verified Drive backup.

Scientific protocol is implemented in the existing run_dimnet_canonical,
run_count_canonical and run_hva_pair modules. This is scheduling and I/O only.
"""
from __future__ import annotations
import argparse, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
NENT, NVALID, NTEST = 10623, 19523, 20026
REQUIRED = ('valid_scores.npy', 'valid_queries.npy', 'test_scores.npy', 'test_queries.npy')


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def copy_verified(source, destination):
    source=Path(source);destination=Path(destination)
    if not source.is_file():raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.is_file() and destination.stat().st_size==source.stat().st_size:
        if sha(destination)==sha(source):
            print(f'Already verified on Drive: {destination.name}',flush=True)
            return
    shutil.copy2(source, destination)
    if (destination.stat().st_size!=source.stat().st_size or sha(destination)!=sha(source)):
        raise IOError(f'Drive backup SHA256 validation failed: {destination}')
    print(f'Verified Drive backup: {destination.name} ({source.stat().st_size/1e6:.1f} MB)',flush=True)


def dataset_identity(work):
    root=work/'data'/'YAGO'
    manifest=root/'dataset_manifest.json'
    if not manifest.is_file():
        raise FileNotFoundError(f'Prepare YAGO first: {manifest}')
    m=json.loads(manifest.read_text())
    assert m['dataset']=='YAGO'
    assert m['counts']=={'train':161540,'valid':NVALID,'test':NTEST}
    assert m['n_entity']==NENT and m['n_relation']==10
    for split in ('train','valid','test'):
        assert (root/f'{split}.txt').is_file()
    return m


def fingerprint(m):
    return hashlib.sha256(json.dumps(m['ordinal_sha256_order_insensitive'],sort_keys=True).encode()).hexdigest()


def verified_dumps(dump, ds, verbose=False):
    dump=Path(dump)
    if not all((dump/name).is_file() for name in REQUIRED):return False
    for stage,n in (('valid',NVALID),('test',NTEST)):
        scores=np.load(dump/f'{stage}_scores.npy',mmap_mode='r')
        q=np.load(dump/f'{stage}_queries.npy',mmap_mode='r')
        if scores.shape!=(n,NENT) or scores.dtype!=np.float32 or q.shape!=(n,4):
            raise ValueError(f'Invalid {stage} dump: {scores.shape} {scores.dtype} {q.shape}')
        canonical=np.loadtxt(ds/f'{stage}.txt',dtype=np.int64,ndmin=2)
        if not np.array_equal(q,canonical):
            raise ValueError(f'Predicted {stage} queries not aligned to canonical YAGO')
        if verbose:print(f'Validated {stage}: {scores.shape}',flush=True)
        del scores,q,canonical
    return True


def copy_rule_files(run, remote):
    rules=run/'count_runtime/files/rules'
    if rules.exists():
        for p in sorted(rules.glob('*ruleset-*.txt')):
            if p.stat().st_size>0:copy_verified(p,remote/'learned_rules'/p.name)


def restore_rule_files(run,remote):
    src=remote/'learned_rules'
    if not src.exists():return
    dst=run/'count_runtime/files/rules'
    dst.mkdir(parents=True,exist_ok=True)
    for p in sorted(src.glob('*ruleset-*.txt')):
        if not (dst/p.name).exists():copy_verified(p,dst/p.name)


def checkpoint_files(run,model):
    if model=='dimnet':
        return sorted((run/'dimnet_runtime/model/YAGO').glob('*.pth'))
    return []


def backup_partial(run,remote,model):
    if model=='counttrucola':
        copy_rule_files(run,remote)
    else:
        for p in checkpoint_files(run,model):
            copy_verified(p,remote/'checkpoints'/p.name)
    name='dimnet_train.log' if model=='dimnet' else 'count_train.log'
    log=run/name
    if log.is_file():copy_verified(log,remote/name)
    manifest=run/('baseline_manifest.json' if model=='dimnet' else 'count_manifest.json')
    if manifest.exists():copy_verified(manifest,remote/manifest.name)


def restore_checkpoint(run,remote):
    saved=sorted((remote/'checkpoints').glob('*.pth')) if (remote/'checkpoints').exists() else []
    dest=run/'dimnet_runtime/model/YAGO'
    if saved and not list(dest.glob('*.pth')):
        # Rebuild the exact local source adapter, then restore the completed checkpoint.
        # Never call patch_runtime if a local checkpoint already exists.
        from run_dimnet_canonical import patch_runtime, BASE
        runtime=run/'dimnet_runtime'
        patch_runtime(BASE/'upstream'/'DiMNet',runtime)
        data=run.parents[3]/'data/YAGO'  # work/runs/YAGO/dimnet/seed_0 -> work/data/YAGO
        if not data.is_dir():raise FileNotFoundError(data)
        target=runtime/'data/YAGO';target.mkdir(parents=True,exist_ok=True)
        for name in ('train.txt','valid.txt','test.txt','stat.txt','entity2id.txt','relation2id.txt'):
            shutil.copy2(data/name,target/name)
        dest.mkdir(parents=True,exist_ok=True)
        for ckpt in saved:copy_verified(ckpt,dest/ckpt.name)
        print('Restored DiMNet runtime and saved checkpoint. Backbone training will be skipped.',flush=True)


def run_logged(cmd, log, cwd):
    print('Executing:', ' '.join(map(str,cmd)),flush=True)
    result=subprocess.run(cmd,cwd=cwd)
    if result.returncode:
        if log.is_file():
            print('\nLAST 40 LOG LINES:',flush=True)
            print('\n'.join(log.read_text(errors='replace').splitlines()[-40:]),flush=True)
        raise subprocess.CalledProcessError(result.returncode,cmd)


def run(args):
    if args.seed!=0:raise ValueError('This YAGO package is explicitly scoped to seed 0')
    work=Path(args.work).resolve();drive=Path(args.drive_root).resolve()
    if not Path('/content/drive/MyDrive').is_dir() or not str(drive).startswith('/content/drive/MyDrive/'):
        raise RuntimeError('Mount Google Drive at /content/drive and use a Drive backup directory')
    work.mkdir(parents=True,exist_ok=True)
    m=dataset_identity(work);identity=fingerprint(m)
    model=args.model
    run=work/'runs/YAGO'/model/'seed_0'
    remote=drive/'YAGO'/model/'seed_0'
    run.mkdir(parents=True,exist_ok=True)
    remote.mkdir(parents=True,exist_ok=True)
    meta=remote/'source_identity.json'
    identity_info={'dataset':'YAGO','seed':0,'model':model,'dataset_fingerprint':identity,
                   'ordinal_sha256_order_insensitive':m['ordinal_sha256_order_insensitive'],
                   'validation_count':NVALID,'test_count':NTEST,'entity_count':NENT,
                   'pipeline':'frozen baseline + original exact-only HVA, topk 100, max 12 epochs'}
    if meta.exists():
        prior=json.loads(meta.read_text())
        if prior['dataset_fingerprint']!=identity or prior['model']!=model or prior['seed']!=0:
            raise ValueError('Existing Drive backup has a different YAGO split/model/seed. Refusing cache reuse.')
    else:
        meta.write_text(json.dumps(identity_info,indent=2))
    # Save dataset manifest so the exact data identity is recoverable.
    copy_verified(work/'data/YAGO/dataset_manifest.json',remote/'dataset_manifest.json')
    dump=run/'score_dumps'
    if not verified_dumps(dump,work/'data/YAGO'):
        remote_dump=remote/'score_dumps'
        if all((remote_dump/name).exists() for name in REQUIRED):
            print('Restoring saved baseline cache from Drive',flush=True)
            for name in REQUIRED:copy_verified(remote_dump/name,dump/name)
            assert verified_dumps(dump,work/'data/YAGO',True)
        else:
            print(f'No complete baseline prediction cache. Model={model}, seed=0',flush=True)
            try:
                if model=='dimnet':
                    restore_checkpoint(run,remote)
                    if checkpoint_files(run,model):
                        cmd=[sys.executable,str(HERE/'recover_dimnet_checkpoint.py'),
                             '--dataset','YAGO','--seed','0','--run-dir',str(run),
                             '--data-root',str(work/'data')]
                        print('Reusing DiMNet checkpoint: no backbone retraining',flush=True)
                    else:
                        cmd=[sys.executable,str(HERE/'run_dimnet_canonical.py'),
                             '--dataset','YAGO','--seed','0','--epochs','60',
                             '--data-root',str(work/'data'),'--out',str(run)]
                else:
                    restore_rule_files(run,remote)
                    cmd=[sys.executable,str(HERE/'run_count_canonical.py'),
                         '--dataset','YAGO','--seed','0','--cpus',str(args.count_cpus),
                         '--data-root',str(work/'data'),'--out',str(run)]
                run_logged(cmd,run/('dimnet_train.log' if model=='dimnet' else 'count_train.log'),HERE.parent)
            finally:
                backup_partial(run,remote,model)
            assert verified_dumps(dump,work/'data/YAGO',True), 'Incomplete baseline cache after training'
    print('\nBaseline dump complete. Backing up before HVA.',flush=True)
    for name in REQUIRED:copy_verified(dump/name,remote/'score_dumps'/name)
    # Save source checkpoint and manifest again if needed.
    backup_partial(run,remote,model)
    hva=run/'hva'
    metrics=hva/'pair_metrics.json'
    if not metrics.is_file() and (remote/'hva/pair_metrics.json').is_file():
        print('Restoring existing HVA results from Drive.',flush=True)
        shutil.copytree(remote/'hva',hva,dirs_exist_ok=True)
    if not metrics.is_file():
        cmd=[sys.executable,str(HERE/'run_hva_pair.py'),'--dataset','YAGO',
             '--model',model,'--seed','0','--data-root',str(work/'data'),
             '--dump-dir',str(dump),'--output',str(hva),'--topk','100',
             '--epochs','12','--device','cuda']
        run_logged(cmd,run/'hva_train.log',HERE.parent)
    if not metrics.is_file():raise FileNotFoundError('HVA did not produce pair_metrics.json')
    d=json.loads(metrics.read_text())
    if d['dataset']!='YAGO' or d['model']!=model or int(d['seed'])!=0 or d['baseline']['count']!=NTEST:
        raise AssertionError('HVA paired results provenance mismatch')
    for p in sorted(hva.rglob('*')):
        if p.is_file():copy_verified(p,remote/'hva'/p.relative_to(hva))
    print('\nCOMPLETED',model,'YAGO seed 0',flush=True)
    for name in ('MRR','Hits@1','Hits@3','Hits@10'):
        print(name,'baseline',d['baseline'][name], 'HVA',d['hva'][name], 'delta',d['delta'][name],flush=True)
    if model=='counttrucola':
        print('WARNING: sparse-rule score ties. Inspect expected_uniform_tie_MRR in pair_metrics.json',flush=True)
    print('Drive output:',remote,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',required=True,choices=('dimnet','counttrucola'))
    ap.add_argument('--seed',type=int,default=0)
    ap.add_argument('--work',default='/content/hva_yago_seed0')
    ap.add_argument('--drive-root',default='/content/drive/MyDrive/HVA_YAGO_Seed0')
    ap.add_argument('--count-cpus',type=int,default=1)
    args=ap.parse_args()
    if args.count_cpus!=1:
        raise ValueError('This tested integration uses CountTRuCoLa single-process scoring (cpus=1) to avoid Ray issues')
    run(args)
