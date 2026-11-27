# HVA YAGO extension: DiMNet + CountTRuCoLa, seed 0

The included Colab notebook runs **two independent YAGO seed-0 experiments**:

1. DiMNet backbone fitted on canonical YAGO training facts; extract original-object validation/test score matrices from its best checkpoint, train HVA on validation, and evaluate on test.
2. CountTRuCoLa rule learner fitted on canonical YAGO training facts; produce its original sparse rule confidences, convert them to full-vocabulary scores, train the same HVA, and evaluate on test.

## Dataset and common evaluation protocol

Source: `https://github.com/waltbai/TKG-forecasting-datasets/tree/main/YAGO`.
The ZIP includes source code and the notebook, **not the YAGO dataset**. Colab fetches it during notebook step 4. The expected split is 161,540 training quadruples, 19,523 validation, 20,026 test; 10,623 entities and 10 relations. Quadruple IDs, split membership, and fact multiplicity are retained. Original times are converted to chronological ordinal snapshots. SHA256 unordered split hashes and a dataset manifest are stored.

- Subject/object prediction: filtered **original-object** full-vocabulary ranking.
- Validation backbone history: frozen train-only. Test backbone history: frozen train+valid only. No progressing test graph in either model.
- HVA historical features use original user's exact-only HVA v3 source with the frozen analogous split history, strict previous time, 100 candidates, relation embeddings of size 16 and MLP size 64, gamma 0.1, AdamW learning rate 1e-3, CE plus 0.25 pairwise plus 1e-4 regularizer, max 12 epochs, early-stopping patience 3.
- The chronological 80/20 split of the YAGO validation set selects HVA training and development sets. TEST is never used for model fitting or early stopping.
- Seed is strictly zero. There are **no fictitious scores** or pretrained checkpoints in the package.

## Important distinction between the two backbones

DiMNet has not been empirically validated by this package on YAGO. The integration retains its model architecture and ICEWS14 settings, adapting only dataset input, seeding, and evaluation/export. This is **not** a claimed reproduction of a published DiMNet YAGO baseline.

CountTRuCoLa uses its upstream YAGO rule-hyperparameter overrides, with the original rule learner and scoring. For stability on Colab, its inference runs in single-process CPU mode rather than Ray, and a narrow guard replaces direct history indexing with an empty result when a subject has no observed historical facts. The original upstream predictor is not modified in the `upstream/` directory; a runtime copy is patched. All such changes should be disclosed in manuscript implementation details.

CountTRuCoLa scores are sparse and contain many ties. Strict-greater ranking **can make all-zero predictions look perfect**. The `pair_metrics.json` includes an expected uniform-tie MRR and Hits@K audit. Both strict and tie-adjusted figures should be examined before drawing conclusions. Raw rule confidence scores are used in HVA with no score normalization, as in the existing integration. Applicability of CE to this score scale requires empirical scrutiny.

## Run instructions

Use `HVA_YAGO_Seed0_Colab.ipynb`. Choose a T4 GPU runtime. Upload this ZIP, install matched dependencies, restart the Python session as instructed, mount Google Drive, prepare YAGO, run DiMNet, and separately run CountTRuCoLa.

The wrapper `scripts/yago_seed0_colab.py` saves successful baseline caches and checkpoints **before** HVA, and saves all HVA results after completion. On failure, it also saves existing `.pth` checkpoints or learned rule files. Backups are SHA256-checked against their source and reuse is blocked if the dataset manifest fingerprint differs.

Google Drive output: `MyDrive/HVA_YAGO_Seed0/YAGO/{dimnet,counttrucola}/seed_0/`.

Each float32 validation/test score pair is about **1.68 GB per method**, excluding checkpoints, rules and intermediate output. These files are stored first under `/content/hva_yago_seed0` and then backed up to Drive. Provide sufficient disk and Drive space. CountTRuCoLa is CPU-heavy, and a single-process run may be slow.

## Verify and interpret carefully

All local unit/syntax checks must pass. This package has **not** been subjected to a full GPU/CPU Colab run on YAGO, and running into upstream or environment issues is possible. This is an experimental extension, not a verified journal result. Even successful seed-0 gains do not establish statistical consistency or outperformance of other datasets or published benchmarks. Validation of exact source identity with the historical HVA study would additionally require the original historical raw split data and a direct hash match.

## Source references

- `upstream/DiMNet` from user supplied DiMNet official source, https://github.com/hhdo/DiMNet
- `upstream/CountTRuCoLa` from user supplied source, https://github.com/JuliaGast/counttrucola
- `hva_original/hva` from user's manuscript-aligned HVA v3 package
- YAGO forecast benchmark, https://github.com/waltbai/TKG-forecasting-datasets
