# History Validity Adapter (HVA)

Code supplement for **Learning Candidate-Level History Validity Correction for Temporal Knowledge Graph Forecasting**.

HVA refines frozen temporal knowledge graph forecasting scores using strictly preceding exact candidate histories, relation context and query-local ranking context. This source release covers seven forecasters: TiRGN, RE-GCN, CyGNet, CENET, TeMP, DiMNet and CountTRuCoLa, across ICEWS14, ICEWS18 and YAGO.

## Reproduction scope

The repository preserves the supplied HVA implementation, original five frozen-score integrations and later two-backbone training/inference package. It also adds input checks, a seven-backbone launcher, a no-history control, deterministic diagnostic sampling, full candidate-score extraction and paired aggregation. The release utilities were added for reproducibility; they are not evidence that they produced the previously reported numbers. Benchmark data, trained checkpoints, the original five forecaster training implementations, the final score dumps and measured result files are not bundled. Exact historical numerical reproduction requires the original experiment inputs and configurations. See [reproduction checklist](docs/REPRODUCTION_CHECKLIST.md) and [experiment coverage](docs/EXPERIMENT_COVERAGE.md).

## 1. Installation and checks

Use Python and install a hardware-compatible PyTorch build. The core tests were executed with Python 3.13, NumPy 2.3.5 and PyTorch 2.10.0 CPU. These are release-test versions, not an assertion of the original experimental environment.

```bash
python -m pip install -r requirements.txt pytest
python -m pytest -q
python -m pytest -q new_backbones/tests
```

For the two newer backbone training pipelines, use an additional environment with their required packages. See `new_backbones/upstream/DiMNet/README.md`, `new_backbones/upstream/CountTRuCoLa/requirements.txt`, and the supplied Colab notebook in `new_backbones/`. PyG and `torch_scatter` binaries must match PyTorch/CUDA. The core tests use small synthetic fixtures and do not establish benchmark accuracy.

## 2. Dataset and frozen-score inputs

Use the original chronological split files `DATA_ROOT/<dataset>/{train,valid,test,stat}.txt`. Each fact row contains integer `(subject, relation, object, timestamp)`; `stat.txt` contains entity and original relation counts. Primary evaluation uses only original object prediction queries. Use consecutive ordinal timestamp indices. To prepare data and the paired scores together, see `scripts/prepare_ordinal_snapshots.py --help`. For the original five forecasters, obtain the original source/checkpoint and export the dense full-vocabulary validation and test scores in the original split order. The legacy NPZ input contract is `scores: float32 [N,E]`, `triples: int64 [N,4]`, `entity: ['object']`. Do not insert the target, filter scores before HVA, replace missing scores with guessed values, or change score scale. Frozen-score exports must be made under the reported forecasting protocol. The release validates dimensions, IDs, chronology and query membership; it cannot infer which upstream model generated a score dump.

Dataset acquisition: https://github.com/waltbai/TKG-forecasting-datasets and https://github.com/Lee-zix/RE-GCN. Prefer the exact author-supplied split files rather than assuming a current upstream download is byte-identical. The later backbone pipeline also has a canonical dataset preparation utility (`new_backbones/scripts/prepare_dataset.py`). It normalizes timestamps and sorts by time stably; record the exact row ordering used in the diagnostic sample.

## 3. Primary seven-backbone matrix from frozen scores

Place the actual files in `SCORE_ROOT/<backbone>/<dataset>/<seed>/{valid,test}.npz`; model identifiers are `tirgn regcn cygnet cenet temp dimnet counttrucola`. Dataset identifiers are `ICEWS14 ICEWS18 YAGO`. Seeds are `0 99 12345 2026 3407`.

```bash
python scripts/make_plan.py --data-root /path/data --score-root /path/scores --out /path/plan.json
python scripts/run_experiment_matrix.py --plan /path/plan.json --output-root /path/runs --require-complete-matrix
# Add --execute to the previous command after reviewing its preview.
python scripts/summarize_primary.py --plan /path/plan.json --matrix-root /path/runs --out /path/summary --require-complete
```

This trains HVA for all 105 matched pairs (seven backbones, three datasets, five seeds), without training the forecasters themselves. The legacy NPZ runner loads score matrices into RAM. ICEWS18 can require substantial memory and storage; do not use this path on low-RAM hardware without appropriate capacity. The shared architecture is the supplied one, but different trainers or CPU/GPU tie ordering and RNG implementations can produce different results. For DiMNet/CountTRuCoLa original newer training path, use Section 4 instead of counting a convenience rerun as the same original run.

## 4. DiMNet and CountTRuCoLa native training path

From the repository root, after installing dependencies, use a separate output root for each dataset. Example:

```bash
python new_backbones/scripts/run_experiment.py --dataset ICEWS14 --models both --seeds 0,99,12345,2026,3407 --source /path/original/ICEWS14 --output-root /path/native_icews14
```

Repeat with ICEWS18 and YAGO and their exact split directories. The supplied YAGO extension is the source of this pipeline. `--source` can be omitted to attempt the canonical download; original-run equivalence must then be checked. DiMNet evaluation is adapted to frozen history and original-object prediction, as documented in the wrapper; the decoder and training architecture remain upstream. CountTRuCoLa uses its original rule learner with canonical dataset I/O and frozen histories. Its zero-filled sparse confidence vectors create ties. The native paired runner exports the manuscript strict-greater ranks and expected-uniform tie metrics. The original runner flags CountTRuCoLa and YAGO results as not automatically reportable; these flags are preserved in aggregation. Check actual protocol and tie sensitivity before scientific reporting. No pilot run is eligible for paper aggregation. Full GPU training was not executed in the release audit.

`run_hva_pair.py` uses memory-mapped NPY scores for the two newer backbones. To use existing measured new-backbone scores for controlled analyses, convert the files to legacy NPZ (additional disk/RAM required):

```bash
python scripts/convert_npy_dumps.py --dump-dir /path/native_icews14/runs/ICEWS14/dimnet/seed_0/score_dumps --out /path/scores/dimnet/ICEWS14/0
```

Use `scripts/summarize_primary.py --native-root /path/native_icews14 --native-root /path/native_icews18 --native-root /path/native_yago --plan /path/original_five_plan.json --matrix-root /path/runs --out /path/summary --require-complete` to combine non-overlapping native and legacy runs. The command refuses duplicated pairs and incomplete matrices if requested. It does not turn a source eligibility flag into proof of reportability.

## 5. Controlled comparisons, ablations and other analyses

Make a separate plan for ICEWS14 and the reported seeds, then run the matrix with `--include-controls --include-exact-recency --include-feature-ablations --execute`. The control code includes exact recency, RFS and linear correction of the four exact historical features. The full and single-feature ablations use independently fitted adapters with masked feature inputs; the added `no_history` option masks all four history features and retains the relation and ranking context. This implements a no-history conditioning control, not a recovered historical result. Match the original run's configuration before reporting comparisons. Use separate TiRGN ICEWS14 plans for `--include-dual`, `--include-budget-sensitivity`, `--include-runtime-profile` and `--include-posthoc` according to the manuscript scope. The existing posthoc launcher analyzes the input dump population only; it is not the 10K diagnostic sampler. RHVC requires the actual original broad-history coefficients via `--rhvc-params-json`; the available broad-history runner is a later reimplementation. HRI-inspired results are a deterministic standalone reference via `--include-hri`, not reconstructed five-seed HRI results. See [traceability](docs/CODE_TO_MANUSCRIPT_TRACEABILITY.md).

## 6. Reviewer-requested diagnostic population (10,000 ICEWS14 queries)

First verify the actual dataset and history group counts **without running a model**:

```bash
python scripts/reproduce_diagnostics.py --dataset ICEWS14 --data-root /path/data --backbone tirgn --seed 0 --group-only --budget 10000 --sampling-seed 42 --expect-groups 4317 3085 2598 --output /path/diagnostic_count_check
```

The `--expect-groups` values are the manuscript's targets for checking, not inputs to the sampling procedure. The script records actual computed counts and fails if they differ. It does not resample, relabel, or overwrite a discrepancy. If the actual recorded experiment differs, reconcile the actual protocol, manuscript and figures. The seed argument identifies the forecaster/adapter run; use the actual diagnostic seed, which must not be confused with the fixed sampling seed 42.

To compute group metrics and rank transitions, use original and inverse full-vocabulary score matrices from the same TiRGN checkpoint and the actual HVA checkpoint used for the diagnostic run:

```bash
python scripts/reproduce_diagnostics.py --dataset ICEWS14 --data-root /path/data --backbone tirgn --seed 0 --base-original /path/original.npz --base-inverse /path/inverse.npz --checkpoint /path/hva_adapter.pt --device cpu --budget 10000 --sampling-seed 42 --output /path/diagnostic_results
```

Use the actual run device to reproduce tie ordering. Inverse score dumps must contain actual inverse predictions, never transposed or invented original scores. Inverse NPZ may contain canonical inverse triples with `entity=['object']`, or original test triples with `entity=['subject']`. All diagnostic dumps must follow the exact original test-file row order. NPY matrices additionally require paired `--queries-original`/`--queries-inverse` files containing canonical query quadruples. This program retains all original rows, samples 2,629 inverse indices without replacement using PCG64 seed 42, and computes all metrics on that same population. It saves selected indices, query records, full-pool group counts, SHA-256 split/score/checkpoint fingerprints, per-group/age Hits@1 and rank transitions. The `--original-only` option is for a different population, not Table 10. The manuscript does not report StaleTop1; legacy diagnostics may still export it independently of training.

## 7. Reviewer-requested case records (Table 11)

Use the actual DiMNet ICEWS14 seed-0 score dump, trained HVA checkpoint and dataset:

```bash
python scripts/reproduce_diagnostics.py --dataset ICEWS14 --data-root /path/data --backbone dimnet --seed 0 --original-only --base-original /path/dimnet_test_scores.npy --queries-original /path/dimnet_test_queries.npy --checkpoint /path/hva_adapter.pt --case-query 886 0 201 334 --case-query 299 52 1 334 --output /path/case_records
```

The extractor records actual full-vocabulary filtered ranks, candidate IDs, prior exact occurrence timestamps, counts, ages (blank when undefined), staleness, original scores, gated residuals and final scores. The displayed candidates are the union of the filtered top five before/after correction plus the gold. Case query identifiers are manuscript targets to locate, not a guarantee that the resulting table reproduces the reported case. Verify the CSV against the manuscript. Missing or nonunique query identifiers cause an explicit error. For duplicated quadruples use `--case-indices` with the actual row indices. No synthetic case data are emitted as measured evidence.

## 8. Statistical and efficiency reporting

Use `scripts/summarize_primary.py` to create the primary summary and exact conditional sign-permutation Wilcoxon, paired t-test, CI and effect-size tables. `analysis/revision_tools/04_STATISTICS_AND_TABLES/` also contains original statistical tools. Preserve the original five paired seeds. Do not treat an incomplete seed group as a full reported experiment. Runtime profiling is performed by `scripts/profile_hva_runtime.py` and reports hardware, warm-up/repetition counts, timing components and the actual memory convention. Python-tracked memory is not full native memory; absolute CUDA allocation is not incremental peak memory. Runtime measurements on new hardware are new measurements, not historical replication. `scripts/plot_study_figures.py` generates plots from measured CSVs.

## 9. Source attribution and license

See the respective upstream licenses under `new_backbones/upstream/`. The author-owned HVA contribution retains the supplied MIT license. Upstream forecaster code and data must be obtained and used under their respective terms. DiMNet: https://github.com/hhdo/DiMNet ; CountTRuCoLa: https://github.com/JuliaGast/counttrucola . No upstream architecture was replaced with an imitation. Source hashes and exact release-test scope are in `docs/RELEASE_VALIDATION.json`. Before publishing, complete the author-side checklist and release actual matching artifacts or clearly disclose their absence.
