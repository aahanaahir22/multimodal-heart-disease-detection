# Single-modality fusion benchmark

The three public datasets contain separate cohorts. The experiment measures how a shared model behaves with one modality present and compares it with the classifier from that modality's frozen encoder. The public CPU demo checks all seven nonempty input masks using generated embeddings.

```mermaid
flowchart LR
  I["One available scan"] --> E["Frozen modality encoder"]
  E --> M["LayerNorm and missing inputs"]
  M --> F["Shared fusion MLP"]
  F --> H["Modality-specific head"]
  E --> S["Standalone head"]
```

## Verified results

The frozen-encoder and original fusion run used source revision `eb75e1c250c7b4c63763a333652fd1c3e45933b0`. The matched evaluation and ablation commands were run from revision `5402afbcabfc827defcd401812f52e2297861f57`. The original fusion checkpoint was selected at epoch 3 using validation AUROC after a 30-epoch run. The held-out scores below were checked against the saved fusion evaluation and run manifest. The [aggregate results CSV](benchmarks/verified_results.csv) contains the same results without row-level predictions.

| Dataset | Test samples | Metric | Standalone, matched | Fusion | Paired difference | 95% interval |
|---|---:|---|---:|---:|---:|---|
| NIH ChestX-ray14 | 25,596 images | Mean label AUROC | Pending | 0.8159 | — | — |
| EchoNet-Dynamic | 1,277 videos | Macro one-vs-rest AUROC | 0.8060 | 0.8077 | +0.0018 | [−0.0036, +0.0073] |
| ACDC MRI | 15 cases | Macro one-vs-rest AUROC | Pending | 0.6722 | — | — |

The matched Echo analysis checked the saved split index, standalone predictions, and standalone checkpoint against their run manifest. The test predictions aligned by video ID with identical class labels. The 1,000 paired bootstrap replicates use video IDs as the grouping unit because the archived index has no separate patient identifier.

The X-ray and MRI feature archives use sequential, split-local IDs. The standalone prediction files use source record IDs. A verified crosswalk between those namespaces is required to establish a matched comparison. X-ray also needs standalone validation predictions on the same 8,000 validation cases to compare thresholded errors. The historical standalone values in the legacy reports use earlier runs and cannot fill those gaps.

### Matched routed linear-head baseline

A separate linear classifier per modality was fit on the same frozen training
rows as fusion. Validation selected the regularization setting. Each routed
test prediction corresponds to the same cache row, label, and ID as the
fusion prediction. This comparison uses new linear heads and addresses a
different question from the original standalone checkpoint comparison.

| Modality | Routed AUROC | Shared fusion AUROC | Fusion − routed |
|---|---:|---:|---:|
| X-ray | 0.8063 | 0.8159 | +0.0096 |
| Echo | 0.8109 | 0.8077 | −0.0032 |
| MRI | 0.7111 | 0.6722 | −0.0389 |

These are matched point estimates. X-ray's cache aliases do not preserve
patient grouping, so an image-level confidence interval would ignore repeated
patients. The MRI test cohort has 15 cases. The shared model merits further
testing for X-ray. For single-input Echo, the routed head offers similar
performance with less complexity. Routing is the simpler MRI default pending
a larger evaluation.

This experiment used source revision `04fc79c7e45153287fc3e3d986e689b8e8ba4170`.
See the [routed results CSV](benchmarks/routed_baseline.csv).

### Input provenance

| Modality | Split and sample checks | Dataset version evidence |
|---|---|---|
| X-ray | Original split index and encoder checkpoint verified against the training manifest during feature extraction. The original run logged no patient overlap between splits. The frozen features retain split-local aliases. | NIH ChestX-ray14 Kaggle dataset version 18613 was mounted for the feature run. |
| Echo | Saved index, standalone probabilities and encoder checkpoint verified against the run manifest. Split counts, unique video IDs, exact test membership and clinical EF-class order were checked. | EchoNet-Dynamic approved source. The run records source code and split hashes. The archive version identifier was not recorded in the run manifest. |
| MRI | Original split index and normalization stats verified during feature extraction. The original run logged no patient overlap between splits. The frozen features retain split-local aliases. | ACDC labeled 100-patient training collection with the project's 70/15/15 split. An immutable archive version was not recorded. |

### Echo error analysis

| True EF class | Cases | Standalone recall | Fusion recall | Standalone only correct | Fusion only correct |
|---|---:|---:|---:|---:|---:|
| Reduced | 160 | 48.8% | 57.5% | 0 | 14 |
| Mildly reduced | 241 | 31.5% | 22.8% | 21 | 0 |
| Normal | 876 | 87.8% | 88.8% | 4 | 13 |

Rows are true classes and columns follow reduced, mildly reduced, normal.

| True class | Standalone counts | Fusion counts |
|---|---|---|
| Reduced | 78 / 54 / 28 | 92 / 38 / 30 |
| Mildly reduced | 21 / 76 / 144 | 31 / 55 / 155 |
| Normal | 10 / 97 / 769 | 21 / 77 / 778 |

The AUROC interval includes zero. Fusion improved recall for reduced EF and classified more mildly reduced cases as normal. It also called 30 reduced cases normal, versus 28 for the standalone head. The observed recall trade-off matters more than the small increase in aggregate AUROC. Keep standalone routing as the default for this one-input setting until a deployment objective and an external cohort justify choosing a different head.

### Chest X-ray error analysis

Each threshold was selected on the same 8,000 fusion validation embeddings by maximizing per-label F1. All metrics in the table are on the full held-out test cohort.

| Finding | Positive cases | AUROC | Average precision | Threshold | Recall | Precision |
|---|---:|---:|---:|---:|---:|---:|
| Cardiomegaly | 1,069 | 0.8428 | 0.2632 | 0.1480 | 34.7% | 33.4% |
| Effusion | 4,658 | 0.7889 | 0.4432 | 0.0699 | 62.9% | 39.1% |

Cardiomegaly had higher AUROC and lower recall at its selected operating point. Its positive rate was 4.2%, compared with 18.2% for effusion, which provides context for the precision differences. Compared with the routed
head at its own validation-selected operating point, fusion improved
cardiomegaly precision (33.4% versus 29.8%) at similar recall (34.7% versus
34.4%). For effusion, fusion gained precision (39.1% versus 36.5%) and lost
recall (62.9% versus 65.5%).

### MRI error analysis

The fusion checkpoint correctly classified 5 of 15 cases. Each diagnosis had three test cases. The predicted classes covered DCM, HCM, and MINF; the model assigned no case to NOR or RV. With only three examples per class, one changed prediction moves class recall by 33 percentage points. The routed baseline correctly identified two NOR and one RV case, but missed all three HCM cases. A larger independent cohort is needed for a stable comparison.

Columns and rows follow DCM, HCM, MINF, NOR, RV.

| True diagnosis | DCM | HCM | MINF | NOR | RV |
|---|---:|---:|---:|---:|---:|
| DCM | 2 | 0 | 1 | 0 | 0 |
| HCM | 0 | 2 | 1 | 0 | 0 |
| MINF | 0 | 2 | 1 | 0 | 0 |
| NOR | 1 | 1 | 1 | 0 | 0 |
| RV | 0 | 2 | 1 | 0 | 0 |

## Missing-input ablation results

Both variants ran for 30 epochs for each of three fixed seeds (17, 42, 73).
Each run selected the checkpoint with the best validation score. Values are
held-out mean AUROC ± sample standard deviation over training seeds.

| Modality | Learned missing tokens | Zero-filled missing inputs | Mean learned − zero |
|---|---:|---:|---:|
| X-ray | 0.8032 ± 0.0110 | 0.8074 ± 0.0075 | −0.0042 |
| Echo | 0.8109 ± 0.0028 | 0.8075 ± 0.0013 | +0.0034 |
| MRI | 0.6852 ± 0.0140 | 0.6981 ± 0.0424 | −0.0130 |

Learned tokens scored higher on Echo in all three runs and lower on X-ray in two.
The MRI difference changed sign across seeds, with 15 fixed test cases.
These runs show small Echo gains on this fixed test cohort.
They provide no consistent advantage for learned tokens across modalities.
The [aggregate CSV](benchmarks/missing_input_ablation.csv) includes each paired seed difference.


## Reproduce the analyses

Install the project dependencies and a CPU PyTorch build. Run these commands from the repository root. Point the paths at authorized local files and keep row-level outputs in private storage.

Export a checkpoint's probabilities from frozen embeddings:

```bash
python -m src.fusion_experiments export \
  --cache-dir /private/features \
  --checkpoint /private/checkpoints/fusion_best.pt \
  --modality echo --split test \
  --output /private/reports/echo_fusion_test.csv
```

The cache files are `<modality>_<split>.npz` with `emb` (shape `[N, 1024]`), `label`, string `id`, and scalar `checkpoint_sha256`. ID values must match the authorized cohort index. A split-local pseudonym can be used if the same verified crosswalk is applied to every input. Never align data by position. If rebuilding the caches, freeze the original encoders and record the dataset versions, split index and checkpoint hashes before export. Use NIH ChestX-ray14, EchoNet-Dynamic, and ACDC access through their respective providers under their terms. The legacy [cloud training guide](https://github.com/aahanaahir22/multimodal-heart-disease-detection/blob/eb75e1c250c7b4c63763a333652fd1c3e45933b0/CLOUD_TRAINING.md) describes encoder preparation.

Run the paired benchmark:

```bash
python -m src.matched_benchmark \
  --modality echo \
  --cohort /private/cohorts/echo.csv \
  --standalone-test /private/reports/echo_standalone_test.csv \
  --fusion-test /private/reports/echo_fusion_test.csv \
  --output /private/reports/echo-matched
```

The cohort CSV requires `sample_id,patient_id,split`, plus `true_class` for Echo and MRI or `true_Cardiomegaly,true_Effusion` for X-ray. Use exact class order from `src/fusion_config.py`. Prediction files add `score_<class name>`. Existing standalone evaluator CSVs are also accepted. For X-ray supply both `--standalone-val` and `--fusion-val` and include the locked validation cases in the cohort CSV. Thresholds maximize validation F1 separately for each model and label. Held-out results include per-label average precision, precision and recall, or class confusion matrices and paired disagreements. The command saves aggregate CSV and JSON results and records input hashes. The default paired bootstrap samples 1,000 sets of patient clusters and skips draws with missing classes. It withholds intervals with fewer than 30 groups or fewer than 90% valid replicates.

Run the missing-input ablations using the same encoder caches, splits, validation selection rule, optimizer, epoch budget, and three fixed seeds:

```bash
python -m src.fusion_experiments ablate \
  --cache-dir /private/features \
  --output /private/reports/ablation
```

Both variants use the same model initialization and training sequence for each seed. The zero variant freezes the missing tokens at zero. The learned variant updates them during training. Cache checks enforce a consistent frozen-encoder hash across splits and disjoint sample IDs. The split manifests remain the source of truth for patient-level separation and exact dataset versions. Per-run checkpoints and aggregate CSV/JSON summaries stay in the output directory. Seed standard deviation describes retraining variation on the fixed test set. The paired bootstrap above describes sampling uncertainty for a fixed pair of models.

Run the same-cache routing comparison:

```bash
python -m src.fusion_experiments route \
  --cache-dir /private/features \
  --checkpoint /private/checkpoints/fusion_best.pt \
  --output /private/reports/routing
```

This comparator trains a separate logistic head for each modality on the same
frozen embeddings and row order as fusion. X-ray uses one binary head per label.
The validation split selects the L2 strength from `0.01, 0.1, 1.0` separately for
each modality, then the test split is scored once. Those routed heads provide
an additional matched baseline with the available cache IDs. Each original
standalone checkpoint retains its own evaluation and provenance requirements.

Run the public smoke test and alignment tests:

```bash
python -m src.temporary_fusion_demo --train
python -m src.temporary_fusion_demo
python -m unittest discover -s tests
```
