# Accuracy–Cost Trade-offs in Compact YOLOv8n Models for Vehicle Damage Detection

**Linah Aljiffri** · Effat College of Engineering, Effat University

[Watch the video demo on Google Drive](https://drive.google.com/file/d/11bp1HapQ1klcOsizNm0E2h1cnfP3p1Lc/view?usp=sharing) · [Training and evaluation notebook](notebooks/05_Fair_Reruns_and_Analysis.ipynb) · [Test results](results/fair_reruns/test_evaluation/test_metrics_all_runs.csv) · [Repository](https://github.com/linahaljiffri23/Car_Damage_Detection)

M1 achieved the highest three-seed mean mAP@0.5 (71.12%). Its gain over M0 was 0.42 percentage points, below the two-point target. M2 reduced checkpoint size by 41.59% relative to M1, but lost 6.36 percentage points and took longer per forward pass.

The video includes a flat-tire detection from an earlier checkpoint. Its 0.89 confidence belongs to that individual detection. The tables below summarize the ten matched runs.

## Project files

| Path | Contents |
| --- | --- |
| [Matched experiments](results/fair_reruns/) | Nine main runs plus the single-seed DS-only ablation |
| [Model audit](results/fair_reruns/audits/) | Parameter counts, conversion paths and initialization checks |
| [Data provenance](docs/DATA_PROVENANCE_AND_LIMITATIONS.md) | Kaggle copy, class counts and licensing limitations |
| [Analysis scripts](scripts/) | CSV verification, paired differences and validation plots |
| [Configuration example](configs/data.example.yaml) | Local dataset paths and the six class labels |
| [Original study](docs/README_LEGACY.md) | Historical protocol and results, kept separate from the matched runs |

## Models and matched protocol

- **M0:** six-class YOLOv8n.
- **M1:** M0 plus CBAM after SPPF (65,890 additional parameters).
- **M2:** M1 with 27 selected standard 3×3 convolutions replaced by depthwise and pointwise layers, initialized via per-input-channel rank-one SVD.
- **ABLATION_DS_ONLY:** M0 with the same conversion policy (without CBAM), seed 42 only.

All three primary models use the same pretrained starting source and shared weights, 100 epochs, seeds 42/123/2026, 640×640, batch 16, SGD, lr0 0.01, momentum 0.937, weight decay 0.0005. M2 is **not** initialized from trained M1. Some trainings were interrupted/resumed; exact bitwise equivalence to uninterrupted runs is not claimed.

![Architecture](results/fair_reruns/figures/architecture.png)

## Primary held-out test results

374 images, 785 boxes. Values below are percentages; ± is sample SD in percentage points, not standard error. All ten runs completed 100 epochs. DS-only is a single-seed result, not a three-seed mean.

| Model | Seeds | Precision (%) | Recall (%) | mAP@0.5 (%) | mAP@0.5:0.95 (%) |
|---|---|---:|---:|---:|---:|
| M0 | 42, 123, 2026 | 72.12 ± 1.52 | 67.31 ± 0.67 | 70.70 ± 0.34 | 54.79 ± 0.61 |
| M1 | 42, 123, 2026 | 75.47 ± 1.39 | 66.99 ± 1.67 | 71.12 ± 0.57 | 55.30 ± 0.48 |
| M2 | 42, 123, 2026 | 67.80 ± 4.15 | 62.46 ± 3.37 | 64.76 ± 0.79 | 49.12 ± 1.38 |
| DS-only | 42 only | 63.22 | 64.55 | 64.47 | 48.51 |

### Cost (same best.pt format, MiB = 2^20 bytes)

| Model | Parameters | Mean checkpoint (MiB) | Mean per-seed median (ms) | Mean per-seed p95 (ms) |
|---|---:|---:|---:|---:|
| M0 | 3,012,018 | 5.952 | 7.758 | 9.790 |
| M1 | 3,077,908 | 6.080 | 8.165 | 11.193 |
| M2 | 1,740,991 | 3.551 | 8.463 | 10.069 |
| DS-only | 1,675,101 | 3.422 | 8.038 | 10.105 |

Latency: Tesla T4, FP32, batch 1, 640×640 input, 20 warm-ups + 60 timed forward passes per checkpoint, CUDA synchronization. The table reports arithmetic means of within-run medians and p95s, not pooled percentiles. No claim of end-to-end speed. See raw per-run latency results.

- H1 **not supported**: M1−M0 = +0.42 pp, below +2 pp target.
- H2 **partially supported**: M2 versus M1 reduces parameters by 43.44% and checkpoint size by 41.59%, but loses 6.36 pp mAP@0.5 and shows no forward-median speed advantage.
- DS-only: seed 42 mAP@0.5 = 64.47%; M2 seed 42 = 63.88%. Not a three-seed ablation.
- M2 three-seed crack/scratch AP@0.5: 28.30% / 48.92%. The first 30 logged error images contain 49 FN and 41 FP; they do not represent test-wide counts. Crack: 9 FN/3 FP; scratch: 14 FN/11 FP. Raw annotations and photos are not republished.

![Performance per class](results/fair_reruns/figures/class_ap.png)

## Historical results (do not pool with fair runs)

The first M0/M1/M2 seed-42 mAP@0.5 values were 69.90%, 71.05%, 66.26%. M0 seed 123 reached 72.46%, above M1; the old M0 seed difference of 2.56 pp exceeded the 1.15 pp attention difference. Historical M1 seed 123 reached 39.48%; it was an incomplete run and its checkpoint retained training state, size 12.016 MiB. The exact interruption cause is unknown. Old M2 was trained 100 extra epochs from trained M1, not a fair common-start comparison. Old M2 reduced parameters by 43.44% but lost 4.79 pp and its file was larger (7.214 vs 6.080 MiB). Historical M0/M1 head widths differed (80 vs 64 in the classification intermediate layers): −127,200 head parameters +65,890 CBAM = −61,310 total. New M0/M1 Detect heads have identical 752,482 parameters; only CBAM adds parameters. Historical CSV sizes called MB were computed as MiB. Historical single-pass speed is not comparable with repeated forward timing. The historical README is under docs/README_LEGACY.md.

Historical figures, configs, notebooks and CSVs in the original directories are the legacy experiment, not current claims. The primary revision lives in results/fair_reruns/.

## Reproduction and verification

1. Obtain the **official licensed CarDD dataset** and check the source and annotations. Local archive used in this study was a YOLO-formatted Kaggle copy: 2,816/810/374 images and 6,211/1,744/785 boxes. The original publication reports over 9,000 instances versus our 8,740 valid boxes; the reason is not verified. No claim that the mirror was licensed is made. Official access: https://cardd-ustc.github.io/ . Use the example configuration and your approved dataset paths.
2. Install requirements using a supported Python / PyTorch CUDA environment. Original notebook targets Ultralytics 8.4.231.
3. Open notebooks/05_Fair_Reruns_and_Analysis.ipynb in Colab, GPU runtime. Mount Drive, locate the dataset, use a separate run name for each model/seed and avoid concurrent writes to one run. Follow the sections in order. The updated notebook adds completion and architecture-preserving resume guards; the supplied training/evaluation results are not regenerated by this package. The amended resume code requires GPU validation before use.
4. After training, evaluate only complete runs using best.pt on the held-out test split; use the repeated timing and error-analysis sections. Do not count incomplete runs as completed.
5. For the supplied results, run python scripts/verify_fair_results.py to check all ten logs, initializations, architecture counts, metric aggregation and timing rows. This does not rerun models or verify predictions; it verifies exported evidence and calculations.

## Reproduce the comparisons from CSV exports

Run from the repository root with Python, pandas, NumPy, PyYAML and Matplotlib. These checks use the archived records and require no GPU.

```sh
python scripts/verify_fair_results.py
python scripts/paired_analysis.py
python scripts/plot_validation.py
```

The paired analysis subtracts values before rounding. M2 lost 7.84, 5.67 and 5.57 mAP@0.5 points relative to M1 for seeds 42, 123 and 2026. The corresponding median latency increases were 0.049, 0.409 and 0.436 ms. The 30 selected cases include five missed scratches and two missed cracks in 000042 and a false-positive crack in 000191 (confidence 0.332).

- [Paired differences](results/fair_reruns/test_evaluation/paired_differences.csv)
- [Selected error counts](results/fair_reruns/error_analysis/selected_error_counts.csv)
- [Validation curves](results/fair_reruns/figures/validation.pdf)

The script `summarize_results.py` covers historical data only. The matched experiment uses notebooks numbered 05. The original notebook is retained for comparison.

## Evidence paths

- results/fair_reruns/test_evaluation/test_metrics_all_runs.csv — every fair test result.
- results/fair_reruns/test_evaluation/three_seed_mean_std_summary.csv — primary mean/sample SD.
- results/fair_reruns/test_evaluation/forward_latency_median_p95.csv — repeated results per seed.
- results/fair_reruns/test_evaluation/classwise_test_metrics_all_runs.csv — class-level metrics.
- results/fair_reruns/audits/ — dataset and architecture audit, exact 27 conversion paths.
- results/fair_reruns/training_runs/ — results.csv and args.yaml for each of the ten runs.
- results/fair_reruns/initializations/ — construction metadata for every run.
- results/fair_reruns/error_analysis/error_cases.csv — selected M2 seed-42 errors.
- results/additional_fast_finalization/ — historical seed-123 and repeated timing.

No datasets or model weights are bundled.  Publication use requires author review, license/permission check and supervisor approval.

## Related work

CarDD: Wang et al., IEEE T-ITS (2023), doi:10.1109/TITS.2023.3258480. Ramazhan et al. (2023), doi:10.1109/ICE3IS59323.2023.10335254; enhanced YOLOv9+CBAM (2025), doi:10.3390/info16030211 (~73% mAP@0.5 on CarDD). CrashSplat (2025), arXiv:2509.23947 (76.7% box mAP@0.5, YOLO11-l). These are contextual, not matched comparisons.
