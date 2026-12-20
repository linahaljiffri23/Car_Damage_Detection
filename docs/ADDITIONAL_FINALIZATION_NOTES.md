# Historical evaluation only

These notes refer to the original checkpoints. See [the matched comparison](../README.md) for the ten current runs.


The supplementary CSV files preserve the outputs of the additional checkpoint evaluation and forward-pass timing run.

## Test evaluation

`results/additional_fast_finalization/test_metrics.csv` contains the primary seed-42 checkpoints and two additional saved checkpoints. The additional M0 seed-123 checkpoint achieved mAP@0.5 of 72.46%. The additional M1 seed-123 checkpoint achieved mAP@0.5 of 39.48%, substantially below M1 seed 42, and its checkpoint file was approximately twice the size. No M2 seed-123 checkpoint was available.

The additional M1 result should not be pooled with the primary comparison or used to claim multi-seed performance until its architecture, initialization, and training provenance have been checked.

## Forward-pass timing

`results/additional_fast_finalization/forward_latency.csv` records 20 warm-up runs and 60 timed runs on an NVIDIA Tesla T4 using batch size 1 and 640 × 640 input. It measures the model forward pass only; image decoding, preprocessing, and non-maximum suppression are excluded.

This timing protocol differs from the Ultralytics validation speed values in `results/test_metrics_summary.csv`. The two measurements should be reported separately.
