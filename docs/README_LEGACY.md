> **Historical results only.** See the [current comparison](../README.md) for the ten matched runs.

# Efficient Car Damage Detection Using YOLOv8n

## Project overview

This project evaluates three object-detection configurations for six types of vehicle damage:

- **M0 — Baseline:** YOLOv8n.
- **M1 — Attention model:** YOLOv8n with a Convolutional Block Attention Module (CBAM).
- **M2 — Efficient model:** M1 with selected 3 × 3 convolution modules replaced by depthwise and pointwise convolution operations. The converted layers were initialized using the trained M1 weights and SVD-based factorization, followed by fine-tuning.

The six detection classes are `dent`, `scratch`, `crack`, `glass shatter`, `lamp broken`, and `tire flat`.

## Repository structure

```text
notebooks/
  01_Dataset_Preparation_and_M0.ipynb
  02_M0_Resume_M1_and_M2_Construction.ipynb
  03_M2_Training_and_Final_Evaluation.ipynb
  04_Final_Test_Evaluation_and_Latency.ipynb
configs/
  M0_args.yaml
  M1_args.yaml
  M1_yolov8n_cbam.yaml
  M2_args.yaml
  M2_conversion_metadata.json
  data.example.yaml
results/
  test_metrics_summary.csv
  classwise_test_metrics.csv
  dataset_split_summary.csv
  dataset_class_distribution.csv
  corrected_computational_audit.csv
  checkpoint_storage_audit.csv
  training_curves/
  figures/
  additional_fast_finalization/
scripts/
  summarize_results.py
docs/
  DATA_PROVENANCE_AND_LIMITATIONS.md
  ADDITIONAL_FINALIZATION_NOTES.md
requirements.txt
```

## Dataset

The experiments use a YOLO-formatted CarDD dataset mirror. The recorded dataset audit contains 4,000 images:

| Split | Images | Bounding boxes |
|---|---:|---:|
| Train | 2,816 | 6,211 |
| Validation | 810 | 1,744 |
| Test | 374 | 785 |
| **Total** | **4,000** | **8,740** |

The original CarDD publication reports more than 9,000 annotations. The counts above refer to the local dataset copy used in these experiments. The supplied project files do not establish the licensing status of the mirrored dataset; obtain the dataset through an authorized source and confirm its terms before redistribution. Dataset files are not included in this repository.

## Experimental setup

The recorded training configuration was:

- Environment: Google Colab, NVIDIA Tesla T4.
- Python 3.13.18; PyTorch 2.14.1+cu130; Ultralytics 8.4.231.
- Image size: 640 × 640.
- Epochs: 100 per model.
- Batch size: 16.
- Optimizer: SGD; initial learning rate 0.01; momentum 0.937; weight decay 0.0005.
- Random seed: 42; two data-loader workers.

M0 and M1 use pretrained initialization. M2 is initialized from the trained M1 model before fine-tuning; its `pretrained: false` training flag does not indicate random initialization.

## Final test results

The following table reports the primary comparison using the complete M0, M1, and M2 runs with seed 42.

| Model | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Inference (ms/image) | Checkpoint (MB) |
|---|---:|---:|---:|---:|---:|---:|
| M0 | 73.58% | 65.61% | 69.90% | 54.22% | 3.632 | 6.196 |
| M1 | 71.62% | 66.83% | **71.05%** | **54.63%** | 3.822 | 6.080 |
| M2 | 71.93% | 63.79% | 66.26% | 50.79% | **3.477** | 7.214 |

M1 achieved the highest mAP scores. Compared with M1, M2 reduced the parameter count by approximately 43.45% and convolution MACs by approximately 38.91%, with a reduction in mAP@0.5 of approximately 4.79 percentage points. M2's serialized checkpoint is larger than M1's despite its lower parameter count.

## Computational comparison

The corrected computational audit was performed at an input size of 640 × 640 and counts Conv2d operations.

| Model | Parameters | Conv layers | Conv MACs (G) | Conv FLOPs (G) | Checkpoint (MB) |
|---|---:|---:|---:|---:|---:|
| M0 | 3,139,218 | 64 | 4.3223 | 8.6445 | 6.196 |
| M1 | 3,077,908 | 66 | 4.0442 | 8.0883 | 6.080 |
| M2 | 1,740,991 | 93 | 2.4707 | 4.9414 | 7.214 |

The MAC/FLOP values cover convolutional operations only; they are not a count of every operation in the network.

## Reproducing the experiments

1. Open the notebooks in Google Colab with a compatible GPU runtime.
2. Obtain the dataset from an authorized source and arrange it in YOLO format using the structure in `configs/data.example.yaml`.
3. Mount Google Drive and update the project and dataset paths in the notebooks to match the location of the project files in your Drive.
4. Install the dependencies listed in `requirements.txt`. Ensure that the installed PyTorch build is compatible with the Colab CUDA runtime.
5. Run the notebooks in order:
   - `01_Dataset_Preparation_and_M0.ipynb` — dataset preparation and M0 training.
   - `02_M0_Resume_M1_and_M2_Construction.ipynb` — M0 continuation, M1 construction/training, and M2 construction.
   - `03_M2_Training_and_Final_Evaluation.ipynb` — M2 training and model evaluation.
   - `04_Final_Test_Evaluation_and_Latency.ipynb` — evaluation of saved checkpoints and forward-pass latency measurement; no model training is performed.
6. Keep the test split separate from training and validation. The recorded final evaluation used image size 640, batch size 16, confidence threshold 0.001, and IoU threshold 0.7.

The notebooks retain the experiment code, but the original Google Drive paths must be updated for the user's own Drive structure. Model checkpoint files and the raw dataset are not included.

## Additional evaluation

The supplementary files in `results/additional_fast_finalization/` contain the outputs from an additional checkpoint evaluation and a repeated forward-pass timing run. They include two extra checkpoints (M0 seed 123 and M1 seed 123); an M2 seed-123 checkpoint was not available. The M1 seed-123 metrics differ substantially from the seed-42 result and should not be pooled with the primary results without first verifying the checkpoint architecture and training provenance. These supplementary runs do not constitute a complete multi-seed comparison.

The forward-pass latency benchmark used a Tesla T4, batch size 1, 640 × 640 input, 20 warm-up runs, and 60 timed runs. It measures model forward-pass time only and excludes image loading, preprocessing, and non-maximum suppression. These measurements are separate from the Ultralytics validation speed values in `test_metrics_summary.csv`.

## Limitations

- The primary comparison is based on one documented random seed (42).
- The experiments do not include a separate formal ablation study.
- The additional seed-123 runs are incomplete and are not sufficient for multi-seed statistical analysis.
- The mirrored dataset's redistribution permissions have not been verified from the supplied files.
- The recorded experiments use one dataset split and one GPU environment.
- Exact-hash duplicate checks do not rule out near-duplicate images.

## References

1. Wang et al. (2023). CarDD: A New Dataset for Vision-Based Car Damage Detection. https://doi.org/10.1109/TITS.2023.3258480
2. Redmon et al. (2016). You Only Look Once: Unified, Real-Time Object Detection. https://doi.org/10.1109/CVPR.2016.91
3. Woo et al. (2018). CBAM: Convolutional Block Attention Module. https://doi.org/10.1007/978-3-030-01234-2_1
4. Howard et al. (2017). MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications. https://arxiv.org/abs/1704.04861
5. Ramazhan et al. (2025). https://doi.org/10.3390/info16030211
6. Parihar et al. (2024). https://doi.org/10.1109/IC-SIT63503.2024.10861909
7. Hasan et al. (2025). https://doi.org/10.1002/widm.70027
8. Dalal et al. (2026). https://doi.org/10.1038/s41598-026-50925-0
9. Ultralytics. YOLOv8 Documentation. https://docs.ultralytics.com/models/yolov8/
