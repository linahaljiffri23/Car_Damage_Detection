# Data provenance and limitations

The dataset audit records 4,000 images arranged into 2,816 training, 810 validation, and 374 test images, with 8,740 valid bounding boxes across six CarDD classes. The project records identify a Kaggle-hosted YOLO-annotation mirror (`cardd-with-yolo-annotations-images-labels`). The supplied project files do not establish whether that mirror is covered by the official CarDD research-use permission. Obtain the dataset from an authorized source and confirm its terms before redistribution.

The held-out test split contains 374 images and 785 annotated instances. The recorded class instance counts are: dent 236, scratch 307, crack 70, glass shatter 71, lamp broken 69, and tire flat 32.

The matched comparison uses 42, 123 and 2026 for M0, M1 and M2. DS-only uses seed 42. Each run has 100 recorded epochs. The earlier single-seed comparison and incomplete historical M1 run are separate. Repeated Tesla T4 measurements cover forward passes only. These seeds vary training on one split and cannot establish transfer to a new dataset.

The original [CarDD project](https://cardd-ustc.github.io/) reports over 9,000 instances. The cause of the discrepancy with the 8,740 valid boxes in the Kaggle copy remains unknown. The local audit cannot establish equivalence to the original annotations or permission to redistribute them. This package excludes dataset photos, labels and checkpoints.
