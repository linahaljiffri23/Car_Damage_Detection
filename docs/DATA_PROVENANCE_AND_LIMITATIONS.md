# Data provenance and limitations

The dataset audit records 4,000 images arranged into 2,816 training, 810 validation, and 374 test images, with 8,740 valid bounding boxes across six CarDD classes. The training notebook references a Kaggle-hosted YOLO-annotation mirror (`cardd-with-yolo-annotations-images-labels`). The supplied project files do not establish whether that mirror is covered by the official CarDD research-use permission. Obtain the dataset from an authorized source and confirm its terms before redistribution.

The held-out test split contains 374 images and 785 annotated instances. The recorded class instance counts are: dent 236, scratch 307, crack 70, glass shatter 71, lamp broken 69, and tire flat 32.

The primary experiments use one documented random seed (42). The recorded validation speed is a single run. The supplementary forward-pass benchmark uses repeated timing on a Tesla T4, but it does not replace end-to-end inference latency. The project uses one dataset split and one GPU environment; these limitations should be considered when interpreting generalization and efficiency.
