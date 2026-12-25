# Training package validation

The portable training package was used to prepare, train, evaluate and report the revised EzoDeer-Multi release. The current reference experiment used seed 42, a fresh COCO-pretrained YOLO26n initialization and a fresh ImageNet-pretrained ResNet-50 encoder. It completed 70 detection epochs (selected epoch 40) and 44 segmentation epochs (selected epoch 32). Full run artifacts and logs are retained outside this source package.

The revised data totals were 1,980 images, 4,945 bounding boxes and 2,597 semantic category regions. Source image and annotation SHA-256 hashes were rechecked across the run. Detection preparation asserted the revised box count. Segmentation predictions and confusion matrices were checked against native-resolution RLE masks. The generated manuscript tables were reproduced from saved evaluation JSON files.

The revised test set has zero unknown reference boxes and zero unknown reference pixels. Detection AP is averaged across the two test-present categories. The fixed three-category segmentation mean assigns zero to unsupported per-class terms; the report also gives male/female-only averages. Unknown test sensitivity is not measurable on this split.

No test images or labels were used to select checkpoints. Validation selected YOLO26n epoch 40 by mAP50–95 and DeepLabV3+ epoch 32 by foreground mIoU. One seed was run for each model, so between-run variation was not measured.

Packaging checks previously performed for this source package:

- Python files parsed successfully.
- Public command-line entry points displayed help successfully.
- Wrapper tests covered command routing and protection of existing runs.
- A local wheel was built without network access or installation into the existing experiment environment.
- `scripts/audit_release.py` can inventory the release and scan for credential/path patterns. The detailed audit report is stored outside this directory.

The experiment outputs and trained checkpoints are not included in this training-only package. No dataset images, videos, pretrained weights, trained checkpoints, local environments or third-party source trees are bundled.
