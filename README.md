# EzoDeer-Multi: Training and Evaluation

Reference training and evaluation code for two tasks:

- **Bounding-box detection with sex-category labels:** YOLO26n initialized with COCO-pretrained weights.
- **Semantic segmentation:** DeepLabV3+ with an ImageNet-pretrained ResNet-50 encoder.

This repository contains code only. Dataset images, annotation collections, original videos, pretrained model files, trained checkpoints, cached data and experiment outputs are not included.

## 1. Download the dataset

**EzoDeer-Multi is publicly available on Kaggle and Figshare. Download it independently from either platform using the dataset record associated with the paper.** Extract the archive before running this code. A Kaggle API key, Figshare token or other credential is not required by these scripts; downloading is performed separately by the user.

The extracted directory must have the following structure:

```text
EzoDeer-Multi/
├── README.md
├── metadata.csv
├── classes.json
├── train/
│   ├── images/*.jpg
│   ├── bbox/*.json
│   └── seg/*.json
├── val/
│   ├── images/*.jpg
│   ├── bbox/*.json
│   └── seg/*.json
└── test/
    ├── images/*.jpg
    ├── bbox/*.json
    └── seg/*.json
```

`--data-root` must point directly to this directory, not to the archive, its parent directory or a training-cache directory. The dataset can be placed anywhere; the code does not contain machine-specific paths.

| Subset | Images | Recording groups | Bounding boxes | Semantic category masks |
|---|---:|---:|---:|---:|
| Training | 1,407 | 150 | 3,473 | 1,884 |
| Validation | 214 | 36 | 648 | 321 |
| Test | 359 | 56 | 824 | 392 |
| Total | 1,980 | 242 | 4,945 | 2,597 |

Only image files are counted. `Thumbs.db`, if present, is a thumbnail cache and is ignored. Recording-group counts are derived from filename prefixes; no prefix is shared across the existing train, validation, and test partitions. No new random image split is created. Each semantic category mask is a per-image category union, not an individual deer instance.

## 2. Install dependencies

Python 3.10 or newer and an NVIDIA CUDA-capable GPU are required for the reference training recipes. Use a separate environment. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install a mutually compatible CUDA-enabled PyTorch/torchvision pair appropriate for your GPU and driver using the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/). The reference experiments used Python 3.10.20, PyTorch 2.11.0+cu128 and torchvision 0.26.0+cu128 on one NVIDIA RTX 5090 with 32 GB of memory.

Then install this package with the tasks you need:

```bash
# Both tasks:
python -m pip install -e '.[all]'

# Alternatively, install just one task:
# python -m pip install -e '.[detection]'
# python -m pip install -e '.[segmentation]'
```

`requirements.txt` provides an alternative list of application dependencies; install a compatible PyTorch/torchvision pair first. Verify GPU availability with:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

The supplied recipes use GPU 0. Batch sizes and epoch budgets reproduce the reference experiments and are defined in each task's `train.py`. Changes for another hardware configuration should be recorded alongside the resulting experiment.

## 3. Train and test bounding-box detection

Run the commands below from the repository root, replacing `/path/to/EzoDeer-Multi` with your extracted dataset location:

```bash
python train.py --task detection --data-root /path/to/EzoDeer-Multi --output outputs/bbox
python test.py --task detection --data-root /path/to/EzoDeer-Multi --output outputs/bbox
```

The training command first converts COCO bounding boxes into normalized YOLO labels and creates an aspect-preserving, lossless resized image cache. It then fine-tunes YOLO26n. `yolo26n.pt` is obtained through the official Ultralytics model-loading mechanism if not already available. To use a local initialization file:

```bash
python train.py --task detection --data-root /path/to/EzoDeer-Multi --output outputs/bbox --pretrained /path/to/yolo26n.pt
```

Reference settings: `imgsz=960`, batch size 16, AdamW, initial learning rate 0.001, weight decay 0.0005, three warm-up epochs, cosine learning-rate decay, seed 42, a maximum of 100 epochs and early-stopping patience 30. Augmentation includes mosaic, horizontal flipping, translation, scaling and HSV perturbations. Training inputs are square; evaluation uses aspect-preserving rectangular stride-padded batches. The complete settings are saved in `training_config.json` and `runs/.../args.yaml`.

The best checkpoint is selected using **validation mAP50-95**, not test performance. Testing evaluates the selected checkpoint on validation and test subsets without tuning it. Reported precision/recall/F1 are class-aware and micro-averaged at confidence 0.25 and IoU 0.50; AP metrics use a confidence floor of 0.001. Framework confidence-curve precision/recall summaries are retained separately and have a different definition. Prediction JSON boxes use resized-cache coordinates.

Key outputs:

```text
outputs/bbox/
├── training_config.json
├── platform.json
├── data_manifest.csv
├── data_summary.json
├── runs/yolo26n_960_seed42/
│   ├── weights/best.pt
│   ├── weights/last.pt
│   ├── args.yaml
│   └── results.csv
├── evaluation/{val,test}/
├── evaluation_metrics.json
├── overall_results.csv
├── test_per_class_results.csv
├── result_tables.md
└── Technical_Validation_EN.md
```

## 4. Train and test semantic segmentation

```bash
python train.py --task segmentation --data-root /path/to/EzoDeer-Multi --output outputs/semantic
python test.py --task segmentation --data-root /path/to/EzoDeer-Multi --output outputs/semantic
```

Preparation decodes the released COCO uncompressed RLE masks into mutually exclusive class maps. Background is 0, male is 1, female is 2 and unknown is 3. The released same-category masks are semantic unions, not animal-instance masks. Cross-category overlaps must already be resolved according to the released conventions: male > female > unknown. Preparation checks this and does not silently overwrite conflicting labels.

DeepLabV3+ uses a ResNet-50 encoder initialized with official PyTorch ImageNet-1K V1 weights. The default checkpoint is downloaded from the official PyTorch model host with its expected hash prefix verified. To provide a local initialization file, add `--pretrained /path/to/resnet50-0676ba61.pth` to the training command.

Images are resized to 960 × 540 using bilinear interpolation, masks use nearest-neighbor interpolation, and tensors are padded to 960 × 544. Padded label pixels use ignore value 255. The recipe uses batch size 8, AdamW, encoder/decoder learning rates 0.0001/0.001, weight decay 0.0001, one warm-up epoch, polynomial learning-rate decay, seed 42, at most 50 epochs and patience 12. The loss combines training-frequency-weighted cross-entropy and foreground soft Dice. Augmentation uses horizontal flipping and brightness/contrast perturbations.

The checkpoint is selected using **validation foreground mIoU at working resolution**. Final evaluation removes padding, bilinearly upsamples logits to each original image resolution, and applies argmax before comparison with native RLE reference masks. Main metrics are the fixed-category foreground mIoU and mean Dice over male/female/unknown. Empty-denominator per-class terms are set to zero in these means. The revised test set contains no reference unknown pixels, so unknown recognition sensitivity cannot be measured; report this limitation and consider also reporting means over reference-present categories. All-class mIoU includes background; pixel accuracy and binary deer IoU/Dice are secondary metrics. Predicted original-resolution PNG maps have pixel values 0–3. Neither task uses test-time augmentation.

Key outputs:

```text
outputs/semantic/
├── config.json
├── platform.json
├── data_manifest.csv
├── data_summary.json
├── history.csv
├── weights/best.pth
├── weights/last.pth
├── predictions/{val,test}/*.png
├── evaluation_metrics.json
├── overall_results.csv
├── test_per_class_results.csv
├── result_tables.md
├── test_prediction_examples.png
└── Technical_Validation_Semantic_EN.md
```

Additional result verification is available:

```bash
python -m ezodeer_training.segmentation.verify_results --data-root /path/to/EzoDeer-Multi --output outputs/semantic
```

## 5. Run individual stages

The convenience commands above can be replaced with explicit stages. Use the same dataset and output arguments for all stages:

```bash
python -m ezodeer_training.detection.prepare_data --data-root /path/to/EzoDeer-Multi --output outputs/bbox
python -m ezodeer_training.detection.train --data-root /path/to/EzoDeer-Multi --output outputs/bbox
python -m ezodeer_training.detection.evaluate --data-root /path/to/EzoDeer-Multi --output outputs/bbox
python -m ezodeer_training.detection.make_report --data-root /path/to/EzoDeer-Multi --output outputs/bbox
```

Replace `detection` with `segmentation` and use `outputs/semantic` for the segmentation workflow. Run `python train.py --help` or `python test.py --help` for wrapper options. Use `--skip-prepare` only when the prepared cache already exists. `--skip-report` computes evaluation metrics without producing tables/figures.

The `test.py` command expects a completed run in `--output`, including its selected model and preparation artifacts. It does not include trained models and is not a standalone test of an arbitrary unrelated checkpoint. Use a new output directory for a new training run; existing weights are protected from accidental overwrite. Never load an untrusted checkpoint.

## 6. Reference results and limitations

Fresh single-seed (seed 42) experiments were completed on the revised annotation files described above. The values below supersede results from the earlier annotation version. YOLO26n completed 70 epochs and selected epoch 40 by validation mAP50–95. DeepLabV3+ completed 44 epochs and selected epoch 32 by validation foreground mIoU.

| Model | Test metric | Revised-data result |
|---|---|---:|
| YOLO26n | mAP50 | 82.01% |
| YOLO26n | mAP50–95 | 57.56% |
| YOLO26n | Fixed-threshold micro precision / recall / F1 | 79.39% / 72.45% / 75.76% |
| DeepLabV3+ / ResNet-50 | Foreground mIoU (fixed mean over male, female, unknown) | 43.60% |
| DeepLabV3+ / ResNet-50 | Foreground mean Dice (fixed mean over male, female, unknown) | 52.72% |
| DeepLabV3+ / ResNet-50 | Binary deer IoU / Dice | 81.28% / 89.67% |
| DeepLabV3+ / ResNet-50 | Mean IoU over test-present male and female categories | 65.40% |
| DeepLabV3+ / ResNet-50 | Mean Dice over test-present male and female categories | 79.08% |

The revised test set contains 482 male and 342 female bounding boxes, with no unknown bounding boxes. Detection test mAP is therefore averaged over male and female only; unknown AP is not estimable. Unknown detections at the fixed confidence threshold still count as false positives. The test segmentation masks likewise contain zero unknown reference pixels. The fixed three-category segmentation means assign zero to the unknown term when it is unsupported, so they should be interpreted alongside male/female results and category-agnostic binary deer metrics. These support differences mean test metrics are not directly comparable to validation metrics or results from the earlier annotation version.

These experiments used one random seed and two fixed collection locations. They do not establish performance across independent training runs, unseen locations, or independent animals. The test split cannot measure unknown-category recall. Empty annotation images are retained as released and have not been independently confirmed as deer-free.

## 7. Publication and dependencies

No passwords, API tokens, raw videos, dataset files, proprietary fonts or third-party source trees are intentionally bundled. `.gitignore` excludes data, videos, local environments, outputs and model files. A file inventory and credential/path pattern check can be run before uploading:

```bash
python scripts/audit_release.py --report ../training_code_audit.json
```

This repository does not download data from Kaggle/Figshare, access their APIs, or upload/publish anything. Dataset use is governed by its published Kaggle/Figshare release terms. Dependencies retain their upstream licenses; no code license or dataset license is selected on the authors' behalf. A content audit cannot establish legal ownership or authorization.
