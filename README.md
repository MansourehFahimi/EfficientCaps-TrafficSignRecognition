# EfficientCaps: A Lightweight Capsule Network for Robust Traffic Sign Recognition Under Real-World Degradation

**Author:** Mansoureh Fahimi | Artificial Intelligence Engineering, Bahçeşehir University

EfficientCaps investigates traffic sign classification under challenging visual conditions through a capsule-based architecture, class-aware training, adaptive inference, and capsule agreement-based reliability analysis. The classifier is trained from scratch on the original GTSRB training split with online augmentation, without training on the dedicated corrupted benchmark splits or the manually collected real-world evaluation images.

## Key results

| Evaluation | Result |
|---|---:|
| Best validation accuracy (epoch 30; augmented validation protocol) | 99.06% |
| Clean GTSRB test accuracy (12,630 images; notebook run) | **97.48%** |
| Clean GTSRB test Macro F1 | **96.53%** |
| Clean GTSRB test Weighted F1 | 97.52% |
| Mean accuracy across seven synthetic corruption splits (separate comparison run, reported) | 93.4% |
| Manual real-world degraded evaluation (13 represented classes) | 51.52% (17/33) |

The validation, final test, synthetic benchmark and manual real-world experiments are distinct evaluations. Their scores should not be interpreted as interchangeable.

## Motivation and research contributions

Traffic sign classifiers can perform well on standard benchmark data yet struggle with blur, noise, lighting variation and other real-world distortions. This project explores the combination of:

- **Efficient capsule architecture:** depthwise-separable convolutions, primary capsules and learned single-step capsule routing, rather than iterative routing.
- **Class-aware training:** weighted margin loss, balanced sampling and stronger online augmentation for ten difficult classes.
- **Degradation-aware inference:** optional sign localization, condition detection, adaptive image enhancement, test-time augmentation (TTA) and prediction disambiguation.
- **Reliability analysis:** investigation of capsule agreement as a signal associated with correct and incorrect predictions.
- **Experimental evaluation:** three development versions, four external architecture baselines, per-class metrics, confusion matrices and a reported cumulative training-component ablation.

## Architecture

```mermaid
flowchart TD
    A[48 x 48 RGB input] --> B[Convolution and depthwise-separable blocks]
    B --> C[Primary capsules]
    C --> D[Learned single-step routing]
    D --> E[43 class capsules, 16 dimensions each]
    E --> F[Capsule length scores]
    F --> G[Class prediction]
    E --> H[Reconstruction decoder - training only]
```

The backbone extracts features that are passed to the primary capsule layer. A learned routing step produces class capsules; their vector lengths determine the predicted class. A reconstruction decoder provides regularization during training.

### Adaptive inference pipeline

```mermaid
flowchart TD
    A[Input image] --> B[Optional YOLO-based localization / crop]
    B --> C[Condition detection]
    C --> D[Adaptive image enhancement]
    D --> E[Test-time augmentation when applicable]
    E --> F[EfficientCaps classifier]
    F --> G[Disambiguation and capsule agreement]
    G --> H[Prediction and reliability assessment]
```

## Dataset and experimental protocol

The supplied notebook loads the [tanganke/gtsrb dataset](https://huggingface.co/datasets/tanganke/gtsrb). Its recorded split sizes are:

| Split | Samples | Purpose |
|---|---:|---|
| Training | 23,976 | Model fitting |
| Validation | 2,664 | Checkpoint selection |
| Clean test | 12,630 | Final test evaluation |
| Synthetic corruptions | 7 × 12,630 | Corruption-specific evaluation |
| Manual real-world degraded set | 33 | Exploratory evaluation on difficult examples |

Seven synthetic corruption splits, each containing 12,630 images, were used for robustness evaluation. The split sizes in the table reflect the recorded notebook run.

### Online augmentation

The original training split is augmented on the fly using random affine transforms, color jitter, occasional grayscale conversion and Gaussian blur. For ten hard classes, a stronger augmentation branch is selected with probability 0.70, including wider affine ranges, stronger color jitter and random perspective distortion.

The model was trained from scratch on the original GTSRB training split using standard and class-aware online data augmentation. The dedicated corrupted benchmark splits and manually collected real-world degraded images were reserved for evaluation.

## Training configuration

| Setting | Value |
|---|---|
| Input resolution | 48 × 48 RGB |
| Classes | 43 |
| Batch size | 128 |
| Epochs | 30 |
| Random seed | 42 |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Scheduler | Cosine annealing |
| Margin loss parameters | m+ = 0.9, m− = 0.1, alpha = 0.5 |
| Reconstruction loss weight | 0.0005 |
| Pre-trained weights | No |

## Results

### 1. Clean benchmark test

The final notebook evaluation reports 12,312 correct and 318 incorrect predictions across 12,630 test samples.

![Training history](results/V3Results/A_training_history.png)

![Per-class F1 on the final test set](results/V3Results/C_per_class_f1.png)

- 33 of 43 classes obtained F1 ≥ 95%.
- The remaining 10 classes obtained F1 between 80% and 95%.
- No class fell below 80%; the lowest class F1 was 84.5%.

[Confusion matrix](results/V3Results/B_confusion_matrix.png) · [Best and worst classes](results/V3Results/D_best_worst_classes.png)

### 2. Synthetic corruption benchmark

These results are from a separate comparison experiment, with its own clean reference accuracy.

| Condition | EfficientCaps V3 | EfficientNet-B0 | MobileNetV2 |
|---|---:|---:|---:|
| Clean | 97.8% | 98.1% | 98.6% |
| Gaussian noise | 82.2% | 95.6% | 92.7% |
| Impulse noise | 95.3% | 95.7% | 92.5% |
| Motion blur | 96.3% | 97.5% | 96.9% |
| Contrast | 96.2% | 95.7% | 94.2% |
| Pixelation | 95.2% | 95.4% | 94.7% |
| Spatter (rain) | 93.4% | 95.5% | 93.2% |
| JPEG compression | 95.3% | 97.2% | 95.2% |
| **Mean across seven corruptions** | **93.4%** | **96.1%** | **94.2%** |

EfficientCaps performs better than MobileNetV2 on five of the seven corruption types in this comparison, but its mean accuracy is lower than both CNN baselines, particularly because of its sensitivity to Gaussian noise. The results indicate corruption-specific trade-offs rather than universal robustness superiority.

### 3. Manual real-world evaluation

The manual set contains 33 images across 13 represented traffic-sign classes. This is an exploratory stress test, not a statistically representative estimate of real-world performance.

| Version | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| V1 — Baseline | 45.5% (15/33) | 36.3% | 54.0% |
| V2 — Inference pipeline | 45.5% (15/33) | 37.3% | 54.4% |
| V3 — Improved model and pipeline | **51.5% (17/33)** | **40.3%** | **58.1%** |

![V1 vs V2 vs V3 on the manual set](results/comparisons/v1_v2_v3/1_overall.png)

### Baseline comparisons on the manual set

| Model | Accuracy |
|---|---:|
| Cireșan-style DNN (2012) | 45.5% |
| CSNN + CBAM | 48.5% |
| EfficientNet-B0 | 45.5% |
| MobileNetV2 | 48.5% |
| **EfficientCaps V3** | **51.5%** |

### 4. Capsule agreement and reliability

| Prediction outcome | Mean capsule agreement (clean final test) |
|---|---:|
| Correct | 0.585 |
| Incorrect | 0.129 |

![Capsule agreement distribution on the final test set](results/V3Results/E_capsule_agreement.png)

Higher capsule agreement was observed in correct predictions, suggesting its potential as a reliability indicator.

### 5. Cumulative training-component ablation

The original report (Table 4) records the following cumulative experiments on the manual degraded set:

| Training configuration | Real-world accuracy |
|---|---:|
| Baseline | 42.4% |
| + Weighted margin loss | 45.5% |
| + Hard-class augmentation | 48.5% |
| + Balanced sampling | 51.5% |

This is a cumulative comparison, not an isolated estimate of each component's causal effect. These ablation configurations should not be conflated with the separate V1/V2/V3 inference comparison.

## Computational efficiency

The following measurements were reported in the project report; they are not independently reproduced here.

| Metric | Reported value |
|---|---:|
| Model parameters | 14.20 M |
| FLOPs per image | 35 MFLOPs |
| Inference time | 6.01 ms/image |
| Throughput | 166.3 FPS |
| Peak inference GPU memory | 90.7 MB |

Hardware, timing methodology and the precise scope of the measured inference path should be established before comparing speed against other implementations. These figures do not establish end-to-end road-scene processing speed.

## Reproducibility and repository contents

- [Training and evaluation notebook](notebooks/EfficientCapsTrafficSign_V3.ipynb)
- [V3 configuration](configs/config_V3.json)
- [Python dependencies](requirements.txt)
- [Project report](report/EfficientCaps_Report.pdf)
- [Research poster](poster/EfficientCaps_Poster.pdf)
- [Experimental figures](results/)
- [Sample images](samples/)

This repository provides the project notebook, model configuration, experimental results, visualizations, and research documentation. Trained checkpoints and private evaluation datasets are not publicly distributed.

## Limitations and future work

### Limitations

- The real-world degraded evaluation set contains 33 images, which is relatively small for a robustness study.
- The YOLO-based sign localization stage is not specifically trained for traffic sign detection, which may reduce performance on some full road images.

### Future work

- Collect a larger degraded traffic sign benchmark for more extensive robustness evaluation.
- Improve performance on synthetic degradation benchmarks, particularly Gaussian noise and other synthetic corruptions.
- Improve the localization stage and explore smaller or faster architectures while maintaining robustness.

## Author and license

**Mansoureh Fahimi**

Copyright © 2026 Mansoureh Fahimi. All Rights Reserved.

See [LICENSE](LICENSE) for usage restrictions.
