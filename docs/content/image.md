---
status: ready
summary: YOLO26n achieved 0.730 test mAP@0.50 and 0.579 mAP@0.50:0.95 across 25 FieldPlant classes after duplicate screening.
problem: Detect plant regions in field photographs and classify 27 disease and health classes
dataset: "[Roboflow FieldPlant](https://universe.roboflow.com/plant-disease-detection/fieldplant), 4,854 of 5,156 photographs retained after duplicate screening. Paper: [doi:10.1109/ACCESS.2023.3263042](https://doi.org/10.1109/ACCESS.2023.3263042)."
colab: "https://colab.research.google.com/drive/1mW8tB1TZM61_wQfw8NlHz4ytCpepSgh8?usp=sharing"
notebook: "https://github.com/tatkien/programming-for-ai/blob/main/image_part_assignment.ipynb"
pdf: "https://github.com/tatkien/programming-for-ai/blob/main/docs/assets/image/main.pdf"
video: "https://youtu.be/SrKEOh6OiNI"
---

## Problem and dataset

A single field photograph can show both healthy and diseased leaves. YOLO26n predicts a box and a label for each annotated region across 27 cassava, corn and tomato classes. The original [FieldPlant export](https://universe.roboflow.com/plant-disease-detection/fieldplant) contains **5,156 photographs and 8,580 boxes**.

## Duplicate screening before splitting

SHA-256 found 231 pairs of byte-identical files. We also compared 64-bit perceptual hashes (pHash), which capture coarse visual structure. The 80%, 85% and 90% thresholds recovered every exact pair and flagged 349, 142 and 87 additional pairs, respectively.

![Exact and additional pairs at each similarity threshold](assets/image/duplicate_comparison.png)

Only the **90% threshold** determined which images to keep. It allows up to six differing bits. The 318 matching pairs involved 599 files, with some files appearing in several pairs. In filename order, we kept each photograph unless it matched one already retained. This excluded **302 photographs and 504 boxes**.

We split the remaining photographs by their most frequent class using seed 42. All boxes from a photograph stayed together. Singleton majority classes stayed in training.

| Partition | Photographs | Boxes | Classes present |
| --- | ---: | ---: | ---: |
| Training | 3,398 | 5,698 | 27 |
| Validation | 728 | 1,182 | 25 |
| Test | 728 | 1,196 | 25 |
| **Total** | **4,854** | **8,076** | **27** |

## Exploratory data analysis

All 4,854 retained images were readable and all 8,076 boxes passed the annotation checks. The plots below use the training split before repetition or augmentation.

### Class imbalance and split coverage

Cassava Mosaic, Tomato Brown Spots and Corn leaf blight account for **62.8% of training boxes**. Ten classes have fewer than 20 boxes. Corn Charcoal and Tomato bacterial wilt are absent from both holdouts, so the evaluation covers 25 classes.

![Distinct training photographs and annotated boxes for each of the 27 classes](assets/image/class_distribution.png)

### Objects per image

Before repetition, 62.6% of training photographs contain one annotation, 37.4% contain several and 18.1% of all photographs in training contain at least three.

![Distribution of the number of boxes per training photograph](assets/image/leaf_counts.png)

### Where annotations appear

The central quarter of the image contains **65.7% of box centers**. The concentration is highest for corn (71.1%), followed by cassava (64.1%) and tomato (60.5%). This pattern makes predictions near the frame edges worth checking.

![Training box centers for all crops and separately for cassava, corn and tomato](assets/image/box_center_heatmap.png)

### Classes that occur together

Of the 97 training photographs with healthy tomato annotations, **89 also contain tomato blight**. Corn Healthy and Corn leaf blight occur together in 19 photographs. These mixed scenes explain why the task needs labels for individual regions.

![Tomato training examples with single, multiple, small and large annotated regions](assets/image/tomato_samples.png)

### Object scale

At a 640-pixel input size, the median resized short side of a training box is 220 pixels. Only six boxes have a short side below 32 pixels. Disease symptoms can still occupy a small part of a large annotated leaf.

## Model selection rationale

YOLO26n can locate several regions in one pass and assign a different label to each. Its 2.51 million parameters made it a compact choice for fine-tuning on one GPU.

![YOLO26 training heads and the one-to-one prediction path at inference](assets/image/yolo26_enhancements.png)

During training, the one-to-many head provides several matches per target. Progressive Loss shifts emphasis toward the one-to-one head, which returns detections without a separate non-maximum suppression step. YOLO26 also uses direct box regression and supports small targets through its label assignment strategy. See the [YOLO26 paper](https://arxiv.org/abs/2606.03748) and [Sapkota et al., Figure 4](https://arxiv.org/pdf/2509.25164#page=6).

### Augmentation and class-aware repetition

We fine-tuned the pretrained detector at 640 × 640 for **50 epochs** on a Kaggle Tesla T4. Ultralytics selected a batch size of 22 and AdamW with an initial learning rate of 0.000323. The training pipeline used horizontal and vertical flips, rotation, translation, scaling, HSV jitter, brightness and contrast adjustments, Mosaic and MixUp. Mosaic and MixUp were disabled for the final 10 epochs.

![Original training crops and illustrative augmentations for the four repetition tiers](assets/image/yolo_augmentation_preview.png)

Classes with fewer than 10, 10–19, 20–99 and at least 100 training boxes received multipliers of 4, 3, 2 and 1, respectively. Each photograph took the highest multiplier among its labels. This produced **3,765 training entries from 3,398 distinct images**. Validation and test checksums stayed unchanged.

## YOLO26n results

The selected checkpoint achieved **0.730 test mAP@0.50** and **0.579 test mAP@0.50:0.95**. The second metric averages performance over ten increasingly strict overlap thresholds.

| Metric | Validation | Test |
| --- | ---: | ---: |
| mAP@0.50 | 0.721 | 0.730 |
| mAP@0.50:0.95 | 0.566 | 0.579 |
| Precision | 0.749 | 0.678 |
| Recall | 0.637 | 0.679 |

### Training dynamics

![Training and validation losses, precision, recall and mean average precision over 50 epochs](assets/image/yolo_training_curves.png)

The blue points show individual epochs and the dotted lines show smoothed trends. Precision, recall and mAP in this chart use **validation data**. Validation mAP@0.50:0.95 rose from 0.040 at epoch 1 to 0.527 at epoch 20 and peaked at 0.568 at epoch 46. The drop in training loss at epoch 41 coincided with disabling Mosaic and MixUp for the final ten epochs.

### Per-class results on Kaggle

Among classes with similar test support, Corn leaf blight had **0.632 recall** on 244 boxes, compared with 0.816 for Tomato Brown Spots on 256 and 0.804 for Cassava Mosaic on 262. Recall also differed between Tomato healthy (0.500) and Tomato blight leaf (0.862). The [full report](assets/image/main.pdf) includes the validation and test results for every represented class.

## Limitations

- Visual similarity can group distinct photographs or miss different views of the same plant. Generalization to unseen farms remains untested.
- Corn Smut had perfect recall on two test boxes. Corn Purple Discoloration had zero recall on one. These samples are too small for stable estimates.
- A single training run cannot isolate the individual effects of duplicate screening, augmentation and image repetition.

## Conclusion

YOLO26n achieved **0.579 test mAP@0.50:0.95 across 25 represented classes**. The main priorities for further evaluation are missed corn leaf blight and healthy tomato regions, along with independent examples of the two classes absent from both holdouts.
