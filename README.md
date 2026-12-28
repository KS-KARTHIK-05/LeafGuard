# LeafGuard

Plant disease classification on PlantVillage — a benchmark of five architectures,
and the single missing function call that invalidated the first version of it.

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16+-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-3-D00000?logo=keras&logoColor=white)](https://keras.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4+-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Best val accuracy](https://img.shields.io/badge/best%20val%20accuracy-0.9928-success)]()
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

</div>

**PlantVillage · 38 classes · 54,305 images · trained on an RTX 4050 Laptop (6 GB)**

**[Try the live demo](https://huggingface.co/spaces/KS-Karthik/leafguard)** · [Inference weights on Hugging Face](https://huggingface.co/KS-Karthik/leafguard)

---

## Results

All models: 80/20 split, seed 42, batch size 16, 15 frozen-backbone epochs +
10 fine-tuning epochs, full backbone unfrozen during fine-tuning.
Validation set: **10,861 images**, 38 classes.

| Model | Val accuracy | Parameters | Report |
|---|---|---|---|
| **Hybrid CNN-ViT** (2 blocks, 128-dim) | **0.9928** | 4,621,513 | [report](reports/hybrid_d2e128_full_classification_report.txt) |
| EfficientNetB0 + CBAM | 0.9913 | 4,507,947 | [report](reports/efficientnetb0_cbam_full_classification_report.txt) |
| EfficientNetB0 | 0.9903 | 4,098,249 | [report](reports/efficientnetb0_full_classification_report.txt) |
| DenseNet121 | 0.9902 | 7,076,454 | [report](reports/densenet121_full_classification_report.txt) |
| Hybrid CNN-ViT (4 blocks, 256-dim) | 0.9889 | 7,559,369 | [report](reports/hybrid_d4e256_full_classification_report.txt) |
| ResNet50 | 0.9871 | 23,665,574 | [report](reports/resnet50_full_classification_report.txt) |

![Benchmark accuracy by model](figures/benchmark.png)

The top four span 0.26 percentage points — about 28 images out of 10,861 —
from one run each. Sampling error alone is ~0.1 points and seed-to-seed
variance is larger, so **the ordering at the top is not a result**. These
figures are also chosen on the same split they are measured on; see
[Limitations](#limitations).

Two things in that table are robust, and both are below: ResNet50 finishing
last with five times the parameters of the winner, and the smaller hybrid
beating the larger one.

---

## The finding

An earlier version of this benchmark concluded that DenseNet121 was clearly
superior, beating ResNet50 by 9 points and both EfficientNet variants by more
than 50. That conclusion was wrong, and the cause was one line.

The original pipeline applied `layers.Rescaling(1./255)` inside every model
and never called the backbone's own `preprocess_input`. Each Keras backbone
ships a different one, and they disagree. On a raw pixel `(0, 127, 255)`:

```
densenet121      [-2.118   0.188    2.640 ]   scales, then normalises
resnet50         [151.061  10.221 -123.680]   BGR mean subtraction
efficientnetb0   [  0.0   127.0    255.0  ]   identity — does nothing
```

EfficientNet carries its own `Normalization` layer **inside the graph** and
expects raw `[0, 255]`. Rescaling to `[0, 1]` in front of it normalises twice,
and the internal normaliser then operates on a range it was never calibrated
for. DenseNet, whose own preprocessing starts with `x/255`, barely notices.

![Effect of correct preprocessing on each backbone](figures/preprocessing_effect.png)

So the shared pipeline handicapped each architecture by a different amount —
and the benchmark measured *tolerance to missing preprocessing*, not
architecture.

The four original architectures were re-run at the same epoch budget, batch size
and fine-tuning depth, with each backbone's own `preprocess_input` applied.
The corrected pipeline differs in other ways too — split seed 42 against 123,
stronger augmentation and early stopping — so this is not a single-variable
experiment. None of those differences moves a model by tens of points:

| Model | Original | Corrected | Change |
|---|---|---|---|
| EfficientNetB0 | 0.4133 | 0.9903 | **+57.70** |
| EfficientNetB0 + CBAM | 0.4740 | 0.9913 | **+51.73** |
| ResNet50 | 0.9037 | 0.9871 | +8.34 |
| DenseNet121 | 0.9925 | 0.9902 | −0.23 |

The damage ordering predicted from what each `preprocess_input` does — severe
for EfficientNet, moderate for ResNet, none for DenseNet — holds across three
orders of magnitude. DenseNet moved by 25 images, which is noise. Its original
score was always valid; the other three were not.

### Three ways to pool the same feature map

EfficientNetB0 produces a 7×7×1280 feature map. The three variants here differ
only in what happens next:

| Head | Val accuracy | Extra parameters over the baseline |
|---|---|---|
| Global average pooling | 0.9903 | — |
| CBAM, then global average pooling | 0.9913 | +409,698 |
| 49 tokens through 2 transformer blocks | 0.9928 | +523,264 |

Monotonic, and the whole range is 0.25 points. Learned attention over the
feature map beats plain averaging, and a small transformer beats CBAM — but
all three are close enough that a second seed could reorder them.

The hybrid also won at the shallower fine-tuning depth (0.9889 against
ResNet50's 0.9875 and CBAM's 0.9852), so it leads under both training regimes.
Those two runs share a seed and a split, so they are not independent evidence,
but winning twice is better than winning once.

**Smaller beat larger, both times.** The 2-block / 128-dim hybrid beat the
4-block / 256-dim version at full unfreeze (0.9928 vs 0.9889) and at partial
unfreeze (0.9889 vs 0.9874), with 40% fewer parameters. On 43,444 training
images the larger transformer has more to learn from scratch and no more data
to learn it from.

> Worth being precise about why this works, because it is the opposite of the
> usual framing. A Vision Transformer reading raw pixels must learn locality
> and translation equivariance from data, which is why ViTs need enormous
> pretraining sets to beat CNNs. This hybrid never pays that cost: the
> pretrained convolutional backbone supplies those priors, and the transformer
> only learns how to weight 49 already-convolutional features. It is closer to
> learned attention pooling than to a ViT.

### A second variable worth reporting

Fine-tuning depth matters more than expected. Unfreezing only the last 40
backbone layers instead of all of them costs:

| Model | Last 40 layers | Full backbone | Cost |
|---|---|---|---|
| DenseNet121 | 0.9663 | 0.9902 | −2.39 |
| EfficientNetB0 | 0.9818 | 0.9903 | −0.85 |
| EfficientNetB0 + CBAM | 0.9852 | 0.9913 | −0.61 |
| ResNet50 | 0.9875 | 0.9871 | +0.04 |

DenseNet121 has ~427 layers, so 40 is 9% of the network; ResNet50 has ~175,
where 40 is 23%. The deeper the network, the more a fixed unfreeze count
starves it. ResNet50, the largest model, gains nothing from full unfreezing —
consistent with it being the most prone to overfitting at this data scale.

---

## Error analysis

From the best model's [classification report](reports/hybrid_d2e128_full_classification_report.txt)
(accuracy 0.9928, macro F1 0.9916, weighted F1 0.9928), the five weakest classes:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Tomato — Target Spot | 0.9142 | 0.9928 | 0.9519 | 279 |
| Corn — Cercospora / Gray leaf spot | 0.9537 | 0.9537 | 0.9537 | 108 |
| Tomato — Early blight | 0.9888 | 0.9462 | 0.9670 | 186 |
| Tomato — Spider mites | 0.9875 | 0.9491 | 0.9679 | 334 |
| Corn — Northern Leaf Blight | 0.9744 | 0.9744 | 0.9744 | 195 |

![Per-class F1 for the hybrid CNN-ViT](figures/per_class_f1.png)

![Confusion matrix for the hybrid CNN-ViT](figures/confusion_matrix.png)

Every one falls into one of two clusters, and precision and recall separate
them into two distinct failure modes.

**The corn pair trade errors one-for-one.** Both classes have precision
exactly equal to recall — 0.9537 and 0.9744 — which means each loses as many
images as it gains. Working the counts back: Cercospora misses 5 of its 108
and receives 5 from elsewhere; Northern Leaf Blight misses 5 of its 195 and
receives 5. The confusion matrix confirms they are each other's source. This
pairing is well documented as hard to separate by eye on a single leaf, both
presenting as elongated grey-brown lesions tracking the veins. The model is
confused by what confuses agronomists.

**Target Spot is the opposite case — it absorbs its neighbours' mistakes.**
It recovers 99.3% of its own images, the highest recall of the five, and still
holds the lowest F1 in the dataset. The damage is entirely in precision: 26
images from other classes are predicted as Target Spot. 16 of them are Spider
mites and 4 are Early blight, so 77% of its false positives arrive from just
two neighbours. Early blight fails the other way round, a mostly-recall
problem: 10 of its 186 missed against only 2 false positives.

So the tomato cluster is not one weak class but a directed flow — Spider mites
and Early blight leak, and Target Spot catches three quarters of what they
lose. Note that this direction is only visible in the confusion matrix; the
per-class report gives the magnitude of each error but never its destination.

Worth naming what is *not* a failure mode here: rarity. Potato healthy has the
smallest support in the dataset — 25 validation images against Orange
Haunglongbing's 1,106, a 44× imbalance — and scores a perfect 1.000. Macro F1
(0.9916) trails weighted F1 (0.9928) by just 0.0012, so the rare classes are
not dragging the average.

### What Grad-CAM shows, including where it is unflattering

**The Grad-CAM figure is deliberately error-enriched and is not
representative of overall accuracy.** Across the validation set, at least one
of the three EfficientNetB0-backbone models is wrong on 184 of 10,861 images
and the three disagree on 165 — an error rate under 2%. The figure instead
selects six images spanning every combination of right and wrong, so each
model is correct on exactly three. It is chosen to show disagreement, not to
show typical behaviour.

![Grad-CAM across three models on six disagreement cases](figures/gradcam.png)

What it reveals is worth the distortion. On several panels **the attention
falls on the background rather than the leaf.** All three models light up the
area around the cherry leaf — and two of the three then misclassify it as
soybean. The hybrid classifies a bacterial-spot leaf correctly with its heat
concentrated at the left edge of the frame, entirely off the leaf: right
answer, wrong reason. On one panel the hybrid produces no positive evidence
anywhere, yet still predicts correctly.

That is not a rendering artefact. These models have partly learned the
photographic setup — the plain backdrop, the shadow, the framing — alongside
the lesions. On PlantVillage that costs nothing, because every image shares
that setup. On a field photograph it costs everything, which is the concrete
form of the limitation below.

## Method

**Dataset.** [PlantVillage](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset),
colour variant: 54,305 single-leaf images, 38 classes across 14 crop species.
Split 80/20 with seed 42 → 43,444 train / 10,861 validation.

![Sample images from the dataset](figures/sample_images.png)

**Preprocessing.** Images stay in `[0, 255]` through augmentation (random flip,
±15% rotation, ±10% zoom). The backbone's own `preprocess_input` is applied
last and is the only normalisation in the pipeline. Validation is never
augmented.

**Training.** Two stages. Stage 1 trains the classifier head on a frozen
ImageNet backbone with Adam at 1e-3 for 15 epochs. Stage 2 unfreezes the
backbone — BatchNorm layers stay frozen to keep their running statistics — and
fine-tunes with Adam at 1e-5 for 10 more. Early stopping on validation accuracy
with patience 5, restoring best weights. Mixed precision (`mixed_float16`)
throughout, with the softmax pinned to float32 since it overflows in fp16.

![Training curves across both stages](figures/training_curves.png)

**Models.** DenseNet121, ResNet50, EfficientNetB0, EfficientNetB0 with a CBAM
attention block before global pooling, and a hybrid CNN-ViT: an EfficientNetB0
backbone whose 7×7 feature map is projected by a 1×1 convolution into 49
tokens with learned position embeddings, then passed through transformer
encoder blocks and average-pooled.

Two hybrid configurations were run: 2 blocks with 128-dim embeddings and 4
heads, and 4 blocks with 256-dim embeddings and 8 heads.

> The hybrid is a **new design**, written for this study. An earlier hybrid
> existed but its code was deleted during development and its weights lost; no
> accuracy for it was ever recorded. Nothing here reconstructs it, and nothing
> in this table is claimed on its behalf.

**Split integrity.** `image_dataset_from_directory` shuffles the file list
*before* carving off the validation split, so passing `shuffle=False` to the
validation call silently slices a different list than the training call
excluded. On a controlled fixture this produced 79% train/validation overlap
with validation collapsed to a single class. `train.py` now asserts, before
any training begins, that the two splits are disjoint and that validation
covers every class, and refuses to run otherwise.

---

## Reproducing

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install "tensorflow[and-cuda]" scikit-learn matplotlib seaborn pandas

python train.py --model efficientnetb0_cbam \
  --data-dir "path/to/plantvillage dataset/color" \
  --epochs 15 --finetune-epochs 10 --batch-size 16 --unfreeze 1000
```

Results in this README were produced with Python 3.14.4, TensorFlow 2.22.1 and Keras 3.16.0. The TensorFlow and scikit-learn badges and requirements.txt give the minimum supported versions.

`--unfreeze 1000` exceeds every backbone's layer count, which unfreezes all of
them. Models: `densenet121`, `resnet50`, `efficientnetb0`,
`efficientnetb0_cbam`, `hybrid`. Use `--tag` to keep variant runs from
overwriting each other, and `--embed-dim`, `--depth` and `--heads` to configure
the hybrid.

Every run writes its own classification report, confusion matrix and history
CSV, and appends to `results.json`. **`RESULTS.md` is generated from that file
and is never edited by hand** — every figure in this README traces to it.

Stripped inference copies of the three models served by the demo are published at [KS-Karthik/leafguard](https://huggingface.co/KS-Karthik/leafguard) and served by the demo Space.

---

## Repository layout

```
train.py              reproducible trainer, one model per run
notebook.ipynb        full pipeline with evaluation, charts and Grad-CAM
results.json          single source of truth for every accuracy
RESULTS.md            benchmark table, generated from results.json
class_names.json      38 class names in training order
figures/              the eight figures used in this README
reports/              per-model classification reports, confusion matrices, histories
run_all.sh            the four CNNs, fine-tuning only the last 40 backbone layers
run_overnight.sh      the four CNNs fully unfrozen, and both hybrids at the last 40 layers
run_hybridfull.sh     the fully-unfrozen hybrid runs that produced the top result
original_study/       the original notebook and its DenseNet121 report
requirements.txt      Python dependencies for training and the notebook
LICENSE               MIT license
```

The original notebook is kept deliberately. It is where the preprocessing bug
lives, and the corrected results only mean something next to it.

---

## Limitations

**One seed per configuration.** Differences under about half a point are not
resolvable by this study. The large effects are; the podium is not.

**Validation doubles as the model-selection set.** Both `EarlyStopping` and
`ModelCheckpoint` monitor validation accuracy, so each reported figure is the
best of roughly 25 evaluations against the same images it is reported on. That
makes these numbers mildly optimistic as estimates of held-out performance.
The bias applies equally to every model, so the comparison between them stands,
but a genuinely untouched test split would score slightly lower. A three-way
train/validation/test split would fix this; this study does not have one.

**PlantVillage is a laboratory dataset.** Single leaves, plain backgrounds,
controlled lighting. 99% here does not transfer to a phone photograph of a
plant in a field with overlapping leaves, soil and harsh sun. Published work
on this dataset reports large drops under field conditions, and nothing in
this repository tests that. These are screening models, not a diagnostic tool.

![Training against validation accuracy](figures/training_vs_validation.png)

**Class imbalance is unaddressed.** No reweighting, no resampling. The 44×
support imbalance is reported rather than corrected.

---

## License

MIT covers the code in this repository. See [LICENSE](LICENSE).

Figures and example images derived from PlantVillage remain under the dataset's own licence, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

Built by **Karthik K S** · [GitHub](https://github.com/KS-KARTHIK-05) · [LinkedIn](https://www.linkedin.com/in/karthik-ks-1k/)
