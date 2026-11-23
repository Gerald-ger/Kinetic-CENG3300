# Gerald_modified.ipynb: what changed vs chloe_modified.ipynb

**Measured** = full run on all 12k images (RTX 3070 Ti, 2026-11-24), or the saved notebook outputs. random / group = the two test splits (2,400 images each).

## 1. Changes

| # | Where (Chloe → Gerald) | Change | Difference |
|---|---|---|---|
| 1 | Cell 11 split → §4 | Random 80/20 split kept for comparison, plus a **group split** that keeps every augmented copy of a leaf on one side | **Measured:** test images with a copy of the same leaf in training **83.6% → 0%** |
| 2 | Cell 3 data index → §2 | Group id per source leaf (JPG UUID; PNG augmentation batch) | **Measured:** 12,000 images = only **3,595 distinct leaves**. Healthy: 437 leaves × ~6.9 copies each |
| 3 | Cell 26 report / confusion matrix → §1, §11 | Class names now follow the encoding (`Healthy=0, ESCA=1, Leaf Blight=2, Black Rot=3`) | Chloe's per-class rows were mislabelled. The real hardest pair is **ESCA ↔ Black Rot** |
| 4 | Cell 28 stacking → §10 | MLP gets scaled features. The CNN is trained once (no second 15-epoch training). Meta-learner uses out-of-fold predictions | Removes the 10-vs-15-epoch confound; **saves 1 full CNN training** (~5 min CPU) |
| 5 | Cell 26 fixed weights 0.60/0.25/0.15 → §10 | Weights tuned on the validation fold (simplex grid), never on test | **Measured** (group): tuned vote = CNN-effnet alone (weight 1.00) → 98.83%; LR stack 99.04% (+0.2 pp, p = 0.46). Neither beats `scratch_v2` (99.50%) |
| 6 | Cell 8 float32 images → §2 | uint8 at 224 px + `.npy` cache | **Measured:** RAM **4.16 GB → 1.81 GB**, and no ~8 GB peak from copies |
| 7 | Cell 11 raw 32×32 pixels → §5 | Frozen ImageNet **EfficientNetB0 embeddings** (1,280-d) + 16 Otsu lesion features | **Measured** (random / group): LogReg 80.5% → 99.8% / 99.2%, RF 81.8% → 98.3% / 96.4%, MLP 89.1% → 99.7% / 98.5% |
| 8 | Cell 15 KNN (Euclidean, 3,072-d, k=5) → §7 | StandardScaler → PCA → tuned k / weights / **cosine** distance | **Measured** (random / group): 62.9% → 79.4% / 71.3% (raw pixels + PCA), 99.3% / 94.7% (embeddings); prediction time −64% / −69% with PCA |
| 9 | No tuning → §7 | `HalvingRandomSearchCV` with grouped CV on train+val only | ~3–5× cheaper than a full grid with the same candidates |
| 10 | Cell 21 CNN (28k params, 10 epochs, no augmentation) → §9 | `scratch_v2` (BatchNorm, augmentation, early stopping, LR schedule) and **EfficientNetB0 fine-tune** + test-time augmentation. Augmentation includes rotation, so a rotated leaf no longer signals "Healthy" | **Measured:** 94.75% → **99.50%** (scratch, group), 99.50% / 98.83% (EfficientNet, random / group). Chloe's CNN re-run here: 92.88% / 90.83% |
| 11 | Otsu unused (Chloe) / mask as input (Otsu nb) → §3 | Otsu on Lab chroma → fill holes → largest object → **background removal (RGB × mask)**; 2nd Otsu on a* → lesion map | Lesions are kept instead of erased (see §3 figure) |
| 12 | Accuracy only → §6, §11 | + macro-F1, bootstrap 95% CI, McNemar test, leakage table, timing/RAM table | ±0.9 pp CI at n=2400, so differences under 1 pp are not significant |
| 13 | Housekeeping | `keras.utils.set_random_seed`, one weights file per run (`cache/weights/`), `DRY_RUN` switch, results cached so a re-run resumes | — |

## 2. Cross-check: Chloe (RGB) vs `Training with otsu.ipynb` (Otsu mask)

**Measured** (saved outputs of both notebooks, same random split):

| Model | Chloe (RGB) | Otsu nb (mask) | Δ |
|---|---|---|---|
| Logistic Regression | 80.54% | 61.58% | −18.96 |
| KNN | 62.88% | 52.71% | −10.17 |
| Random Forest | 81.75% | 70.12% | −11.63 |
| MLP | 89.08% | 73.96% | −15.12 |
| CNN | 94.75% | 83.46% | −11.29 |
| Soft vote (top 3) | 95.71% | 88.04% | −7.67 |
| Stacking | **96.88%** | 92.46% | −4.42 |

**Verdict:** Chloe's RGB version is better on all 7 models. The Otsu notebook is Chloe's pipeline with one change (`x = x_otsu`), and that change hurts because:
1. The ExG mask turns brown lesions into holes, so **the disease is removed** from the input.
2. Colour and texture are thrown away; only the leaf silhouette remains.
3. The CNN receives **unscaled 0/255** values (Chloe's gets 0–1), so part of the gap may come from that rather than from Otsu itself.
4. It has the same leakage and label-order bugs as Chloe's notebook, and it keeps both image arrays in RAM.

**Better ways to use Otsu** (all built into Gerald §3; results in section 3 below):
- Use the mask to **remove the background**, not as the image (`rgb_masked`).
- Threshold **Lab chroma** instead of ExG, and **fill holes**, so the lesions stay inside the mask.
- Use Otsu to measure lesions → `lesion16` features (lesion ratio, count, colour stats), alone or added to the embeddings.
- Scale every input the same way, and compare on the **group split**.

The comparison grid in §11 runs these side by side (raw pixels / embeddings / CNN × `rgb` / `otsu_mask` / `rgb_masked`).

## 3. Full-run results

| | Chloe (random) | Measured random | Measured group |
|---|---|---|---|
| Best single CNN | 94.75% | 99.50% (EfficientNet) | **99.50%** (scratch_v2) |
| Best ensemble | 96.88% | 99.88% (LR stack, OOF classical) | 99.04% (LR stack, meta on val) |
| KNN | 62.88% | 99.33% (embeddings; raw 63.92%) | 94.71% (embeddings; raw 61.08%) |
| Logistic Regression | 80.54% | 99.83% (embeddings; raw 81.08%) | 99.17% (embeddings; raw 76.71%) |
| Best Otsu variant | 83.46% (CNN, mask) | 75.08% (MLP, raw mask) | 99.17% (LogReg, emb + lesion16 = emb alone); CNN: rgb_masked 98.42%, mask 96.00% |

Leakage (random − group): +0.7 pp (EfficientNet, LogReg on embeddings) up to +8 pp (RF, KNN+PCA on raw pixels); Chloe's CNN +2.0 pp.
