# Gerald_modified.ipynb: what changed vs chloe_modified.ipynb

**Measured** = numbers already obtained (full 12k images, or the saved notebook outputs). **Expected** = planning estimate; fill in after the full run (desktop GPU / Colab).

## 1. Changes

| # | Where (Chloe → Gerald) | Change | Difference |
|---|---|---|---|
| 1 | Cell 11 split → §4 | Random 80/20 split kept for comparison, plus a **group split** that keeps every augmented copy of a leaf on one side | **Measured:** test images with a copy of the same leaf in training **83.6% → 0%** |
| 2 | Cell 3 data index → §2 | Group id per source leaf (JPG UUID; PNG augmentation batch) | **Measured:** 12,000 images = only **3,595 distinct leaves**. Healthy: 437 leaves × ~6.9 copies each |
| 3 | Cell 26 report / confusion matrix → §1, §11 | Class names now follow the encoding (`Healthy=0, ESCA=1, Leaf Blight=2, Black Rot=3`) | Chloe's per-class rows were mislabelled. The real hardest pair is **ESCA ↔ Black Rot** |
| 4 | Cell 28 stacking → §10 | MLP gets scaled features. The CNN is trained once (no second 15-epoch training). Meta-learner uses out-of-fold predictions | Removes the 10-vs-15-epoch confound; **saves 1 full CNN training** (~5 min CPU) |
| 5 | Cell 26 fixed weights 0.60/0.25/0.15 → §10 | Weights tuned on the validation fold (simplex grid), never on test | **Expected:** best single model + 0.3–1.0 pp |
| 6 | Cell 8 float32 images → §2 | uint8 at 224 px + `.npy` cache | **Measured:** RAM **4.16 GB → 1.81 GB**, and no ~8 GB peak from copies |
| 7 | Cell 11 raw 32×32 pixels → §5 | Frozen ImageNet **EfficientNetB0 embeddings** (1,280-d) + 16 Otsu lesion features | **Expected:** LogReg 80.5% → 96–98%, RF 81.8% → 91–95%, MLP 89.1% → 97–99% |
| 8 | Cell 15 KNN (Euclidean, 3,072-d, k=5) → §7 | StandardScaler → PCA → tuned k / weights / **cosine** distance | **Expected:** 62.9% → 70–76% (raw pixels), 93–97% (embeddings); prediction cost about −90% |
| 9 | No tuning → §7 | `HalvingRandomSearchCV` with grouped CV on train+val only | ~3–5× cheaper than a full grid with the same candidates |
| 10 | Cell 21 CNN (28k params, 10 epochs, no augmentation) → §9 | `scratch_v2` (BatchNorm, augmentation, early stopping, LR schedule) and **EfficientNetB0 fine-tune** + test-time augmentation. Augmentation includes rotation, so a rotated leaf no longer signals "Healthy" | **Expected:** 94.75% → 97–98.5% (scratch), **98.5–99.7%** (EfficientNet) |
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

**Better ways to use Otsu** (all built into Gerald §3; results pending the full run):
- Use the mask to **remove the background**, not as the image (`rgb_masked`).
- Threshold **Lab chroma** instead of ExG, and **fill holes**, so the lesions stay inside the mask.
- Use Otsu to measure lesions → `lesion16` features (lesion ratio, count, colour stats), alone or added to the embeddings.
- Scale every input the same way, and compare on the **group split**.

The comparison grid in §11 runs these side by side (raw pixels / embeddings / CNN × `rgb` / `otsu_mask` / `rgb_masked`).

## 3. To fill in after the full run

| | Chloe (random) | Measured random | Measured group |
|---|---|---|---|
| Best single CNN | 94.75% | | |
| Best ensemble | 96.88% | | |
| KNN | 62.88% | | |
| Logistic Regression | 80.54% | | |
| Best Otsu variant | 83.46% (CNN, mask) | | |
