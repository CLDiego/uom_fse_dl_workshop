# Start Your Own Project: Checklist, Model Guide & Glossary

*FSE Deep Learning Workshop — Day 2 Wrap-Up Handout*

---

## 1. When (and When NOT) to Use Deep Learning

Deep learning is not automatically the best model for every scientific dataset. Always start with the simplest defensible baseline.

| Data type & size | First model to try | When to move to Deep Learning |
|---|---|---|
| **Small–medium tabular** (< 10k rows, engineered physical features) | Linear/Ridge regression, **Gradient Boosted Trees** (`HistGradientBoosting`, XGBoost, LightGBM), Random Forest, or Gaussian Processes (if you need calibrated uncertainty) | When you need a **differentiable surrogate** (e.g. inside gradient-based optimisation / PINNs), multi-modal fusion (table + images), or have > 50k rows |
| **1-D signals / spectra** (vibration, acoustic, ECG, spectroscopy) | Classical DSP features (FFT/MFCC/wavelets) + **PCA / GBDT / SVM** | 1-D CNN or 2-D CNN on spectrograms when raw temporal/spectral patterns outperform hand-crafted features |
| **Images, < 50 labels/class** (micrographs, inspection, bio-imaging) | **Frozen foundation model** (`DINOv2` + linear probe; `PatchCore`-style memory bank; `SAM 2` for assisted labelling) | Fine-tune a pretrained CNN/U-Net once you have 100+ labels or fine pixel boundaries |
| **Images, 100–5,000 labels** | **Pretrained CNN / U-Net** (`ResNet`, `ConvNeXt`, `segmentation_models_pytorch`) with two-phase fine-tuning | Fine-tuned ViT / hierarchical Transformer (`timm`) when dataset grows (> 5k) or global context dominates |
| **Known governing PDEs + sparse measurements** | Physics-based solver / reduced-order model | Physics-Informed Neural Networks (PINNs) or Neural Operators |

---

## 2. Ten-Step Research Workflow Checklist

1. **Inspect raw data for traps first:** Check units, class imbalance, missing values and **sentinel codes** (e.g. `-999.0` in ATLAS Higgs), duplicate files, and image dimensions.
2. **Define the independent split unit *before* touching preprocessing:** Split by **patient, specimen, recording, bridge deck, or experimental run** (`GroupShuffleSplit` / `StratifiedGroupKFold`) — never split overlapping windows or adjacent image tiles across train/val/test.
3. **Fit all preprocessing on `train` only:** Scalers, imputers, PCA, and alarm thresholds must never see validation or test data.
4. **Build a fast classical baseline first:** Measure linear regression / GBDT / PCA on the exact same split so you know whether deep learning genuinely adds value.
5. **Sanity-check with "overfit one batch":** Before launching a long run, verify your model can drive loss near zero on a single mini-batch (catches shape, label, and loop bugs in 10 seconds).
6. **Train with modern defaults:** `AdamW` + LR schedule (`CosineAnnealingLR` or `OneCycleLR`) + gradient clipping + AMP (`bf16`/`fp16`) + `torch.inference_mode()` + checkpointing.
7. **Select models on validation, touch test once:** Never tune learning rates, epochs, architectures, or thresholds on the test set.
8. **Report uncertainty & failure modes:** Run **3–5 random seeds** (or k-fold CV) and report **mean ± SD**; show per-class metrics, confusion matrices, residual plots, and spatial attributions (**Grad-CAM** / attention maps) — reviewers will ask *why* your model predicts what it does.
9. **Save the reproducible artefact:** Save `state_dict`, preprocessing stats, config, `pyproject.toml`/`uv.lock` (or `pip freeze`), and git commit hash; write a standalone inference script for unseen lab data.
10. **Check governance & licences:** Respect data governance (UoM ethics/NDA/CSF3 vs. Colab), dataset licences (e.g. DeepCrack non-commercial, MVTec CC BY-NC-SA), and disclose AI-assisted coding per your School and journal policy.

---

## 3. Interdisciplinary Deep Learning Glossary

| Term | Plain-English Meaning |
|---|---|
| **Tensor** | Multi-dimensional numerical array (like a NumPy array) that can run on GPUs and track gradients for `autograd`. |
| **Autograd** | PyTorch's automatic differentiation engine: records operations in a computational graph and computes exact derivatives via `.backward()`. |
| **Epoch / Batch** | One **batch** is a small subset of samples processed together; one **epoch** is one full pass over the training set. |
| **Logit** | Raw, unnormalised output of a classifier before `sigmoid` or `softmax`. Losses like `BCEWithLogitsLoss` and `CrossEntropyLoss` expect logits directly. |
| **Data leakage** | Information from validation/test data accidentally influencing training (e.g. fitting a scaler on all data or splitting overlapping clips/crops from the same recording/specimen). |
| **Overfitting / Underfitting** | **Overfitting:** memorises training data (low train loss, high val loss). **Underfitting:** too simple or under-trained (both losses high). |
| **AdamW** | Default modern optimiser combining adaptive learning rates with **decoupled weight decay** (regularisation). |
| **LR Schedule** | Varying the learning rate during training (e.g. warm-up + cosine decay, or `OneCycleLR`) for faster, more stable convergence. |
| **AMP (`fp16` / `bf16`)** | Automatic Mixed Precision: executes most GPU tensor operations in 16-bit for ~2× speed and half memory while keeping master weights in `float32`. |
| **Translation equivariance** | A property of convolution: shifting the input image shifts the output feature map by the same amount. |
| **Skip connection** | Shortcuts passing early high-resolution features directly to later layers (prevents vanishing gradients in ResNet; preserves fine edges/cracks in U-Net). |
| **Transfer learning** | Starting from weights pretrained on a large dataset (e.g. ImageNet) rather than random weights. |
| **Discriminative LR** | Using a smaller learning rate for pretrained encoder layers and a larger learning rate for newly initialised head/decoder layers. |
| **Dice / IoU** | Overlap metrics ($0$–$1$) for imbalanced segmentation where pixel accuracy is misleading: $\text{Dice} = \frac{2|P\cap T|}{|P|+|T|}$, $\text{IoU} = \frac{|P\cap T|}{|P\cup T|}$. |
| **Grad-CAM** | Visual explanation highlighting which image regions most influenced a CNN's prediction. |
| **Self-attention** | Mechanism letting every token (word, image patch, sensor reading) weight information from every other token dynamically: $\operatorname{softmax}(QK^\top/\sqrt{d_k})V$. |
| **Vision Transformer (ViT)** | Architecture that cuts an image into fixed patches (e.g. $16\times 16$) and processes them as a token sequence with Transformer blocks. |
| **Foundation model** | Large model pretrained once at massive scale (often self-supervised, e.g. DINOv2 or SAM 2) and reused across many tasks with few or zero labels. |
| **AUROC** | Threshold-free anomaly/classification score: probability that a randomly chosen positive/defective item scores higher than a negative/normal one ($0.5$ = random, $1.0$ = perfect). |
| **Slopsquatting** | Security attack registering hallucinated package names frequently invented by AI coding assistants on PyPI. |
