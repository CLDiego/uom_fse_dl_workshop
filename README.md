![Workshop Banner](https://github.com/CLDiego/uom_fse_dl_workshop/blob/main/figs/banner.png)

[![Version](https://img.shields.io/badge/version-2.0-blue?logo=github)](https://github.com/CLDiego/uom_fse_dl_workshop)

# Deep Learning with PyTorch – Workshop

## Overview 📋

A hands-on, two-day introduction to deep learning with PyTorch for postgraduate researchers and staff in the Faculty of
Science and Engineering at The University of Manchester. Every session is built around **real research data** (aerodynamic
noise, heart sounds, steel defects, cracks in concrete, satellite images, industrial inspection) and current PyTorch practice.

**Dates and venue:** to be announced.

### What You'll Learn

* Core PyTorch: tensors, autograd, `Dataset`/`DataLoader`, GPUs
* Neural networks from a single neuron to multi-layer perceptrons, and why non-linearity matters
* The modern training loop: AdamW, learning-rate schedules, gradient clipping, mixed precision, early stopping, checkpoints
* Convolutional networks for image classification, built from scratch and pretrained
* Transfer learning for image segmentation (U-Net with a pretrained encoder)
* Attention, Vision Transformers and foundation models for few-shot learning and anomaly detection
* Using AI coding assistants productively, responsibly, and with verification

### How the Sessions Work

Each session has a **code-along notebook** (`SE##_CA_*.ipynb`) and a **solution notebook** (`solutions/SE##_SL_*.ipynb`).
Most cells are ready to run: read, predict, run, and change one value (🔧 **CHANGE ME**). Exercises are short (one to three
lines), each with a ✅ self-check and a collapsible solution, so nobody falls behind.

---

## Getting Started 🛠️

### ✅ Recommended Platform: [Google Colab](https://colab.research.google.com/)

Colab provides a free, GPU-enabled environment and is the **primary platform** for this workshop. No local installation is required.

#### What You Need

* A Google account
* Reliable internet connection

#### Running the Notebooks on Colab

1. Open the GitHub repo and click the **"Open in Colab"** badge at the top of any notebook, or:
   * Download the notebook locally.
   * Open [Google Colab](https://colab.research.google.com/).
   * Use **File > Upload Notebook** to load it.
2. Enable GPU: **Runtime > Change runtime type > Hardware Accelerator > GPU**
3. Run the first setup cell: it downloads the workshop helper files and installs anything missing.

📘 [Colab Tips](https://colab.research.google.com/notebooks/basic_features_overview.ipynb) | [Colab FAQ](https://research.google.com/colaboratory/faq.html)

---

### 💻 Running Locally (Optional)

> **Note:** Local setup is optional. Google Colab is strongly preferred for the workshop.

#### Requirements

* Python 3.11+
* `pip` or [`uv`](https://docs.astral.sh/uv/) (recommended for faster installs)

#### Setup Steps

**Option A – using `uv` (recommended):**

```bash
# 1. Install uv (if not already installed)
pip install uv

# 2. Clone the repository
git clone https://github.com/CLDiego/uom_fse_dl_workshop.git
cd uom_fse_dl_workshop

# 3. Create a virtual environment and install all dependencies
uv sync

# 4. Launch Jupyter
uv run jupyter notebook
```

**Option B – using `pip`:**

```bash
# 1. Clone the repository
git clone https://github.com/CLDiego/uom_fse_dl_workshop.git
cd uom_fse_dl_workshop

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\Scripts\activate         # Windows

# 3. Install the project and all dependencies (from pyproject.toml)
pip install .

# 4. Launch Jupyter
jupyter notebook
```

Then open any `SE##_CA_*.ipynb` notebook and run the first setup cell.

> **Running on the University's CSF3 cluster?** Load a GPU-enabled PyTorch module or your own environment and start Jupyter on a GPU node (never on the login node); see the [CSF3 PyTorch documentation](https://ri.itservices.manchester.ac.uk/csf3/software/applications/pytorch/).

---

## Workshop Schedule 🧠

**Before Day 1 (optional, 15 min):** [`SE00_Python_refresher.ipynb`](SE00_Python_refresher.ipynb), a NumPy and Pandas refresher. [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CLDiego/uom_fse_dl_workshop/blob/main/SE00_Python_refresher.ipynb)

### Day 1: Foundations

| Time | Session | Notebook |
| --- | --- | --- |
| 08:30 | Registration, setup and troubleshooting | |
| 09:00 – 10:00 | **SE01 PyTorch through real data**: tensors from images, signals and tables; autograd; GPUs | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CLDiego/uom_fse_dl_workshop/blob/main/SE01_CA_Intro_to_pytorch.ipynb) |
| 10:00 – 10:15 | Break | |
| 10:15 – 11:15 | **SE02 Neural networks on airfoil noise**: from linear regression to an MLP | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CLDiego/uom_fse_dl_workshop/blob/main/SE02_CA_Artificial_neural_networks.ipynb) |
| 11:15 – 12:30 | **SE03 The modern training loop**: autoencoder anomaly detection on heart sounds | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CLDiego/uom_fse_dl_workshop/blob/main/SE03_CA_Training_neural_networks.ipynb) |
| 12:30 – 13:15 | Lunch | |
| 13:15 – 14:00 | **SE07 AI-assisted coding for research**: tools, rules, prompting and verification | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CLDiego/uom_fse_dl_workshop/blob/main/SE07_CA_AI_Assisted_Coding.ipynb) |

### Day 2: Images and Modern Architectures

| Time | Session | Notebook |
| --- | --- | --- |
| 09:00 – 10:15 | **SE04 CNNs for engineering images**: steel-defect classification, MobileNet, pretrained ResNet | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CLDiego/uom_fse_dl_workshop/blob/main/SE04_CA_Convolutional_Neural_Networks.ipynb) |
| 10:15 – 10:30 | Break | |
| 10:30 – 11:45 | **SE05 Transfer learning for segmentation**: crack (or skin-lesion) segmentation with U-Net | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CLDiego/uom_fse_dl_workshop/blob/main/SE05_CA_Transfer_Learning.ipynb) |
| 11:45 – 12:30 | Lunch | |
| 12:30 – 13:45 | **SE06 Attention, ViTs and foundation models**: few-shot learning and training-free anomaly detection | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CLDiego/uom_fse_dl_workshop/blob/main/SE06_CA_Attention_and_Foundation_Models.ipynb) |
| 13:45 – 14:00 | Wrap-up: where next (CSF3, your own data), Q&A | |

> Session 07 runs on Day 1 so that assistants can be used, and verified, throughout Day 2.

---

## Learning Outcomes 🎯

By the end of the workshop you will be able to:

* Turn research data (images, signals, tables) into PyTorch tensors and data pipelines
* Build, train and evaluate MLPs, autoencoders, CNNs, U-Nets and Vision Transformers
* Apply current training practice and avoid data leakage and other common pitfalls
* Reuse pretrained and foundation models when labelled data is scarce
* Evaluate models honestly (held-out test sets, appropriate metrics, per-class results)
* Use AI coding assistants within University rules and verify what they produce

---

## Datasets 📊

| Session | Dataset | Task | Licence / terms |
| --- | --- | --- | --- |
| SE01 | ATLAS Higgs Boson Machine Learning Challenge (CERN, 2014) | tabular data pipeline | see the CERN Open Data portal |
| SE01, SE03 | HLS-CMDS heart and lung sounds (Torabi et al., 2025) | signal processing, anomaly detection | CC BY 4.0 |
| SE02, SE07 | NASA Airfoil Self-Noise (Brooks et al., 1989) | non-linear regression | CC BY 4.0 |
| SE01, SE04, SE06 | NEU-CLS steel surface defects (Northeastern University) | image classification, few-shot learning | research use |
| SE05 | DeepCrack (Liu et al., 2019) | crack segmentation | non-commercial research and education |
| SE05 (option) | ISIC 2016 skin lesions | lesion segmentation | ISIC terms of use |
| SE04 (take-home), SE06 | EuroSAT (Helber et al., 2019) | satellite land-cover classification | MIT |
| SE06 | MVTec AD (Bergmann et al., 2019) | industrial anomaly detection | CC BY-NC-SA 4.0 |

Datasets are downloaded automatically by the notebooks. Small copies of the airfoil data and two heart-sound clips are included
in `training_data/` so Day 1 does not depend on external servers.

---

## Repository Structure 📁

```
uom_fse_dl_workshop/
├── SE00_Python_refresher.ipynb   # optional pre-reading
├── SE##_CA_*.ipynb               # code-along notebooks (generated from the solutions)
├── solutions/SE##_SL_*.ipynb     # solution notebooks
├── docs/                         # handouts (AI coding cheat sheet)
├── figs/                         # figures and banners
├── slides/                       # session slides (SE01–SE07, .pptx with speaker notes)
├── training_data/                # small bundled datasets
├── tools/                        # notebook build, branch and checkpoint scripts
├── tests/                        # tests for the helper package and notebooks
└── utils/                        # helper package used by the notebooks
    ├── data/   ml/   plotting/   models.py   ai_coding.py
```

Slides are in `slides/` as PowerPoint files with speaker notes; export PDFs from PowerPoint so the deck fonts are used.

---

## Prerequisites 🔧

* Basic Python programming
* Some familiarity with NumPy and Pandas (or work through `SE00_Python_refresher.ipynb`)
* Basic machine learning ideas (training/test data, loss functions) are helpful but not required
* No PyTorch experience required

---

## Where Next? 🚀

* **Run on the University's GPUs:** the [CSF3](https://ri.itservices.manchester.ac.uk/csf3/) offers GPU nodes for research; see its [PyTorch page](https://ri.itservices.manchester.ac.uk/csf3/software/applications/pytorch/).
* **Pretrained models:** [`timm`](https://huggingface.co/docs/timm), [torchvision models](https://pytorch.org/vision/stable/models.html), [Hugging Face Hub](https://huggingface.co/models), [`segmentation_models_pytorch`](https://github.com/qubvel-org/segmentation_models.pytorch)
* **AI-assisted coding:** [cheat sheet](docs/ai_coding_cheatsheet.md) and the University's [AI guidelines](https://www.staffnet.manchester.ac.uk/ai-hub/guidelines/)

## Additional Resources 📚

* [PyTorch documentation](https://pytorch.org/docs/stable/) and [tutorials](https://pytorch.org/tutorials/)
* [Dive into Deep Learning](https://d2l.ai/) (free textbook with PyTorch code)
* [Practical Deep Learning for Coders (fast.ai)](https://course.fast.ai/)
* [CNN Explainer](https://poloclub.github.io/cnn-explainer/) (interactive)

---

## For Maintainers 🧰

The code-along notebooks are generated from the solution notebooks (`python tools/build_notebooks.py`), and development
branches are switched back to `main` with `python tools/set_branch.py main`. Run the tests with `pytest`. Catch-up
checkpoints are trained and published with `python tools/train_checkpoints.py --upload`. See [VERSIONING.md](VERSIONING.md).
