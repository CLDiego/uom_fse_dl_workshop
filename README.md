![Deep Learning with PyTorch, hands-on workshop](figs/banners/workshop.png)

[![Version](https://img.shields.io/badge/version-2.0-blue?logo=github)](https://github.com/CLDiego/uom_fse_dl_workshop)

# Deep Learning with PyTorch – Workshop

## Overview 📋

A hands-on, two-day introduction to deep learning with PyTorch for postgraduate researchers and staff in the Faculty of
Science and Engineering at The University of Manchester. Every session is built around **real research data** (aerodynamic
noise, heart sounds, steel defects, cracks in concrete, satellite images, industrial inspection) and current PyTorch practice.

**Dates:** Day 1 on Monday 15 February 2027 and Day 2 on Monday 22 February 2027, both 12:00 to 17:00. **Venue:** to be announced.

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
Notebooks keep the full conceptual grounding, mathematical formulations (with collapsible **📐 Mathematical Deep Dive** callouts),
and visible end-to-end pipelines so they remain thorough post-workshop references, while live delivery stays low-friction:
most cells are ready to run (read, predict, run, or tweak 🔧 **CHANGE ME**), and coding exercises are short (1–3 lines,
≤ 10 blanks per notebook), each paired with a ✅ self-check, a collapsible solution, and `utils.catch_up()` checkpoints.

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
git clone --single-branch https://github.com/CLDiego/uom_fse_dl_workshop.git
cd uom_fse_dl_workshop

# 3. Create a virtual environment and install all dependencies
uv sync

# 4. Launch Jupyter
uv run jupyter notebook
```

**Option B – using `pip`:**

```bash
# 1. Clone the repository
git clone --single-branch https://github.com/CLDiego/uom_fse_dl_workshop.git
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

**Before Day 1 (at home, about an hour):** [`SE00_CA_Python_refresher.ipynb`](SE00_CA_Python_refresher.ipynb), the pre-read. It checks your set-up and revises Python classes, NumPy, Pandas and the main ideas of machine learning. A [short self-test](https://cldiego.github.io/uom_fse_dl_workshop/sessions/pre-read.html) shows which parts you can skip. [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CLDiego/uom_fse_dl_workshop/blob/main/SE00_CA_Python_refresher.ipynb)

### Day 1 (Monday 15 February): Foundations & Responsible AI Coding

| Time | Session | Notebook |
| --- | --- | --- |
| 12:00 – 12:15 | Welcome and setup |  |
| 12:15 – 13:15 | **SE01 PyTorch through real data**: tensors from images, signals and tables; autograd; data pipelines; GPUs | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CLDiego/uom_fse_dl_workshop/blob/main/SE01_CA_Intro_to_pytorch.ipynb) |
| 13:15 – 14:15 | **SE02 Neural networks on airfoil noise**: neuron math, activation functions, non-linearity and MLPs | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CLDiego/uom_fse_dl_workshop/blob/main/SE02_CA_Artificial_neural_networks.ipynb) |
| 14:15 – 14:30 | Break |  |
| 14:30 – 15:45 | **SE03 The modern training loop**: MFCCs, leakage-free splits, AdamW, schedules, AMP and autoencoders | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CLDiego/uom_fse_dl_workshop/blob/main/SE03_CA_Training_neural_networks.ipynb) |
| 15:45 – 16:00 | Break |  |
| 16:00 – 16:45 | **SE04 AI-assisted coding for research**: UoM rules, prompting, spotting 6 DL bugs and verification tests | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CLDiego/uom_fse_dl_workshop/blob/main/SE04_CA_AI_Assisted_Coding.ipynb) |
| 16:45 – 17:00 | Q&A |  |

### Day 2 (Monday 22 February): Computer Vision, Transfer Learning & Modern Architectures

| Time | Session | Notebook |
| --- | --- | --- |
| 12:00 – 12:10 | Setup and recap |  |
| 12:10 – 13:25 | **SE05 CNNs for engineering images**: convolution math, steel-defect classification, MobileNet, pretrained ResNet-18 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CLDiego/uom_fse_dl_workshop/blob/main/SE05_CA_Convolutional_Neural_Networks.ipynb) |
| 13:25 – 13:40 | Break |  |
| 13:40 – 14:55 | **SE06 Transfer learning for segmentation**: crack (or skin-lesion) U-Net and two-phase fine-tuning | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CLDiego/uom_fse_dl_workshop/blob/main/SE06_CA_Transfer_Learning.ipynb) |
| 14:55 – 15:10 | Break |  |
| 15:10 – 16:25 | **SE07 Attention, ViTs and foundation models**: scaled dot-product attention, Vision Transformers, DINOv2 few-shot learning and training-free anomaly detection | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CLDiego/uom_fse_dl_workshop/blob/main/SE07_CA_Attention_and_Foundation_Models.ipynb) |
| 16:25 – 17:00 | Wrap-up: applying this to your own research ([checklist & glossary](docs/project_checklist_and_glossary.md)), running on CSF3 ([quickstart](docs/csf3_quickstart.md)), Q&A |  |

> SE04 runs at the end of Day 1 so participants can use, and systematically verify, AI coding assistants throughout Day 2.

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
| SE02, SE04 | NASA Airfoil Self-Noise (Brooks et al., 1989) | non-linear regression | CC BY 4.0 |
| SE01, SE05, SE07 | NEU-CLS steel surface defects (Northeastern University) | image classification, few-shot learning | research use |
| SE06 | DeepCrack (Liu et al., 2019) | crack segmentation | non-commercial research and education |
| SE06 (option) | ISIC 2016 skin lesions | lesion segmentation | ISIC terms of use |
| SE05 (take-home), SE07 | EuroSAT (Helber et al., 2019) | satellite land-cover classification | MIT |
| SE07 | MVTec AD (Bergmann et al., 2019) | industrial anomaly detection | CC BY-NC-SA 4.0 |
| SE02 (take-home alt) | UCI Concrete Compressive Strength (Yeh, 1998) & Combined Cycle Power Plant (Tüfekci, 2014) | non-linear engineering regression | CC BY 4.0 |

Datasets are downloaded automatically by the notebooks. Small copies of the airfoil data, NEU-CLS, Higgs subset, and two
heart-sound clips are included in `training_data/` so Day 1 does not depend on external servers.

SE03 looks for the heart sounds in `training_data/HLS-CMDS.zip`, then on the UCI site, and falls back to artificial sounds with a
warning. Create the ZIP once with `python -m utils.data.hls`, on a computer that can reach UCI.

---

## Repository Structure 📁

```
uom_fse_dl_workshop/
├── SE00_CA_*.ipynb               # the pre-read, to do at home
├── SE##_CA_*.ipynb               # code-along notebooks (generated from the solutions)
├── solutions/SE##_SL_*.ipynb     # solution notebooks
├── docs/                         # handouts and the authoring guide
├── figs/                         # figures and banners; src/SE##.py draws the diagrams in figs/SE##/, src/banners.py the banners
├── website/                      # workshop website; slides/SE##.pdf are the slides for participants
├── slides/src/assets/            # images and results shared by the slides and the diagrams
├── training_data/                # small bundled datasets
├── tools/                        # notebook, slide, branch and checkpoint scripts
├── tests/                        # tests for the helper package and notebooks
└── utils/                        # helper package used by the notebooks
    ├── data/   ml/   plotting/   models.py   ai_coding.py
```

To change notebooks or diagrams, start with the [authoring guide](docs/authoring.md). Notebooks marked `code_along` in their metadata follow one standard: *Type* cells (3 to 8 lines, written live), *Run* cells
(15 lines at most) and *Take-home* cells (after the session). Edit the solution notebook, then run
`python tools/build_notebooks.py`.

The slides are PDF files: [1](website/slides/SE01.pdf), [2](website/slides/SE02.pdf), [3](website/slides/SE03.pdf),
[4](website/slides/SE04.pdf), [5](website/slides/SE05.pdf), [6](website/slides/SE06.pdf) and [7](website/slides/SE07.pdf).

---

## Prerequisites 🔧

* Basic Python programming
* Some familiarity with NumPy and Pandas (or work through the pre-read, `SE00_CA_Python_refresher.ipynb`)
* Basic machine learning ideas (training/test data, loss functions) are helpful but not required
* No PyTorch experience required

---

## Where Next? 🚀

* **Run on the University's GPUs:** see our [CSF3 PyTorch & Slurm Quickstart](docs/csf3_quickstart.md) and the [CSF3 PyTorch documentation](https://ri.itservices.manchester.ac.uk/csf3/software/applications/pytorch/).
* **Start your own research project:** [Project Checklist, When NOT to Use DL & Glossary](docs/project_checklist_and_glossary.md)
* **Pretrained models:** [`timm`](https://huggingface.co/docs/timm), [torchvision models](https://pytorch.org/vision/stable/models.html), [Hugging Face Hub](https://huggingface.co/models), [`segmentation_models_pytorch`](https://github.com/qubvel-org/segmentation_models.pytorch)
* **AI-assisted coding:** [cheat sheet](docs/ai_coding_cheatsheet.md), the University's [Staff AI Hub](https://www.staffnet.manchester.ac.uk/ai-hub/guidelines/) (staff) and [UoM Library Generative AI guidance](https://www.library.manchester.ac.uk/using-the-library/support/generative-ai/) (PGRs & students)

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
