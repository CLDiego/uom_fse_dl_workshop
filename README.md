<p><a href="https://cldiego.github.io/uom_fse_dl_workshop/"><img src="figs/readme/hero.png" width="100%" align="top" alt="Deep Learning: a hands-on PyTorch workshop for the Faculty of Science and Engineering, The University of Manchester. Two afternoons, Monday 15 and Monday 22 February 2027, 12:00 to 17:00."></a><a href="https://cldiego.github.io/uom_fse_dl_workshop/"><img src="figs/readme/website.png" width="25%" align="top" alt="Open the website"></a><a href="https://cldiego.github.io/uom_fse_dl_workshop/setup.html"><img src="figs/readme/setup.png" width="25%" align="top" alt="Set up Colab"></a><a href="https://cldiego.github.io/uom_fse_dl_workshop/how-to.html"><img src="figs/readme/how-to.png" width="25%" align="top" alt="How-tos and tips"></a><a href="https://cldiego.github.io/uom_fse_dl_workshop/glossary.html"><img src="figs/readme/glossary.png" width="25%" align="top" alt="Glossary"></a><a href="https://cldiego.github.io/uom_fse_dl_workshop/sessions/pre-read.html"><img src="figs/readme/session-0.png" width="25%" align="top" alt="Session 0: Pre-read: Python, NumPy and the main ideas"></a><a href="https://cldiego.github.io/uom_fse_dl_workshop/sessions/pytorch.html"><img src="figs/readme/session-1.png" width="25%" align="top" alt="Session 1: PyTorch through real data"></a><a href="https://cldiego.github.io/uom_fse_dl_workshop/sessions/neural-networks.html"><img src="figs/readme/session-2.png" width="25%" align="top" alt="Session 2: Neural networks on airfoil noise"></a><a href="https://cldiego.github.io/uom_fse_dl_workshop/sessions/training.html"><img src="figs/readme/session-3.png" width="25%" align="top" alt="Session 3: The modern training loop"></a><a href="https://cldiego.github.io/uom_fse_dl_workshop/sessions/ai-coding.html"><img src="figs/readme/session-4.png" width="25%" align="top" alt="Session 4: AI-assisted coding for research"></a><a href="https://cldiego.github.io/uom_fse_dl_workshop/sessions/cnn.html"><img src="figs/readme/session-5.png" width="25%" align="top" alt="Session 5: CNNs for engineering images"></a><a href="https://cldiego.github.io/uom_fse_dl_workshop/sessions/segmentation.html"><img src="figs/readme/session-6.png" width="25%" align="top" alt="Session 6: Transfer learning for segmentation"></a><a href="https://cldiego.github.io/uom_fse_dl_workshop/sessions/attention.html"><img src="figs/readme/session-7.png" width="25%" align="top" alt="Session 7: Attention, Vision Transformers and foundation models"></a></p>

# From one neuron to foundation models in two afternoons

A hands-on introduction to deep learning with PyTorch, for postgraduate researchers and staff in the Faculty of Science
and Engineering at The University of Manchester. Every session uses real research data: aerodynamic noise, heart sounds,
steel defects, cracks in concrete, satellite images and industrial inspection.

You need basic Python and a Google account. You do not need to know PyTorch. In each session we write the important code
together in a Colab notebook, and every exercise checks itself.

**Day 1:** Monday 15 February 2027 · **Day 2:** Monday 22 February 2027 · **Time:** 12:00 to 17:00 · **Venue:** to be announced

## Start here

1. **Open a notebook.** Use an *Open in Colab* button in the schedule below. Nothing needs installing.
2. **Turn on the GPU.** In Colab, choose **Runtime > Change runtime type > GPU**.
3. **Run the first cell.** It downloads the workshop files and installs anything missing.

The [set-up guide](https://cldiego.github.io/uom_fse_dl_workshop/setup.html) shows each step. If something goes wrong, search for the error in the
[how-tos and tips](https://cldiego.github.io/uom_fse_dl_workshop/how-to.html).

## Schedule

Select a session name for its page on the website, with interactive figures and the key ideas.

### Before Day 1

| Time | Session | Notebook |
| --- | --- | --- |
| At home, about an hour | **[0. Pre-read: Python, NumPy and the main ideas](https://cldiego.github.io/uom_fse_dl_workshop/sessions/pre-read.html)**<br>Checks your set-up and revises Python classes, NumPy, Pandas and the main ideas of machine learning. A short self-test on the page shows which parts you can skip | <a href="https://colab.research.google.com/github/CLDiego/uom_fse_dl_workshop/blob/main/SE00_CA_Python_refresher.ipynb"><img src="figs/readme/colab.png" width="124" alt="Open in Colab"></a><br>[Solutions](solutions/SE00_SL_Python_refresher.ipynb) |

### Day 1, Monday 15 February

| Time | Session | Notebook |
| --- | --- | --- |
| 12:00&nbsp;–&#8288;&nbsp;12:15 | Welcome, set-up and troubleshooting | |
| 12:15&nbsp;–&#8288;&nbsp;13:15 | **[1. PyTorch through real data](https://cldiego.github.io/uom_fse_dl_workshop/sessions/pytorch.html)**<br>Tensors from images, signals and tables; autograd; data pipelines; GPUs | <a href="https://colab.research.google.com/github/CLDiego/uom_fse_dl_workshop/blob/main/SE01_CA_Intro_to_pytorch.ipynb"><img src="figs/readme/colab.png" width="124" alt="Open in Colab"></a><br>[Slides](website/slides/SE01.pdf)&nbsp;·&#8288;&nbsp;[Solutions](solutions/SE01_SL_Intro_to_pytorch.ipynb) |
| 13:15&nbsp;–&#8288;&nbsp;14:15 | **[2. Neural networks on airfoil noise](https://cldiego.github.io/uom_fse_dl_workshop/sessions/neural-networks.html)**<br>From linear regression to multi-layer perceptrons, and why non-linearity matters | <a href="https://colab.research.google.com/github/CLDiego/uom_fse_dl_workshop/blob/main/SE02_CA_Artificial_neural_networks.ipynb"><img src="figs/readme/colab.png" width="124" alt="Open in Colab"></a><br>[Slides](website/slides/SE02.pdf)&nbsp;·&#8288;&nbsp;[Solutions](solutions/SE02_SL_Artificial_neural_networks.ipynb) |
| 14:15&nbsp;–&#8288;&nbsp;14:30 | Break | |
| 14:30&nbsp;–&#8288;&nbsp;15:45 | **[3. The modern training loop](https://cldiego.github.io/uom_fse_dl_workshop/sessions/training.html)**<br>Anomaly detection in heart sounds: splits without leakage, AdamW, schedules, mixed precision, autoencoders | <a href="https://colab.research.google.com/github/CLDiego/uom_fse_dl_workshop/blob/main/SE03_CA_Training_neural_networks.ipynb"><img src="figs/readme/colab.png" width="124" alt="Open in Colab"></a><br>[Slides](website/slides/SE03.pdf)&nbsp;·&#8288;&nbsp;[Solutions](solutions/SE03_SL_Training_neural_networks.ipynb) |
| 15:45&nbsp;–&#8288;&nbsp;16:00 | Break | |
| 16:00&nbsp;–&#8288;&nbsp;16:45 | **[4. AI-assisted coding for research](https://cldiego.github.io/uom_fse_dl_workshop/sessions/ai-coding.html)**<br>University rules, prompting, six common bugs, and tests that verify generated code | <a href="https://colab.research.google.com/github/CLDiego/uom_fse_dl_workshop/blob/main/SE04_CA_AI_Assisted_Coding.ipynb"><img src="figs/readme/colab.png" width="124" alt="Open in Colab"></a><br>[Slides](website/slides/SE04.pdf)&nbsp;·&#8288;&nbsp;[Solutions](solutions/SE04_SL_AI_Assisted_Coding.ipynb) |
| 16:45&nbsp;–&#8288;&nbsp;17:00 | Questions and close of Day 1 | |

### Day 2, Monday 22 February

| Time | Session | Notebook |
| --- | --- | --- |
| 12:00&nbsp;–&#8288;&nbsp;12:10 | Set-up and recap | |
| 12:10&nbsp;–&#8288;&nbsp;13:25 | **[5. CNNs for engineering images](https://cldiego.github.io/uom_fse_dl_workshop/sessions/cnn.html)**<br>Convolution, steel-defect classification, MobileNet and a pretrained ResNet-18 | <a href="https://colab.research.google.com/github/CLDiego/uom_fse_dl_workshop/blob/main/SE05_CA_Convolutional_Neural_Networks.ipynb"><img src="figs/readme/colab.png" width="124" alt="Open in Colab"></a><br>[Slides](website/slides/SE05.pdf)&nbsp;·&#8288;&nbsp;[Solutions](solutions/SE05_SL_Convolutional_Neural_Networks.ipynb) |
| 13:25&nbsp;–&#8288;&nbsp;13:40 | Break | |
| 13:40&nbsp;–&#8288;&nbsp;14:55 | **[6. Transfer learning for segmentation](https://cldiego.github.io/uom_fse_dl_workshop/sessions/segmentation.html)**<br>Crack segmentation with a U-Net, a pretrained encoder and two-phase fine-tuning | <a href="https://colab.research.google.com/github/CLDiego/uom_fse_dl_workshop/blob/main/SE06_CA_Transfer_Learning.ipynb"><img src="figs/readme/colab.png" width="124" alt="Open in Colab"></a><br>[Slides](website/slides/SE06.pdf)&nbsp;·&#8288;&nbsp;[Solutions](solutions/SE06_SL_Transfer_Learning.ipynb) |
| 14:55&nbsp;–&#8288;&nbsp;15:10 | Break | |
| 15:10&nbsp;–&#8288;&nbsp;16:25 | **[7. Attention, Vision Transformers and foundation models](https://cldiego.github.io/uom_fse_dl_workshop/sessions/attention.html)**<br>Scaled dot-product attention, DINOv2 with few labels, and anomaly detection without training | <a href="https://colab.research.google.com/github/CLDiego/uom_fse_dl_workshop/blob/main/SE07_CA_Attention_and_Foundation_Models.ipynb"><img src="figs/readme/colab.png" width="124" alt="Open in Colab"></a><br>[Slides](website/slides/SE07.pdf)&nbsp;·&#8288;&nbsp;[Solutions](solutions/SE07_SL_Attention_and_Foundation_Models.ipynb) |
| 16:25&nbsp;–&#8288;&nbsp;17:00 | Wrap-up: your own research ([checklist and glossary](docs/project_checklist_and_glossary.md)), GPU computing on CSF3 ([quickstart](docs/csf3_quickstart.md)), questions | |

## What you will be able to do

* Turn research data (images, signals, tables) into PyTorch tensors and data pipelines
* Build, train and evaluate MLPs, autoencoders, CNNs, U-Nets and Vision Transformers
* Apply current training practice, and avoid data leakage and other common mistakes
* Reuse pretrained and foundation models when labelled data is scarce
* Evaluate models honestly, with held-out test sets, suitable metrics and results per class
* Use AI coding assistants within University rules, and verify what they produce

## How the notebooks work

Each session has a **code-along notebook** (`SE##_CA_*.ipynb`) and a **solution notebook** (`solutions/SE##_SL_*.ipynb`).

| Cell | What you do |
| --- | --- |
| **Type** | Write 3 to 8 lines with the presenter. A check tells you if they are right |
| **Run** | Read the code, predict the result, then run it |
| **Take-home** | Try it after the session |

If you fall behind, Sessions 3, 5 and 6 have cells that bring you back in step. They load the results or a trained model.

<details>
<summary><b>Run the notebooks on your own computer</b></summary>

<br>

Colab is the best choice for the workshop. To work locally, you need Python 3.11 or newer.

With [`uv`](https://docs.astral.sh/uv/) (recommended):

```bash
git clone --single-branch https://github.com/CLDiego/uom_fse_dl_workshop.git
cd uom_fse_dl_workshop
uv sync
uv run jupyter notebook
```

With `pip`:

```bash
git clone --single-branch https://github.com/CLDiego/uom_fse_dl_workshop.git
cd uom_fse_dl_workshop
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install .
jupyter notebook
```

Then open any `SE##_CA_*.ipynb` notebook and run the first cell.

On the University's CSF3 cluster, start Jupyter on a GPU node, never on the login node. See the
[CSF3 quickstart](docs/csf3_quickstart.md) and the
[CSF3 PyTorch documentation](https://ri.itservices.manchester.ac.uk/csf3/software/applications/pytorch/).

</details>

## Datasets

| Sessions | Dataset | Task | Licence / terms |
| --- | --- | --- | --- |
| 1 | ATLAS Higgs Boson Machine Learning Challenge (CERN, 2014) | tabular data pipeline | see the CERN Open Data portal |
| 1, 3 | HLS-CMDS heart and lung sounds (Torabi et al., 2025) | signal processing, anomaly detection | CC BY 4.0 |
| 2, 4 | NASA Airfoil Self-Noise (Brooks et al., 1989) | non-linear regression | CC BY 4.0 |
| 1, 5, 7 | NEU-CLS steel surface defects (Northeastern University) | image classification, few-shot learning | research use |
| 6 | DeepCrack (Liu et al., 2019) | crack segmentation | non-commercial research and education |
| 6 (option) | ISIC 2016 skin lesions | lesion segmentation | ISIC terms of use |
| 5 (take-home), 7 | EuroSAT (Helber et al., 2019) | satellite land-cover classification | MIT |
| 7 | MVTec AD (Bergmann et al., 2019) | industrial anomaly detection | CC BY-NC-SA 4.0 |
| 2 (take-home alt) | UCI Concrete Compressive Strength (Yeh, 1998) & Combined Cycle Power Plant (Tüfekci, 2014) | non-linear engineering regression | CC BY 4.0 |

Datasets are downloaded automatically by the notebooks. Small copies of the airfoil data, NEU-CLS, Higgs subset, and two
heart-sound clips are included in `training_data/` so Day 1 does not depend on external servers.

Session 3 looks for the heart sounds in `training_data/HLS-CMDS.zip`, then on the UCI site, and falls back to artificial sounds with a
warning. Create the ZIP once with `python -m utils.data.hls`, on a computer that can reach UCI.

## Where next

* **Start your own project:** the [project checklist, when not to use deep learning, and glossary](docs/project_checklist_and_glossary.md)
* **Use the University's GPUs:** the [CSF3 PyTorch and Slurm quickstart](docs/csf3_quickstart.md)
* **Code with AI:** the [cheat sheet](docs/ai_coding_cheatsheet.md), the University's [Staff AI Hub](https://www.staffnet.manchester.ac.uk/ai-hub/guidelines/) for staff, and the [Library's generative AI guidance](https://www.library.manchester.ac.uk/using-the-library/support/generative-ai/) for students
* **Find a pretrained model:** [`timm`](https://huggingface.co/docs/timm), [torchvision](https://pytorch.org/vision/stable/models.html), [Hugging Face Hub](https://huggingface.co/models) and [`segmentation_models_pytorch`](https://github.com/qubvel-org/segmentation_models.pytorch)
* **Keep learning:** the [PyTorch tutorials](https://pytorch.org/tutorials/) and [documentation](https://pytorch.org/docs/stable/), [Dive into Deep Learning](https://d2l.ai/), [Practical Deep Learning for Coders](https://course.fast.ai/) and the [CNN Explainer](https://poloclub.github.io/cnn-explainer/)

## For maintainers

[![Version](https://img.shields.io/badge/version-2.0-blue?logo=github)](VERSIONING.md)

<details>
<summary><b>Repository structure</b></summary>

<br>

```
uom_fse_dl_workshop/
├── SE00_CA_*.ipynb               # the pre-read, to do at home
├── SE##_CA_*.ipynb               # code-along notebooks (generated from the solutions)
├── solutions/SE##_SL_*.ipynb     # solution notebooks
├── docs/                         # handouts and the authoring guide
├── figs/                         # figures and banners; src/SE##.py draws the diagrams in figs/SE##/, src/banners.py the banners,
│                                 # src/readme.py the images on this page
├── website/                      # workshop website; slides/SE##.pdf are the slides for participants
├── slides/src/assets/            # images and results shared by the slides and the diagrams
├── training_data/                # small bundled datasets
├── tools/                        # notebook, slide, branch and checkpoint scripts
├── tests/                        # tests for the helper package and notebooks
└── utils/                        # helper package used by the notebooks
    ├── data/   ml/   plotting/   models.py   ai_coding.py
```

</details>

* **Notebooks:** edit the solution notebook, then run `python tools/build_notebooks.py`. Start with the [authoring guide](docs/authoring.md).
* **Images on this page:** `python figs/src/readme.py` draws them from the home page of the website.
* **Branches:** `python tools/set_branch.py main` points the notebooks and the website at `main`. See [VERSIONING.md](VERSIONING.md).
* **Catch-up weights:** `python tools/train_checkpoints.py` trains them. The notebooks download them from the `weights` branch, so keep it.
* **Tests:** `pytest`
