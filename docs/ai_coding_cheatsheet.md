# AI-Assisted Coding for Research: Cheat Sheet

*FSE Deep Learning Workshop, Session 04 — The University of Manchester*

## 1. Which tool, which data

| Tool | On the University's approved list? | Good to know |
|---|---|---|
| **Microsoft 365 Copilot** | Yes | Word, Excel, Teams. Staff and PGRs have been [receiving licences since June 2026](https://www.staffnet.manchester.ac.uk/ai-hub/news/display/?id=34079), in phases |
| **Copilot Chat** | Yes | Everyone with a University account, in the browser or Teams. Prompts do not train the model |
| **NebulaONE** | Yes | Early adopters, by request. For building your own assistants |
| **GitHub Copilot** | Not listed | [Free with GitHub Education](https://research-it.manchester.ac.uk/news/2025/11/11/github-tools/), on a personal account. Your prompts and code train GitHub's models **unless you opt out** |
| **Colab's AI features** | Not listed | [Google keeps prompts and code](https://research.google.com/colaboratory/faq.html), and human reviewers may read them |
| **Coding agents** | Not listed | Edit files and run commands: separate git branch, smallest permissions, approve each command, no credentials within reach, beware of prompt injection |

*Checked on 22 December 2026 against the [approved tools page](https://www.staffnet.manchester.ac.uk/ai-hub/tools-and-resources/) and the pages linked above. The list changes: check it again. Questions: ai-hub@manchester.ac.uk*

**May I paste this?**

| What it is | Rule |
|---|---|
| Passwords, API keys, tokens, SSH keys | **Never**, in any tool |
| Data under an ethics approval, a contract or NDA, or export control; personal or patient data | **Stop and ask** the Information Governance Office. An approved tool does not change what your approval or contract allows |
| Unpublished research, and other information [classed as Restricted](https://www.staffnet.manchester.ac.uk/ai-hub/news/display/?id=34364) | **Approved tools only**. If it should not be in SharePoint or an email, do not upload it |
| Public data, invented examples, general questions | **Any tool** |

Describe your data instead of pasting it: column names, types, shapes and two invented rows.

---

## 2. Prompt patterns that work

**Context → task → constraints → verification**

```
I am using PyTorch 2.x in a Jupyter notebook.
Data: a pandas DataFrame with 5 float input columns and a float target "spl_db" (1,503 rows).
Task: write a torch.utils.data.Dataset that returns (x, y) as float32 tensors of shape (5,) and (1,).
Constraints: only torch, numpy and pandas; no global state; add a short docstring.
Then write 3 pytest-style test functions that would fail if the shapes or dtypes were wrong.
```

| Goal | Ask |
|---|---|
| Understand | "Explain this code line by line. What assumptions does it make about input shapes, dtypes and scaling?" |
| Debug | "This cell raises `<full error message>`. Here is the code: … What is the root cause and the minimal fix?" |
| Review | "Review this training loop for data leakage, train/eval mode errors, gradient handling and shape broadcasting. List problems with line numbers; do not rewrite unrelated code." |
| Test | "Write tests for this function, including edge cases, and one test that would fail if the function returned a constant." |
| Modernise | "Is any of this code deprecated in PyTorch 2.x / torchvision 0.2x? Show the current API (`AdamW`, `weights=`, `transforms.v2`, `inference_mode`)." |

Iterate on **errors and outputs**, not on how plausible the code looks.

---

## 3. Before you trust generated code

- [ ] **Run it on a tiny input** where you know the answer (shapes, dtypes, a value computed by hand).
- [ ] **Verify every package name before `pip install`**: LLMs hallucinate package names that attackers register on PyPI (**"slopsquatting"**) — check PyPI/GitHub first.
- [ ] **Split first (by independent unit).** Split by patient, specimen, recording or experimental configuration *before* fitting scalers, tuning hyperparameters, or choosing thresholds; touch the test set once.
- [ ] **Training loop order (inside the loop):** `optimizer.zero_grad()` → forward → loss → `loss.backward()` → `optimizer.step()`.
- [ ] **Evaluation:** `model.eval()` and `torch.inference_mode()`; back to `model.train()` before training.
- [ ] **Shapes:** `assert pred.shape == target.shape` before every loss — `(N,)` vs `(N, 1)` broadcasts silently into `(N, N)`.
- [ ] **Logits vs probabilities:** `CrossEntropyLoss` and `BCEWithLogitsLoss` expect raw logits (no softmax/sigmoid before them).
- [ ] **APIs exist and are current:** verify against official docs (`weights=` not `pretrained=True`, `transforms.v2` not `ToTensor()`, `torch.linalg.*` not `torch.eig()`).
- [ ] **Tests fail when the code is wrong:** break the function on purpose (mutation check) and confirm a test catches it.
- [ ] **Reproducible artefact:** commit verified code + tests + pinned environment (`uv.lock` / `pip freeze > requirements.txt`); keep prompts as an audit trail (LLM outputs are non-deterministic).
- [ ] **Licensing & IP:** check for copyleft/GPL snippets and industrial CASE/NDA IP clauses before releasing research code.
- [ ] **You can defend every line in your viva.** If you cannot explain it, ask or do not use it.

---

## 4. Example AI disclosure statement

The [Presentation of Theses Policy](https://documents.manchester.ac.uk/display.aspx?DocID=7420) (version 12, March 2026, section 9.1) lets you include an AI declaration. The University's [AI guidelines](https://www.staffnet.manchester.ac.uk/ai-hub/guidelines/) ask you to declare significant use and keep records. Adapt this to your School, funder and journal:

> *AI-assisted coding tools (Microsoft Copilot Chat, [month/year]) were used to draft boilerplate data-loading code and unit tests. All scientific methodology, model design, experimental analysis, and verification were carried out by the author; every generated function was reviewed line-by-line and validated against automated tests and held-out data.*

---

## 5. Six classic bugs (all appear in Session 04)

| Bug | What you see | Fix |
|---|---|---|
| 1. Scaler fitted on all data | Nothing: the score looks normal | `StandardScaler().fit(X_train)` |
| 2. Target shape `(N,)` with output `(N, 1)` | A warning. The model learns only the average | `df[["target"]]` or `y.reshape(-1, 1)` |
| 3. No `zero_grad()` in the loop | Erratic training, no error | `optimizer.zero_grad()` in every step |
| 4. `step()` before `backward()` | A `RuntimeError` in the second step if bug 3 is there too. Otherwise the model silently never learns | `loss.backward()`, then `optimizer.step()` |
| 5. No `model.eval()` at prediction | Predictions differ at every call | `model.eval()` and `torch.inference_mode()` |
| 6. Settings chosen on the test set | Nothing: the score looks normal, and may be too good | Choose on a validation split |

**A good score does not prove that the code is right.** In our experiment, bugs 1, 5 and 6 left a test R² above 0.9.
