# AI-Assisted Coding for Research: Cheat Sheet

*FSE Deep Learning Workshop, Session 04 — The University of Manchester*

## 1. Which tool, for what (and data boundaries)

| Tool | Use it for | Data & governance notes |
|---|---|---|
| **Microsoft Copilot Chat** (University account) | General coding questions, explaining errors, drafting code & tests | Enterprise Data Protection (EDP) prevents prompts being used to train external models — check for the protected shield. **Important:** EDP does *not* permit pasting ethics-restricted, personal/patient, NDA, or export-controlled data. |
| **Microsoft 365 Copilot** | Word, Excel, Teams workflows | Paid add-on licence (not enabled by default for all PGRs/staff). |
| **Colab AI features** | Generating & explaining notebook cells in Colab | Prompts and notebook code are sent to Google under consumer terms. |
| **GitHub Copilot** (free via GitHub Education) | Inline completion in VS Code / JupyterLab | Typically linked to a personal GitHub account (no UoM DPA) and sends open IDE file context to GitHub; enable the **"Block suggestions matching public code"** filter. |
| **Agentic coding assistants** (CLI/IDE) | Multi-file refactors, writing & running tests | Run on an isolated git branch, review every diff/command before approval, and keep credentials, `.env` files, and CSF3 SSH keys out of scope (watch for prompt injection in untrusted repos/files). |

**Never paste:** personal or patient data · data covered by an ethics approval · unpublished or embargoed results · industrial partner data under NDA · commercially confidential or export-controlled information · passwords, API keys, tokens, or SSH keys.

**UoM Guidance:** [Staff AI Hub](https://www.staffnet.manchester.ac.uk/ai-hub/guidelines/) (staff login) · [UoM Library Generative AI Guidance](https://www.library.manchester.ac.uk/using-the-library/support/generative-ai/) (PGR-accessible) · your School's PGR handbook, funder (e.g. UKRI) rules, and target journal policy.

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

## 4. Example Thesis / Paper AI Disclosure Statement

Adapt to match your School, funder (e.g. UKRI), and journal guidelines:

> *AI-assisted coding tools (Microsoft Copilot Chat, [month/year]) were used to draft boilerplate data-loading code and unit tests. All scientific methodology, model design, experimental analysis, and verification were carried out by the author; every generated function was reviewed line-by-line and validated against automated tests and held-out data.*

---

## 5. Six classic bugs (all appear in Session 04)

| Bug | Symptom | Fix |
|---|---|---|
| Scaler fitted on all data | Optimistic test scores | `StandardScaler().fit(X_train)` |
| Target shape `(N,)` with output `(N, 1)` | Loss decreases, predictions are nonsense | `df[["target"]]` or `y.reshape(-1, 1)` |
| Missing `zero_grad()` (or placed outside loop) | Erratic, exploding updates | Call `optimizer.zero_grad()` at the start of every iteration |
| `step()` before `backward()` | In-place modification `RuntimeError` | `loss.backward()` first, then `optimizer.step()` |
| No `model.eval()` at prediction | Noisy, non-repeatable predictions (dropout active) | `model.eval()` + `torch.inference_mode()` |
| Model selection on the test set | Over-optimistic reported performance | Separate validation split; use `AdamW` & touch test set once |
