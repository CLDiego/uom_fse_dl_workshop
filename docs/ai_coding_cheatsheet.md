# AI-Assisted Coding for Research: Cheat Sheet

*FSE Deep Learning Workshop, Session 07*

## 1. Which tool, for what

| Tool | Use it for | Data |
|---|---|---|
| **Microsoft Copilot Chat** (University account) | general coding questions, explaining errors, drafting code and tests | University's approved route (enterprise data protection) |
| **Colab AI features** | generating and explaining code inside a notebook | prompts and code go to Google |
| **GitHub Copilot** (free via GitHub Education) | inline completion in VS Code / JupyterLab | code context is sent to GitHub |
| **Agentic coding assistants** | multi-file changes, refactors, running tests | review every change before committing |

**Never paste:** personal or patient data · data covered by an ethics approval · unpublished or embargoed results ·
industrial partner data under NDA · commercially confidential or export-controlled information · passwords, API keys, tokens.

Check the University's current guidance (Staff AI Hub), your School's PGR handbook, your funder's rules, and your target
journal's policy on disclosing AI use.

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
| Understand | "Explain this code line by line. What assumptions does it make about the input?" |
| Debug | "This cell raises `<full error message>`. Here is the code: … What is the cause and the minimal fix?" |
| Review | "Review this training loop for data leakage, train/eval mode errors, gradient handling and shape broadcasting. List problems with line numbers; do not rewrite unrelated code." |
| Test | "Write tests for this function, including edge cases, and one test that would fail if the function returned a constant." |
| Modernise | "Is any of this code deprecated in PyTorch 2.x / torchvision 0.2x? Show the current API." |

Iterate on **errors and outputs**, not on how the code looks.

## 3. Before you trust generated code

- [ ] **Run it on a tiny input** where you know the answer (shapes, dtypes, a value you computed by hand).
- [ ] **Split first.** Fit scalers, choose hyper-parameters and thresholds on training/validation data only; use the test set once.
- [ ] **Training loop order:** `optimizer.zero_grad()` → forward → loss → `loss.backward()` → `optimizer.step()`.
- [ ] **Evaluation:** `model.eval()` and `torch.inference_mode()`; back to `model.train()` before training.
- [ ] **Shapes:** `assert pred.shape == target.shape` before every loss: `(N,)` vs `(N, 1)` broadcasts silently.
- [ ] **Logits vs probabilities:** `CrossEntropyLoss` and `BCEWithLogitsLoss` expect raw logits (no softmax/sigmoid before them).
- [ ] **APIs exist and are current:** check the official docs; e.g. `weights=` instead of `pretrained=True`, `v2.ToImage()` + `v2.ToDtype()` instead of `ToTensor()`.
- [ ] **Tests fail when the code is wrong:** break the function on purpose and make sure a test catches it.
- [ ] **Reproducible:** set seeds, save `pip freeze > requirements.txt`, keep the prompts you used.
- [ ] **You can explain every line.** If you cannot, ask, or do not use it.

## 4. Six classic bugs (all appear in Session 07)

| Bug | Symptom | Fix |
|---|---|---|
| Scaler fitted on all data | optimistic test scores | `StandardScaler().fit(X_train)` |
| Target shape `(N,)` with output `(N, 1)` | loss decreases, predictions are nonsense | `df[["target"]]` or `y.reshape(-1, 1)` |
| Missing `zero_grad()` | erratic, exploding updates | call it at the start of every step |
| `step()` before `backward()` | in-place modification `RuntimeError` | backward first, then step |
| No `model.eval()` at prediction | noisy, non-repeatable predictions | `model.eval()` + `torch.inference_mode()` |
| Model selection on the test set | over-optimistic reported performance | separate validation split |
