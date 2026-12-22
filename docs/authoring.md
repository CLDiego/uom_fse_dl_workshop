# Authoring guide: notebooks and diagrams

Everything participants see is generated from a few source files. Edit the source, then run the build command.

| You edit | You run | It writes |
|---|---|---|
| `solutions/SE##_SL_*.ipynb` | `python tools/build_notebooks.py SE##` | `SE##_CA_*.ipynb`, the code-along notebook |
| `figs/src/SE##.py` | `python figs/src/SE##.py` | `figs/SE##/*.png`, the notebook diagrams |
| `figs/src/banners.py` | `python figs/src/banners.py` | `figs/banners/*.png`, the banners of the notebooks and the README |
| any file in `utils/` | `python tools/set_branch.py <branch>` | `colab_files.txt`, plus all code-along notebooks |

Session 0 is the pre-read that participants do at home. It follows the same rules and has no slides. Its interactive page is `website/sessions/pre-read.html`.

Never edit a `SE##_CA_*.ipynb` file by hand. Session 1 is the worked example. Finish with `python -m pytest -q tests`.

## Notebook cells

Set `"code_along": true` in the notebook metadata, under `workshop`. The tests then check these rules:

| Cell | Rule | Cell metadata, under `workshop` |
|---|---|---|
| **Type** | Starts with `# Exercise N ⌨️ Type: ...`. 3 to 8 typed lines, each after a numbered comment such as `# 1) loss: mean squared error`. Follow it with a `# ✅ Check` cell | `"typed": ["the exact source line", ...]` |
| **Run** | Starts with `# ▶️ Run: ...`. At most 15 lines of code | none |
| **Fix** | Broken code that participants repair | `"fix": true` |
| **Setup** | Downloads and imports | `"setup": true` |
| **Take-home** | Any length, below a markdown heading that contains `🏠 Take-home` | none |

- Typed lines are removed from the code-along notebook. The comment above becomes the prompt, so name the variable in it.
- Each session has 20 to 30 typed lines. For a shorter session, set `"typed_range": [low, high]` in the notebook metadata.
- Keep plotting code out of the cells: put it in `utils/plotting/se##_plots.py` and call it in one line.
- Ask for a prediction before a result: `**Predict**: ...`
- If sections build on each other, start each with a catch-up cell: `# rejoin("SE##", section=4)`, commented out. `rejoin` (from `utils.rejoin`) silently runs all solution cells before that section. Session 3 is the example.

## Notebook diagrams

Diagrams are PNG images, because HTML and SVG can display badly in Colab. `tools/figures.py` draws them in the style of the slides, in JetBrains Mono (bundled in `tools/fonts`).

```python
from figures import Figure, ORANGE

f = Figure('SE02', 'neuron', height=3)          # always 12 inches wide; writes figs/SE02/neuron.png
f.flow(.5, .8, 11, ['INPUTS', 'WEIGHTED SUM', 'ACTIVATION'], active=(2,))
f.text(.5, 2.2, 11, '**Key words** are bold.', size=14)
f.save()
```

| Method | Draws |
|---|---|
| `text`, `box`, `line`, `curve`, `picture` | Basic shapes. Positions are in inches from the top left |
| `flow`, `cycle`, `grid` | A row of steps, a loop (such as the training loop), a table or tensor |
| `panel` | A code panel |
| `axes` | Styled Matplotlib axes, for charts |

Reference the image in a **markdown** cell of the solution notebook, on its own line, with alt text that says what it shows:

```markdown
![A neuron: inputs, weighted sum, activation.](https://github.com/CLDiego/uom_fse_dl_workshop/raw/dev-v2/figs/SE02/neuron.png)
```

- Use the full `github.com/.../raw/<branch>/` address. Colab opens a notebook without the rest of the repository, so relative paths do not work. `tools/set_branch.py` updates the branch name.
- Use markdown, not an HTML `<img>` tag.
- Do not give away the answer to a prediction or an exercise.
- Use grey for the background, blue for shapes and orange for the one thing to look at. Text is 12 pt or larger.
- Look at every image after you build it.

## Slides

Participants get PDF files, in `website/slides/`. The PowerPoint files with the speaker notes, and the scripts that build both, are on the `presenter` branch. Never merge `presenter` into another branch: merge the development branch into `presenter`, rebuild there (see `docs/slides.md` on that branch), and copy the new PDFs back.

## Reviewing on Colab before a merge

```bash
python tools/review_copy.py SE02 my-branch /tmp/SE02_review.ipynb
```

The copy uses the helpers and images from `my-branch`. Push the branch first, then upload the copy to Colab.
