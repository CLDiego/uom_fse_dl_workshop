# Authoring guide: notebooks, diagrams and slides

Everything participants see is generated from a few source files. Edit the source, then run the build command.

| You edit | You run | It writes |
|---|---|---|
| `solutions/SE##_SL_*.ipynb` | `python tools/build_notebooks.py SE##` | `SE##_CA_*.ipynb`, the code-along notebook |
| `figs/src/SE##.py` | `python figs/src/SE##.py` | `figs/SE##/*.png`, the notebook diagrams |
| `slides/src/SE##.py` | `python slides/src/SE##.py` | `slides/SE##.pptx` |
| any file in `utils/` | `python tools/set_branch.py <branch>` | `colab_files.txt`, plus all code-along notebooks |

Never edit a `SE##_CA_*.ipynb` file by hand. Slides also need `pip install python-pptx pygments`. Session 1 is the worked example for all three. Finish with `python -m pytest -q tests`.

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

`slides/template.pptx` holds the layouts, colours and fonts (InputMono). `tools/deck.py` fills it with native shapes, so diagrams stay editable in PowerPoint.

```python
from deck import Deck

d = Deck('SE02')
s = d.grey('A SINGLE NEURON HITS A WALL', 'PART I', """
[05:00] Speaker notes, with the minute at which the slide starts.
""")
s.pill('TYPE ALONG · EXERCISE 1')               # marks slides that go with the notebook
s.code(1, 9.6, 3.0, 11.3)                       # code of exercise 1, read from the solution notebook
s.text(1.11, 3.0, 7.5, 3, '**Key words** are bold.', size=23)
d.save()
```

- Slide types: `grey` and `blue` (content), `divider`, `question`, and `slide('Session title', ...)`. Alternate grey and blue.
- The title is a claim on one line, 45 characters at most.
- The slide is 22 by 12.375 inches. Content sits between x = 1.11 and 20.91, and y = 2.8 and 10.4.
- Body text is 20 to 25 pt. Every slide has speaker notes.
- After changing an exercise, rebuild the deck. A test fails if a code panel no longer matches the notebook.
- Previews without InputMono are approximate. Check line breaks in PowerPoint.

## Reviewing on Colab before a merge

```bash
python tools/review_copy.py SE02 my-branch /tmp/SE02_review.ipynb
```

The copy uses the helpers and images from `my-branch`. Push the branch first, then upload the copy to Colab.
