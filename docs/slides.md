# Presenter branch: slides with speaker notes

This branch is the development branch plus the PowerPoint files. **Present from `slides/SE##.pptx`**, in Presenter View to see the notes.

Install the four fonts in `tools/fonts/` first (open each `.ttf` file and choose *Install*). Without them, PowerPoint replaces the fonts and lines break in other places.

The repository is public, so this branch and the notes are public too.

## Change a deck

| Step | Command |
|---|---|
| Get the latest notebooks | `git merge dev-v2` |
| Edit `slides/src/SE##.py`, then rebuild | `python slides/src/SE##.py` |
| Export the PDFs for participants, without notes | `python tools/make_pdfs.py` |
| Check | `python -m pytest -q tests/test_slides.py` |
| Copy the PDFs to the development branch | `git checkout dev-v2`, then `git checkout presenter -- website/slides` and commit |

Building needs `pip install python-pptx pygments pypdf` and LibreOffice. A rebuild overwrites changes made in PowerPoint, so change either the script or the PowerPoint file, not both. If you edit in PowerPoint, run only the PDF step.

Never merge this branch into `dev-v2` or `main`: that would put the PowerPoint files back.

## Write a slide

`slides/template.pptx` holds the layouts, colours and fonts (JetBrains Mono for titles, labels and code; Archivo for sentences). `tools/deck.py` fills it with native shapes, so diagrams stay editable in PowerPoint.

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
- `s.live('fig-convolution', 'DRAW AND FILTER')` adds the orange button that opens an interactive figure of the website.
