"""Session 4: AI-assisted coding for research. Run this file to rebuild slides/SE04.pptx."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]

from deck import BLUE, CENTER, DARK, GREEN, GREY, MID, ORANGE, OVAL, RED, WHITE, Deck, fit_size  # noqa: E402

CHECKED = '22 December 2026'                   # the day the tool list was compared with the University's pages
SCORES = json.loads((Path(__file__).parent / 'assets' / 'se04_bug_effects.json').read_text())
SCORE = {bug: sum(values) / len(values) for bug, values in SCORES.items()}
d = Deck('SE04')


def buggy(s, exercise, x, y, w, first, last, size=None):
    """The broken code of an exercise, from the code-along notebook: the lines from ``first`` to ``last``."""
    cells = json.loads(next(ROOT.glob('SE04_CA_*.ipynb')).read_text(encoding='utf-8'))['cells']
    lines = next(''.join(c['source']) for c in cells if ''.join(c['source']).startswith(f'# Exercise {exercise} ')).split('\n')
    start = next(i for i, line in enumerate(lines) if first in line)
    stop = next(i for i, line in enumerate(lines) if last in line and i >= start)
    rows = [('', line) for line in lines[start:stop + 1] if '"""' not in line]
    return s.panel(rows, x, y, w, size or fit_size(rows, w - .6), f'SE04 · exercise {exercise} · contains bugs', f'buggy SE04 {exercise}')


def table(s, x, y, widths, rows, size=17, head=.55, row_h=.95):
    """A plain table: bold headings, thin rules, text aligned left."""
    for i, row in enumerate(rows):
        h = head if i == 0 else row_h
        cx = x
        for w, cell in zip(widths, row):
            s.text(cx, y, w - .3, h, cell, size=size, bold=i == 0, anchor='middle', gap=0)
            cx += w
        y += h
        s.line(x, y, x + sum(widths), y, weight=1.5 if i == 0 else .75)
    return y


# ------------------------------------------------------------------ opening
s = d.slide('Session title', 'SESSION 04', details='FSE DL WORKSHOP      BY DR CORONA-LOPEZ',
            subtitle='AI-ASSISTED CODING\nFOR RESEARCH',
            faculty='FACULTY OF SCIENCE AND ENGINEERING      UNIVERSITY OF MANCHESTER', notes='''
[00:00] Welcome back. In the last three sessions you wrote a training loop yourselves. An assistant writes one in seconds. It can also write one with a silent bug, and that can invalidate a thesis chapter.

So this session is about using assistants well: which ones you may use, how to ask, and above all how to check.

Open two tabs: the SE04 notebook in Colab, with the setup cells run, and Microsoft Copilot Chat, signed in with your University account.

[before the session: open the University's approved tools page and compare it with slide 7. The list changes]
''')
s.panel([('', 'for epoch in range(epochs):'), ('', '    loss = loss_fn(model(X), y)'), ('', '    optimizer.step()'),
         ('', '    loss.backward()'), ('', '# tidy, plausible, wrong')], 12.1, 4.2, 8.8, size=20, title='assistant.py', name='panel')

s = d.grey('THE ASSISTANT WRITES. YOU VERIFY.', 'INTRODUCTION', '''
[00:30] Four parts. First the rules: which tools and which data. Then how to ask. Then the main part, where you repair a script with six bugs. Then tests.

There is one new kind of cell today. FIX cells contain code that is wrong on purpose. Run the check, read what it says, repair the code.

No access to an assistant? Every exercise also works without one, and the notebook has saved answers.
''')
s.flow(1.11, 3.2, 19.8, ['RULES\ntools and data', 'ASK\nso it can be checked', 'FIX\nsix classic bugs', 'TEST\na test that can fail'], h=1.7, size=20, active=(2,))
for i, (head, body) in enumerate([
        ('TYPE', 'We write this together, or your assistant writes it. The check decides.'),
        ('FIX', 'The code is wrong on purpose. Run the check, read, repair.'),
        ('RUN', 'Ready-made code. Predict the output, run the cell, compare.')]):
    s.card(1.11 + i * 6.75, 5.6, 6.3, 3.4, head, body, size=21)
s.text(1.11, 9.5, 19.8, .6, '**No assistant?** Every exercise has a saved answer.', size=21)

d.question('"16 experienced developers, their own repositories, early-2025 AI tools. With AI, were they faster or slower?"', 'INTRODUCTION', '''
[01:15] A study from 2025. Sixteen experienced developers, working on projects they knew very well. Each task was randomly assigned: AI allowed, or not allowed.

Were they faster or slower? Decide. [pause five seconds]
''')

s = d.grey('THEY FELT FASTER. THEY WERE SLOWER.', 'INTRODUCTION', '''
[01:45] After the study they believed that AI had made them about 20 percent faster. Measured, their tasks took 19 percent longer.

Be careful with this result. It is sixteen people, on code they knew by heart, with tools from early 2025. The same group reported in February 2026 that developers are now probably faster, but called its own data very weak evidence.

So I am not saying that AI makes you slower. The lesson that survives is this: feeling productive is not a measurement. We measure. That is what the checks today are for.
''')
s.text(1.11, 3.2, 9, 2.2, '20% faster', size=80)
s.text(1.11, 5.45, 8.8, 1.2, 'what the developers **believed**, after the study', size=22)
s.text(11.5, 3.2, 9.4, 2.2, '19% slower', size=80, colour=RED)
s.text(11.5, 5.45, 9, 1.2, 'what the study **measured**: 246 tasks, randomly assigned', size=22)
s.line(1.11, 7.1, 20.91, 7.1, weight=1)
s.text(1.11, 7.5, 19.8, 2.4, '**Caveats:** 16 people, code they knew well, tools from early 2025. A 2026 update suggests that developers are now faster, on what its authors call very weak evidence.\n**The lesson that survives: feeling productive is not a measurement.**', size=22, gap=14)
s.source('METR, "Measuring the impact of early-2025 AI on experienced open-source developer productivity", July 2025. METR update, 24 February 2026.')

s = d.blue('"ALMOST RIGHT" IS THE DEFAULT FAILURE', 'INTRODUCTION', '''
[03:00] Assistants rarely give you nonsense. Nonsense is easy to spot. They give you something almost right.

Two thirds of developers in the 2025 Stack Overflow survey named that as a frustration: almost right, but not quite.

44 percent of code generation tasks in Veracode's 2026 tests introduced a known security flaw. Veracode sells security tools, so treat the exact number with care.

And assistants invent package names. Between 5 percent, for commercial models, and 22 percent, for open models, of suggested packages did not exist. Attackers register those names with malicious code inside. This is called slopsquatting. So check that a package exists, and is the one you want, before you install it.
''')
for i, (number, body, src) in enumerate([
        ('66%', 'of developers are frustrated by AI answers that are "almost right, but not quite"', 'Stack Overflow Developer Survey 2025'),
        ('44%', 'of AI code-generation tasks introduced a known security flaw', 'Veracode, July 2026 (a security vendor)'),
        ('5 to 22%', 'of the packages that code models suggested did not exist. Attackers register the names', 'Spracklen et al., USENIX Security 2025')]):
    x = 1.11 + i * 6.75
    s.text(x, 3.1, 6.4, 1.9, number, size=72)
    s.text(x, 5.1, 5.9, 2, body, size=22)
    s.text(x, 7.35, 6, .4, src, size=13)
s.line(1.11, 8.1, 20.91, 8.1, weight=1)
s.text(1.11, 8.5, 19.8, 1.5, '**In deep learning it is worse:** a wrong shape or a leaked test set raises no error. It runs. It gives a number. The number is wrong.', size=23)

# ------------------------------------------------------------------ part 1: rules
P = 'PART I'
s = d.divider('PART I:', 'WHICH TOOL, WHICH DATA', 'Two questions to answer before you paste anything.', P, '''
[04:15] Part one: the rules. Two questions. Is this tool approved? And may this data go into it?
''')
for i, label in enumerate(('YOUR DATA', 'YOUR CODE', 'YOUR KEYS')):
    s.box(14.9, 2.6 + i * 1.7, 2.9, 1.2, label, size=17)
    s.line(17.85, 3.2 + i * 1.7, 19.1, 4.9, arrow=True, colour=ORANGE if i == 2 else None)
s.box(19.15, 4.2, 1.75, 1.4, '?', size=40, fill=GREY)

s = d.grey('THREE TOOLS ARE ON THE APPROVED LIST', P, f'''
[04:30] The University has a list of approved tools. I checked it on {CHECKED}. The link is in the notebook. Check it again before you rely on it.

Three tools are on it. Microsoft 365 Copilot, inside Word, Excel and Teams: staff and PGRs have been receiving licences since June 2026, in phases, so you may not have it yet. Copilot Chat: everyone with a University account has it. And NebulaONE, for building your own assistants, for early adopters.

GitHub Copilot, Colab's AI features and coding agents are not on the list. That does not mean forbidden. It means you are responsible for what you share. GitHub Copilot is free through GitHub Education, but on a personal account, and it trains on your prompts and code unless you opt out in the settings. Colab keeps your prompts and code, and people at Google may read them.
''')
bottom = table(s, 1.11, 2.75, (5.4, 3.6, 10.8), [
    ('TOOL', 'APPROVED LIST', 'GOOD TO KNOW'),
    ('**Microsoft 365 Copilot**', 'yes', 'Word, Excel, Teams. Staff and PGRs, in phases since June 2026'),
    ('**Copilot Chat**', 'yes', 'Everyone, with a University account. Prompts do not train the model'),
    ('**NebulaONE**', 'yes', 'Early adopters, by request. For building your own assistants'),
    ('**GitHub Copilot**', 'not listed', 'Free with GitHub Education. Trains on your code unless you opt out'),
    ('**Colab’s AI features**', 'not listed', 'Google keeps prompts and code. Human reviewers may read them'),
    ('**Coding agents**', 'not listed', 'Edit files and run commands. They need the most checking')], size=19, row_h=.96)
for i in range(6):
    s.box(6.05, 3.3 + i * .96 + .36, .24, .24, fill=GREEN if i < 3 else ORANGE, line=False, shape=OVAL)
s.text(1.11, 9.4, 19.8, .5, '**Not listed is not forbidden.** It means that you are responsible for what you share.', size=20)
s.source(f'Checked on {CHECKED}: University AI Hub (approved tools; news, 19 June 2026), Research IT (GitHub tools), Google Colab FAQ.')

s = d.blue('MAY I PASTE THIS?', P, '''
[06:15] Four questions, from the top.

A password, a key or a token: never, in any tool. They hide in notebooks and config files, so look before you paste a whole cell.

Data covered by an ethics approval, a contract or export control: stop and ask. An approved tool does not change what your ethics approval or your industrial contract allows. The Information Governance Office can advise you.

Unpublished research: the University classes it as restricted, so approved tools only. Their rule for Copilot Chat is simple: if you should not store it in SharePoint or send it by email, do not upload it.

Public data, invented examples, general questions: any tool.

And a tip that solves most cases: describe your data instead of pasting it. Column names, types, shapes and two invented rows are enough.
''')
s.live('fig-paste', 'CHECK YOUR OWN DATA')
for i, (question, answer, detail, colour) in enumerate([
        ('Is it a password, key or token?', 'NEVER', 'in any tool', RED),
        ('Is it covered by an ethics approval, a contract or export control?', 'STOP AND ASK', 'Information Governance Office', ORANGE),
        ('Is it unpublished research, or restricted in another way?', 'APPROVED TOOLS ONLY', 'Copilot, Copilot Chat, NebulaONE', MID),
        ('Public data, invented examples, general questions', 'ANY TOOL', 'you still check the answer', GREEN)]):
    y = 2.85 + i * 1.75
    s.box(1.11, y, 9.6, 1.2, question, size=20)
    s.line(10.75, y + .6, 13.0, y + .6, arrow=True, weight=2)
    if i < 3:
        s.text(10.9, y + .1, 1.8, .4, 'YES', size=16, bold=True, align=CENTER)
        s.line(5.9, y + 1.22, 5.9, y + 1.72, arrow=True, weight=2)
        s.text(6.15, y + 1.26, 1, .4, 'NO', size=16, bold=True)
    s.box(13.05, y, 7.86, 1.2, f'**{answer}**\n{detail}', size=19, fill=colour, line=False, colour=WHITE)
s.text(1.11, 9.75, 19.8, .6, '**Describe your data instead:** column names, types, shapes and two invented rows.', size=21)

s = d.grey('YOU ARE STILL THE AUTHOR', P, '''
[07:45] Whatever wrote the code, your name is on the paper.

You are responsible for correctness. If you cannot explain a line, you cannot defend it in your viva. Ask the assistant to explain it, or do not use it.

Disclose it. The University asks you to be open about how you used AI and to keep records. The thesis policy lets you include an AI declaration. Your journal and your funder may ask for more. There is a template in the take-home part.

And check licences: generated code can repeat licensed code. If a company funds your project, check your contract.
''')
for i, (head, body) in enumerate([
        ('CORRECTNESS', 'You ran the experiment, not the assistant.\n**If you cannot explain a line, you cannot defend it in your viva.**'),
        ('DISCLOSURE', 'Keep a record of what you used and how.\nYour thesis can include **an AI declaration**. Journals and funders may ask for more.'),
        ('LICENCES', 'Generated code can repeat licensed code.\nCheck before you publish, and **check your contract** if a company funds you.')]):
    s.card(1.11 + i * 6.75, 3.1, 6.3, 5.4, head, body, size=22)
s.text(1.11, 9.0, 19.8, .6, 'The take-home part has a disclosure template, and rules for working with coding agents.', size=21)
s.source('University of Manchester AI guidelines. Presentation of Theses Policy, version 12, March 2026, section 9.1.')

# ------------------------------------------------------------------ part 2: ask
P = 'PART II'
s = d.blue('A VAGUE REQUEST GETS A GUESS', P, '''
[08:45] Part two: how to ask. On the left, what we all type at eleven at night. On the right, the same requests in a form that can be checked.

The difference is not politeness and it is not magic words. The right side says what goes in, what comes out, and in what shape. Then a computer can decide whether the answer is right.

The pattern has four parts: context, task, constraints, check. The fourth is the one people forget.
''')
s.live('fig-prompts', 'COMPARE THE REQUESTS')
for i, (bad, good) in enumerate([
        ('"write pytorch code for my data"', 'A Dataset for a DataFrame with 5 float inputs and a target "spl_db". Item i is (x, y): **float32, shapes (5,) and (1,)**.'),
        ('"why doesn\'t it work"', 'This cell raises **[the full error message]**. Here is the loop. What is the cause, and what is the smallest fix?'),
        ('"make it better"', 'Review this loop for **data leakage, train/eval mode and shape errors**. List each problem with its line.')]):
    y = 2.9 + i * 1.75
    s.box(1.11, y, 6.3, 1.4, bad, size=19)
    s.line(7.45, y + .7, 8.4, y + .7, arrow=True, weight=2)
    s.box(8.45, y, 12.46, 1.4, fill=GREY, line=False)
    s.text(8.75, y, 11.9, 1.4, good, size=19, colour=BLUE, anchor='middle')
s.flow(1.11, 8.45, 19.8, ['CONTEXT\nversions, shapes', 'TASK\none function', 'CONSTRAINTS\nlibraries, style', 'CHECK\nhow you will test it'], h=1.35, size=18, active=(3,))

s = d.grey('SPECIFY, GENERATE, VERIFY', P, '''
[10:30] The method for the rest of the session. Specify. Generate. Check. If the check fails, send the error message back and go round again. If it passes, read the code. When you can explain it, keep it.

Go to section 3 of the notebook. The first cell holds a saved answer to a vague request: write a pytorch dataset for my dataframe. It is short and tidy. Will it pass all six checks?

[take a show of hands, then run the cell]

Three out of six. The values are right. The type and the shape are wrong, because the request never mentioned them. Almost right.
''')
s.pill('RUN · SECTION 3')
for i, (head, body) in enumerate([('SPECIFY', 'types, shapes, behaviour'), ('GENERATE', 'the assistant, or you'),
                                  ('CHECK', 'run it against the specification'), ('READ', 'can you explain every line?')]):
    x = 1.11 + i * 5.25
    fill = s.fg if i == 2 else None
    s.box(x, 3.0, 4.05, 2.0, f'**{head}**\n{body}', size=19, fill=fill)
    if i:
        s.line(x - 1.15, 4.0, x - .05, 4.0, arrow=True, weight=2.5)
s.text(15.65, 3.4, 1.2, .4, 'PASS', size=15, bold=True, align=CENTER)
s.line(13.63, 5.05, 13.63, 5.75, colour=ORANGE, weight=3)
s.line(13.63, 5.75, 8.38, 5.75, colour=ORANGE, weight=3)
s.line(8.38, 5.75, 8.38, 5.07, colour=ORANGE, weight=3, arrow=True)
s.text(8.0, 5.9, 6.0, .5, '**FAIL:** send back the error message', size=18, align=CENTER)
s.text(1.11, 7.0, 19.8, .5, 'A SAVED ANSWER TO "WRITE A PYTORCH DATASET FOR MY DATAFRAME"', size=17, bold=True)
for i, (label, ok) in enumerate([('is a Dataset', 1), ('right length', 1), ('right values', 1), ('x is float32', 0), ('y is (1,)', 0), ('batch shapes', 0)]):
    s.box(1.11 + i * 3.34, 7.7, 3.1, 1.1, f'{"✓" if ok else "✗"} {label}', size=17, fill=s.fg if ok else ORANGE, line=False, colour=WHITE)
s.text(1.11, 9.25, 19.8, .8, '**Three of six.** The values are right. The request never mentioned type or shape.', size=23)

s = d.blue('THE CHECK DECIDES, NOT THE LOOK', P, '''
[13:00] Exercise 1. The specification is in the notebook. Copy it into your assistant and paste the whole answer into the cell. Or type the four steps with me.

[LIVE DEMO: paste the specification into Copilot Chat, copy the answer into the notebook and run the check. If Copilot is slow or offline, open the solution under the exercise and use that]

Step 1: the five inputs, float32. Step 2: the target, with double brackets, so that the shape is N by 1 and not N. Remember this detail. Step 3: the number of rows. Step 4: one row.

Your assistant probably wrote it differently from mine. That is fine. The check does not care how it looks.

If it fails, send the failing check back to the assistant, not "it doesn't work".

[move on at minute 21]
''')
s.pill('TYPE OR GENERATE · EXERCISE 1')
bottom = s.code(1, 1.11, 2.9, 12.9)
s.text(14.7, 3.1, 6.2, .5, 'TWO WAYS', size=20, bold=True)
s.text(14.7, 3.8, 6.2, 5, '**Generate:** paste the specification into your assistant, and its answer into the cell.\n**Type:** follow the four steps.\nThen run the same check.\n**It fails?** Send back the failing check, not "it doesn\'t work".', size=22, gap=18)
s.text(1.11, 9.55, 19.8, .7, 'This data is public, so any tool is fine.', size=20)

# ------------------------------------------------------------------ part 3: bugs
P = 'PART III'
s = d.divider('PART III:', 'FIND THE SIX BUGS', 'A tidy, commented, plausible training script. Two bugs in each part.', P, '''
[21:00] Part three, the main exercise. We asked for a complete experiment: train a network on the airfoil data, choose the learning rate, report the test score. The answer looks professional. It has six bugs.
''')
for r in range(2):
    for c in range(3):
        s.box(15.3 + c * 1.95, 3.3 + r * 1.95, 1.5, 1.5, '?', size=40, fill=ORANGE, line=False, colour=WHITE, shape=OVAL)

s = d.grey('TWO BUGS IN EACH PART', P, '''
[21:20] The script has three parts, and each part is one exercise with two bugs. Prepare the data. Train. Choose and report.

For each part: read first. Can you see them? Then run the check. It names the bugs and gives a hint. Then fix, with or without your assistant, and check again.

You have about four minutes for each part.
''')
s.live('fig-bugs', 'HUNT FOR THE BUGS')
for i, (head, body) in enumerate([('PREPARE', 'load, split, scale,\nmake tensors'), ('TRAIN', 'forward, loss,\ngradients, update'),
                                  ('CHOOSE AND REPORT', 'predict, pick the\nlearning rate, score')]):
    x = 1.11 + i * 7.05
    s.text(x, 2.85, 5.7, .4, f'EXERCISE {i + 2}', size=16, align=CENTER)
    s.box(x, 3.35, 5.7, 2.3, f'**{head}**\n{body}', size=21)
    if i:
        s.line(x - 1.3, 4.5, x - .05, 4.5, arrow=True, weight=2.5)
    for k in range(2):
        s.box(x + 1.85 + k * 1.1, 5.95, .9, .9, '?', size=22, fill=ORANGE, line=False, colour=WHITE, shape=OVAL)
s.flow(1.11, 8.0, 19.8, ['1 READ\ncan you see them?', '2 CHECK\nnames and hints', '3 FIX\nalone or with AI', '4 CHECK AGAIN\n2 of 2'], h=1.5, size=19)

s = d.blue('PREPARE: TWO BUGS, NO CRASH', P, '''
[22:00] Exercise 2. Read these lines for thirty seconds. Nothing here crashes.

[let them work, then run the check together]

Bug 1: the scaler is fitted on X, all of it, including the test rows. Fit it on X_train.

Bug 2: the target. One pair of brackets gives shape N. The network's output is N by 1. You saw the double brackets in exercise 1.

[move on at minute 25:30]
''')
s.pill('FIX · EXERCISE 2')
bottom = buggy(s, 2, 1.11, 2.9, 19.8, 'def prepare_data', '(y_train - mean)')
s.text(1.11, bottom + .5, 19.8, 1.6, '**Ask of every line:** has it seen the test data? What shape does it return?', size=24)

s = d.grey('ONE MISSING BRACKET, SIXTEEN ERRORS', P, '''
[25:30] Why does the shape matter so much? With shapes N by 1 and N by 1, the loss compares each prediction with its own target. Four predictions, four errors.

With a target of shape N, PyTorch stretches both sides and compares every prediction with every target. Four predictions, sixteen errors. The best the network can do is predict the average. PyTorch prints a warning and carries on.

One line protects you: assert that the two shapes are equal before every loss.
''')
s.live('fig-broadcasting', 'CHANGE THE SHAPE')
for x, head in ((1.11, 'target (4, 1): **4 errors**'), (11.4, 'target (4,): **16 errors**')):
    s.text(x, 2.85, 9.5, .6, head, size=24)
c = .95
for k in range(4):
    s.box(1.7, 4.0 + k * c, c, c, fill=BLUE, line=GREY)
    s.box(4.3, 4.0 + k * c, c, c, fill=MID, line=GREY)
    s.box(6.9, 4.0 + k * c, c, c, fill=ORANGE, line=GREY)
    s.box(11.6, 4.0 + k * c, c, c, fill=BLUE, line=GREY)
    s.box(13.55 + k * .55, 5.43, .55, c, fill=MID, line=GREY)
    for j in range(4):
        s.box(16.9 + j * c, 4.0 + k * c, c, c, fill=ORANGE, line=GREY)
for x, sign in ((2.95, '−'), (5.55, '='), (12.6, '−'), (15.95, '=')):
    s.text(x, 5.45, 1.0, .9, sign, size=34, align=CENTER, anchor='middle')
for x, w, label in ((1.2, 2, 'prediction'), (3.8, 2, 'target'), (6.4, 2, 'errors'), (11.1, 2, 'prediction'), (13.65, 2, 'target'), (17.8, 2, 'errors')):
    s.text(x, 8.0, w, .4, label, size=16, align=CENTER)
s.panel([('', 'assert pred.shape == y.shape')], 1.11, 8.75, 9.2, size=20, title='before every loss', name='panel')
s.text(11.4, 9.0, 9.5, 1.3, 'No error, only a warning. The model learns **the average** and nothing else.', size=22)

s = d.blue('TRAIN: THIS ONE CRASHES. WHEN?', P, '''
[27:00] Exercise 3. This part does crash. In the first step, or later? Decide, then run the check.

[run the check cell]

The first step works. The second one crashes: a variable needed for the gradient has been modified. Copy this error message into your assistant, together with the loop.

The order must be: reset, forward, loss, backward, step. Bug 3: there is no zero_grad. Bug 4: step comes before backward.

A trap. If you only add zero_grad, the crash disappears, and all looks well. But now the gradients are wiped just before the update, so the model never learns. A missing error message is not a check.

[move on at minute 30:30]
''')
s.pill('FIX · EXERCISE 3')
bottom = buggy(s, 3, 1.11, 2.9, 11.6, 'def train', 'return model')
s.text(13.4, 3.0, 7.5, .5, 'REMEMBER SESSION 3', size=20, bold=True)
for i, step in enumerate(['reset the gradients', 'forward and loss', 'loss.backward()', 'optimizer.step()']):
    s.box(13.4, 3.7 + i * 1.1, 6.4, .8, f'{i + 1}  {step}', size=19)
    if i:
        s.line(16.6, 3.42 + i * 1.1, 16.6, 3.68 + i * 1.1, arrow=True)
s.text(1.11, 8.9, 19.8, 1.4, '**Try it:** give your assistant the full error message and the loop.\nDoes its answer pass both checks, or does it only stop the crash?', size=23)

s = d.grey('CHOOSE AND REPORT: IS IT AN HONEST SCORE?', P, '''
[30:30] Exercise 4. The code is longer, but only two lines are wrong. One is in predict, one is in run_experiment.

[let them work, then run the check]

Bug 5: no model.eval, so dropout stays on. Call predict twice and you get two different answers.

Bug 6: the learning rate is chosen with the test set. Then the test score is no longer an independent result. The validation split is already there, it is just not used.

Then run the whole experiment. All six checks should be green.

[move on at minute 33:30]
''')
s.pill('FIX · EXERCISE 4')
bottom = buggy(s, 4, 1.11, 2.75, 19.8, 'def run_experiment', 'epochs=epochs, lr=lr)', size=19)
buggy(s, 4, 1.11, bottom + .35, 8.6, 'def predict', 'return model(X)', size=19)
s.text(10.4, bottom + .6, 10.5, 2.4, '**Call predict twice.** Do you get the same answer?\n**Follow the test set.** Who sees it before the final score?', size=23, gap=16)

s = d.blue('THREE OF THE SIX LEAVE A GOOD SCORE', P, f'''
[33:30] We put each bug back on its own and ran the experiment on five random splits. This is the test score that the script reports.

The correct code gives {SCORE['none']:.2f}. Three bugs ruin the score, so you would notice. The wrong shape even gives minus 300, because the score compares everything with everything too.

But look at the top. The leaking scaler, the learning rate chosen on the test set, and the missing eval all leave a score above 0.9. Here the two leaks change nothing you can measure. With a small dataset, or with hundreds of settings to choose from, the same mistakes can make a result look better than it is.

So a good score does not prove that the code is right. You have to read it.
''')
s.live('fig-scores', 'SEE EACH BUG’S SCORE')
bars = [('correct code', 'none', 'none'), ('1 scaler sees all data', 'scaler', 'fit(X_train)'),
        ('6 chosen on the test set', 'test_set', 'use a validation split'), ('5 no model.eval()', 'eval', 'eval() + inference_mode()'),
        ('3 no zero_grad()', 'zero_grad', 'reset in every step'), ('4 step before backward', 'order', 'backward, then step'),
        ('2 target shape (N,)', 'shape', 'df[["spl_db"]]')]
s.text(1.11, 2.75, 5.6, .5, 'BUG', size=17, bold=True)
s.text(7.3, 2.75, 8, .5, 'TEST R² REPORTED BY THE SCRIPT', size=17, bold=True)
s.text(15.6, 2.75, 5.3, .5, 'FIX', size=17, bold=True)
for i, (label, key, fix) in enumerate(bars):
    y, v = 3.35 + i * .82, SCORE[key]
    s.text(1.11, y, 6, .6, label, size=19, anchor='middle', bold=i == 0)
    width = .55 if v < -1 else max(abs(v) * 5.8, .06)
    s.box(7.3, y + .06, width, .48, fill=GREY if v > .5 else ORANGE, line=False)
    s.text(7.3 + width + .2, y, 4, .6, f'{v:.0f}'.replace('-', '−') if v < -1 else f'{v:.2f}'.replace('-', '−'), size=19, bold=True, anchor='middle')
    if i:
        s.text(15.6, y, 5.3, .6, fix, size=19, anchor='middle')
s.text(1.11, 9.3, 19.8, .8, '**A good score does not prove that the code is right.** Read the code, and check it.', size=23)
s.source('Airfoil data, mean of five random splits, one bug at a time. The scores near zero vary between −0.3 and +0.3.')

# ------------------------------------------------------------------ part 4: tests
P = 'PART IV'
d.question('"A function always returns zero. A test checks its shape and its sign. Does the test fail?"', P, '''
[35:00] Part four: tests. Assistants write tests quickly, and they are good at it. But look at this case.

The function should compute the reconstruction error, as in the anomaly detector of session 3. Somebody broke it, and it always returns zero. The test checks that there is one value per sample, and that no value is negative.

Does the test fail? [pause, then run the first cell of section 5]

It passes. Zero has the right shape, and zero is not negative.
''')

s = d.grey('TEST WITH AN ANSWER YOU KNOW', P, '''
[36:30] Exercise 5. Type with me. A good test uses an input for which you know the answer.

Step 1: two samples of ten zeros. Step 2: a copy. Step 3: make the second sample wrong by 3 everywhere. Its mean squared error must be 3 squared, which is 9. The first sample is perfect, so 0. Step 4: call the function. Step 5: assert that the result is 0 and 9.

[switch to the notebook, then run the check cell]

The check runs your test twice: on the correct function, where it must pass, and on the broken one, where it must fail. Do this with every test an assistant writes for you. Break the code on purpose, and see whether the test notices.

[move on at minute 42]
''')
s.pill('TYPE ALONG · EXERCISE 5')
s.code(5, 1.11, 2.9, 11.6)
for j, head in enumerate(['correct', 'always zero']):
    s.text(15.35 + j * 2.85, 3.0, 2.7, .5, head, size=18, bold=True, align=CENTER)
for i, (head, results) in enumerate([('SHAPE\nTEST', ('passes', 'passes')), ('VALUE\nTEST', ('passes', 'FAILS'))]):
    y = 3.65 + i * 1.75
    s.text(13.3, y, 2.0, 1.5, head, size=18, bold=True, anchor='middle', gap=0)
    for j, result in enumerate(results):
        missed = i == 0 and j == 1
        s.box(15.35 + j * 2.85, y, 2.7, 1.5, result + ('\nbug missed' if missed else '\nbug caught' if result == 'FAILS' else ''),
              fill=ORANGE if missed else BLUE, line=False, colour=WHITE, size=17)
s.text(1.11, 8.3, 19.8, 1.9, 'Wrong by 3 everywhere, so the mean squared error is **3² = 9**.\n**Break the code on purpose.** A test that still passes is not testing what you think.', size=24, gap=16)

# ------------------------------------------------------------------ close
P = 'CLOSE'
s = d.blue('BEFORE YOU TRUST IT', P, '''
[42:00] The checklist. It is in the notebook, and on the one-page cheat sheet in the docs folder.

Run it on something small where you know the answer. Follow the test set. Check the order and the mode. Assert the shapes. Break the code and see whether the tests notice. Check that every function and every package exists. Commit the code with its tests and versions. And respect the data rules.
''')
s.live('fig-checklist', 'USE THE CHECKLIST')
items = [('KNOWN ANSWER', 'Run it on a tiny input that you can compute by hand'), ('SPLIT', 'Nothing learns from the test set, not even a scaler'),
         ('LOOP', 'Reset, forward, loss, backward, step. eval() to predict'), ('SHAPES', 'assert pred.shape == y.shape'),
         ('TESTS', 'Break the code. Does a test fail?'), ('NAMES', 'Does the function exist? Is it the right package?'),
         ('RECORD', 'Commit code, tests and versions. Keep the prompts'), ('DATA', 'Restricted information only in approved tools')]
for i, (head, body) in enumerate(items):
    x, y = 1.11 + (i % 2) * 10.05, 2.95 + (i // 2) * 1.8
    s.box(x, y, 9.75, 1.45)
    s.box(x + .3, y + .5, .45, .45, weight=2)
    s.text(x + 1.1, y + .2, 8.4, .5, head, size=19, bold=True)
    s.text(x + 1.1, y + .72, 8.5, .6, body, size=18)

s = d.grey('MORE AUTONOMY NEEDS MORE CHECKING', P, '''
[43:15] One last picture, for what comes next. Assistants differ in how much they do on their own. Inline suggestions: read them. Chat: check the answer. Edits across files: review every change. An agent, which edits files and runs commands: it needs tests that it must pass, and you approve each command.

If you try an agent: a separate git branch, the smallest permissions that work, and no passwords or CSF3 keys where it can read them. Files and web pages can contain hidden instructions for an agent. That is called prompt injection.

The details are in take-home section D.
''')
for i, (head, does, you) in enumerate([('INLINE', 'suggests the next lines', 'read it'), ('CHAT', 'answers and explains', 'check it'),
                                       ('EDIT', 'proposes changes to files', 'review every change'),
                                       ('AGENT', 'edits files and runs commands', 'tests, and approve each command')]):
    x, h = 1.11 + i * 5.05, 2.1 + i * 1.0
    s.card(x, 8.0 - h, 4.65, h, head, does, size=18, fill=s.fg if i == 3 else None)
    s.text(x, 8.2, 4.65, .9, f'**YOU:** {you}', size=18)
s.text(1.11, 3.0, 9.5, 1.6, '**Least permission:** a separate git branch, no passwords or CSF3 keys within reach, and tests that must pass.', size=21)
s.source('GitHub Blog, "Copilot ask, edit, and agent modes", 2025. OWASP Top 10 for Agentic Applications 2026.')

s = d.blue('TAKE THIS HOME', P, '''
[44:15] To summarise. Two questions before you paste: is the tool approved, and may this data go in? Ask for something that can be checked. Let the check decide. And do not trust a test until you have seen it fail.

Next Monday, 22 February, you build convolutional networks, segmentation models and foundation models. Use your assistant, and verify.

Any questions? [finish by minute 45. The closing Q&A starts at 16:45]
''')
s.text(1.11, 3.0, 10.8, .5, 'TODAY YOU', size=20, bold=True)
s.text(1.11, 3.75, 10.8, 5, '- **Checked** which tools and which data are allowed\n- **Specified** a Dataset so that a check could judge it\n- **Repaired** six bugs, three of them invisible in the score\n- **Wrote** a test that catches a broken function', size=24, gap=22)
s.text(13.2, 3.0, 7.7, .5, 'IN THE TAKE-HOME PART', size=20, bold=True)
s.text(13.2, 3.75, 7.7, 5, '- Invented and outdated functions\n- More tests and edge cases\n- Disclosure template\n- Rules for coding agents\n- A request template for your research', size=22, gap=16)
s.line(1.11, 8.6, 20.91, 8.6, weight=1)
s.text(1.11, 8.95, 19.8, .8, '**Day 2, Monday 22 February:** convolutional networks learn to recognise defects in steel. Bring your assistant, and verify.', size=22)

d.save()
