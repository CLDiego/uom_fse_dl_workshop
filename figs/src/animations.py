"""Record the animated images of the notebooks from the interactive figures of the website.

    pip install playwright && playwright install chromium
    python figs/src/animations.py            # all sessions
    python figs/src/animations.py SE05       # one session

Each recording operates a figure in ``website/`` step by step and takes one picture per step. Run it again after a
change to one of these figures. Set ``CHROMIUM`` to use a browser that is already installed.
"""

import io
import os
import sys
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
WIDTH = 760
CLEAN = ('.band,.toslide,.skip,figcaption{display:none!important} .in{padding:12px!important} html{scroll-behavior:auto!important}'
         ' .fig{padding:14px!important} *{transition:none!important}')


def slide(page, selector, value):
    """Move a slider, as a person would."""
    page.locator(selector).evaluate('(e, v) => { e.value = v; e.dispatchEvent(new Event("input", {bubbles: true})); }', str(value))


# Each recording does something to the page, then yields how long to show the result, in milliseconds.
def overfitting(page):
    for degree in range(1, 13):
        slide(page, '#degree', degree)
        yield 1400 if degree in (1, 3, 12) else 600


def shapes(page):
    yield 1500
    for name in ('x.unsqueeze(0)', 'torch.stack(images)'):
        page.locator('#ops button', has_text=name).click()
        yield 2600


def learning_rates(page):
    for rate in ('0.05', '0.3', '1.05'):
        page.click('#reset1')
        page.click(f'#lr [data-v="{rate}"]')
        yield 900
        for step in range(14):
            page.click('#one')
            yield 1300 if step == 13 else 280


def patience(page):
    for epochs in range(10, 401, 30):
        slide(page, '#patience', epochs)
        yield 1400 if epochs in (10, 400) else 450


def broadcasting(page):
    for shape in ('1', '0'):
        page.click(f'#target [data-v="{shape}"]')
        yield 2400


def convolution(page):
    page.locator('#cout').scroll_into_view_if_needed()
    box = page.locator('#cout').bounding_box()
    cell = box['width'] / 14
    for row in (2, 6, 10):
        for column in range(14):
            page.mouse.move(box['x'] + (column + .5) * cell, box['y'] + (row + .5) * cell)
            yield 260


def threshold(page):
    for percent in [*range(6, 98, 8)]:
        slide(page, '#cut', percent / 100)
        yield 900 if percent in (6, 94) else 450


def attention(page):
    for button in page.locator('#word button').all():
        button.click()
        yield 1300


# session: (file, page, figure, recording, extra CSS)
RECORDINGS = {
    'SE00': ('overfitting', 'pre-read', 'fig-overfitting', overfitting, ''),
    'SE01': ('image_to_batch', 'pytorch', 'fig-shapes', shapes,
             '#fig-shapes .bar,.opgroups>div:not(:nth-child(2)),#fig-shapes .code{display:none!important}'),
    'SE02': ('learning_rates', 'neural-networks', 'fig-neuron', learning_rates, '#fig-neuron .bar:first-child{display:none}'),
    'SE03': ('patience', 'training', 'fig-early-stopping', patience, ''),
    'SE04': ('broadcasting', 'ai-coding', 'fig-broadcasting', broadcasting, ''),
    'SE05': ('convolution', 'cnn', 'fig-convolution', convolution, ''),
    'SE06': ('dice_threshold', 'segmentation', 'fig-dice', threshold, '#never{display:none!important}'),
    'SE07': ('attention', 'attention', 'fig-attention', attention, '#fig-attention .bar>:nth-child(2){display:none}'),
}


def record(browser, session: str) -> Path:
    name, page_name, figure, steps, css = RECORDINGS[session]
    page = browser.new_page(viewport={'width': WIDTH + 24, 'height': 1000})
    page.goto((ROOT / 'website' / 'sessions' / f'{page_name}.html').as_uri())
    page.add_style_tag(content=CLEAN + css)
    page.evaluate('document.fonts.ready')
    page.wait_for_timeout(300)
    frames, durations = [], []
    for duration in steps(page):
        page.wait_for_timeout(30)
        if steps is not convolution:
            page.mouse.move(0, 0)                       # no hover colours
        shot = page.locator(f'#{figure}').screenshot()
        frames.append(Image.open(io.BytesIO(shot)).convert('RGB'))
        durations.append(duration)
    page.close()
    size = (max(f.width for f in frames), max(f.height for f in frames))
    for i, frame in enumerate(frames):                  # the same size for all, on the paper colour of the website
        canvas = Image.new('RGB', size, '#f6f2e8')
        canvas.paste(frame)
        frames[i] = canvas
    sample = Image.new('RGB', (size[0], size[1] * 3))   # one palette for the whole recording
    for i, k in enumerate((0, len(frames) // 2, len(frames) - 1)):
        sample.paste(frames[k], (0, i * size[1]))
    palette = sample.quantize(64, dither=Image.Dither.NONE)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    out = ROOT / 'figs' / session / f'{name}.gif'
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=False)
    print(f'{out.relative_to(ROOT)}  {size[0]}x{size[1]}  {len(frames)} frames  {out.stat().st_size / 1e3:.0f} kB')
    return out


if __name__ == '__main__':
    with sync_playwright() as p:
        chromium = p.chromium.launch(executable_path=os.environ.get('CHROMIUM'))
        for key in sys.argv[1:] or RECORDINGS:
            record(chromium, key)
        chromium.close()
