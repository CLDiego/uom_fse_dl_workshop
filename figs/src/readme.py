"""Draw the images of the README from the home page of the website. Run this file to rebuild figs/readme/*.png.

    pip install playwright && playwright install chromium
    python figs/src/readme.py

The session tiles are the ones on ``website/index.html``, so run it again after a change to them or to the dates.
Set ``CHROMIUM`` to use a browser that is already installed.
"""

import base64
import io
import os
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'figs' / 'readme'
LOGO = base64.b64encode((ROOT / 'figs' / 'src' / 'uom_logo.png').read_bytes()).decode()

STYLE = """
.shot{position:absolute;left:0;top:0;z-index:99;background:var(--ink)}
.shot *{transition:none!important}
.shot>.tile{width:100%;height:100%;border:1px solid var(--ink)}
.hero-shot{display:grid;grid-template-columns:minmax(0,1.75fr) minmax(0,1fr);grid-template-rows:minmax(0,1.12fr) minmax(0,1fr);gap:1px;border:1px solid var(--ink)}
.hero-shot .title{grid-row:1/-1;padding:22px 26px}
.hero-shot .title .top{font-size:21px}
.hero-shot .title h1{font-size:150px;line-height:1.02}
.hero-shot .title svg{position:absolute;right:26px;top:66px;width:250px;height:auto;margin:0;overflow:visible}
.hero-shot .side{padding:18px 20px}
.hero-shot .side .name{font-size:29px}
.hero-shot .side ol{font-size:18px}
.hero-shot .logo{width:178px;height:auto;flex:none;margin:0;display:block}
.bar-shot .tile{justify-content:center;padding:0 16px}
.bar-shot [style*="--violet)"]{color:#fff}
.bar-shot .name{font-size:21px;letter-spacing:-.02em}
.button-shot{font:600 15px/34px var(--sans);background:var(--violet);color:#fff;text-align:center;letter-spacing:-.01em}
"""

HERO = f"""
<div class="tile title" style="--c:var(--pink)">
  <p class="top"><span>PyTorch, hands on</span><span>Feb 2027</span></p>
  <svg id="heronet" viewBox="0 0 300 130"></svg>
  <h1>Deep<br>learning</h1>
  <p class="top"><span>A pre-read and seven sessions on real research data.</span></p>
</div>
<div class="tile side"><span class="name">Two afternoons</span>
  <ol><li><b>Day 1</b>Monday 15 February</li><li><b>Day 2</b>Monday 22 February</li><li><b>Time</b>12:00 to 17:00</li></ol></div>
<div class="tile side dark"><span class="name">Faculty of Science and Engineering</span>
  <img class="logo" src="data:image/png;base64,{LOGO}"></div>
"""

LINKS = {'website': ('violet', 'Open the website'), 'setup': ('paper', 'Set up Colab'),
         'how-to': ('violet-2', 'How-tos and tips'), 'glossary': ('green', 'Glossary')}


def shoot(page, name, html, width, height, kind=''):
    """Show ``html`` in a box of this size, on top of the page, and save a picture of it."""
    page.evaluate("""([html, w, h, kind]) => {
        document.querySelector('.shot')?.remove();
        const box = document.createElement('div');
        box.className = 'shot ' + kind; box.style.width = w + 'px'; box.style.height = h + 'px'; box.innerHTML = html;
        document.body.append(box);
        const net = box.querySelector('#heronet'); if (net) net.innerHTML = document.querySelector('#art0').innerHTML;
    }""", [html, width, height, kind])
    picture = Image.open(io.BytesIO(page.locator('.shot').screenshot())).convert('RGB')
    picture.quantize(128, dither=Image.Dither.NONE).save(OUT / f'{name}.png', optimize=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get('CHROMIUM'))
        # Without motion, the kernel on tile 5 stays in one place
        page = browser.new_page(viewport={'width': 1280, 'height': 900}, device_scale_factor=3, reduced_motion='reduce')
        page.goto((ROOT / 'website' / 'index.html').as_uri())
        page.add_style_tag(content=STYLE)
        page.evaluate('document.fonts.ready')
        shoot(page, 'hero', HERO, 1000, 420, 'hero-shot')
        for n in range(8):
            shoot(page, f'session-{n}', page.locator(f'.wall .tile[data-n="{n}"]').evaluate('e => e.outerHTML'), 250, 260)
        for name, (colour, text) in LINKS.items():
            shoot(page, name, f'<div class="tile" style="--c:var(--{colour})"><span class="name">{text}</span></div>', 250, 64, 'bar-shot')
        shoot(page, 'colab', 'Open in Colab', 124, 34, 'button-shot')
        browser.close()


if __name__ == '__main__':
    main()
