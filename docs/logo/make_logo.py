"""BITE logo: two inverted Gaussians hang from the axis like teeth; their overlap is red. Run: python make_logo.py"""
import math
import pathlib

out = pathlib.Path(__file__).parent
NAVY, BONE, RED, AXIS = "#0f172a", "#f8fafc", "#e11d48", "#94a3b8"
XS = range(0, 513, 4)


def g(x, c, s=44, a=300):
    return a * math.exp(-((x - c) ** 2) / (2 * s * s))


def f1(x): return g(x, 208)
def f2(x): return g(x, 304)
def lo(x): return min(f1(x), f2(x))
def hi(x): return max(f1(x), f2(x))


def area(f, y0):
    return f"M0,{y0} " + " ".join(f"L{x},{y0 + f(x):.1f}" for x in XS) + f" L512,{y0} Z"


grid = "".join(f'<path d="M{k},0V512M0,{k}H512"/>' for k in range(16, 512, 48))
GRID = f'<g stroke="#fff" stroke-opacity=".09" stroke-width="2" fill="none">{grid}</g>'
ticks = "".join(f"M{k},112v-10" for k in range(112, 448, 48))

# A: dark tile, teeth hang from the x axis
mark_a = f"""<clipPath id="t"><rect width="512" height="512" rx="112"/></clipPath>
<g clip-path="url(#t)"><rect width="512" height="512" fill="{NAVY}"/>{GRID}
<path d="{area(hi, 112)}" fill="{BONE}"/><path d="{area(lo, 112)}" fill="{RED}"/>
<path d="M48,112H464M64,96V448{ticks}" stroke="{AXIS}" stroke-width="4" stroke-linecap="round" fill="none"/></g>"""

# B: the two Gaussians are bitten out of the tile's top edge
mark_b = f"""<mask id="m"><rect width="512" height="512" rx="112" fill="#fff"/><path d="{area(hi, 0)}" fill="#000"/></mask>
<g mask="url(#m)"><rect width="512" height="512" fill="{NAVY}"/>{GRID}</g>
<path d="{area(lo, 0)}" fill="{RED}"/>"""


def svg(body, w=512):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} 512">{body}</svg>\n'


word = (f'<text x="590" y="372" font-family="Inter,Segoe UI,Helvetica,Arial,sans-serif" font-size="330" '
        f'font-weight="800" letter-spacing="8" fill="{NAVY}">BITE</text>')

word_dark = word.replace(f'fill="{NAVY}"', f'fill="{BONE}"')
social = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 640"><rect width="1280" height="640" fill="{BONE}"/>'
          f'<g transform="translate(202,160) scale(0.625)">{mark_a}{word}</g></svg>\n')
files = {"bite-mark.svg": svg(mark_a),
         "bite-lockup.svg": svg(mark_a + word, 1400),
         "bite-lockup-dark.svg": svg(mark_a + word_dark, 1400), "social-preview.svg": social}
for name, text in files.items():
    (out / name).write_text(text, encoding="utf-8")

