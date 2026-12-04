"""
Extract the standard-approach (ST, solid line) curves of Bernardi et al. (2003a), figures 7-14 panel (a)
(R_et = 12.5 cm), from the vector graphics of the published PDF:

    D. Bernardi, V. Colombo, E. Ghedini, A. Mentrelli, "Comparison of different techniques for the
    FLUENT-based treatment of the electromagnetic field in inductively coupled plasma torches",
    Eur. Phys. J. D 27, 55-72 (2003).

The article is not distributed with this repository; supply your own copy of the publisher PDF.

Method (no manual digitising): every page is converted to SVG with pdftocairo and the text positions are read
with pdftotext -bbox (both from poppler-utils). Panel (a) is the top-left plot frame; the axes are calibrated
by a linear fit through the numeric tick labels; the ST curve is the longest solid thin path that starts at the
left edge of the frame. x is converted from cm to m and the values are multiplied by the axis-label factor
(10^2 V/m for E, 10^3 A/m for H_z).

Usage:  python scripts/validation/extract_bernardi_em_profiles.py path/to/Bernardi2003_EPJD27_55.pdf
Output: data/validation/bernardi2003a_em/bernardi2003a_fig<N>a_<quantity>.csv  (columns r_m or z_m, value_SI)
"""
import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]  # repository root
_PDF_ARG = str(_Path(_sys.argv[1]).resolve()) if len(_sys.argv) > 1 else None   # resolve before chdir
_sys.path.insert(0, str(_ROOT)); _os.chdir(_ROOT)
import os, re, subprocess, sys, tempfile, numpy as np
if _PDF_ARG is None:
    sys.exit(__doc__)
PDF = _PDF_ARG
OUT = "data/validation/bernardi2003a_em"
_SVG = _os.path.join(tempfile.mkdtemp(), "page.svg")
FIGS = {7: (9, 'E_real_radial', 1e2), 8: (10, 'E_imag_radial', 1e2), 9: (11, 'Hz_real_radial', 1e3), 10: (12, 'Hz_imag_radial', 1e3),
        11: (13, 'E_real_axial', 1e2), 12: (14, 'E_imag_axial', 1e2), 13: (15, 'Hz_real_axial', 1e3), 14: (16, 'Hz_imag_axial', 1e3)}
def words(page):
    out = subprocess.run(['pdftotext', '-bbox', '-f', str(page), '-l', str(page), PDF, '-'], capture_output=True, text=True).stdout
    W = []
    for m in re.finditer(r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">([^<]*)</word>', out):
        x0, y0, x1, y1 = map(float, m.groups()[:4]); W.append(((x0 + x1) / 2, (y0 + y1) / 2, m.group(5)))
    return W
def paths(page):
    subprocess.run(['pdftocairo', '-svg', '-f', str(page), '-l', str(page), PDF, _SVG], check=True)
    s = open(_SVG).read(); out = []
    for p in re.findall(r'<path[^>]*?/>', s, re.S):
        d = re.search(r' d="([^"]*)"', p).group(1)
        if 'C' in d: continue
        nums = list(map(float, re.findall(r'-?\d+\.?\d*', d)))
        pts = np.array(nums).reshape(-1, 2); pts[:, 1] = 842 - pts[:, 1]     # to top-down page coords
        sw = re.search(r'stroke-width="([\d.]+)"', p); dash = 'dasharray' in p
        out.append(dict(pts=pts, sw=float(sw.group(1)) if sw else None, dash=dash, n=len(pts)))
    return out
for fig, (page, name, scale) in FIGS.items():
    P = paths(page); W = words(page)
    frames = [p for p in P if p['n'] == 8 and p['sw'] is not None and p['sw'] < 0.6]
    # panel (a): top-left frame
    ymin = min(p['pts'][:, 1].min() for p in frames)
    top = [p for p in frames if p['pts'][:, 1].min() < ymin + 20]
    fr = min(top, key=lambda p: p['pts'][:, 0].min())
    x0, x1 = fr['pts'][:, 0].min(), fr['pts'][:, 0].max(); y0, y1 = fr['pts'][:, 1].min(), fr['pts'][:, 1].max()
    num = lambda t: re.fullmatch(r'[−-]?\d+(\.\d+)?', t.replace('−', '-'))
    xt = [(x, float(t.replace('−', '-'))) for x, y, t in W if num(t) and x0 - 5 < x < x1 + 5 and y1 + 1 < y < y1 + 12]
    yt = [(y, float(t.replace('−', '-'))) for x, y, t in W if num(t) and x0 - 14 < x < x0 and y0 - 5 < y < y1 + 5]
    ax = np.polyfit([a for a, b in xt], [b for a, b in xt], 1); ay = np.polyfit([a for a, b in yt], [b for a, b in yt], 1)
    cands = [p for p in P if not p['dash'] and p['sw'] is not None and p['sw'] < 0.6 and p['n'] > 20 and p is not fr
             and p['pts'][:, 0].min() < x0 + 3 and y0 - 2 < p['pts'][:, 1].mean() < y1 + 2]
    st = max(cands, key=lambda p: p['n'])
    X = np.polyval(ax, st['pts'][:, 0]); Y = np.polyval(ay, st['pts'][:, 1]) * scale
    xs = X / 100.0                               # cm -> m
    os.makedirs(OUT, exist_ok=True)
    np.savetxt(f'{OUT}/bernardi2003a_fig{fig}a_{name}.csv', np.c_[xs, Y], delimiter=',',
               header=('r_m' if 'radial' in name else 'z_m') + ',value_SI', comments='', fmt='%.6g')
    print(fig, name, 'xticks', [b for a, b in xt], 'yticks', [b for a, b in yt], 'n', st['n'], 'x %.3f..%.3f m' % (xs.min(), xs.max()), 'y %.4g..%.4g' % (Y.min(), Y.max()))
