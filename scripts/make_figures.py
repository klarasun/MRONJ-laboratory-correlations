"""Journal-format exports of Fig. 1 and Fig. 2 (Clinical Oral Investigations).

Design (domains, node layout, colours) is imported from the authors' original
plot_results.py so that it is defined in one place. Only journal requirements are
changed (G1 R11-R14): 174 mm width; 8-9 pt lettering at final size; lines >= 0.3 pt;
sans-serif font (Arial final, Liberation Sans draft, decision D7); positive and
negative correlations distinguished by line style as well as colour; file names
Fig1/Fig2; vector PDF and EPS with embedded fonts.

Usage: python make_figures.py --code-dir CODE --results DIR --ext EXT.json --outdir OUT --preview-dir PREV [--font NAME]
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--code-dir', type=Path, required=True); ap.add_argument('--results', type=Path, required=True)
ap.add_argument('--ext', type=Path, required=True); ap.add_argument('--outdir', type=Path, required=True)
ap.add_argument('--preview-dir', type=Path, required=True)
ap.add_argument('--pair-curves', type=Path, required=True, help='pair_curves.json: GGT at the quartiles of ALT (Fig. 2b, decision D52)')
ap.add_argument('--font', default='Liberation Sans', help='Use Arial for the final export (D7)')
a = ap.parse_args()
sys.path.insert(0, str(a.code_dir.resolve()))
import matplotlib
matplotlib.use('Agg')
import plot_results as pr          # authors' design: DOMAINS, network_layout, colours
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D

MM = 1 / 25.4
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': [a.font], 'font.size': 8,
                     'axes.titlesize': 9, 'axes.labelsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
                     'legend.fontsize': 8, 'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6,
                     'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False,
                     'text.color': 'black', 'axes.labelcolor': 'black', 'xtick.color': 'black', 'ytick.color': 'black',
                     'axes.edgecolor': 'black',  # same as Fig. S1 (build_supplement.py)
                     'savefig.facecolor': 'white', 'figure.facecolor': 'white'})
font_file = font_manager.findfont(font_manager.FontProperties(family=a.font), fallback_to_default=False)
a.outdir.mkdir(parents=True, exist_ok=True); a.preview_dir.mkdir(parents=True, exist_ok=True)


def save(fig, stem, eps=False):
    """PDF (vector, for LaTeX), optional EPS (vector, no transparency), and RGB TIFF at
    1200 dpi with LZW compression (meets the line-art minimum, G1 R11)."""
    from PIL import Image
    fig.savefig(a.outdir / f'{stem}.pdf')
    if eps: fig.savefig(a.outdir / f'{stem}.eps')
    png = a.preview_dir / f'{stem}_1200dpi.png'; fig.savefig(png, dpi=1200)
    im = Image.open(png).convert('RGB'); im.save(a.outdir / f'{stem}.tif', compression='tiff_lzw', dpi=(1200, 1200))
    im.reduce(2).save(a.preview_dir / f'{stem}.png'); png.unlink()
    plt.close(fig)


# ------------------------------------------------------------------ Fig. 1
# Layout follows pr.network_layout(); spacing is widened only so that 8-pt labels fit
# inside their boxes at 174 mm (the original 240-mm figure would print at 6.6 pt).
p, edges, *_ = pr.read_reports(a.results)
sel = [e for e in edges.values() if max(abs(e['rho_nonsevere']), abs(e['rho_severe'])) >= .30]
centers0, _ = pr.network_layout()
LABEL = {'Inflammation': 'Leukocytes'}                      # decision D52
HIGHLIGHT = ({'ALT', 'GGT'},)                                # pair that differed after permutation calibration (D64, D68)
centers = [(np.sign(cx) * 2.02 if cx else 0., cy) for cx, cy in centers0]
NODE_W, NODE_H, DX, DOM_HW = .88, .33, .47, .97
pos = {}
for (_, labs, _), (cx, cy) in zip(pr.DOMAINS, centers):
    offs = [(-DX, .23), (DX, .23), (-DX, -.25), (DX, -.25)] if len(labs) == 4 else [(-DX, .23), (DX, .23), (0, -.25)]
    for nm, (dx, dy) in zip(labs, offs): pos[nm] = (cx + dx, cy + dy)
width = lambda r: .5 + 2.0 * abs(r)            # points at final size; minimum 1.1 pt at |r| = 0.30
LS = lambda r: '-' if r > 0 else (0, (3.2, 1.6))
def opaque(color, alpha):                       # EPS has no transparency: blend with white instead
    c = np.array(matplotlib.colors.to_rgb(color)); return tuple(alpha * c + (1 - alpha))
fig, axs = plt.subplots(1, 2, figsize=(174 * MM, 100 * MM))   # 100 mm keeps the node scale of the 96-mm version with the two-row legend (D52)
fig.subplots_adjust(left=.005, right=.995, top=.93, bottom=.135, wspace=.02)   # room for the two-row legend (D52)
fit_checks = []
for ax, key, lab, n in zip(axs, ('rho_nonsevere', 'rho_severe'), ('a', 'b'), p['class_counts']):
    ax.set(xlim=(-3.05, 3.05), ylim=(-2.81, 2.94), aspect='equal'); ax.axis('off')
    ax.set_title(f'{lab}  Stage {"I/II" if lab == "a" else "III"} (n = {n})', loc='left', fontweight='bold', pad=2)
    for (label, labs, color), (cx, cy) in zip(pr.DOMAINS, centers):
        ax.add_patch(FancyBboxPatch((cx - DOM_HW, cy - .50), 2 * DOM_HW, 1.02, boxstyle='round,pad=.02,rounding_size=.14',
                                    fc=opaque(color, .10), ec=opaque(color, .68), lw=.6, zorder=0))
        ax.text(cx, cy + .66 if cy > 0 else cy - .66, LABEL.get(label, label), ha='center', va='center', fontsize=8, fontweight='bold')
    for e in sorted(sel, key=lambda d: abs(d[key])):
        r = e[key]; x, y = zip(*(pos[nm] for nm in e['edge']))
        hl = set(e['edge']) in HIGHLIGHT
        if hl:   # black outline under the two pairs that differed after maxT adjustment
            ax.plot(x, y, c='black', lw=width(r) + 1.4, ls='-', solid_capstyle='round', zorder=1.5)
        if r != 0:
            ax.plot(x, y, c=opaque(pr.ORANGE if r > 0 else pr.BLUE, .35 + .5 * abs(r)), lw=width(r), ls=LS(r),
                    solid_capstyle='round', dash_capstyle='butt', zorder=2 if hl else 1)
    for _, labs, color in pr.DOMAINS:
        for nm in labs:
            x, y = pos[nm]
            box = FancyBboxPatch((x - NODE_W / 2, y - NODE_H / 2), NODE_W, NODE_H, boxstyle='round,pad=.012,rounding_size=.075',
                                 fc='white', ec=color, lw=.7, zorder=3)
            ax.add_patch(box); txt = ax.text(x, y, nm, ha='center', va='center', fontsize=8, zorder=4)
            fit_checks.append((nm, box, txt, ax))
handles = [Line2D([0], [0], color=pr.ORANGE, lw=1.6, ls='-', label='Positive correlation'),
           Line2D([0], [0], color=pr.BLUE, lw=1.6, ls=(0, (3.2, 1.6)), label='Negative correlation')]
handles += [Line2D([0], [0], color=pr.GRAY, lw=width(r), label=f'|r| = {r:.1f}') for r in (.3, .6, .9)]
from matplotlib.legend_handler import HandlerTuple
hl_handle = (Line2D([0], [0], color='black', lw=3.0), Line2D([0], [0], color=pr.ORANGE, lw=1.6))
# two rows (column-major fill): positive / negative / maxT pair over the three |r| widths
hs = [handles[0], handles[2], handles[1], handles[3], hl_handle, handles[4]]
ls = [h.get_label() for h in hs[:4]] + ['Differed after permutation calibration', handles[4].get_label()]
fig.legend(handles=hs, labels=ls, handler_map={tuple: HandlerTuple(ndivide=1)}, loc='lower center', bbox_to_anchor=(.5, .003),
           ncol=3, frameon=False, handlelength=2.6, columnspacing=2.0, labelspacing=.35)
fig.canvas.draw(); rend = fig.canvas.get_renderer()
margins = []
for nm, box, txt, ax in fit_checks:
    tb = txt.get_window_extent(rend); bb = box.get_window_extent(rend)
    margins.append(((min(tb.x0 - bb.x0, bb.x1 - tb.x1)) / fig.dpi * 25.4, nm))
min_margin = min(margins)
save(fig, 'Fig1', eps=True)
print('Fig1 label-to-box minimum horizontal margin: %.2f mm (%s)' % min_margin)

# ------------------------------------------------------------------ Fig. 2
ext = json.loads(a.ext.read_text(encoding='utf-8')); pc = json.loads(a.pair_curves.read_text(encoding='utf-8'))
COL = {'Q25': '#2C6FAC', 'Q50': '#6E6E6E', 'Q75': '#C0502A'}; LQ = {'Q25': (0, (4, 2)), 'Q50': (0, (1.2, 1.6)), 'Q75': '-'}
fig, axes = plt.subplots(1, 2, figsize=(174 * MM, 74 * MM), sharey=True)
# panel a: GGT at the quartiles of UREA; panel b: GGT at the quartiles of ALT (decision D52); 'urea' holds the moderator
PANELS = ((ext['curves']['GGT_linear'], 'UREA', 'mmol/L', '{:.2f}', 'a'), (pc['curves']['GGT_by_ALT_linear'], 'ALT', 'U/L', '{:.0f}', 'b'))
for ax, (cv, mod, unit, fmt, lab) in zip(axes, PANELS):
    for q in ('Q25', 'Q50', 'Q75'):
        c = cv['curves'][q]; x = np.array(c['enzyme'])
        ax.fill_between(x, 100 * np.array(c['ci_low']), 100 * np.array(c['ci_high']), color=COL[q], alpha=.12, lw=0)
        ax.plot(x, 100 * np.array(c['probability']), color=COL[q], ls=LQ[q], lw=1.4, label=f'{mod} {fmt.format(c["urea"])} {unit} ({q})')
    ax.set_xlabel('GGT (U/L)'); ax.set_ylim(0, 60); ax.set_xlim(x.min(), x.max())
    ax.set_title(lab, loc='left', fontweight='bold'); ax.legend(frameon=False, loc='upper left', handlelength=2.6)
axes[0].set_ylabel('Estimated stage III probability (%)')
fig.tight_layout(w_pad=1.5)
save(fig, 'Fig2', eps=False)  # CI shading uses transparency: PDF + TIFF only
print('Fig1 edges:', len(sel), '| font:', font_file)
