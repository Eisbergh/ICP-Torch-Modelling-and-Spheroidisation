import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]  # repository root
_sys.path.insert(0, str(_ROOT)); _sys.path.insert(1, str(_Path(__file__).resolve().parent)); _os.chdir(_ROOT)
import os, sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch
plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "savefig.bbox": "tight", "mathtext.default": "it"})
OUT = "outputs/figures"
def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "svg"): fig.savefig(f"{OUT}/{name}.{ext}")
    fig.savefig(f"{OUT}/{name}.png", dpi=600); plt.close(fig)

# ---------------- schematic (mm) ----------------
# Dimensions as in table 1 and input.py:
#   probe (carrier tube):   outer radius R1 = 3.7, wall t1 = 2.0 (inner radius 1.7), length L1 = 50
#   intermediate tube:      inner radius R2 = 18.8, wall t2 = 2.2 (outer radius 21.0), length L2 = 50
#   confinement tube:       inner radius Ri = 25, wall tw = 3.5, length Lt = 200
#   coil: 3 turns at z = 63, 92, 121, radius Rc = 33, conductor diameter Dc = 6;
#         L3 = 60 (inlet to the upstream edge of the first turn), L4 = 124 (inlet to the downstream edge of the last)
Lt, L1, L2, L3, L4 = 200, 50, 50, 60, 124
R1, t1, R2, t2, Ri, tw, Rc, Dc = 3.7, 2.0, 18.8, 2.2, 25.0, 3.5, 33.0, 6.0
coils = (63, 92, 121)
WALL = dict(fc="0.62", ec="0.15", lw=0.6, zorder=3)
COIL = dict(fc="#c98446", ec="0.15", lw=0.6, zorder=3)
DIM = dict(color="k", lw=0.55)
EXT = dict(color="0.45", lw=0.4, zorder=2)
FS = 8


def geometry(ax, zmax):
    """Half-section above the axis of symmetry (z horizontal, r vertical, mm)."""
    ax.add_patch(Rectangle((0, Ri), min(Lt, zmax), tw, **WALL))
    ax.add_patch(Rectangle((0, R1 - t1), L1, t1, **WALL))
    ax.add_patch(Rectangle((0, R2), L2, t2, **WALL))
    for zc in coils:
        if zc < zmax:
            ax.add_patch(Circle((zc, Rc), Dc / 2, **COIL))
    ax.plot([-4, zmax + 2], [0, 0], color="0.25", lw=0.6, ls=(0, (8, 2, 1.5, 2)), zorder=2)
    ax.plot([0, 0], [0, Ri + tw], color="0.15", lw=0.8, zorder=3)          # inlet plane z = 0


def hdim(ax, x0, x1, y, txt, above=True):
    ax.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle="<|-|>", mutation_scale=6, shrinkA=0, shrinkB=0, **DIM))
    ax.text((x0 + x1) / 2, y + (0.8 if above else -0.8), txt, ha="center", va="bottom" if above else "top", fontsize=FS,
            bbox=dict(fc="w", ec="none", pad=0.4))


def vdim(ax, x, y0, y1, txt, side="right"):
    ax.annotate("", xy=(x, y1), xytext=(x, y0), arrowprops=dict(arrowstyle="<|-|>", mutation_scale=6, shrinkA=0, shrinkB=0, **DIM))
    dx = 0.9 if side == "right" else -0.9
    ax.text(x + dx, (y0 + y1) / 2, txt, ha="left" if side == "right" else "right", va="center", fontsize=FS,
            bbox=dict(fc="w", ec="none", pad=0.4))


def vsmall(ax, x, y0, y1, txt, gap=3.0):
    """Dimension of a thin wall: arrows from outside pointing at both faces, label beside."""
    for ya, yb in ((y0 - gap, y0), (y1 + gap, y1)):
        ax.annotate("", xy=(x, yb), xytext=(x, ya), arrowprops=dict(arrowstyle="-|>", mutation_scale=6, shrinkA=0, shrinkB=0, **DIM))
    ax.plot([x, x], [y0, y1], **DIM)
    ax.text(x + 0.9, y1 + gap * 0.55, txt, ha="left", va="center", fontsize=FS)


def ext(ax, x0, y0, x1, y1):
    ax.plot([x0, x1], [y0, y1], **EXT)


fig, (axa, axb) = plt.subplots(2, 1, figsize=(7.0, 5.3), gridspec_kw=dict(height_ratios=[1.0, 1.05]))

# (a) whole torch, to scale
geometry(axa, Lt)
for y, x1, lab in ((40.5, L3, "$L_3$"), (45.5, L4, "$L_4$"), (50.5, Lt, "$L_t$")):
    hdim(axa, 0, x1, y, lab)
ext(axa, 0, Ri + tw, 0, 52)
ext(axa, L3, Rc, L3, 42); ext(axa, L4, Rc, L4, 47); ext(axa, Lt, Ri + tw, Lt, 52)
vdim(axa, 150, 0, Rc, "$R_c$", side="left")
ext(axa, coils[-1], Rc, 151.5, Rc)
vdim(axa, 175, 0, Ri, "$R_i$", side="left")
ext(axa, Lt, Ri, 205.5, Ri); ext(axa, Lt, Ri + tw, 205.5, Ri + tw)
vsmall(axa, 204, Ri, Ri + tw, "", gap=4.0)
axa.text(205, Ri + tw / 2, "$t_w$", ha="left", va="center", fontsize=FS)
# coil conductor diameter, on the middle turn
zc = coils[1]
for xa, xb in ((zc - Dc / 2 - 5, zc - Dc / 2), (zc + Dc / 2 + 5, zc + Dc / 2)):
    axa.annotate("", xy=(xb, Rc), xytext=(xa, Rc), arrowprops=dict(arrowstyle="-|>", mutation_scale=6, shrinkA=0, shrinkB=0, **DIM))
axa.text(zc + Dc / 2 + 5.8, Rc, "$D_c$", ha="left", va="center", fontsize=FS)
axa.annotate("", xy=(Lt + 12, Ri / 2), xytext=(Lt + 1, Ri / 2), arrowprops=dict(arrowstyle="-|>", mutation_scale=8, lw=0.8))
axa.text(Lt + 6.5, Ri / 2 + 2, "outlet", ha="center", va="bottom", fontsize=FS)
axa.text(Lt - 2, -2.2, "axis of symmetry", ha="right", va="top", fontsize=FS - 0.3, color="0.3")
axa.text(0, -2.2, "$z$ = 0", ha="center", va="top", fontsize=FS - 0.3)
axa.add_patch(Rectangle((-1.5, -1.5), 59, Ri + tw + 3, fc="none", ec="0.35", lw=0.6, ls="--", zorder=5))
axa.text(1, Ri + tw + 2.0, "detail (b)", ha="left", va="bottom", fontsize=FS - 0.3, color="0.35")
axa.annotate("", xy=(-6, 12), xytext=(-6, -0.5), arrowprops=dict(arrowstyle="-|>", mutation_scale=7, lw=0.6))
axa.text(-7, 12, "$r$", ha="right", va="top", fontsize=FS)
axa.set_xlim(-12, Lt + 16); axa.set_ylim(-6, 54); axa.set_aspect("equal"); axa.axis("off")
axa.set_title("(a) Whole torch, to scale (mm)", loc="left", fontsize=FS)

# (b) inlet region, enlarged
zmax = 58
geometry(axb, zmax)
xt, xR1, xR2 = 52.5, 56.5, 60.0
ext(axb, L1, R1 - t1, xt + 1.0, R1 - t1); ext(axb, L1, R1, xR1 + 0.7, R1)
ext(axb, L2, R2, xR2 + 0.7, R2); ext(axb, L2, R2 + t2, xt + 1.0, R2 + t2)
vsmall(axb, xt, R1 - t1, R1, "", gap=2.2)
axb.text(xt + 0.7, R1 + 2.4, "$t_1$", ha="left", va="center", fontsize=FS)
vsmall(axb, xt, R2, R2 + t2, "", gap=2.2)
axb.text(xt + 0.7, R2 + t2 + 2.4, "$t_2$", ha="left", va="center", fontsize=FS)
vdim(axb, xR1, 0, R1, "$R_1$", side="right")
vdim(axb, xR2, 0, R2, "$R_2$", side="right")
hdim(axb, 0, L1, 6.5, "$L_1$")
ext(axb, L1, R1, L1, 7.5)
hdim(axb, 0, L2, 16.0, "$L_2$", above=False)
ext(axb, L2, R2, L2, 15.0)
for y, lab in ((0.85, "$Q_c$"), (11.3, "$Q_m$"), ((R2 + t2 + Ri) / 2, "$Q_s$")):
    axb.annotate("", xy=(0, y), xytext=(-6.5, y), arrowprops=dict(arrowstyle="-|>", mutation_scale=7, lw=0.7))
    axb.text(-7.2, y, lab, ha="right", va="center", fontsize=FS)
axb.text(L1 / 2, R1 - t1 / 2, "injection probe", ha="center", va="center", fontsize=FS - 0.3, color="w", zorder=6)
axb.text(L2 / 2, R2 + t2 / 2, "intermediate tube", ha="center", va="center", fontsize=FS - 0.3, color="w", zorder=6)
axb.text(L2 / 2, Ri + tw / 2, "confinement tube", ha="center", va="center", fontsize=FS - 0.3, color="w", zorder=6)
axb.text(0, -1.0, "$z$ = 0", ha="center", va="top", fontsize=FS - 0.3)
axb.set_xlim(-13, xR2 + 5); axb.set_ylim(-2.5, Ri + tw + 0.5); axb.set_aspect("equal"); axb.axis("off")
axb.set_title("(b) Inlet region, enlarged", loc="left", fontsize=FS)
fig.tight_layout(h_pad=0.6)
save(fig, "fig_schematic")

# ---------------- mesh ----------------
import input as inp
g = inp.grid
attrs = [a for a in dir(g) if not a.startswith("_")]
Z = None
for zn, rn in (("z_faces", "r_faces"), ("zf", "rf"), ("Z_faces", "R_faces")):
    if hasattr(g, zn) and hasattr(g, rn):
        Z, R = np.asarray(getattr(g, zn)), np.asarray(getattr(g, rn)); break
if Z is None:
    d = np.load("data/plasma_states/P05_Q1.npz"); zc = d["Z"][1:-1, 1]; rc = d["R"][1, 1:-1]
    Z = np.concatenate([[0], 0.5 * (zc[1:] + zc[:-1]), [0.2]]); R = np.concatenate([[0], 0.5 * (rc[1:] + rc[:-1]), [0.025]])
Z, R = Z * 1e3, R * 1e3
fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.0), gridspec_kw=dict(width_ratios=[3.2, 1]))
for ax, (zl, rl) in zip(axs, (((0, 200), (0, 25)), ((40, 60), (0, 25)))):
    for z in Z: ax.plot([z, z], [0, 25], color="0.35", lw=0.25)
    for r in R: ax.plot([0, 200], [r, r], color="0.35", lw=0.25)
    for r_in, r_out in ((1.7, 3.7), (18.8, 21.0)):
        ax.add_patch(Rectangle((0, r_in), 50, r_out - r_in, fc="0.6", ec="k", lw=0.6, alpha=0.6, zorder=3))
    ax.set_xlim(*zl); ax.set_ylim(*rl); ax.set_xlabel("$z$ (mm)")
axs[0].set_ylabel("$r$ (mm)"); axs[0].set_title("(a)", loc="left", fontsize=8); axs[1].set_title("(b) tube tips", loc="left", fontsize=8)
fig.tight_layout(); save(fig, "fig_mesh")
print(len(Z) - 1, len(R) - 1)
