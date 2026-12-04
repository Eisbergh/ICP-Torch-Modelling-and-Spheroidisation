"""
Field plotter for the revision plasma states (data/plasma_states, .npz).

Typical use (from the ICP Torch folder):

    from Post_Process.plot_rev2 import load_state, plot_torch, plot_series, \
        plot_axis_profiles, plot_compare

    s = load_state("P05_Q1")                       # data/plasma_states/P05_Q1.npz
    plot_torch(s, left="T", right="U", save="figs/P05_T_U")   # mirrored view
    plot_torch(s, left="uz", right="joule")

    plot_series(["P02_Q1", "P05_Q1", "P10_Q1", "P15_Q1"], field="T")
    plot_axis_profiles(["P02_Q1", "P05_Q1", "P10_Q1", "P15_Q1"])
    plot_compare(load_state("161_steady_produc", "data/submitted_version/plasma_states"),
                 load_state("P05_Q1"), labels=("submitted", "corrected"))

Command line:

    python -m Post_Process.plot_rev2 P05_Q1 P10_Q1 --out figs

Every figure is written as both PDF (vector, for the journal) and PNG (300 dpi).

Fields (all interpolated to cell centres):
    T      temperature (K)
    U      velocity magnitude (m/s)
    uz     axial velocity (m/s), diverging colour map centred on 0 so that
           reverse flow (recirculation) shows up in blue
    joule  Joule heating density (W/m^3), from the stored 'P' array
Streamlines are drawn on the velocity panels by default.
"""

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Circle, Rectangle
from scipy.interpolate import RegularGridInterpolator

# --------------------------------------------------------------------------- #
# Tekna PL-50 geometry (input.py)                                             #
# --------------------------------------------------------------------------- #
GEOM = dict(
    Lz=0.200, Lr=0.025,
    # (r_in, r_out, z_tip) of the solid tube walls, as in input.py and the solver:
    # probe r_in = Lr_carrier - t_carrier, r_out = Lr_carrier;
    # intermediate tube r_in = Lr_sheath, r_out = Lr_sheath + t_sheath
    probe=(0.0017, 0.0037, 0.050),
    sheath=(0.0188, 0.0210, 0.050),
    t_wall=0.0035,
    coils_z=(0.063, 0.092, 0.121), coil_r=0.033, coil_d=0.006,
)

FIELD_INFO = {
    "T": dict(label="Temperature (K)", cmap="inferno"),
    "U": dict(label="Velocity magnitude (m s$^{-1}$)", cmap="viridis"),
    "uz": dict(label="Axial velocity $u_z$ (m s$^{-1}$)", cmap="RdBu_r"),
    "joule": dict(label="Joule heating (MW m$^{-3}$)", cmap="magma"),
}

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight",
})


# --------------------------------------------------------------------------- #
# Loading                                                                     #
# --------------------------------------------------------------------------- #
def load_state(name, directory="data/plasma_states"):
    """Load a saved state and return cell-centred fields plus its metadata."""
    path = name if name.endswith(".npz") else os.path.join(directory, f"{name}.npz")
    d = np.load(path, allow_pickle=True)
    T = d["T"][1:-1, 1:-1]
    z = d["Z"][1:-1, 1]
    r = d["R"][1, 1:-1]
    uz = 0.5 * (d["uz"][1:, 1:-1] + d["uz"][:-1, 1:-1])
    ur = 0.5 * (d["ur"][1:-1, 1:] + d["ur"][1:-1, :-1])
    joule = np.real(d["P"]) if "P" in d.files else np.zeros_like(T)
    vol = d["volume"]
    s = dict(name=os.path.basename(path)[:-4], z=z, r=r, T=T, uz=uz, ur=ur,
             U=np.hypot(uz, ur), joule=joule / 1e6,        # MW/m^3
             P_kW=float(np.sum(joule * vol)) / 1e3)
    js = path[:-4] + ".json"
    if os.path.exists(js):
        with open(js) as f:
            s["meta"] = json.load(f)
        s["P_kW"] = s["meta"].get("absorbed_power_kW", s["P_kW"])
    s["solid"] = _solid_mask(z, r)
    for k in ("uz", "ur", "U"):
        s[k] = np.where(s["solid"], 0.0, s[k])
    return s


def _solid_mask(z, r):
    Zc, Rc = np.meshgrid(z, r, indexing="ij")
    m = np.zeros_like(Zc, dtype=bool)
    for r_in, r_out, z_tip in (GEOM["probe"], GEOM["sheath"]):
        m |= (Rc > r_in) & (Rc < r_out) & (Zc < z_tip)
    return m


def label(s):
    """Short panel title: power, carrier flow, radiation factor."""
    t = f"{s['P_kW']:.1f} kW"
    m = s.get("meta", {})
    if m.get("carrier_slpm", 1.0) != 1.0:
        t += f", {m['carrier_slpm']:g} slpm"
    if m.get("rad_factor", 1.0) != 1.0:
        t += f", radiation ×{m['rad_factor']:g}"
    return t


# --------------------------------------------------------------------------- #
# Drawing helpers                                                             #
# --------------------------------------------------------------------------- #
def _geometry(ax, sign=1.0, coils=True):
    """Draw tubes, outer wall and coil turns (z horizontal, r vertical, mm)."""
    g = GEOM
    for r_in, r_out, z_tip in (g["probe"], g["sheath"]):
        ax.add_patch(Rectangle((0, sign * r_in * 1e3), z_tip * 1e3,
                               sign * (r_out - r_in) * 1e3,
                               fc="0.75", ec="0.25", lw=0.6, zorder=4))
    ax.add_patch(Rectangle((0, sign * g["Lr"] * 1e3), g["Lz"] * 1e3,
                           sign * g["t_wall"] * 1e3,
                           fc="0.88", ec="0.25", lw=0.6, zorder=4))
    if coils:
        for zc in g["coils_z"]:
            ax.add_patch(Circle((zc * 1e3, sign * g["coil_r"] * 1e3),
                                g["coil_d"] * 1e3 / 2, fc="#b87333",
                                ec="0.25", lw=0.6, zorder=4))


def _norm(field, data, vmin=None, vmax=None):
    if field == "uz":
        lo = vmin if vmin is not None else min(np.nanmin(data), -1e-3)
        hi = vmax if vmax is not None else max(np.nanmax(data), 1e-3)
        return TwoSlopeNorm(vcenter=0.0, vmin=lo, vmax=hi)
    return plt.Normalize(vmin if vmin is not None else np.nanmin(data),
                         vmax if vmax is not None else np.nanmax(data))


def _streamlines(ax, s, sign=1.0, density=1.0, color="w", lw=0.5):
    zu = np.linspace(s["z"][0], s["z"][-1], 400)
    ru = np.linspace(max(s["r"][0], 0.0), s["r"][-1], 100)
    pts = np.stack(np.meshgrid(zu, ru, indexing="ij"), -1)
    kw = dict(bounds_error=False, fill_value=0.0)
    uz = RegularGridInterpolator((s["z"], s["r"]), s["uz"], **kw)(pts)
    ur = RegularGridInterpolator((s["z"], s["r"]), s["ur"], **kw)(pts)
    y, U, V = ru * 1e3, uz.T, ur.T
    if sign < 0:                       # mirrored half: y must still increase
        y, U, V = -y[::-1], U[::-1, :], -V[::-1, :]
    sp = ax.streamplot(zu * 1e3, y, U, V, density=density, color=color,
                       linewidth=lw, arrowsize=0.6, zorder=3)
    sp.lines.set_alpha(0.75)


def _half(ax, s, field, sign, norm, streams):
    data = s[field]
    if field == "joule":
        data = np.where(data > 0, data, np.nan)
    masked = np.ma.masked_where(s["solid"], data)
    pc = ax.pcolormesh(s["z"] * 1e3, sign * s["r"] * 1e3, masked.T,
                       cmap=FIELD_INFO[field]["cmap"], norm=norm,
                       shading="nearest", rasterized=False)
    if field == "T":
        ax.contour(s["z"] * 1e3, sign * s["r"] * 1e3, s["T"].T,
                   levels=[3000, 6000, 8000, 9500], colors="w",
                   linewidths=0.4, alpha=0.7)
    if streams and field in ("U", "uz"):
        _streamlines(ax, s, sign,
                     color="k" if field == "uz" else "w")
    return pc


def _colorbar(fig, mappable, cax, field):
    cb = fig.colorbar(mappable, cax=cax)
    if field == "uz":
        lo, hi = mappable.norm.vmin, mappable.norm.vmax
        step = 5.0 if hi - lo > 15 else 2.0
        cb.set_ticks(np.arange(np.ceil(lo / step) * step, hi + 1e-9, step))
    cb.set_label(FIELD_INFO[field]["label"], fontsize=6.5)
    cb.ax.tick_params(labelsize=6.5)
    return cb


def _save(fig, save):
    if save:
        os.makedirs(os.path.dirname(save) or ".", exist_ok=True)
        fig.savefig(save + ".pdf")
        fig.savefig(save + ".svg")
        fig.savefig(save + ".png", dpi=300)


# --------------------------------------------------------------------------- #
# Public plotting functions                                                   #
# --------------------------------------------------------------------------- #
def plot_torch(s, left="T", right="U", streams=True, coils=True,
               lims=None, ax=None, save=None, title=None, colorbars=True):
    """Mirrored view of one state: `left` field on top (r > 0), `right` field
    below (r < 0). lims = {"T": (vmin, vmax), ...} fixes colour ranges."""
    lims = lims or {}
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(7.0, 2.4))
    else:
        fig = ax.figure
    pcs = []
    for field, sign in ((left, 1.0), (right, -1.0)):
        data = s[field] if field != "joule" else s[field][s[field] > 0]
        norm = _norm(field, data, *lims.get(field, (None, None)))
        pcs.append((field, _half(ax, s, field, sign, norm, streams)))
        _geometry(ax, sign, coils)
    ax.axhline(0, color="0.3", lw=0.5, ls="--", zorder=5)
    ymax = (GEOM["coil_r"] + GEOM["coil_d"]) * 1e3 if coils else (GEOM["Lr"] + GEOM["t_wall"]) * 1e3
    ax.set_xlim(0, GEOM["Lz"] * 1e3)
    ax.set_ylim(-ymax, ymax)
    ax.set_aspect("equal")
    ax.set_xlabel("z (mm)")
    ax.set_ylabel("r (mm)")
    ax.set_yticks([-30, -15, 0, 15, 30] if coils else [-25, 0, 25])
    ax.set_yticklabels([str(abs(t)) for t in ax.get_yticks()])
    ax.set_title(title if title is not None else label(s), loc="left")
    if colorbars:
        for (field, pc), y0 in zip(pcs, (0.53, 0.07)):
            _colorbar(fig, pc, ax.inset_axes([1.015, y0, 0.012, 0.40]), field)
    if own:
        _save(fig, save)
    return fig, ax


def plot_series(names, field="T", partner="U", directory="data/plasma_states",
                save=None, streams=True):
    """Stack of mirrored panels on common colour scales (e.g. a power sweep)."""
    states = [load_state(n, directory) if isinstance(n, str) else n for n in names]
    lims = {}
    for f in (field, partner):
        vals = np.concatenate([st[f][~st["solid"]].ravel() for st in states])
        if f == "joule":
            vals = vals[vals > 0]
        lims[f] = (np.nanmin(vals), np.nanmax(vals))
    fig, axes = plt.subplots(len(states), 1, figsize=(7.0, 2.45 * len(states)),
                             sharex=True, squeeze=False)
    for ax, st in zip(axes[:, 0], states):
        plot_torch(st, field, partner, streams=streams, lims=lims, ax=ax,
                   colorbars=False)
        if ax is not axes[-1, 0]:
            ax.set_xlabel("")
    fig.subplots_adjust(right=0.86, hspace=0.35)
    fig.canvas.draw()                       # resolve equal-aspect positions
    x1 = axes[0, 0].get_position().x1
    top, bot = axes[0, 0].get_position().y1, axes[-1, 0].get_position().y0
    mid, h = 0.5 * (top + bot), 0.42 * (top - bot)
    for f, sign, y0 in ((field, 1.0, mid + 0.04 * (top - bot)),
                        (partner, -1.0, mid - 0.04 * (top - bot) - h)):
        norm = _norm(f, None, *lims[f])
        sm = plt.cm.ScalarMappable(norm=norm, cmap=FIELD_INFO[f]["cmap"])
        cb = _colorbar(fig, sm, fig.add_axes([x1 + 0.02, y0, 0.013, h]), f)
        cb.set_label(FIELD_INFO[f]["label"] + (" (top halves)" if sign > 0 else " (bottom halves)"),
                     fontsize=6.5)
    _save(fig, save)
    return fig, axes


def _ramp(n):
    """Ordered single-hue ramp (light -> dark) for cases ordered by power."""
    return plt.cm.Blues(np.linspace(0.4, 1.0, n)) if n > 1 else ["#1f4e8c"]


def plot_axis_profiles(names, directory="data/plasma_states", z_cut=0.102,
                       save=None, colors=None, labels=None, styles=None):
    """Centreline T and u_z versus z, plus radial T and u_z at z = z_cut."""
    states = [load_state(n, directory) if isinstance(n, str) else n for n in names]
    colors = colors or _ramp(len(states))
    labels = labels or [label(s) for s in states]
    styles = styles or ["-"] * len(states)
    fig, ax = plt.subplots(2, 2, figsize=(6.2, 4.4))
    for s, c, lab, ls in zip(states, colors, labels, styles):
        z = s["z"] * 1e3
        ax[0, 0].plot(z, s["T"][:, 0], color=c, ls=ls, lw=1.5, label=lab)
        ax[1, 0].plot(z, s["uz"][:, 0], color=c, ls=ls, lw=1.5, label=lab)
        k = int(np.argmin(abs(s["z"] - z_cut)))
        r = s["r"] * 1e3
        ax[0, 1].plot(r, s["T"][k, :], color=c, ls=ls, lw=1.5, label=lab)
        ax[1, 1].plot(r, s["uz"][k, :], color=c, ls=ls, lw=1.5, label=lab)
    for a in ax[1, :]:
        a.axhline(0, color="0.5", lw=0.6)
    for a in ax[:, 0]:
        a.axvline(GEOM["probe"][2] * 1e3, color="0.2", lw=1.0, ls=":")
        a.set_xlim(0, GEOM["Lz"] * 1e3)
        for zc in GEOM["coils_z"]:
            a.axvspan(zc * 1e3 - 3, zc * 1e3 + 3, color="#b87333", alpha=0.12, lw=0)
    for a in ax[:, 1]:
        a.set_xlim(0, GEOM["Lr"] * 1e3)
    ax[0, 0].set_ylabel("T (K)")
    ax[1, 0].set_ylabel("$u_z$ (m s$^{-1}$)")
    ax[1, 0].set_xlabel("z (mm), r = 0")
    ax[1, 1].set_xlabel(f"r (mm), z = {z_cut * 1e3:.0f} mm")
    ax[0, 0].set_title("Centreline", loc="left")
    ax[0, 1].set_title(f"Radial profile at z = {z_cut * 1e3:.0f} mm", loc="left")
    for a in ax.ravel():
        a.grid(True, color="0.92", lw=0.5)
    ax[0, 1].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    _save(fig, save)
    return fig, ax


def plot_compare(old, new, labels=("submitted code", "corrected code"),
                 save=None):
    """Old vs new state: mirrored T/U panels for each, then axis profiles."""
    lims = {}
    for f in ("T", "U"):
        v = np.concatenate([old[f][~old["solid"]], new[f][~new["solid"]]])
        lims[f] = (v.min(), v.max())
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.0), sharex=True)
    for ax, s, lab in zip(axes, (old, new), labels):
        plot_torch(s, "T", "U", lims=lims, ax=ax, colorbars=False,
                   title=f"{lab}: {s['P_kW']:.1f} kW, T$_{{max}}$ = "
                         f"{s['T'].max():,.0f} K, U$_{{max}}$ = {s['U'].max():.1f} m s$^{{-1}}$")
    axes[0].set_xlabel("")
    fig.subplots_adjust(right=0.86, hspace=0.3)
    fig.canvas.draw()
    x1 = axes[0].get_position().x1
    top, bot = axes[0].get_position().y1, axes[-1].get_position().y0
    mid, h = 0.5 * (top + bot), 0.42 * (top - bot)
    for f, y0 in (("T", mid + 0.04 * (top - bot)), ("U", mid - 0.04 * (top - bot) - h)):
        sm = plt.cm.ScalarMappable(norm=_norm(f, None, *lims[f]),
                                   cmap=FIELD_INFO[f]["cmap"])
        cb = _colorbar(fig, sm, fig.add_axes([x1 + 0.02, y0, 0.013, h]), f)
        cb.set_label(FIELD_INFO[f]["label"] + (" (top halves)" if f == "T" else " (bottom halves)"),
                     fontsize=6.5)
    _save(fig, save)
    return fig, axes


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases", nargs="+")
    ap.add_argument("--dir", default="data/plasma_states")
    ap.add_argument("--out", default="outputs/figures")
    a = ap.parse_args()
    for c in a.cases:
        s = load_state(c, a.dir)
        plot_torch(s, "T", "U", save=os.path.join(a.out, f"{c}_T_U"))
        plot_torch(s, "uz", "joule", save=os.path.join(a.out, f"{c}_uz_joule"))
        plt.close("all")
    if len(a.cases) > 1:
        plot_series(a.cases, save=os.path.join(a.out, "series_T_U"))
        plot_axis_profiles(a.cases, save=os.path.join(a.out, "series_profiles"))


if __name__ == "__main__":
    main()


def plot_old_vs_new_trends(csv_path="data/plasma_states/old_vs_new_power_sweep.csv",
                           save=None):
    """Peak temperature, peak velocity and recirculation strength versus power
    for the submitted and corrected codes (three panels, one measure each)."""
    import csv
    rows = list(csv.DictReader(open(csv_path)))
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.4))
    style = {"old": dict(color="#9a9a9a", ls="--", marker="o", ms=3.5, label="Submitted code"),
             "new": dict(color="#08519c", ls="-", marker="o", ms=3.5, label="Corrected code")}
    cols = (("T_max_K", "Peak temperature (K)"),
            ("U_max_m_s", "Peak velocity (m s$^{-1}$)"),
            ("uz_eddy_min_m_s", "Strongest reverse flow (m s$^{-1}$)"))
    for code in ("old", "new"):
        rr = [r for r in rows if r["code"] == code]
        P = [float(r["P_kW"]) for r in rr]
        for a, (c, _) in zip(ax, cols):
            v = [float(r[c]) for r in rr]
            if c.startswith("uz"):
                v = [-x for x in v]
            a.plot(P, v, lw=1.5, **style[code])
    for a, (_, lab) in zip(ax, cols):
        a.set_xlabel("Absorbed power (kW)")
        a.set_title(lab, loc="left", fontsize=8)
        a.grid(True, color="0.92", lw=0.5)
        a.set_xlim(0, 16)
    ax[0].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    _save(fig, save)
    return fig, ax
