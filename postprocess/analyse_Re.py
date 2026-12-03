"""
compare_methods.py - u(x=L/2, y) pour plusieurs méthodes d'advection-diffusion + Ghia et al. + ANSYS
Lancement : python postprocess/compare_methods.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "postprocess"))   # pour `from ghia import ...`

import matplotlib.pyplot as plt
import numpy as np

from config import Params
from solver.solver import run_simulation
from postprocess.save_load import run_folder, save_run, load_run
from postprocess.plots import save_figure
from ghia import Y_GHIA, U_GHIA
from fluent import Y_FLUENT, U_FLUENT

# ----------------------------------------------------------------------------
# Réglages
# ----------------------------------------------------------------------------
RE = 100
N = [0, 81, 81, 257]
METHODS = (1, 2)            # les deux méthodes à comparer
PRESSURE_METHOD = 1
RECOMPUTE = False
SAVE = True 
file_name = f"compare_Re{RE}_ghia_m1_m2_N{N}_labelled.png"               # True : enregistre la figure dans results/

STYLES = {1: ("m-", "Méthode 1"), 2: ("g-", "Méthode 2"), 3: ("b-", "Méthode 3")}   # style, label

# Réglage des étiquettes : (y visé sur la courbe, décalage du texte en points)
LABELS = {
    1: (0.3, (70, 0)),
    2: (0.24, (70, 0)),
    3: (0.18, (70, 0)),
    "Ghia": (0.5, (70, 0)),
    "Fluent": (0.4, (70, 0)),
}


def get_run(method):
    prm = Params(Re=RE, Nx=N[method], advection_diffusion_method=method,
                 pressure_method=PRESSURE_METHOD, live_plot=False)
    folder = run_folder(prm, root=ROOT / "results")
    if (folder / "fields.npz").exists() and not RECOMPUTE:
        print(f"[rechargé] {folder.name}")
        prm, u, v, p, _, _ = load_run(folder)
    else:
        print(f"[calcul]   {folder.name}")
        u, v, p, hist, phys = run_simulation(prm, verbose=False)
        save_run(prm, u, v, p, hist, phys, root=ROOT / "results")
    return prm, u

def label_curve(ax, x, y, text, y_target, offset, color):
    """Étiquette reliée à la courbe (x, y) au point d'ordonnée y_target.

    offset : décalage (dx, dy) du texte, en points, par rapport au point visé.
    """
    x, y = np.asarray(x), np.asarray(y)
    order = np.argsort(y)                          # np.interp exige des y croissants
    x_t = np.interp(y_target, y[order], x[order])
    ax.annotate(text, xy=(x_t, y_target), xytext=offset, textcoords="offset points",
                color=color, fontsize=15, fontweight="bold", va="center",
                arrowprops=dict(arrowstyle="-", color=color, lw=1,
                                shrinkA=2, shrinkB=3))

def main():
    fig, ax = plt.subplots(figsize=(7, 7))

    for m in METHODS:
        prm, u = get_run(m)
        y = np.linspace(0.0, prm.Ly, prm.Ny) / prm.Ly
        x = u[(prm.Nx - 1) // 2, :]
        style, label = STYLES.get(m, ("-", f"Méthode {m}"))
        line, = ax.plot(x, y, style)                       # plus de label= : pas de légende
        y_t, off = LABELS.get(m, (0.5, (60, 0)))
        label_curve(ax, x, y, f"{label} (N = {N[m]})", y_t, off, line.get_color())

    if RE in U_GHIA:
        pts, = ax.plot(U_GHIA[RE], Y_GHIA, "ro", mfc="none", ms=5)
        ug, yg = np.asarray(U_GHIA[RE]), np.asarray(Y_GHIA)
        label_curve(ax, ug, yg, "Ghia et al. (1982)", 0.5, (70, 0), "red")

    if RE in U_FLUENT:
        line, = ax.plot(U_FLUENT[RE], Y_FLUENT, "k-.", lw=1.5)
        label_curve(ax, U_FLUENT[RE], Y_FLUENT, "Fluent (N=81)", 0.4, (70, 0), "black")

    ax.set(xlabel=r"$u(x = L/2,\ y)$", ylabel=r"$y/L$", title=f"Re = {RE}")
    ax.grid(True, ls=":")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    ax.set_ylim(0, 1)
    ax.set_xlim(-0.5, 0.55)
    fig.tight_layout()

    if SAVE:
        save_figure(fig, ROOT / "results" / file_name)
    plt.show()


if __name__ == "__main__":
    main()