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

# ----------------------------------------------------------------------------
# Réglages
# ----------------------------------------------------------------------------
RE = 100
N = 81
METHODS = (1, 2)            # les deux méthodes à comparer
PRESSURE_METHOD = 1
RECOMPUTE = False
SAVE = True 
file_name = f"compare_Re{RE}_ghia_m1_m2_N{N}_labelled.png"               # True : enregistre la figure dans results/

STYLES = {1: ("b-", "Méthode 1"), 2: ("g-", "Méthode 2")}   # style, label

# Réglage des étiquettes : (y visé sur la courbe, décalage du texte en points)
LABELS = {
    1: (0.46, (70, 0)),
    2: (0.435, (70, 0)),
    "Ghia": (0.5, (70, 0)),
    "ANSYS": (0.4, (70, 0)),
}

# Données ANSYS Fluent (Re = 100)
U_ANSYS = np.array([
    1.0, 0.917851, 0.835068, 0.753765, 0.675653, 0.602002, 0.533612, 0.470902,
    0.413951, 0.362565, 0.316384, 0.274933, 0.237671, 0.204052, 0.173551, 0.145685,
    0.120016, 0.0961761, 0.0738549, 0.0527948, 0.0327968, 0.0137086, -0.00458529,
    -0.0221609, -0.0390652, -0.055325, -0.0709435, -0.0859091, -0.100203, -0.113793,
    -0.126644, -0.13872, -0.149981, -0.160392, -0.169919, -0.178535, -0.186216,
    -0.192948, -0.198722, -0.203539, -0.207407, -0.210342, -0.212368, -0.213516,
    -0.213824, -0.213334, -0.212096, -0.212096, -0.21016, -0.207582, -0.204419,
    -0.200728, -0.196565, -0.191988, -0.187051, -0.181804, -0.176298, -0.170576,
    -0.16468, -0.158647, -0.152508, -0.146291, -0.14002, -0.13371, -0.127377,
    -0.121029, -0.11467, -0.108302, -0.101919, -0.0955146, -0.0890768, -0.0825905,
    -0.0760375, -0.0693942, -0.0626351, -0.0557313, -0.0486483, -0.0413494,
    -0.0337937, -0.0259344, -0.0177213, -0.00909962, 0.0
])

Y_ANSYS = np.array([
    1.0, 0.987654, 0.975309, 0.962963, 0.950617, 0.938272, 0.925926, 0.91358,
    0.901235, 0.888889, 0.876543, 0.864198, 0.851852, 0.839506, 0.82716, 0.814815,
    0.802469, 0.790123, 0.777778, 0.765432, 0.753086, 0.740741, 0.728395, 0.716049,
    0.703704, 0.691358, 0.679012, 0.666667, 0.654321, 0.641975, 0.62963, 0.617284,
    0.604938, 0.592593, 0.580247, 0.567901, 0.555556, 0.54321, 0.530864, 0.518519,
    0.506173, 0.493827, 0.481481, 0.469136, 0.45679, 0.444444, 0.432099, 0.432099,
    0.419753, 0.407407, 0.395062, 0.382716, 0.37037, 0.358025, 0.345679, 0.333333,
    0.320988, 0.308642, 0.296296, 0.283951, 0.271605, 0.259259, 0.246914, 0.234568,
    0.222222, 0.209877, 0.197531, 0.185185, 0.17284, 0.160494, 0.148148, 0.135802,
    0.123457, 0.111111, 0.098765, 0.08642, 0.074074, 0.061728, 0.049383, 0.037037,
    0.024691, 0.012346, 0.0
])


def get_run(method):
    prm = Params(Re=RE, Nx=N, advection_diffusion_method=method,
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
        label_curve(ax, x, y, f"{label} (N = {N})", y_t, off, line.get_color())

    if RE in U_GHIA:
        pts, = ax.plot(U_GHIA[RE], Y_GHIA, "ro", mfc="none", ms=5)
        ug, yg = np.asarray(U_GHIA[RE]), np.asarray(Y_GHIA)
        label_curve(ax, ug, yg, "Ghia et al. (1982)", 0.5, (70, 0), "red")

    if RE == 100:
        line, = ax.plot(U_ANSYS, Y_ANSYS, "k-.", lw=1.5)
        label_curve(ax, U_ANSYS, Y_ANSYS, "ANSYS Fluent", 0.4, (70, 0), "black")

    ax.set(xlabel=r"$u(x = L/2,\ y)$", ylabel=r"$y/L$", title=f"Re = {RE}")
    ax.grid(True, ls=":")
    ax.set_ylim(0, 1.05)
    fig.tight_layout()

    if SAVE:
        save_figure(fig, ROOT / "results" / file_name)
        print(f"Figure enregistrée : {ROOT / 'results' / file_name}")
    plt.show()


if __name__ == "__main__":
    main()