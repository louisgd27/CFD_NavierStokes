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
RE = 7500
N = [0, 0, 301, 257]
METHODS = (2, 3)            # les deux méthodes à comparer
PRESSURE_METHOD = 1
RECOMPUTE = False
SAVE = True 
file_name = f"compare_Re{RE}_ghia_m1_m2_N{N}_labelled.png"               # True : enregistre la figure dans results/

STYLES = {1: ("b-", "Méthode 1"), 2: ("g-", "Méthode 2")}   # style, label

# Réglage des étiquettes : (y visé sur la courbe, décalage du texte en points)
LABELS = {
    2: (0.3, (70, 0)),
    3: (0.2, (70, 0)),
    "Ghia": (0.5, (70, 0)),
    "ANSYS": (0.4, (70, 0)),
}

data = np.array([
    [1, 1],
    [0.545418, 0.987654],
    [0.398465, 0.975309],
    [0.365871, 0.962963],
    [0.359075, 0.950617],
    [0.354422, 0.938272],
    [0.347302, 0.925926],
    [0.337302, 0.91358],
    [0.324942, 0.901235],
    [0.310959, 0.888889],
    [0.296248, 0.876543],
    [0.28154, 0.864198],
    [0.267215, 0.851852],
    [0.25342, 0.839506],
    [0.240166, 0.82716],
    [0.227405, 0.814815],
    [0.215069, 0.802469],
    [0.203103, 0.790123],
    [0.191465, 0.777778],
    [0.18012, 0.765432],
    [0.169045, 0.753086],
    [0.158218, 0.740741],
    [0.14762, 0.728395],
    [0.137237, 0.716049],
    [0.127052, 0.703704],
    [0.117048, 0.691358],
    [0.107213, 0.679012],
    [0.0975325, 0.666667],
    [0.0879909, 0.654321],
    [0.0785758, 0.641975],
    [0.0692766, 0.62963],
    [0.0600805, 0.617284],
    [0.0509776, 0.604938],
    [0.0419585, 0.592593],
    [0.0330117, 0.580247],
    [0.0241279, 0.567901],
    [0.0153013, 0.555556],
    [0.00652869, 0.54321],
    [-0.00219647, 0.530864],
    [-0.0108802, 0.518519],
    [-0.0195268, 0.506173],
    [-0.0281419, 0.493827],
    [-0.0367286, 0.481481],
    [-0.0452869, 0.469136],
    [-0.05382, 0.45679],
    [-0.0623305, 0.444444],
    [-0.070822, 0.432099],
    [-0.070822, 0.432099],
    [-0.0793012, 0.419753],
    [-0.0877732, 0.407407],
    [-0.0962439, 0.395062],
    [-0.104722, 0.382716],
    [-0.113213, 0.37037],
    [-0.121726, 0.358025],
    [-0.130268, 0.345679],
    [-0.138849, 0.333333],
    [-0.147478, 0.320988],
    [-0.156164, 0.308642],
    [-0.164918, 0.296296],
    [-0.173749, 0.283951],
    [-0.182664, 0.271605],
    [-0.191662, 0.259259],
    [-0.200732, 0.246914],
    [-0.209844, 0.234568],
    [-0.218953, 0.222222],
    [-0.228009, 0.209877],
    [-0.236994, 0.197531],
    [-0.245979, 0.185185],
    [-0.255186, 0.17284],
    [-0.265032, 0.160494],
    [-0.276084, 0.148148],
    [-0.28891, 0.135802],
    [-0.303702, 0.123457],
    [-0.319563, 0.111111],
    [-0.333391, 0.098765],
    [-0.340302, 0.08642],
    [-0.337264, 0.074074],
    [-0.322409, 0.061728],
    [-0.295444, 0.049383],
    [-0.260378, 0.037037],
    [-0.215671, 0.024691],
    [-0.141651, 0.012346],
    [0, 0],
])

U_ANSYS = data[:, 0]   # X Velocity
Y_ANSYS   = data[:, 1]   # Position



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

    if RE == 3200:
        line, = ax.plot(U_ANSYS, Y_ANSYS, "k-.", lw=1.5)
        label_curve(ax, U_ANSYS, Y_ANSYS, "Fluent (SST k-ω)", 0.4, (70, 0), "black")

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