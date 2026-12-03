"""
plots.py - Fonctions de tracé.

Elles ne lisent rien sur le disque et ne sauvent rien (sauf save_figure).
Chaque fonction renvoie la figure ; c'est l'appelant qui fait plt.show().
Pour ajouter un nouveau graphe, ajouter une fonction ici puis l'appeler
depuis main.py (au moment du run) ou plot_from_file.py (a posteriori).
"""
from matplotlib.colors import LogNorm
import numpy as np
import matplotlib.pyplot as plt
from postprocess.ghia import Y_GHIA, U_GHIA 

#CM_TO_INCH = 1.0 / 2.54
LABELS = {"K": "K [J/m]", "P_lid": "P_lid [W/m]", "div": "rms(div) [1/s]",
          "du_dt": "max|du/dt| [m/s²]", "n_pressure": "it. Poisson"}

STREAMLINES = False

def make_grid(prm):
    """Grilles X, Y de taille (Nx, Ny), indexées [i, j] <-> (x, y)."""
    x = np.linspace(0.0, prm.Lx, prm.Nx)
    y = np.linspace(0.0, prm.Ly, prm.Ny)
    return np.meshgrid(x, y, indexing="ij")


def get_field_params(FIELD, u, v, p, N):
    """Renvoie les paramètres de tracé associés à FIELD.

    Retourne
    --------
    data  : tableau 2D à tracer
    cmap  : colormap associée
    label : titre de la colorbar
    """
    dx = 1/N
    params = {
        "Velocity": (np.sqrt(u**2 + v**2), "rainbow", "Velocity [m/s]"),
        "X-Velocity": (u, "rainbow", "X-Velocity [m/s]"),
        "Y-Velocity": (v, "rainbow", "Y-Velocity [m/s]"),
        "Pressure": (p, "coolwarm", "Pressure [Pa]"),
        "Vorticity": (np.gradient(v, dx, axis=0, edge_order=1)
                  - np.gradient(u, dx, axis=1, edge_order=1),
                  "rainbow", "Vorticity [1/s]"),
        
        # Exemples d'ajouts possibles, sous réserve d'ajouter les grad en paramètres:
        # "Vorticity": (np.gradient(v, axis=0) - np.gradient(u, axis=1), "seismic", "Vorticity [1/s]"),
    }
    if FIELD not in params:
        raise ValueError(
            f"FIELD inconnu : '{FIELD}'. Choix possibles : {list(params.keys())}"
        )
    return params[FIELD]


def plot_fields(prm, u, v, p, t=None, fig=None, pause=0.0,
                fields=("Velocity", "Pressure")):
    """Trace un ou plusieurs champs côte à côte (un sous-graphe par champ).

    fields : noms de champs, voir get_field_params (ex. ("Velocity",)).
    t      : temps affiché dans le titre (facultatif).
    fig    : figure existante à réutiliser (tracé du transitoire), sinon nouvelle.
    pause  : si > 0, met à jour l'affichage pendant `pause` secondes
             (utilisé par le tracé en direct de run_simulation).
    """
    X, Y = make_grid(prm)
    n = len(fields)
    if fig is None:
        fig = plt.figure(figsize=(5.5 * n + 1.5, 5))
    fig.clf()

    for k, name in enumerate(fields, start=1):
        data, cmap, label = get_field_params(name, u, v, p, prm.Nx)
        ax = fig.add_subplot(1, n, k)
        cs = ax.contourf(X, Y, data, levels=10, cmap=cmap) #, levels=np.linspace(0, 0.5, 31), vmin=0, vmax=1.0
        """# Niveaux log entre data.min() et data.max()
        dmin = np.nanmin(data[data > 0])   # exclure les zéros/négatifs
        dmax = np.nanmax(data)
        levels = np.logspace(np.log10(dmin), np.log10(dmax), 20)

        cs = ax.contourf(X, Y, data, levels=levels,
                     cmap=cmap, norm=LogNorm(vmin=dmin, vmax=dmax))"""
        if STREAMLINES:
            ax.streamplot(X[:, 0], Y[0, :], u.T, v.T, color='black', linewidth=1, density=1.2, arrowstyle="-")
        fig.colorbar(cs, ax=ax).set_label(label, fontsize=14)
        ax.set_aspect("equal")
        ax.set_xlabel("x [m]")
        if k == 1:
            ax.set_ylabel("y [m]")
            if t is not None:
                ax.set_title(f"t = {t:.2f} s")

    fig.tight_layout()
    if pause > 0:
        fig.canvas.draw_idle()
        plt.pause(pause)
    return fig


def plot_history(hist):
    """Trace chaque série de l'historique en fonction du temps (une case par série)."""
    keys = [k for k in hist if k != "t"]
    fig, axes = plt.subplots(len(keys), 1, figsize=(8, 2.5 * len(keys)),
                             sharex=True, squeeze=False)
    for ax, key in zip(axes[:, 0], keys):
        ax.plot(hist["t"], hist[key])
        ax.set_ylabel(LABELS.get(key, key))
        ax.grid(alpha=0.3)
    axes[-1, 0].set_xlabel("t [s]")
    fig.tight_layout()
    return fig

def plot_phys(phys):
    """Trace K(t) et P_lid(t), chacun sur sa propre figure. Renvoie {nom: fig}."""
    figures = {}
    print("")
    for key in ("K", "P_lid"):
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(phys["t"], phys[key])
        ax.set_xlabel("t [s]")
        ax.set_ylabel(LABELS.get(key, key))
        ax.grid(alpha=0.3)
        fig.tight_layout()
        figures[key] = fig
        print(f"Valeur finale de {key} : {phys[key][-1]:.3e}")
    return figures

def plot_ghia(prm, u, Re=None, fig=None):
    """u(x = L/2, y) du run, comparé aux points de Ghia et al. (1982).

    Re  : Reynolds du run (par défaut prm.Re). Doit être une clé de U_GHIA,
          sinon seul le profil calculé est tracé.
    Les grandeurs sont adimensionnées (y/Ly, u/U0) comme dans l'article.
    """
    if Re is None:
        Re = prm.Re
    Re = int(round(Re))

    y = np.linspace(0.0, prm.Ly, prm.Ny) / prm.Ly
    u_center = u[(prm.Nx - 1) // 2, :] / prm.U0       # médiane verticale x = L/2

    if fig is None:
        fig = plt.figure(figsize=(5.5, 5))
    fig.clf()
    ax = fig.add_subplot(111)

    ax.plot(u_center, y, "b-", lw=1.5, label=f"Calcul (N = {prm.Nx})")
    if Re in U_GHIA:
        ax.plot(U_GHIA[Re], Y_GHIA, "ro", mfc="none", ms=5, label="Ghia et al. (1982)")
    else:
        print(f"Pas de données de Ghia pour Re = {Re} (disponibles : {sorted(U_GHIA)})")

    ax.set_xlabel(r"$u(x = L/2,\ y)\,/\,U_{lid}$")
    ax.set_ylabel(r"$y/L$")
    ax.set_title(f"Re = {Re}")
    ax.grid(True, ls=":")
    ax.legend()
    fig.tight_layout()
    return fig

def save_figure(fig, path, dpi=200):
    """Enregistre une figure (l'extension de `path` donne le format : .png, .pdf...)."""
    fig.savefig(path, dpi=dpi, bbox_inches="tight")