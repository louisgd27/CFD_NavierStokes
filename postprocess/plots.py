"""
plots.py - Fonctions de tracé.

Elles ne lisent rien sur le disque et ne sauvent rien (sauf save_figure).
Chaque fonction renvoie la figure ; c'est l'appelant qui fait plt.show().
Pour ajouter un nouveau graphe, ajouter une fonction ici puis l'appeler
depuis main.py (au moment du run) ou plot_from_file.py (a posteriori).
"""
import numpy as np
import matplotlib.pyplot as plt

#CM_TO_INCH = 1.0 / 2.54
LABELS = {"K": "K [J/m]", "P_lid": "P_lid [W/m]", "div": "rms(div) [1/s]",
          "du_dt": "max|du/dt| [m/s²]", "n_pressure": "it. Poisson"}

def make_grid(prm):
    """Grilles X, Y de taille (Nx, Ny), indexées [i, j] <-> (x, y)."""
    x = np.linspace(0.0, prm.Lx, prm.Nx)
    y = np.linspace(0.0, prm.Ly, prm.Ny)
    return np.meshgrid(x, y, indexing="ij")


def get_field_params(FIELD, u, v, p):
    """Renvoie les paramètres de tracé associés à FIELD.

    Retourne
    --------
    data  : tableau 2D à tracer
    cmap  : colormap associée
    label : titre de la colorbar
    """
    params = {
        "Velocity": (np.sqrt(u**2 + v**2), "rainbow", "Velocity [m/s]"),
        "X-Velocity": (u, "rainbow", "X-Velocity [m/s]"),
        "Y-Velocity": (v, "rainbow", "Y-Velocity [m/s]"),
        "Pressure": (p, "coolwarm", "Pressure [Pa]"),
        
        # Exemples d'ajouts possibles, sous réserve d'ajouter les grad en paramètres:
        # "Vorticity": (np.gradient(v, axis=0) - np.gradient(u, axis=1), "seismic", "Vorticity [1/s]"),
    }
    if FIELD not in params:
        raise ValueError(
            f"FIELD inconnu : '{FIELD}'. Choix possibles : {list(params.keys())}"
        )
    return params[FIELD]


def plot_field(prm, u, v, p, FIELD="Velocity", t=None, fig=None, pause=0.0):
    """Trace un seul champ (selon FIELD) sur une figure matplotlib.

    FIELD : str, nom du champ à tracer ("Velocity" ou "Pressure").
    t     : temps affiché dans le titre (facultatif).
    fig   : figure existante à réutiliser (tracé du transitoire), sinon nouvelle.
    pause : si > 0, met à jour l'affichage pendant `pause` secondes
            (utilisé par le tracé en direct de run_simulation).
    """
    X, Y = make_grid(prm)
    data, cmap, label = get_field_params(FIELD, u, v, p)

    if fig is None:
        fig = plt.figure(figsize=(7,5))
        # fig = plt.figure(figsize=(10 * CM_TO_INCH, 5 * CM_TO_INCH))
    fig.clf()

    ax = fig.add_subplot(111)
    cs = ax.contourf(X, Y, data, levels=30, cmap=cmap)
    fig.colorbar(cs, ax=ax).set_label(label, fontsize=14)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    if t is not None:
        ax.set_title(f"t = {t:.2f} s")

    fig.tight_layout()
    if pause > 0:
        fig.canvas.draw_idle()
        plt.pause(pause)
    return fig


def plot_fields(prm, u, v, p, t=None, fig=None, pause=0.0):
    """Module de la vitesse (gauche) et pression (droite).

    t     : temps affiché dans le titre (facultatif).
    fig   : figure existante à réutiliser (tracé du transitoire), sinon nouvelle.
    pause : si > 0, met à jour l'affichage pendant `pause` secondes
            (utilisé par le tracé en direct de run_simulation).
    """
    X, Y = make_grid(prm)
    if fig is None:
        fig = plt.figure(figsize=(12, 5))
    fig.clf()

    ax1 = fig.add_subplot(121)
    cs1 = ax1.contourf(X, Y, np.sqrt(u**2 + v**2), levels=30, cmap="rainbow")
    fig.colorbar(cs1, ax=ax1).set_label("Velocity [m/s]", fontsize=14)
    ax1.set_aspect("equal")
    ax1.set_xlabel("x [m]")
    ax1.set_ylabel("y [m]")
    if t is not None:
        ax1.set_title(f"t = {t:.2f} s")

    ax2 = fig.add_subplot(122)
    cs2 = ax2.contourf(X, Y, p, levels=30, cmap="coolwarm")
    fig.colorbar(cs2, ax=ax2).set_label("Pressure [Pa]", fontsize=14)
    ax2.set_aspect("equal")
    ax2.set_xlabel("x [m]")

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
    for key in ("K", "P_lid"):
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(phys["t"], phys[key])
        ax.set_xlabel("t [s]")
        ax.set_ylabel(LABELS.get(key, key))
        ax.grid(alpha=0.3)
        fig.tight_layout()
        figures[key] = fig
    return figures

def save_figure(fig, path, dpi=200):
    """Enregistre une figure (l'extension de `path` donne le format : .png, .pdf...)."""
    fig.savefig(path, dpi=dpi, bbox_inches="tight")