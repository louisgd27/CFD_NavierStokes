"""
plots.py - Fonctions de tracé.

Elles ne lisent rien sur le disque et ne sauvent rien (sauf save_figure).
Chaque fonction renvoie la figure ; c'est l'appelant qui fait plt.show().
Pour ajouter un nouveau graphe, ajouter une fonction ici puis l'appeler
depuis main.py (au moment du run) ou plot_from_file.py (a posteriori).
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
from postprocess.ghia import Y_GHIA, U_GHIA 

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
        data, cmap, label = get_field_params(name, u, v, p)
        ax = fig.add_subplot(1, n, k)
        cs = ax.contourf(X, Y, data, levels=30, cmap=cmap)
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

def plot_streamlines(prm, u, v, density=0.8, color="black", fig=None):
    """Trace la norme de vitesse avec les lignes de courant superposées."""
    X, Y = make_grid(prm)
    velocity_mag = np.sqrt(u**2 + v**2)

    if fig is None:
        fig = plt.figure(figsize=(6, 5))
    fig.clf()
    ax = fig.add_subplot(111)

    cs = ax.contourf(X, Y, velocity_mag, levels=30, cmap="rainbow")
    ax.streamplot(X[:, 0], Y[0, :], u.T, v.T,
                  color=color, linewidth=0.7, density=density, arrowstyle="-")
    ax.set_xlim(0.0, prm.Lx)
    ax.set_ylim(0.0, prm.Ly)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"Re = {int(round(prm.Re))}, N = {prm.Nx}")
    fig.colorbar(cs, ax=ax).set_label("Velocity [m/s]", fontsize=14)

    fig.tight_layout()
    return fig

def plot_vorticity(prm, u, v, t=None, fig=None, pause=0.0):
    """Trace la vorticité adimensionnée w*L/U (échelle SymLog) + lignes de courant."""
    X, Y = make_grid(prm)
    dv_dx = np.gradient(v, prm.dx, axis=0)
    du_dy = np.gradient(u, prm.dy, axis=1)
    omega = (dv_dx - du_dy) * (prm.Lx / prm.U0)
    # Fonction de courant psi par intégration trapézoïdale de u selon y
    psi = np.zeros_like(u)
    psi[:, 1:] = np.cumsum(0.5 * (u[:, :-1] + u[:, 1:]) * prm.dy, axis=1)

    if fig is None:
        fig = plt.figure(figsize=(6, 5))
    fig.clf()
    ax = fig.add_subplot(111)

    norm = SymLogNorm(linthresh=1.0, linscale=0.5, vmin=-30, vmax=30)
    im = ax.pcolormesh(X, Y, omega, cmap="PRGn_r", norm=norm, shading="gouraud")

    # Iso-contours de psi (boucles fermées continues)
    levels_psi = [-0.10, -0.07, -0.04, -0.01, -1e-3, 1e-4, 1e-3, 3e-3]
    ax.contour(X, Y, psi, levels=levels_psi, colors="black", linewidths=0.6, linestyles="solid")

    ax.set_xlim(0.0, prm.Lx)
    ax.set_ylim(0.0, prm.Ly)
    ax.set_aspect("equal")
    titre = f"Re = {int(round(prm.Re))}"
    if t is not None:
        titre += f" — t = {t:.2f} s"
    ax.set_title(titre)

    cbar = fig.colorbar(im, ax=ax, ticks=[-30, -10, -3, -1, 0, 1, 3, 10, 30])
    cbar.set_label(r"$\omega L / U$", fontsize=14)

    fig.tight_layout()
    if pause > 0:
        fig.canvas.draw_idle()
        plt.pause(pause)
    return fig

def save_figure(fig, path, dpi=200):
    """Enregistre une figure (l'extension de `path` donne le format : .png, .pdf...)."""
    fig.savefig(path, dpi=dpi, bbox_inches="tight")