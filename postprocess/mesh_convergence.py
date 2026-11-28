"""
mesh_convergence.py - Étude de convergence en maillage (solveur complet :
advection-diffusion + pression + correction).

Pour chaque méthode d'advection-diffusion : un run de référence sur un maillage
fin (N_REF) et des runs plus grossiers (N_LIST), comparés à la référence
sous-échantillonnée. Les runs déjà présents dans RUNS_DIR sont réutilisés sauf
si RECOMPUTE = True.

Lancement (depuis n'importe où) :  python postprocess/mesh_convergence.py

Contraintes sur les maillages : N impair (le centre tombe sur un noeud) et
(N_REF - 1) multiple de (N - 1) pour le sous-échantillonnage exact.
"""
import sys
from dataclasses import replace
from pathlib import Path
from ghia import Y_GHIA, U_GHIA

# Racine du projet dans le path, pour que `config` et `solver` s'importent
# même quand on lance le script depuis postprocess/
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np

from config import Params
from solver.solver import run_simulation
from postprocess.save_load import run_folder, save_run, load_run

# ----------------------------------------------------------------------------
# Réglages de l'étude
# ----------------------------------------------------------------------------
N_LIST = (21, 41, 81)       # maillages testés
N_REF = 161                 # maillage de référence
METHODS = (2,)              # méthodes d'advection-diffusion à comparer
RECOMPUTE = False           # True : relance tout, même si le dossier du run existe
FIX_DT = True              # True : dt commun = dt automatique du maillage de référence
                            #        (isole l'erreur d'espace de l'erreur de temps)

# Dossier séparé des runs normaux : le nom d'un dossier run_* n'encode ni dt, ni
# tmax, ni les tolérances, donc un run "normal" du même nom serait rechargé à tort.
RUNS_DIR = ROOT / "results"
OUT_DIR = ROOT / "results" / "convergence"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------------
# Obtention d'un run (rechargé ou calculé)
# ----------------------------------------------------------------------------
def get_run(base, N, method, dt_fixed=None):
    """Renvoie (prm, u, v, p) pour un maillage N x N et une méthode donnés."""
    # Ny et dt sont des propriétés de Params : Ny suit Nx, dt passe par dt_fixed
    prm = replace(base, Nx=N, advection_diffusion_method=method,
                  live_plot=False, dt_fixed=dt_fixed)

    folder = run_folder(prm, root=RUNS_DIR)
    if folder.exists() and (folder / "fields.npz").exists() and not RECOMPUTE:
        print(f"  [rechargé] {folder.name}")
        _, u, v, p, _, _ = load_run(folder)
    else:
        print(f"  [calcul]   {folder.name}")
        u, v, p, hist, phys = run_simulation(prm, verbose=True)
        save_run(prm, u, v, p, hist, phys, root=RUNS_DIR)
    return prm, u, v, p


# ----------------------------------------------------------------------------
# Métriques
# ----------------------------------------------------------------------------
def rms(a, b):
    return np.sqrt(np.mean((a - b) ** 2))


def centerline_u(u):
    """u(y) sur la médiane verticale x = L/2."""
    return u[(u.shape[0] - 1) // 2, :]


def compute_errors(u, v, p, u_ref, v_ref, p_ref):
    """Erreurs par rapport à la référence sous-échantillonnée sur la grille de (u, v, p)."""
    N, N_ref = u.shape[0], u_ref.shape[0]
    if (N_ref - 1) % (N - 1) != 0:
        raise ValueError(f"Maillages incompatibles : N = {N}, N_REF = {N_ref}")
    s = (N_ref - 1) // (N - 1)
    ur, vr, pr = u_ref[::s, ::s], v_ref[::s, ::s], p_ref[::s, ::s]
    return {
        "u": rms(u, ur),
        "v": rms(v, vr),
        "p": rms(p - p.mean(), pr - pr.mean()),    # pression définie à une constante près
        "umin": abs(centerline_u(u).min() - centerline_u(u_ref).min()),
    }


# ----------------------------------------------------------------------------
# Étude
# ----------------------------------------------------------------------------
def study(base):
    results = {}
    for m in METHODS:
        print(f"\n=== Méthode {m} ===")
        dt = replace(base, Nx=N_REF).dt if FIX_DT else None
        print(f"  dt = {dt if dt is not None else 'automatique (dépend du maillage)'}")

        _, u_ref, v_ref, p_ref = get_run(base, N_REF, m, dt)

        dx_vals, errs, profiles = [], {k: [] for k in ("u", "v", "p", "umin")}, {}
        for N in N_LIST:
            prm, u, v, p = get_run(base, N, m, dt)
            e = compute_errors(u, v, p, u_ref, v_ref, p_ref)
            dx_vals.append(prm.dx)
            for k in errs:
                errs[k].append(e[k])
            profiles[N] = centerline_u(u)

        dx_vals = np.array(dx_vals)
        errs = {k: np.array(val) for k, val in errs.items()}

        print(f"\n  Méthode {m} : erreurs par rapport à N = {N_REF}")
        print(f"  {'N':>5} {'dx':>10} {'E_u':>10} {'E_v':>10} {'E_p':>10} {'E_umin':>10}")
        for i, N in enumerate(N_LIST):
            print(f"  {N:5d} {dx_vals[i]:10.3e} {errs['u'][i]:10.3e} {errs['v'][i]:10.3e} "
                  f"{errs['p'][i]:10.3e} {errs['umin'][i]:10.3e}")

        results[m] = {"dx": dx_vals, "err": errs, "profiles": profiles,
                      "ref_profile": centerline_u(u_ref)}
    return results


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def plot_errors(results, Re=None, filename="convergence_errors.png"):
    fig, axes = plt.subplots(1, len(results), figsize=(6.5 * len(results), 5), squeeze=False)
    labels = {"u": r"$E_u$", "p": r"$E_p$"}
    marks  = {"u": "o-",     "p": "^-"}
    re_str = f" — Re = {Re}" if Re is not None else ""

    for ax, (m, res) in zip(axes[0], results.items()):
        dx = res["dx"]
        for k in labels:
            ax.loglog(dx, res["err"][k], marks[k], label=labels[k])
        e0 = res["err"]["u"][0]                       # pentes 1 et 2 ancrées sur E_u
        for order, ls in ((1, ":"), (2, "-.")):
            ax.loglog(dx, e0 * (dx / dx[0]) ** order, "k" + ls, lw=0.8, label=f"pente {order}")
        ax.set(title=f"Méthode {m}{re_str} (réf. N = {N_REF})", xlabel=r"$\Delta x$", ylabel="Erreur")
        ax.grid(True, which="both", ls=":")
        ax.legend()
    plt.tight_layout()
    out = OUT_DIR / filename
    plt.savefig(out, dpi=150)
    print(f"\nFigure enregistrée : {out}")


def plot_centerline(results, Re=None, filename="convergence_centerline_u.png"):
    fig, axes = plt.subplots(1, len(results), figsize=(5.5 * len(results), 5),
                             sharey=True, squeeze=False)
    re_str = f" — Re = {Re}" if Re is not None else ""

    for ax, (m, res) in zip(axes[0], results.items()):
        for N, prof in res["profiles"].items():
            ax.plot(prof, np.linspace(0, 1, N), label=f"N = {N}")
        ref = res["ref_profile"]
        ax.plot(ref, np.linspace(0, 1, ref.size), "k--", lw=1, label=f"réf. N = {N_REF}")
        if Re in U_GHIA:                                   # points de Ghia et al. (1982)
            ax.plot(U_GHIA[Re], Y_GHIA, "ro", mfc="none", ms=5, label="Ghia et al.")
        ax.set(title=f"Méthode {m}{re_str}", xlabel=r"$u(x = L/2,\ y)$")
        ax.grid(True, ls=":")
        ax.legend()
    axes[0][0].set_ylabel(r"$y/L$")
    plt.tight_layout()
    out = OUT_DIR / filename
    plt.savefig(out, dpi=150)
    print(f"Figure enregistrée : {out}")


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    # tmax commun, assez grand pour que le champ soit établi (~13 s à Re = 100) ;
    # tol_steady = 0 : pas d'arrêt anticipé, tous les runs sont comparés au même instant ;
    # tol_abs / n_iter_max_p : erreur de SOR négligeable devant les erreurs d'espace.
    base = Params(Re=100,tmax=40.0, tol_steady=0.0, tol_rel=0.0, tol_abs=5e-4, n_iter_max_p=300)
    results = study(base)
    plot_errors(results, Re=base.Re, filename=f"convergence_errors_Re{base.Re}.png")
    plot_centerline(results, Re=base.Re, filename=f"convergence_centerline_u_Re{base.Re}.png")
    plt.show()