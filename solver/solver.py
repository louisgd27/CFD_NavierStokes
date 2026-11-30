"""
solver.py - Boucle en temps de la cavité entraînée 2D (Navier-Stokes incompressible).

Méthode à pas fractionnaire (projection). À chaque pas de temps :
    1) transport + diffusion : u^n -> u*                        (advection_diffusion.py)
    2) Poisson pression      : lap(p) = rho/dt * div(u*)        (pressure.py)
                               Neumann partout
    3) correction            : u^{n+1} = u* - dt/rho * grad(p)  (pressure.py)
Conditions aux limites : boundary.py. Résidus et divergence : convergence.py.

La simulation s'arrête à tmax, ou plus tôt si max|du/dt| < tol_steady.
Tous les paramètres sont lus dans l'objet `Params` (config.py).

Convention : les tableaux sont indexés [i, j] avec i <-> x et j <-> y.

NB : les fonctions numba reçoivent des SCALAIRES en argument (dx, dt, nu, rho...),
jamais l'objet `Params` ni des variables globales : numba "fige" les globales à la
compilation (et dans le cache disque avec cache=True), donc les modifier
ensuite n'aurait aucun effet.
"""
import time
import numpy as np
from solver.boundary import apply_velocity_boundary_conditions
from solver.advection_diffusion import ADVECTION_DIFFUSION_SOLVERS
from solver.pressure import PRESSURE_SOLVERS, source_term, apply_pressure_correction
from solver.convergence import divergence_norms
from solver.functions import kinetic_energy, lid_power
from postprocess.plots import plot_fields, plot_vorticity
from pathlib import Path

# ----------------------------------------------------------------------------
# Boucle en temps
# ----------------------------------------------------------------------------

def run_simulation(prm, verbose=True):
    """Intègre Navier-Stokes en temps jusqu'à tmax ou jusqu'au régime permanent.

    prm     : objet Params (config.py), seule source des paramètres.
    verbose : affiche une ligne de suivi à chaque échantillon.

    Renvoie (u, v, p, hist) : champs finaux et historique échantillonné.
    """
    # ------------------------------------------------------------------
    # Préparation
    # ------------------------------------------------------------------
    # Choix des méthodes (fonctions du registre) selon les paramètres
    update_phi = ADVECTION_DIFFUSION_SOLVERS[prm.advection_diffusion_method]   # étape 1
    solve_p = PRESSURE_SOLVERS[prm.pressure_method]        # étape 2

    # Scalaires extraits une fois : les fonctions numba reçoivent des
    # scalaires, jamais l'objet prm
    dx, dy, dt = prm.dx, prm.dy, prm.dt
    rho, nu = prm.rho, prm.nu

    # Rappel de la stabilité
    if verbose:
        lim = prm.limits
        print(f"méthode adv/diff {prm.advection_diffusion_method} : dt={dt:.3e}  Nt={prm.Nt}  "
              f"CFL={prm.cfl:.2f} (limite {lim['cfl_max']})  "
              f"Fo={prm.fo:.3f} (limite {lim['fo_max']})  "
              f"taux de stabilité={prm.stab_ratio:.2f} (<= 1)")
        if prm.stab_ratio > 1.0:
            print("ATTENTION : dt au-delà de la limite de stabilité théorique de cette méthode.")
    
    # État initial : fluide au repos, pression nulle
    u = np.zeros((prm.Nx, prm.Ny))
    v = np.zeros((prm.Nx, prm.Ny))
    p = np.zeros((prm.Nx, prm.Ny))

    fig = None              # figure du tracé en direct
    fig_vort = None         # figure du tracé de la vorticité
    hist = {"t": [], "div": [], "n_pressure": [], "du_dt": []}
    phys = {"t": [], "K": [], "P_lid": []}
    
    # Dossier de sortie pour les images de la vidéo
    if prm.record:
        frames_dir = Path("results") / f"frames_{int(round(prm.Re))}_{prm.Nx}"
        (frames_dir / "vort").mkdir(parents=True, exist_ok=True)
        (frames_dir / "fields").mkdir(parents=True, exist_ok=True)

    # ----------------------------------------------------------------------------
    # Chronométrage : temps cumulé par étape, étiqueté avec la méthode utilisée
    # ----------------------------------------------------------------------------

    cle_adv = f"1_advection_diffusion (méthode {prm.advection_diffusion_method})"
    cle_p   = f"2_pression (méthode {prm.pressure_method})"
    temps = {cle_adv: 0.0, cle_p: 0.0, "3_correction": 0.0}
    t_debut = time.perf_counter()

    def sample(n, t, n_iter, res, du, U_t):
        """Ajoute un point à l'historique et affiche la ligne de suivi.
        (Lit u et v courants : ils sont mis à jour dans la boucle ci-dessous.)"""
        div, div_max = divergence_norms(u, v, dx, dy)
        hist["t"].append(t)
        hist["div"].append(div)
        hist["n_pressure"].append(n_iter)
        hist["du_dt"].append(du)
        phys["t"].append(t)
        phys["K"].append(kinetic_energy(u, v, dx, dy, rho))
        phys["P_lid"].append(lid_power(u, v, dx, dy, rho, nu, U_t))
        if verbose:
            print(f"it {n:6d}  t={t:7.3f}  it_p={n_iter:4d}  res_p={res:.2e}  "
                  f"rms(div)={div:.2e}  max|div|={div_max:.2e}  max|du/dt|={du:.2e}")

    # ------------------------------------------------------------------
    # Boucle en temps
    # ------------------------------------------------------------------
    for n in range(1, prm.Nt + 1):
        t = n * dt                     # instant atteint à la fin de ce pas
        U = prm.U_t(t)                 # vitesse du couvercle (rampe du sujet)

        # Étape 1 : transport + diffusion  (u^n -> u*)
        t0 = time.perf_counter()
        u_star = update_phi(u, u, v, dx, dy, dt, nu)
        v_star = update_phi(v, u, v, dx, dy, dt, nu)
        apply_velocity_boundary_conditions(u_star, v_star, U)
        temps[cle_adv] += time.perf_counter() - t0

        # Étape 2 : pression, lap(p) = rho/dt * div(u*)
        # (on repart de la pression du pas précédent comme estimation initiale)
        t0 = time.perf_counter()
        f = source_term(u_star, v_star, dx, dy, dt, rho)
        p, n_iter, res = solve_p(p, f, dx, dy, prm.w_sor, prm.n_iter_max_p,
                                 prm.tol_rel, prm.tol_abs)
        temps[cle_p] += time.perf_counter() - t0

        # Étape 3 : correction pour rendre le champ à divergence nulle
        t0 = time.perf_counter()
        u_new, v_new = apply_pressure_correction(u_star, v_star, p, dx, dy, dt, rho, U)
        temps["3_correction"] += time.perf_counter() - t0

        # Variation maximale de vitesse par unité de temps (critère de convergence)
        du = max(np.max(np.abs(u_new - u)), np.max(np.abs(v_new - v))) / dt
        u, v = u_new, v_new

        # Garde-fou : un champ non fini signifie que le schéma a divergé
        if not np.all(np.isfinite(u)):
            raise RuntimeError(f"Divergence numérique à l'itération {n} : réduire dt.")

        # --------------------------------------------------------------
        # Suivi : échantillonnage, tracé en direct, arrêt
        # --------------------------------------------------------------
        regular = (n % prm.plot_every == 0) or (n == prm.Nt)   # échantillonnage régulier
        steady = (du < prm.tol_steady) and (n > 10)            # régime permanent atteint

        if regular or steady:          # dernier point toujours enregistré
            sample(n, t, n_iter, res, du, prm.U_t(t))
        if regular and (prm.live_plot or prm.record): # tracé du transitoire et/ou enregistrement (optionnel)
            pause = 0.02 if prm.live_plot else 0
            fig = plot_fields(prm, u, v, p, t, fig, pause=pause)
            fig_vort = plot_vorticity(prm, u, v, t, fig_vort, pause=pause)
            if prm.record:
                k = n // prm.plot_every
                fig.savefig(frames_dir / "fields" / f"fields_{k:05d}.png", dpi=150)
                fig_vort.savefig(frames_dir / "vort" / f"vort_{k:05d}.png", dpi=150)
        if steady:
            if verbose:
                print(f"Régime permanent atteint à t = {t:.3f} s (it {n})")
            break

    # ------------------------------------------------------------------
    # Bilan des temps de calcul (après la boucle)
    # ------------------------------------------------------------------
    temps["total"] = time.perf_counter() - t_debut

    if verbose:
        print("\n--- Temps de calcul ---")
        for nom, duree in temps.items():
            print(f"{nom:<40} {duree:8.3f} s")

    return u, v, p, hist, phys