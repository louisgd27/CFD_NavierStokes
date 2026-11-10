"""
config.py - Paramètres de la simulation (cavité entraînée 2D).

Un seul objet `Params` : on le crée, on le passe au solveur.
Les grandeurs dérivées (nu, dx, dt, Nt, w) sont calculées, pas saisies.
"""
import math
from dataclasses import dataclass


@dataclass
class Params:
    # --- Physique ---
    Lx: float = 1.0          # taille de la cavité [m]
    Ly: float = 1.0
    U0: float = 1.0           # vitesse finale du couvercle [m/s]
    Re: float = 100.0        # Re = U0*Lx/nu
    rho: float = 1.0

    # --- Maillage (uniforme, dx = dy) ---
    Nx: int = 41             # nombre de noeuds en x

    # --- Temps ---
    tmax: float = 50.0
    dt_fixed: float = None   # None -> dt automatique (critère explicite)

    # --- Méthodes ---
    advection_diffusion_method: int = 1       # 1 upwind, 2 Lax-Wendroff, 3 Lax-Friedrichs (advection/diffusion)
    pressure_method: int = 1      # 1 SOR, 2 xxx
    
    # --- Pression (SOR) ---
    w: float = None          # None -> w optimal théorique
    n_iter_max_p: int = 200
    tol_rel: float = 1e-5
    tol_abs: float = 1e-10

    # --- Arrêt ---
    tol_steady: float = 3e-4

    # --- Affichage ---
    plot_every: int = 100
    live_plot: bool = False  # True : affiche le transitoire

    # ---------- grandeurs dérivées ----------
    @property
    def nu(self):
        return self.U0 * self.Lx / self.Re

    @property
    def dx(self):
        return self.Lx / (self.Nx - 1)

    @property
    def dy(self):
        return self.dx

    @property
    def Ny(self):
        return 1 + int(round(self.Ly / self.dx))

    @property
    def dt(self):
        if self.dt_fixed is not None:
            return self.dt_fixed
        return 0.5 / (self.U0 / self.dx + self.U0 / self.dy
                      + 2.0 * self.nu * (1.0 / self.dx**2 + 1.0 / self.dy**2))

    @property
    def Nt(self):
        return int(math.ceil(self.tmax / self.dt))

    @property
    def w_sor(self):
        if self.w is not None:
            return self.w
        N = max(self.Nx, self.Ny) - 1
        return 2.0 / (1.0 + math.sin(math.pi / N))

    def U_t(self, t):
        """Rampe du sujet : U0 (1 - exp(-t/tau)), tau = Lx/U0."""
        return self.U0 #* (1.0 - math.exp(-t * self.U0 / self.Lx))


if __name__ == "__main__":
    p = Params(Re=100, Nx=41)
    print(f"nu={p.nu:.2e}  dx={p.dx:.2e}  dt={p.dt:.2e}  Nt={p.Nt}  w={p.w_sor:.3f}")