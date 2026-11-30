"""
config.py - Paramètres de la simulation (cavité entraînée 2D).

Un seul objet `Params` : on le crée, on le passe au solveur.
Les grandeurs dérivées (nu, dx, dt, Nt, w) sont calculées, pas saisies.
"""
import math
from dataclasses import dataclass

# Limites de stabilité théoriques par méthode d'advection-diffusion
#   cfl_max : (|u|/dx + |v|/dy) * dt     fo_max : nu * dt / dx^2  (maillage carré)
STABILITY_LIMITS = {
    1: {"cfl_max": 1.0, "fo_max": 0.25},   # Euler + upwind 1
    2: {"cfl_max": 0.7, "fo_max": 0.25},   # Lax-Wendroff
    3: {"cfl_max": 1.6, "fo_max": 0.31},   # RK3 + upwind 3
}

@dataclass
class Params:
    # --- Physique ---
    Lx: float = 1.0          # taille de la cavité [m]
    Ly: float = 1.0
    U0: float = 1.0           # vitesse finale du couvercle [m/s]
    Re: float = 100.0        # Re = U0*Lx/nu
    rho: float = 1.0

    # --- Maillage (uniforme, dx = dy) ---
    Nx: int = 81             # nombre de noeuds en x

    # --- Temps ---
    tmax: float = 100.0
    dt_fixed: float = None   # None -> dt automatique (critère explicite)
    safety: float = 0.8      # facteur de sécurité sur le dt automatique

    # --- Méthodes ---
    advection_diffusion_method: int = 1       # 1 upwind 1, 2 Lax-Wendroff, 3 RK3 + upwind 3
    pressure_method: int = 1      # 1 SOR, 2 xxx
        
    # --- Pression (SOR) ---
    w: float = None          # None -> w optimal théorique
    n_iter_max_p: int = 100
    tol_rel: float = 0.0
    tol_abs: float = 5e-4

    # --- Arrêt ---
    tol_steady: float = 3e-4

    # --- Affichage ---
    plot_every: int = 100
    live_plot: bool = False  # True : affiche le transitoire
    record: bool = False     # True : enregistre les images (vidéo) dans results/frames_{Re}_{Nx}/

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
    def limits(self):
        return STABILITY_LIMITS[self.advection_diffusion_method]

    @property
    def dt(self):
        if self.dt_fixed is not None:
            return self.dt_fixed
        lim = self.limits
        dt_adv = lim["cfl_max"] / (self.U0 / self.dx + self.U0 / self.dy)   # limite advective
        dt_diff = lim["fo_max"] * self.dx**2 / self.nu                      # limite diffusive
        return self.safety * min(dt_adv, dt_diff)
    
    @property
    def fo(self):
        return self.nu * self.dt / self.dx**2

    @property
    def cfl(self):
        """CFL a priori, avec U0 comme vitesse de référence (somme x + y)."""
        return self.dt * (self.U0 / self.dx + self.U0 / self.dy)

    @property
    def stab_ratio(self):
        """Taux d'utilisation de la marge de stabilité théorique (doit rester <= 1)."""
        lim = self.limits
        return self.cfl / lim["cfl_max"] + self.fo / lim["fo_max"]
    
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
        return self.U0 * (1.0 - math.exp(-t * self.U0 / self.Lx))


if __name__ == "__main__":
    p = Params(Re=100, Nx=41)
    print(f"nu={p.nu:.2e}  dx={p.dx:.2e}  dt={p.dt:.2e}  Nt={p.Nt}  w={p.w_sor:.3f}")