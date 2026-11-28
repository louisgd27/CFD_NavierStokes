import numpy as np
from numba import njit

# ----------------------------------------------------------------------------
# Diagnostics globaux (par unité de profondeur)
# ----------------------------------------------------------------------------
@njit(cache=True)
def kinetic_energy(u, v, dx, dy, rho):
    """Énergie cinétique K = (rho/2) * integrale_Omega (u^2 + v^2) dS.
    Intégration par la méthode des trapèzes 2D (poids 1/2 sur les bords,
    1/4 sur les coins) -> cohérente avec des noeuds situés sur le bord."""
    Nx, Ny = u.shape
    acc = 0.0
    for i in range(Nx):
        wx = 0.5 if (i == 0 or i == Nx - 1) else 1.0
        for j in range(Ny):
            wy = 0.5 if (j == 0 or j == Ny - 1) else 1.0
            acc += wx * wy * (u[i, j] ** 2 + v[i, j] ** 2)
    return 0.5 * rho * acc * dx * dy

@njit(cache=True)
def lid_power(u, v, dx, dy, rho, nu, Ut):
    """Puissance injectée par le couvercle
    P = integrale_0^L rho * nu * (du/dy)|_{y=L} * U_t dx,
    avec du/dy en y=L par différence finie décentrée d'ordre 2 (arrière),
    puis intégration en x par trapèzes."""
    Nx, Ny = u.shape
    acc = 0.0
    for i in range(Nx):
        wx = 0.5 if (i == 0 or i == Nx - 1) else 1.0
        dudy = (3.0 * u[i, Ny - 1] - 4.0 * u[i, Ny - 2] + u[i, Ny - 3]) / (2.0 * dy)
        acc += wx * dudy
    return rho * nu * acc * dx * Ut