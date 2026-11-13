import numpy as np
from numba import njit

@njit(cache=True)
def l2_residual(p, f, dx, dy):
    """Norme L2 (RMS) du résidu r = f - lap(p) sur les noeuds intérieurs."""
    nx, ny = p.shape
    acc = 0.0
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            lap = ((p[i + 1, j] - 2.0 * p[i, j] + p[i - 1, j]) / dx**2
                   + (p[i, j + 1] - 2.0 * p[i, j] + p[i, j - 1]) / dy**2)
            r = f[i, j] - lap
            acc += r * r
    return np.sqrt(acc / ((nx - 2) * (ny - 2)))

@njit(cache=True)
def divergence_norms(u, v, dx, dy):
    """(RMS, max) de la divergence centrée aux noeuds intérieurs.
    Le max se situe au coin du couvercle (singularité u: 0 -> U)."""
    Nx, Ny = u.shape
    somme = 0.0
    dmax = 0.0
    for i in range(1, Nx - 1):
        for j in range(1, Ny - 1):
            d = ((u[i + 1, j] - u[i - 1, j]) / (2.0 * dx)
                 + (v[i, j + 1] - v[i, j - 1]) / (2.0 * dy))
            somme += d * d
            ad = abs(d)
            if ad > dmax:
                dmax = ad
    return np.sqrt(somme / ((Nx - 2) * (Ny - 2))), dmax