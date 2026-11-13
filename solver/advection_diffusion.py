from numba import njit
import numpy as np

# ----------------------------------------------------------------------------
# Étape 1 : transport + diffusion (u -> u*, v -> v*)
# ----------------------------------------------------------------------------
@njit(cache=True)
def update_phi_method_1(phi_n, u, v, dx, dy, dt, nu):
    """Euler explicite + upwind (convection) + centré ordre 2 (diffusion)."""
    Nx, Ny = phi_n.shape
    phi_np1 = phi_n.copy()
    for i in range(1, Nx - 1):
        for j in range(1, Ny - 1):
            if u[i, j] > 0.0:
                dphidx = (phi_n[i, j] - phi_n[i - 1, j]) / dx
            else:
                dphidx = (phi_n[i + 1, j] - phi_n[i, j]) / dx
            if v[i, j] > 0.0:
                dphidy = (phi_n[i, j] - phi_n[i, j - 1]) / dy
            else:
                dphidy = (phi_n[i, j + 1] - phi_n[i, j]) / dy

            d2x = (phi_n[i + 1, j] - 2.0 * phi_n[i, j] + phi_n[i - 1, j]) / dx**2
            d2y = (phi_n[i, j + 1] - 2.0 * phi_n[i, j] + phi_n[i, j - 1]) / dy**2

            phi_np1[i, j] = phi_n[i, j] + dt * (-u[i, j] * dphidx
                                                - v[i, j] * dphidy
                                                + nu * (d2x + d2y))
    return phi_np1


@njit(cache=True)
def update_phi_method_2(phi_n, u, v, dx, dy, dt, nu):
    """Lax-Wendroff (advection, ordre 2) + diffusion centrée (Euler explicite)."""
    Nx, Ny = phi_n.shape
    phi_np1 = phi_n.copy()
    for i in range(1, Nx - 1):
        for j in range(1, Ny - 1):
            p = phi_n[i, j]

            # dérivées de phi
            dTdx = (phi_n[i + 1, j] - phi_n[i - 1, j]) / (2.0 * dx)
            dTdy = (phi_n[i, j + 1] - phi_n[i, j - 1]) / (2.0 * dy)
            d2Tdx2 = (phi_n[i + 1, j] - 2.0 * p + phi_n[i - 1, j]) / dx**2
            d2Tdy2 = (phi_n[i, j + 1] - 2.0 * p + phi_n[i, j - 1]) / dy**2
            d2Tdxdy = (phi_n[i + 1, j + 1] - phi_n[i + 1, j - 1]
                       - phi_n[i - 1, j + 1] + phi_n[i - 1, j - 1]) / (4.0 * dx * dy)

            # dérivées de la vitesse
            dudx = (u[i + 1, j] - u[i - 1, j]) / (2.0 * dx)
            dudy = (u[i, j + 1] - u[i, j - 1]) / (2.0 * dy)
            dvdx = (v[i + 1, j] - v[i - 1, j]) / (2.0 * dx)
            dvdy = (v[i, j + 1] - v[i, j - 1]) / (2.0 * dy)

            uu = u[i, j]
            vv = v[i, j]

            adv1 = uu * dTdx + vv * dTdy
            adv2 = (uu * uu * d2Tdx2 + 2.0 * uu * vv * d2Tdxdy + vv * vv * d2Tdy2
                    + (uu * dudx + vv * dudy) * dTdx
                    + (uu * dvdx + vv * dvdy) * dTdy)

            phi_np1[i, j] = (p + dt * (-adv1 + nu * (d2Tdx2 + d2Tdy2))
                             + 0.5 * dt * dt * adv2)
    return phi_np1


@njit(cache=True)
def update_phi_method_3(phi_n, u, v, dx, dy, dt, nu):
    """Lax-Friedrichs (ordre 1) + diffusion physique.
    Attention : très diffusif (visc. numérique ~ dx^2/(4 dt)), peu adapté ici."""
    Nx, Ny = phi_n.shape
    phi_np1 = phi_n.copy()
    for i in range(1, Nx - 1):
        for j in range(1, Ny - 1):
            c = phi_n[i, j]
            dTdx = (phi_n[i + 1, j] - phi_n[i - 1, j]) / (2.0 * dx)
            dTdy = (phi_n[i, j + 1] - phi_n[i, j - 1]) / (2.0 * dy)
            sumx = phi_n[i + 1, j] - 2.0 * c + phi_n[i - 1, j]
            sumy = phi_n[i, j + 1] - 2.0 * c + phi_n[i, j - 1]
            adv = u[i, j] * dTdx + v[i, j] * dTdy
            phi_np1[i, j] = (c - dt * adv + 0.25 * (sumx + sumy)
                             + dt * nu * (sumx / dx**2 + sumy / dy**2))
    return phi_np1

ADVECTION_DIFFUSION_SOLVERS = {1: update_phi_method_1,
                               2: update_phi_method_2,
                               3: update_phi_method_3}