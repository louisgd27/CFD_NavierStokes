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
    phi_np1 = phi_n.copy()
    phi = phi_n[1:-1, 1:-1]

    dTdx = (phi_n[2:, 1:-1] - phi_n[:-2, 1:-1]) / (2.0 * dx)
    dTdy = (phi_n[1:-1, 2:] - phi_n[1:-1, :-2]) / (2.0 * dy)
    d2Tdx2 = (phi_n[2:, 1:-1] - 2.0 * phi + phi_n[:-2, 1:-1]) / dx**2
    d2Tdy2 = (phi_n[1:-1, 2:] - 2.0 * phi + phi_n[1:-1, :-2]) / dy**2
    d2Tdxdy = (phi_n[2:, 2:] - phi_n[2:, :-2]
               - phi_n[:-2, 2:] + phi_n[:-2, :-2]) / (4.0 * dx * dy)

    dudx = (u[2:, 1:-1] - u[:-2, 1:-1]) / (2.0 * dx)
    dudy = (u[1:-1, 2:] - u[1:-1, :-2]) / (2.0 * dy)
    dvdx = (v[2:, 1:-1] - v[:-2, 1:-1]) / (2.0 * dx)
    dvdy = (v[1:-1, 2:] - v[1:-1, :-2]) / (2.0 * dy)

    uu = u[1:-1, 1:-1]
    vv = v[1:-1, 1:-1]

    adv1 = uu * dTdx + vv * dTdy
    adv2 = (uu * uu * d2Tdx2 + 2.0 * uu * vv * d2Tdxdy + vv * vv * d2Tdy2
            + (uu * dudx + vv * dudy) * dTdx
            + (uu * dvdx + vv * dvdy) * dTdy)

    phi_np1[1:-1, 1:-1] = (phi + dt * (-adv1 + nu * (d2Tdx2 + d2Tdy2))
                           + 0.5 * dt * dt * adv2)
    return phi_np1


@njit(cache=True)
def update_phi_method_3(phi_n, u, v, dx, dy, dt, nu):
    """Lax-Friedrichs (ordre 1) + diffusion physique.
    Attention : très diffusif (visc. numérique ~ dx^2/(4 dt)), peu adapté ici."""
    phi_np1 = phi_n.copy()
    c = phi_n[1:-1, 1:-1]
    dTdx = (phi_n[2:, 1:-1] - phi_n[:-2, 1:-1]) / (2.0 * dx)
    dTdy = (phi_n[1:-1, 2:] - phi_n[1:-1, :-2]) / (2.0 * dy)
    sumx = phi_n[2:, 1:-1] - 2.0 * c + phi_n[:-2, 1:-1]
    sumy = phi_n[1:-1, 2:] - 2.0 * c + phi_n[1:-1, :-2]
    adv = u[1:-1, 1:-1] * dTdx + v[1:-1, 1:-1] * dTdy
    phi_np1[1:-1, 1:-1] = (c - dt * adv + 0.25 * (sumx + sumy)
                           + dt * nu * (sumx / dx**2 + sumy / dy**2))
    return phi_np1

ADVECTION_DIFFUSION_SOLVERS = {1: update_phi_method_1, 2: update_phi_method_2, 3: update_phi_method_3}