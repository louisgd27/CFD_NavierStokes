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
def _rhs_phi(phi, u, v, dx, dy, nu):
    """Second membre L(phi) = -u.grad(phi) + nu*lap(phi).
    Advection : upwind décentré ordre 3 (Kawamura-Kuwahara) à l'intérieur,
    upwind ordre 1 sur les nœuds adjacents aux parois (stencil KK impossible).
    Diffusion : centré ordre 2.
    Les nœuds de bord ne sont pas touchés (L = 0)."""
    Nx, Ny = phi.shape
    L = np.zeros_like(phi)
    inv6dx = 1.0 / (6.0 * dx)
    inv6dy = 1.0 / (6.0 * dy)
    inv_dx = 1.0 / dx
    inv_dy = 1.0 / dy
    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)
    for i in range(1, Nx - 1):
        for j in range(1, Ny - 1):
            c = phi[i, j]

            # advection selon x
            if 2 <= i <= Nx - 3:
                if u[i, j] > 0.0:
                    dpx = (phi[i - 2, j] - 6.0 * phi[i - 1, j] + 3.0 * c
                           + 2.0 * phi[i + 1, j]) * inv6dx
                else:
                    dpx = (-phi[i + 2, j] + 6.0 * phi[i + 1, j] - 3.0 * c
                           - 2.0 * phi[i - 1, j]) * inv6dx
            else:  # nœuds adjacents aux parois : upwind ordre 1
                if u[i, j] > 0.0:
                    dpx = (c - phi[i - 1, j]) * inv_dx
                else:
                    dpx = (phi[i + 1, j] - c) * inv_dx

            # advection selon y
            if 2 <= j <= Ny - 3:
                if v[i, j] > 0.0:
                    dpy = (phi[i, j - 2] - 6.0 * phi[i, j - 1] + 3.0 * c
                           + 2.0 * phi[i, j + 1]) * inv6dy
                else:
                    dpy = (-phi[i, j + 2] + 6.0 * phi[i, j + 1] - 3.0 * c
                           - 2.0 * phi[i, j - 1]) * inv6dy
            else:  # nœuds adjacents aux parois : upwind ordre 1
                if v[i, j] > 0.0:
                    dpy = (c - phi[i, j - 1]) * inv_dy
                else:
                    dpy = (phi[i, j + 1] - c) * inv_dy

            # diffusion centrée ordre 2
            d2x = (phi[i + 1, j] - 2.0 * c + phi[i - 1, j]) * inv_dx2
            d2y = (phi[i, j + 1] - 2.0 * c + phi[i, j - 1]) * inv_dy2

            L[i, j] = -u[i, j] * dpx - v[i, j] * dpy + nu * (d2x + d2y)
    return L


@njit(cache=True)
def update_phi_method_3(phi_n, u, v, dx, dy, dt, nu):
    """RK3 de Heun (3 évaluations) + upwind ordre 3 (advection) + centré ordre 2 (diffusion).
    u et v sont figés pendant les 3 étages."""
    k1 = _rhs_phi(phi_n, u, v, dx, dy, nu)
    k2 = _rhs_phi(phi_n + (dt / 3.0) * k1, u, v, dx, dy, nu)
    k3 = _rhs_phi(phi_n + (2.0 * dt / 3.0) * k2, u, v, dx, dy, nu)
    return phi_n + (dt / 4.0) * (k1 + 3.0 * k3)

ADVECTION_DIFFUSION_SOLVERS = {1: update_phi_method_1,
                               2: update_phi_method_2,
                               3: update_phi_method_3}