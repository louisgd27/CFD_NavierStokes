import numpy as np
from numba import njit
from solver.boundary import apply_pressure_boundary_conditions, apply_velocity_boundary_conditions
from solver.convergence import l2_residual

# ----------------------------------------------------------------------------
# Étape 2 : équation de Poisson pour la pression
# ----------------------------------------------------------------------------
@njit(cache=True)
def source_term(u_star, v_star, dx, dy, dt, rho):
    """f = rho/dt * div(u*) sur les noeuds intérieurs (0 sur le bord).

    On retire la moyenne de f : avec des conditions de Neumann partout, le
    problème n'a de solution que si  somme(f) = 0  (condition de
    compatibilité). La divergence discrète centrée ne la vérifie qu'à
    l'ordre de la discrétisation près ; sans correction le résidu stagne et
    la pression dérive."""
    nx, ny = u_star.shape
    f = np.zeros((nx, ny))
    f[1:-1, 1:-1] = rho / dt * (
        (u_star[2:, 1:-1] - u_star[:-2, 1:-1]) / (2.0 * dx)
        + (v_star[1:-1, 2:] - v_star[1:-1, :-2]) / (2.0 * dy))
    f[1:-1, 1:-1] -= np.mean(f[1:-1, 1:-1])
    return f

@njit(cache=True)
def solve_sor(p, f, dx, dy, w, max_iter, tol_rel, tol_abs):
    """ SOR method to solve the pressure Poisson equation.

    unicity of pressure : At the end of each iteration of the pressure solver, subtract mean(P) to P

    Stop when res < tol_rel * ||f|| ou res < tol_abs, or when max_iter is reached 
    """
    nx, ny = p.shape

    # computed outside the loop for efficiency
    cx = 1.0 / dx**2
    cy = 1.0 / dy**2
    diag = 2.0 * (cx + cy)

    # Residuals
    f_norm = l2_residual(np.zeros_like(p), f, dx, dy)
    target = max(tol_rel * f_norm, tol_abs)

    res = f_norm
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        for i in range(1, nx - 1):
            for j in range(1, ny - 1):
                # Gauss-Seidel update with relaxation (SOR)
                p_gs = (cx * (p[i + 1, j] + p[i - 1, j])
                        + cy * (p[i, j + 1] + p[i, j - 1])
                        - f[i, j]) / diag
                p[i, j] = (1.0 - w) * p[i, j] + w * p_gs

        # BC after each iteration (Neumann)
        apply_pressure_boundary_conditions(p)

        # unicity : mean of the pressure field is set to zero
        p_mean = np.mean(p)
        p -= p_mean

        # Break the loop if the residual is below the target
        res = l2_residual(p, f, dx, dy)
        if res < target:
            break
    return p, n_iter, res

def solve_xxx(p, f, dx, dy, w, max_iter, tol_rel, tol_abs):
    # w et max_iter ignorés si la méthode n'itère pas
    ...
    return p, 1, res          # même retour : (p, n_iter, res)

PRESSURE_SOLVERS = {1: solve_sor, 2: solve_xxx}

# ----------------------------------------------------------------------------
# Étape 3 : correction de pression
# ----------------------------------------------------------------------------

@njit(cache=True)
def apply_pressure_correction(u_star, v_star, p, dx, dy, dt, rho, U):
    """ u^{n+1} = u* - dt/rho grad(p)  for the iner nodes, BC are applied after the correction """
    nx, ny = u_star.shape
    u_np1 = u_star.copy()
    v_np1 = v_star.copy()
    cu = dt / (rho * 2.0 * dx)
    cv = dt / (rho * 2.0 * dy)
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            u_np1[i, j] -= cu * (p[i + 1, j] - p[i - 1, j])
            v_np1[i, j] -= cv * (p[i, j + 1] - p[i, j - 1])
    apply_velocity_boundary_conditions(u_np1, v_np1, U)
    return u_np1, v_np1