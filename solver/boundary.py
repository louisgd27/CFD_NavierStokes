from numba import njit

# ----------------------------------------------------------------------------
# Conditions aux limites
# ----------------------------------------------------------------------------
@njit(cache=True)
def apply_velocity_boundary_conditions(u, v, U):
    """BC en place : couvercle en haut (u=U, v=0), parois adhérentes ailleurs.
    Les parois latérales/basse sont appliquées en dernier -> les deux coins
    du haut valent u=0 (traitement symétrique)."""
    u[:, -1] = U      # top (lid)
    v[:, -1] = 0.0
    u[:, 0] = 0.0     # bottom
    v[:, 0] = 0.0
    u[0, :] = 0.0     # left
    v[0, :] = 0.0
    u[-1, :] = 0.0    # right
    v[-1, :] = 0.0
    return u, v

@njit(cache=True)
def apply_pressure_boundary_conditions(p):
    """ Neumann everywhere : dp/dn = 0, order 1 for convergence """
    p[0, :] = p[1, :]
    p[-1, :] = p[-2, :]
    p[:, 0] = p[:, 1]
    p[:, -1] = p[:, -2]
    return p