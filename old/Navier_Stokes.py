"""
[ANCIEN FICHIER - 1ERE VERSION]

Cavité entraînée 2D (lid-driven cavity) - Navier-Stokes incompressible
Méthode à pas fractionnaire (projection) :
    1) transport + diffusion  : u^n  -> u*
    2) Poisson pression       : lap(p) = rho/dt * div(u*)   (Neumann partout)
    3) correction             : u^{n+1} = u* - dt/rho * grad(p)

Convention : les tableaux sont indexés [i, j] avec i <-> x et j <-> y.

NB : rho et nu sont passés en ARGUMENT aux fonctions numba (et non lus comme
variables globales), sinon numba les "fige" à la compilation (et dans le cache
disque avec cache=True), et les changer dans le script n'aurait aucun effet.
"""
import numpy as np
import matplotlib.pyplot as plt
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
def solve_pressure(p, f, dx, dy, w, max_iter, tol_rel, tol_abs):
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
        p -= np.mean(p)

        # Break the loop if the residual is below the target
        res = l2_residual(p, f, dx, dy)
        if res < target:
            break
    return p, n_iter, res


# ----------------------------------------------------------------------------
# Étape 3 : correction de pression
# ----------------------------------------------------------------------------
def apply_pressure_correction(u_star, v_star, p, dx, dy, dt, rho, U):
    """ u^{n+1} = u* - dt/rho grad(p)  for the iner nodes, BC are applied after the correction """
    u_np1 = u_star.copy()
    v_np1 = v_star.copy()
    u_np1[1:-1, 1:-1] -= (dt / rho) * (p[2:, 1:-1] - p[:-2, 1:-1]) / (2.0 * dx)
    v_np1[1:-1, 1:-1] -= (dt / rho) * (p[1:-1, 2:] - p[1:-1, :-2]) / (2.0 * dy)
    apply_velocity_boundary_conditions(u_np1, v_np1, U)
    return u_np1, v_np1


def divergence_norms(u, v, dx, dy):
    """(RMS, max) de la divergence centrée aux noeuds intérieurs.
    Le max se situe au coin du couvercle (singularité u: 0 -> U)."""
    div = ((u[2:, 1:-1] - u[:-2, 1:-1]) / (2.0 * dx)
           + (v[1:-1, 2:] - v[1:-1, :-2]) / (2.0 * dy))
    return np.sqrt(np.mean(div**2)), np.max(np.abs(div))


# ----------------------------------------------------------------------------
# Post-traitement
# ----------------------------------------------------------------------------
def plot_velocity_pressure(X, Y, u, v, p, t=None, fig=None):
    """Module de vitesse + lignes de courant, et champ de pression."""
    if fig is None:
        fig = plt.figure(figsize=(12, 5))
    fig.clf()
    velocity_mag = np.sqrt(u**2 + v**2)

    ax1 = fig.add_subplot(121)
    cs = ax1.contourf(X, Y, velocity_mag, levels=30, cmap='rainbow')
    #ax1.streamplot(X[:, 0], Y[0, :], u.T, v.T, color='w', linewidth=0.6, density=1.2)
    cbar = fig.colorbar(cs, ax=ax1)
    cbar.set_label('Velocity [m/s]', fontsize=16)
    ax1.set_aspect('equal'); ax1.set_xlabel('x [m]'); ax1.set_ylabel('y [m]')
    if t is not None:
        ax1.set_title(f't = {t:.2f} s')

    ax2 = fig.add_subplot(122)
    cs2 = ax2.contourf(X, Y, p, levels=30, cmap='coolwarm')
    cbar2 = fig.colorbar(cs2, ax=ax2)
    cbar2.set_label('Pressure [Pa]', fontsize=16)
    ax2.set_aspect('equal'); ax2.set_xlabel('x [m]')
    #ax2.set_title('Pression (moyenne nulle)')
    fig.tight_layout()
    fig.canvas.draw_idle()
    plt.pause(0.02)
    return fig

def plot_xvelocity_yvelocity(X, Y, u, v, p, t=None, fig=None):
    """Module de vitesse + lignes de courant, et champ de pression."""
    if fig is None:
        fig = plt.figure(figsize=(12, 5))
    fig.clf()

    ax1 = fig.add_subplot(121)
    cs = ax1.contourf(X, Y, u, levels=30, cmap='rainbow')
    #ax1.streamplot(X[:, 0], Y[0, :], u.T, v.T, color='w', linewidth=0.6, density=1.2)
    cbar = fig.colorbar(cs, ax=ax1)
    cbar.set_label('X-Velocity [m/s]', fontsize=16)
    ax1.set_aspect('equal'); ax1.set_xlabel('x [m]'); ax1.set_ylabel('y [m]')
    if t is not None:
        ax1.set_title(f't = {t:.2f} s')

    ax2 = fig.add_subplot(122)
    cs2 = ax2.contourf(X, Y, v, levels=30, cmap='rainbow')
    cbar2 = fig.colorbar(cs2, ax=ax2)
    cbar2.set_label('Y-Velocity [m/s]', fontsize=16)
    ax2.set_aspect('equal'); ax2.set_xlabel('x [m]')
    #ax2.set_title('Pression (moyenne nulle)')
    fig.tight_layout()
    fig.canvas.draw_idle()
    plt.pause(0.02)
    return fig


# ----------------------------------------------------------------------------
# Boucle en temps
# ----------------------------------------------------------------------------
def run_simulation(coef, plot=False, verbose=True):

    update_phi = {1: update_phi_method_1, 2: update_phi_method_2,
                  3: update_phi_method_3}[coef["METHOD"]]
    
    Nx, Ny = coef["Nx"], coef["Ny"]
    dx, dy, dt = coef["dx"], coef["dy"], coef["dt"]
    rho, nu = coef["rho"], coef["nu"]

    u = np.zeros((Nx, Ny))
    v = np.zeros((Nx, Ny))
    p = np.zeros((Nx, Ny))

    fig = None
    hist = {"t": [], "div": [], "n_pressure": [], "du_dt": []}

    for n in range(1, coef["Nt"] + 1):
        t = n * dt
        U = coef["U_of_t"](t)

        # step 1 : transport + diffusion 
        u_star = update_phi(u, u, v, dx, dy, dt, nu)
        v_star = update_phi(v, u, v, dx, dy, dt, nu)
        apply_velocity_boundary_conditions(u_star, v_star, U)

        # step 2 : pressure : Poisson with Neumann BC, beggining with old pressure field
        f = source_term(u_star, v_star, dx, dy, dt, rho)
        p, n_iter, res = solve_pressure(p, f, dx, dy, coef["w"], coef["n_iter_max_p"], coef["tol_rel"], coef["tol_abs"])

        # step 3 : velocity correction
        u_new, v_new = apply_pressure_correction(u_star, v_star, p, dx, dy, dt, rho, U)

        # Update of the velocity field and check for convergence to steady state
        du = max(np.max(np.abs(u_new - u)), np.max(np.abs(v_new - v))) / dt
        u, v = u_new, v_new

        if n % coef["PLOT_EVERY"] == 0 or n == coef["Nt"]:
            div, div_max = divergence_norms(u, v, dx, dy)
            hist["t"].append(t); hist["div"].append(div)
            hist["n_pressure"].append(n_iter); hist["du_dt"].append(du)
            if verbose:
                print(f"it {n:6d}  t={t:7.3f}  it_p={n_iter:4d}  res_p={res:.2e}  "
                      f"rms(div)={div:.2e}  max|div|={div_max:.2e}  max|du/dt|={du:.2e}")
            if plot:
                fig = plot_velocity_pressure(coef["X"], coef["Y"], u, v, p, t, fig)
                #fig = plot_xvelocity_yvelocity(coef["X"], coef["Y"], u, v, p, t, fig)

        if not np.all(np.isfinite(u)):
            raise RuntimeError(f"Divergence numérique à l'itération {n} : réduire dt.")
        if du < coef["tol_steady"] and n > 10:
            if verbose:
                print(f"Régime permanent atteint à t = {t:.3f} s (it {n})")
            break

    return u, v, p, hist


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main(coef):
    u, v, p, hist = run_simulation(coef, plot=True)

    plt.ioff()
    plt.show()
    return u, v, p


if __name__ == "__main__":
    # Physique : on fixe le nombre de Reynolds Re = U*Lx/nu
    Lx = 1.0
    Ly = 1.0
    U0 = 1.0
    Re = 100.0
    rho = 1.0
    nu = U0 * Lx / Re
    tmax = 50.0

    # Numérique
    METHOD = 1          # 1: upwind+centré ; 2: Lax-Wendroff ; 3: Lax-Friedrichs (non fonctionnel)
    Nx = 41             
    dx = Lx / (Nx - 1)
    Ny = 1 + int(round(Ly / dx))
    dy = dx
    # dt choisi automatiquement (convection + diffusion explicites)
    dt = 0.0015 # 0.5 / (U0 / dx + U0 / dy + 2.0 * nu * (1.0 / dx**2 + 1.0 / dy**2))
    Nt = int(round(tmax / dt))
    n_iter_max_p = 200     # max d'itérations SOR par pas de temps
    w = 1.8                    # sur-relaxation (optimum ~ 2/(1+sin(pi/N)) ~ 1.9)
    tol_rel = 1e-5             # arrêt SOR : résidu < tol_rel * ||f||
    tol_abs = 1e-10
    tol_steady = 3e-4          # arrêt si max|du/dt| < tol_steady
    PLOT_EVERY = 100

    x = np.linspace(0, Lx, Nx)
    y = np.linspace(0, Ly, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    parameters = {"Lx": Lx, "Ly": Ly, "U": U0, "Re": Re, "rho": rho, "nu": nu, "U_of_t": lambda t: U0,   # U(t) : constant ici, modifiable
        "tmax": tmax, "METHOD": METHOD, "Nx": Nx, "Ny": Ny, "dx": dx, "dy": dy, "dt": dt, "Nt": Nt,
        "n_iter_max_p": n_iter_max_p, "w": w, "tol_rel": tol_rel, "tol_abs": tol_abs, 
        "tol_steady": tol_steady, "PLOT_EVERY": PLOT_EVERY, "x": x, "y": y, "X": X, "Y": Y}

    main(parameters)