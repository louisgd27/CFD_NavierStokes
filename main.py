import matplotlib.pyplot as plt
from config import Params
from solver.solver import run_simulation
from postprocess.save_load import save_run
from postprocess.plots import plot_fields

prm = Params(Re=100, Nx=41, advection_diffusion_method=2, pressure_method=1, live_plot=False)  # exemple de paramètres, à ajuster selon le besoin
print(prm)
u, v, p, hist = run_simulation(prm)
save_run(prm, u, v, p, hist)

if not prm.live_plot:               # On ne trace l'état final que si le live plot était désactivé
    plot_fields(prm, u, v, p, t=hist["t"][-1])
plt.show()