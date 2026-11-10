"""
plot_from_file.py - Trace a posteriori un run déjà sauvegardé (sans le relancer).

Trois façons de l'utiliser :
  1. Spyder / bouton "Run" : régler RUN_FOLDER ci-dessous (None = dernier run).
  2. Terminal : python postprocess/plot_from_file.py results/run_Re100_N41_m1_p1
  3. Terminal sans argument : trace le dernier run modifié.

Pour tracer un autre graphe : ajouter un appel à une fonction de plots.py
dans la section "Graphes" en bas de ce fichier.
"""
import sys
from pathlib import Path

# Permet de lancer ce fichier de n'importe où : on ajoute la racine du projet
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt

from postprocess.save_load import load_run, latest_run
from postprocess.plots import plot_field, plot_fields, plot_components, plot_history, save_figure

# ----------------------------------------------------------------------------
# Réglages
# ----------------------------------------------------------------------------
RUN_FOLDER = None        # ex. "results/run_Re100_N41_m1_p1" ; None = dernier run
SAVE_FIGURES = False     # True : enregistre aussi les .png dans le dossier du run
FIELD = "Velocity"       # "Velocity", "X-Velocity", "Y-Velocity", "Pressure"

def main():
    # Priorité : argument ligne de commande > RUN_FOLDER > dernier run
    if len(sys.argv) > 1:
        folder = Path(sys.argv[1])
    elif RUN_FOLDER is not None:
        folder = Path(RUN_FOLDER)
    else:
        folder = latest_run()
    print(f"Run tracé : {folder}")

    prm, u, v, p, hist = load_run(folder)
    t_final = hist["t"][-1] if len(hist.get("t", [])) > 0 else None

    # ------------------------------------------------------------------
    # Graphes (ajouter / retirer ici selon le besoin)
    # ------------------------------------------------------------------
    figures = {"field": plot_field(prm, u, v, p, FIELD=FIELD, t=t_final),
        #"fields": plot_fields(prm, u, v, p, t=t_final),
        #"components": plot_components(prm, u, v, t=t_final),
    }
    #if len(hist.get("t", [])) > 1:
    #    figures["history"] = plot_history(hist)

    if SAVE_FIGURES:
        for name, fig in figures.items():
            save_figure(fig, folder / f"{name}.png")

    plt.show()


if __name__ == "__main__":
    main()