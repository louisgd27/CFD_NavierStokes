"""
save_load.py - Sauvegarde et rechargement d'un run.

Chaque run a son propre dossier  results/run_Re100_N41_m1_p1/  contenant :
    fields.npz   : champs finaux u, v, p
    history.npz  : séries temporelles (t, div, n_pressure, du_dt, ...)
    phys.npz : K(t) et P_lid(t)
    params.json  : paramètres du run (pour pouvoir re-tracer plus tard)

Le nom du dossier encode les paramètres pertinents :
    Re, Nx (maillage), m (méthode advection-diffusion), p (méthode pression).
Deux runs qui ne diffèrent que par un autre paramètre (tmax, dt...) auraient
le même dossier : le second écraserait le premier. Pour les distinguer, il
suffit d'ajouter ce paramètre dans run_folder().
"""
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from config import Params


def run_folder(prm, root="results"):
    """Dossier de sortie du run, ex. results/run_Re100_N41_m1_p1."""
    return Path(root) / (f"run_Re{prm.Re:g}_N{prm.Nx}"
                         f"_m{prm.advection_diffusion_method}_p{prm.pressure_method}")


def save_run(prm, u, v, p, hist, phys, root="results"):
    """Écrit fields.npz, history.npz, phys.npz et params.json. Renvoie le dossier."""
    folder = run_folder(prm, root)
    folder.mkdir(parents=True, exist_ok=True)

    np.savez(folder / "fields.npz", u=u, v=v, p=p)
    np.savez(folder / "history.npz", **{k: np.array(val) for k, val in hist.items()})
    np.savez(folder / "phys.npz", **{k: np.array(val) for k, val in phys.items()})
    with open(folder / "params.json", "w") as f:
        json.dump(asdict(prm), f, indent=2)

    print(f"Résultats sauvegardés dans {folder}")
    return folder


def load_run(folder):
    """Recharge un run sauvegardé. Renvoie (prm, u, v, p, hist, phys)."""
    folder = Path(folder)

    with open(folder / "params.json") as f:
        prm = Params(**json.load(f))

    fields = np.load(folder / "fields.npz")
    phys_path = folder / "phys.npz"
    hist = dict(np.load(folder / "history.npz"))
    phys = dict(np.load(phys_path)) if phys_path.exists() else {}
    return prm, fields["u"], fields["v"], fields["p"], hist, phys


def latest_run(root="results"):
    """Dossier de run modifié le plus récemment (pour re-tracer directement le dernier run)."""
    runs = [d for d in Path(root).glob("run_*") if d.is_dir()]
    if not runs:
        raise FileNotFoundError(f"Aucun dossier run_* dans '{root}'")
    return max(runs, key=lambda d: d.stat().st_mtime)