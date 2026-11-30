# CFD_NavierStokes

Solveur Navier-Stokes 2D incompressible pour l'écoulement dans une **cavité entraînée** (lid-driven cavity), projet CFD CentraleSupélec. Python + numba.

Cavité carrée, parois fixes (adhérence) sauf le couvercle, lancé avec la rampe `U_t(t) = U0 (1 - exp(-t/τ))`, `τ = Lx/U0`. Régime piloté par `Re = U0·Lx/ν`.

## Méthode

Méthode à pas fractionnaire (projection) sur grille colocalisée uniforme, tableaux indexés `[i, j]` avec `i ↔ x` et `j ↔ y`. À chaque pas de temps :

1. **Advection / diffusion** : `u^n → u*`
2. **Pression (Poisson, Neumann partout)** : `lap(p) = ρ/dt · div(u*)`
3. **Correction** : `u^{n+1} = u* - dt/ρ · grad(p)`

### Méthodes disponibles

| Paramètre | Valeur | Méthode |
|---|---|---|
| `advection_diffusion_method` | 1 | Euler explicite, upwind (convection), centré ordre 2 (diffusion) |
| | 2 | Lax-Wendroff + diffusion centrée ordre 2 |
| | 3 | Lax-Friedrichs (pas encore fonctionnelle) |
| `pressure_method` | 1 | SOR (sur-relaxation, `w` optimal théorique par défaut) |

## Structure du projet

```
.
├── README.md
├── config.py                 # Params : tous les paramètres (physique, maillage, temps, méthodes)
├── main.py                   # lance un run : simulation, sauvegarde, affichage
├── solver/
│   ├── solver.py             # run_simulation : boucle en temps
│   ├── advection_diffusion.py  # étape 1 (méthodes 1, 2, 3)
│   ├── pressure.py           # étapes 2 et 3 (SOR, ...) + correction
│   ├── boundary.py           # conditions aux limites (vitesse, pression)
│   ├── functions.py          # calcul de K(t) et P_lid(t)
│   └── convergence.py        # résidu L2, divergence
├── postprocess/
│   ├── save_load.py          # sauvegarde / rechargement d'un run
│   ├── ghia.py               # valeurs issues du papier de Ghia pour différents Re
│   ├── mesh_convergence.py   # étude de convergence en maillage
│   ├── plots.py              # fonctions de tracé
│   └── plot_from_file.py     # tracé a posteriori d'un run sauvegardé
└── results/                  # sorties des runs (ignoré par git)
```

## Installation

Dépendances : `python`, `numpy`, `scipy`, `matplotlib`, `numba` (`spyder` en option).

```bash
conda env create -f environment.yml   # adapter au nom du fichier .yml
```

## Utilisation

**Lancer un run** : régler les paramètres dans `main.py`, par exemple `Params(Re=100, Nx=41)`, puis

```bash
python main.py
```

Le run affiche la figure finale (vitesse, pression) et sauvegarde les résultats. La simulation s'arrête à `tmax` ou dès que `max|du/dt| < tol_steady`.

**Paramètres principaux** (tous dans `config.py`, objet `Params` ; valeurs par défaut entre parenthèses) :

| Paramètre | Rôle |
|---|---|
| `Re` (100), `U0` (1), `Lx`, `Ly` (1), `rho` (1) | physique (`nu = U0·Lx/Re`) |
| `Nx` (81) | nombre de noeuds en x (maillage uniforme, `dx = dy`) ; `Ny` est déduit de `Ly/dx` |
| `tmax` (100), `dt_fixed` | temps final ; `dt_fixed = None` = `dt` automatique |
| `safety` (0,8) | facteur de sécurité du `dt` automatique |
| `advection_diffusion_method` (1), `pressure_method` (1) | choix des méthodes |
| `w` (`None`), `n_iter_max_p` (100), `tol_rel` (0), `tol_abs` (5e-4) | solveur de pression (`w=None` : `w` optimal théorique) |
| `tol_steady` (3e-4) | critère de régime permanent |
| `plot_every` (100), `live_plot` (`False`) | fréquence d'échantillonnage de l'historique ; tracé du transitoire |
| `record` (`False`) | enregistre les images du transitoire dans `results/frames_{Re}_{Nx}/` |

**Grandeurs dérivées** (calculées, pas saisies) : `nu`, `dx`, `dy`, `Ny`, `dt`, `Nt`, `w_sor`, ainsi que les diagnostics de stabilité `cfl`, `fo` et `stab_ratio` (`cfl/cfl_max + fo/fo_max`, doit rester ≤ 1).

**Pas de temps automatique** : `dt = safety × min(dt_adv, dt_diff)` avec
`dt_adv = cfl_max / (U0/dx + U0/dy)` et `dt_diff = fo_max · dx² / nu`.
Les limites `STABILITY_LIMITS` dépendent de la méthode :

| Méthode | `cfl_max` | `fo_max` |
|---|---|---|
| 1 (Euler + upwind 1) | 1,0 | 0,25 |
| 2 (Lax-Wendroff) | 0,7 | 0,25 |
| 3 (RK3 + upwind 3) | 1,6 | 0,31 |

Le CFL est calculé a priori avec `U0` comme vitesse de référence.

**Sorties** : chaque run écrit dans `results/run_Re{Re}_N{Nx}_m{méthode adv.}_p{méthode pression}/`

- `fields.npz` : champs finaux `u`, `v`, `p`
- `history.npz` : historique échantillonné (`t`, `div`, `n_pressure`, `du_dt`)
- `params.json` : paramètres du run
- `phys[]` : K(t) et P_lid(t) échantilloné

**Re-tracer un run sauvegardé** (sans relancer le calcul) :

```bash
python postprocess/plot_from_file.py results/run_Re100_N41_m1_p1
```
Sans argument, c'est le dernier run modifié qui est tracé.

## Notes numériques

- Conditions aux limites : couvercle `u = U_t(t)`, adhérence ailleurs ; pression de Neumann (`dp/dn = 0`), moyenne nulle imposée.
- La divergence résiduelle (`rms(div)` dans l'historique) n'est pas exactement nulle : grille colocalisée, gradient/divergence centrés et Laplacien compact ne sont pas parfaitement cohérents, et la singularité aux coins du couvercle concentre le défaut.
- Les fonctions numba reçoivent des scalaires (jamais l'objet `Params`) ; après modification d'une fonction numba appelée depuis un autre fichier, vider les `__pycache__` (`cache=True`).

## Avancement

- [x] Solveur par projection (méthodes 1 et 2, SOR), sauvegarde et post-traitement
- [x] Diagnostics `K(t)` et `P(t)` (énergie cinétique, puissance injectée par le couvercle)
- [x] Validation à Re = 100 (profils de Ghia et al. 1982) et étude de convergence en maillage
- [x] Re < 7500 : évolution de la topologie, loi d'échelle de `P(Re)`
- [x] Haut Reynolds et perte de stationnarité (Re ≳ 8000)