"""SZINTETIKUS demóadat a B7 statisztika kipróbálásához – NEM Kristóf algoritmusa.

Egy játék-EA (versengő szelekció + csere-mutáció, opcionális elitizmus,
keresztezés és ECM nélkül). Csak azért van, hogy a B7 cellák a valódi
runs.json megérkezése előtt is lefussanak és ellenőrizhetők legyenek.
A változatnevek DEMO-jelölést kapnak, hogy az ábrákon se keveredjenek.
"""
import time

import numpy as np

from .problem import cost_batch
from .runlog import RunLogger


def toy_ea(inst, budget, seed, variant, pop=20, swaps=1, elite=1, tour_k=3):
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    lg = RunLogger(variant, inst.name, seed)
    P = np.argsort(rng.random((pop, inst.n)), axis=1)
    f = cost_batch(P, inst)
    evals, gen = pop, 0
    lg.log(gen, evals, f.tolist(), P)
    best_i = int(np.argmin(f)); best, best_c = P[best_i].copy(), int(f[best_i])
    n_new = pop - elite
    while evals + n_new <= budget:
        gen += 1
        cand = rng.integers(0, pop, (n_new, tour_k))                 # versengő szelekció
        win = cand[np.arange(n_new), np.argmin(f[cand], axis=1)]
        C = P[win].copy()
        rows = np.arange(n_new)
        for _ in range(swaps):                                        # csere-mutáció
            a, b = rng.integers(0, inst.n, n_new), rng.integers(0, inst.n, n_new)
            C[rows, a], C[rows, b] = C[rows, b], C[rows, a].copy()
        fc = cost_batch(C, inst); evals += n_new
        if elite:
            keep = np.argsort(f, kind="stable")[:elite]
            P, f = np.vstack([P[keep], C]), np.concatenate([f[keep], fc])
        else:
            P, f = C, fc
        i = int(np.argmin(f))
        if f[i] < best_c:
            best, best_c = P[i].copy(), int(f[i])
        lg.log(gen, evals, f.tolist(), P)
    return lg.finish(best, best_c, evals, time.perf_counter() - t0)


DEMO_VARIANTS = {
    "ga_DEMO": {"algo": "GA", "label": "DEMO-GA (szintetikus)", "group": "main",
                "params": {"pop": 20, "elite": 1, "tour_k": 3, "swaps": 1, "note": "játék-EA, nem Kristófé"}},
    "evl_DEMO": {"algo": "EVL", "label": "DEMO-EVL (szintetikus)", "group": "main",
                 "params": {"pop": 20, "elite": 1, "tour_k": 3, "swaps": 2, "note": "játék-EA, nem Kristófé"}},
    "evl_noelite_DEMO": {"algo": "EVL", "label": "DEMO-EVL elitizmus nélkül", "group": "ablation",
                         "params": {"pop": 20, "elite": 0, "tour_k": 3, "swaps": 2,
                                    "ablation_of": "evl_DEMO", "off": "elitizmus"}},
}


def demo_runs(instances, budget, seeds):
    runs = []
    for inst in instances:
        for v, V in DEMO_VARIANTS.items():
            p = V["params"]
            for s in seeds:
                runs.append(toy_ea(inst, budget, s, v, pop=p["pop"], swaps=p["swaps"],
                                   elite=p["elite"], tour_k=p["tour_k"]))
    return runs
