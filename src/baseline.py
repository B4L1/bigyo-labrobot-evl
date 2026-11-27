"""B5 – alapvonalak: EDD és véletlen keresés, azonos kiértékelési költségvetéssel.

B szerep (Csiki Balázs). A kimenet a runs.json v1.0 formátuma (lásd runlog.py),
így Kristóf GA/EVL-futásaival egy fájlba fésülhető (runlog.merge).
"""
import time

import numpy as np

from .problem import cost, cost_batch, edd_order, is_permutation
from .runlog import RunLogger


def instance_record(inst, optimum=None, gen_seed=None):
    """Egy példány a runs.json "instances" blokkjába (P/D/W, EDD, optimum)."""
    edd = edd_order(inst)
    return {"n": inst.n, "gen_seed": gen_seed,
            "P": list(inst.p), "D": list(inst.d), "W": list(inst.w),
            "edd_order": edd, "edd_cost": cost(edd, inst),
            "optimum": optimum,
            "best_known": optimum if optimum is not None else cost(edd, inst)}


def random_search(inst, budget, seed, batch=20, variant="random"):
    """Véletlen keresés: `batch` darab egyenletes véletlen permutáció körönként,
    amíg a következő kör még belefér a `budget` fitneszhívásba.

    Egy "generáció" = egy kör, így a napló ugyanúgy néz ki, mint a GA-é
    (evals tengely, best / best_so_far / mean). Diverzitást nem naplóz (None).
    Visszaad: egy runs.json-futás (dict).
    """
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    lg = RunLogger(variant, inst.name, seed)
    best, best_cost, evals, gen = None, np.inf, 0, 0
    while evals + batch <= budget:
        orders = np.argsort(rng.random((batch, inst.n)), axis=1)  # batch db véletlen permutáció
        costs = cost_batch(orders, inst)
        evals += batch
        i = int(np.argmin(costs))
        if costs[i] < best_cost:
            best, best_cost = orders[i].copy(), int(costs[i])
        lg.log(gen, evals, costs.tolist(), None)
        gen += 1
    assert best is not None, "a költségvetés kisebb, mint egy kör"
    assert is_permutation(best.tolist(), inst.n) and cost(best, inst) == best_cost
    return lg.finish(best, best_cost, evals, time.perf_counter() - t0)
