"""A szerep (Botos Kristóf-Gábor): klasszikus GA-ciklus (A1), PMX + csere mutáció.

A naplózás Bali `RunLogger`-ével történik, így a kimenet közvetlenül a
runs.json v1.0 formátum egy futása. A költségvetés a fitneszhívások száma
(`budget`), nem a generációk száma: az elit egyedeket nem értékeljük újra,
ezért generációnként `POP - ELITE` hívás történik.
"""
import time

import numpy as np

from .operators import pmx, select_parents, swap_mutation
from .problem import cost, cost_batch, edd_order, is_permutation
from .runlog import RunLogger

POP = 20          # populációméret
PC = 0.9          # keresztezési valószínűség (szülőpáronként)
PM = 0.3          # mutációs valószínűség (utódonként)
ELITE = 1         # megőrzött legjobb egyedek száma
TOUR_K = 3        # versengő szelekció mérete


def init_population(inst, pop_size, rng, seed_with_edd=False):
    """Véletlen kezdőpopuláció; opcionálisan az EDD-sorrend is bekerül."""
    pop = np.argsort(rng.random((pop_size, inst.n)), axis=1)
    if seed_with_edd:
        pop[0] = edd_order(inst)
    return pop


def run_ga(inst, budget, seed, variant="ga", pop_size=POP, pc=PC, pm=PM,
           elite=ELITE, tour_k=TOUR_K, seed_with_edd=False):
    """Egy GA-futás; visszaad egy runs.json-futást (dict).

    A seed ugyanaz a seed-lista elem, mint a véletlen keresésnél, így minden
    változat azonos kezdőpopulációt kap (azonos seed → azonos `init_population`).
    """
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    lg = RunLogger(variant, inst.name, seed)
    pop = init_population(inst, pop_size, rng, seed_with_edd)
    fit = cost_batch(pop, inst)
    evals, gen = pop_size, 0
    lg.log(gen, evals, fit.tolist(), pop)
    i = int(np.argmin(fit))
    best, best_cost = pop[i].copy(), int(fit[i])
    n_new = pop_size - elite
    while evals + n_new <= budget:
        gen += 1
        parents = select_parents(pop, fit, n_new + n_new % 2, tour_k, rng)
        kids = []
        for a, b in zip(parents[0::2], parents[1::2]):
            if rng.random() < pc:
                kids += [pmx(a, b, rng), pmx(b, a, rng)]
            else:
                kids += [a, b]
        kids = [swap_mutation(c, rng) if rng.random() < pm else c for c in kids[:n_new]]
        kid_pop = np.array(kids)
        kid_fit = cost_batch(kid_pop, inst)
        evals += n_new
        keep = np.argsort(fit, kind="stable")[:elite]
        pop = np.vstack([pop[keep], kid_pop])
        fit = np.concatenate([fit[keep], kid_fit])
        i = int(np.argmin(fit))
        if fit[i] < best_cost:
            best, best_cost = pop[i].copy(), int(fit[i])
        lg.log(gen, evals, fit.tolist(), pop)
    assert is_permutation(best.tolist(), inst.n) and cost(best, inst) == best_cost
    return lg.finish(best, best_cost, evals, time.perf_counter() - t0)
