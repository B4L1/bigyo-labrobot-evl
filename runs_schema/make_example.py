"""Szintetikus runs_example.json előállítása a séma bemutatásához.

FIGYELEM: az itteni "ga" és "evl" csak egy játék-EA (versengő szelekció +
csere-mutáció), NEM Kristóf algoritmusa. Kizárólag arra szolgál, hogy a
fájlformátum és az ábrák kipróbálhatók legyenek, mielőtt az igazi futások
megvannak.
"""
import json
import os
import platform
import time
from datetime import datetime, timezone

import numpy as np

from runlog import RunLogger, cost, SCHEMA_VERSION

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = [42, 43, 44, 45, 46]
BUDGET = 2000
POP = 20

REF10 = {"n": 10, "gen_seed": None,
         "P": [5, 1, 7, 5, 2, 9, 9, 8, 1, 2],
         "D": [38, 2, 11, 9, 5, 8, 8, 0, 31, 20],
         "W": [5, 3, 3, 4, 3, 1, 1, 1, 3, 3]}


def dp_optimum(P, D, W):
    n = len(P)
    T = [0] * (1 << n)
    dp = [0] + [float("inf")] * ((1 << n) - 1)
    for S in range(1, 1 << n):
        low = (S & -S).bit_length() - 1
        T[S] = T[S & (S - 1)] + P[low]
        best = float("inf")
        s = S
        while s:
            j = (s & -s).bit_length() - 1
            s &= s - 1
            v = dp[S ^ (1 << j)] + W[j] * max(0, T[S] - D[j])
            if v < best:
                best = v
        dp[S] = best
    return dp[-1]


def toy_instance(n, gen_seed):
    rng = np.random.default_rng(gen_seed)
    P = rng.integers(1, 10, n).tolist()
    D = rng.integers(0, int(sum(P) * 0.7), n).tolist()
    W = rng.integers(1, 6, n).tolist()
    return {"n": n, "gen_seed": gen_seed, "P": P, "D": D, "W": W}


def finish_instance(I):
    I["edd_order"] = sorted(range(I["n"]), key=lambda j: (I["D"][j], j))
    I["edd_cost"] = cost(I["edd_order"], I["P"], I["D"], I["W"])
    I["optimum"] = dp_optimum(I["P"], I["D"], I["W"]) if I["n"] <= 16 else None
    I["best_known"] = I["optimum"]
    return I


def toy_ea(I, seed, variant, swaps):
    P, D, W, n = I["P"], I["D"], I["W"], I["n"]
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    lg = RunLogger(variant, None, seed)
    pop = [rng.permutation(n) for _ in range(POP)]
    fit = [cost(p, P, D, W) for p in pop]
    evals, gen = POP, 0
    lg.log(gen, evals, fit, pop, k=swaps)
    bi = int(np.argmin(fit)); best, bestc = pop[bi].copy(), fit[bi]
    while evals + POP - 1 <= BUDGET:
        gen += 1
        e = int(np.argmin(fit))
        new, newf = [pop[e].copy()], [fit[e]]            # 1 elit
        while len(new) < POP:
            cand = rng.choice(POP, 3, replace=False)
            child = pop[min(cand, key=lambda c: fit[c])].copy()
            for _ in range(swaps):
                a, b = rng.choice(n, 2, replace=False)
                child[a], child[b] = child[b], child[a]
            new.append(child); newf.append(cost(child, P, D, W)); evals += 1
        pop, fit = new, newf
        bi = int(np.argmin(fit))
        if fit[bi] < bestc:
            best, bestc = pop[bi].copy(), fit[bi]
        lg.log(gen, evals, fit, pop, k=swaps)
    return lg, best, bestc, evals, time.perf_counter() - t0


def random_search(I, seed, variant):
    P, D, W, n = I["P"], I["D"], I["W"], I["n"]
    rng = np.random.default_rng(seed)
    lg = RunLogger(variant, None, seed)
    best, bestc, evals, gen = None, float("inf"), 0, 0
    while evals + POP <= BUDGET:
        batch = [rng.permutation(n) for _ in range(POP)]
        f = [cost(p, P, D, W) for p in batch]; evals += POP
        i = int(np.argmin(f))
        if f[i] < bestc:
            best, bestc = batch[i], f[i]
        lg.log(gen, evals, f, None)
        gen += 1
    return lg, best, bestc, evals, None


def main():
    instances = {"n10_ref": finish_instance(dict(REF10)),
                 "n15_s1": finish_instance(toy_instance(15, 1))}
    assert instances["n10_ref"]["optimum"] == 110 and instances["n10_ref"]["edd_cost"] == 433
    variants = {
        "ga":       {"algo": "GA",  "label": "GA (PMX + csere)", "group": "main",
                     "params": {"pop": POP, "gens": None, "pc": 0.9, "pm": 0.2, "elite": 1,
                                "tour_k": 3, "crossover": "PMX", "mutation": "swap"}},
        "evl_a0.2": {"algo": "EVL", "label": "EVL α=0,2", "group": "main",
                     "params": {"pop": POP, "elite": 1, "alpha": 0.2, "worst_frac": 0.2,
                                "memory": "ECM", "k0": 3, "k_schedule": "linear"}},
        "random":   {"algo": "RANDOM", "label": "Véletlen keresés", "group": "baseline",
                     "params": {"batch": POP}},
    }
    runs = []
    for iid, I in instances.items():
        for s in SEEDS:
            for v, fn in (("ga", lambda: toy_ea(I, s, "ga", 1)),
                          ("evl_a0.2", lambda: toy_ea(I, s, "evl_a0.2", 2)),
                          ("random", lambda: random_search(I, s, "random"))):
                lg, best, bestc, ev, ts = fn()
                lg.instance = iid
                runs.append(lg.finish(best, bestc, ev, ts))
    data = {"schema_version": SCHEMA_VERSION,
            "meta": {"project": "BIGYO-labrobot-EVL",
                     "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     "author": "példa (szintetikus)",
                     "seeds": SEEDS, "budget_evals": BUDGET,
                     "versions": {"python": platform.python_version(), "numpy": np.__version__},
                     "notes": "SZINTETIKUS példa játék-EA-val, csak a formátum bemutatására."},
            "instances": instances, "variants": variants, "runs": runs}
    with open(os.path.join(HERE, "runs_example.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    print(len(runs), "futás;", {k: (v["optimum"], v["edd_cost"]) for k, v in instances.items()})


if __name__ == "__main__":
    main()
