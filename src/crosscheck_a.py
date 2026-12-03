"""Keresztellenőrzés (A szerep → B adatai, fitnesze és naplói): FÜGGETLEN újraszámítás.

A szkript a súlyozott késést, az EDD-sorrendet és a részhalmaz-DP-t SAJÁT kóddal
számolja újra (nem hívja a `src/problem.py`-t az eredmény előállításához), és csak
utána veti össze B értékeivel. A 10 feladatos referenciapéldányt a feladatoldal JS-kódjának
(mulberry32, seed 77) Python-portjából is előállítja.

Futtatás a repó gyökeréből:  python -m src.crosscheck_a
Kilépési kód: 0, ha minden ellenőrzés zöld; 1, ha bármelyik bukik.
"""
import itertools
import json
import sys

import numpy as np

from . import problem as B           # csak az ÖSSZEVETÉSHEZ: B kódja

M32 = 0xFFFFFFFF
HAND = dict(p=(3, 2, 4, 1), d=(4, 3, 6, 5), w=(2, 1, 3, 2))   # B kézi példája (hand4)
HAND_ORDERS = ((0, 1, 2, 3), (1, 0, 3, 2), (0, 3, 2, 1))
N_RANDOM_ORDERS = 2000
RESULTS = []


def record(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'ZÖLD' if ok else 'PIROS'}] {name}" + (f"  – {detail}" if detail else ""))


# ---------- saját számítások (B kódja nélkül) ----------

def wl(order, p, d, w):
    """Súlyozott késés: a befejezési időket összegezzük, költség = Σ w·max(0, t − d)."""
    total, t = 0, 0
    for j in order:
        t += p[j]
        total += w[j] * max(0, t - d[j])
    return total


def edd(p, d):
    """EDD: határidő szerint növekvő, döntetlennél az alacsonyabb index megy előre."""
    return sorted(range(len(p)), key=lambda j: (d[j], j))


def dp_python(p, d, w):
    """Részhalmaz-DP tiszta Pythonban (n ≲ 15): dp[S] = min_j∈S dp[S∖j] + w_j·max(0, T(S) − d_j)."""
    n = len(p)
    full = (1 << n) - 1
    dp = [0] + [10**18] * full
    tt = [0] * (full + 1)
    for s in range(1, full + 1):
        low = s & -s
        tt[s] = tt[s ^ low] + p[low.bit_length() - 1]
        best = 10**18
        for j in range(n):
            if s >> j & 1:
                best = min(best, dp[s ^ (1 << j)] + w[j] * max(0, tt[s] - d[j]))
        dp[s] = best
    return dp[full]


def dp_numpy(p, d, w):
    """Ugyanaz a DP rétegenként (popcount szerint) NumPy-val, n ≤ 20-ig."""
    n = len(p)
    size = 1 << n
    masks = np.arange(size, dtype=np.int64)
    tt = np.zeros(size, dtype=np.int64)
    pop = np.zeros(size, dtype=np.int64)
    for j in range(n):
        bit = (masks >> j) & 1
        tt += bit * p[j]
        pop += bit
    dp = np.full(size, 1 << 60, dtype=np.int64)
    dp[0] = 0
    for k in range(1, n + 1):
        layer = masks[pop == k]
        for j in range(n):
            sel = layer[(layer >> j) & 1 == 1]
            cand = dp[sel ^ (1 << j)] + w[j] * np.maximum(0, tt[sel] - d[j])
            dp[sel] = np.minimum(dp[sel], cand)
    return int(dp[size - 1])


def page_reference_instance():
    """A feladatoldal JS-kódjának portja: rngFrom(77) (mulberry32), n = 10."""
    a = 77 & M32

    def r():
        nonlocal a
        a = (a + 0x6D2B79F5) & M32
        t = ((a ^ (a >> 15)) * (1 | a)) & M32
        t = (((t + (((t ^ (t >> 7)) * (61 | t)) & M32)) & M32) ^ t) & M32
        return ((t ^ (t >> 14)) & M32) / 4294967296

    n = 10
    p = [1 + int(r() * 10) for _ in range(n)]
    w = [1 + int(r() * 5) for _ in range(n)]
    tot = sum(p)
    d = [int(r() * tot * 0.8) for _ in range(n)]
    return p, d, w


# ---------- ellenőrzések ----------

def check_hand():
    p, d, w = HAND["p"], HAND["d"], HAND["w"]
    mine = {o: wl(o, p, d, w) for o in HAND_ORDERS}
    inst = B.Instance("hand4", p, d, w)
    theirs = {o: int(B.cost(list(o), inst)) for o in HAND_ORDERS}
    record("hand4: saját újraszámítás = B cost() (3 sorrend)", mine == theirs, f"saját: {mine}, B: {theirs}")
    best = min(itertools.permutations(range(4)), key=lambda o: wl(o, p, d, w))
    record("hand4: teljes felsorolás optimuma = 13", wl(best, p, d, w) == 13, f"optimális sorrend: {list(best)}")


def check_random_orders():
    insts = json.load(open("results/instances.json", encoding="utf-8"))
    rng = np.random.default_rng(12345)
    for iid, rec in insts.items():
        p, d, w = rec["P"], rec["D"], rec["W"]
        inst = B.Instance(iid, tuple(p), tuple(d), tuple(w))
        bad = 0
        for _ in range(N_RANDOM_ORDERS):
            o = rng.permutation(len(p)).tolist()
            bad += wl(o, p, d, w) != int(B.cost(o, inst))
        record(f"{iid}: {N_RANDOM_ORDERS} véletlen sorrend, saját = B cost()", bad == 0, f"{bad} eltérés")
    return insts


def check_reference(insts):
    p, d, w = page_reference_instance()
    ref = B.reference_instance()
    record("n10: a feladatoldal JS-generátorának portja = B referenciaadata",
           (p, d, w) == (list(ref.p), list(ref.d), list(ref.w)), f"p={p}, d={d}, w={w}")
    rec = insts["n10_ref"]
    record("n10: a naplózott példány (instances.json) = a feladatoldal adata",
           (rec["P"], rec["D"], rec["W"]) == (p, d, w))


def check_edd_and_dp(insts):
    for iid, rec in insts.items():
        p, d, w = rec["P"], rec["D"], rec["W"]
        e = edd(p, d)
        record(f"{iid}: EDD-sorrend és -költség (saját) = B", e == rec["edd_order"] and wl(e, p, d, w) == rec["edd_cost"],
               f"saját EDD-költség {wl(e, p, d, w)}, B {rec['edd_cost']}")
    p, d, w = insts["n10_ref"]["P"], insts["n10_ref"]["D"], insts["n10_ref"]["W"]
    record("n10: EDD-költség = 433 (a feladatleírás szerint)", wl(edd(p, d), p, d, w) == 433)
    record("n10: saját Python-DP = 110 (a feladatleírás szerint)", dp_python(p, d, w) == 110)
    for iid, rec in insts.items():
        if rec["optimum"] is None:
            continue
        p, d, w = rec["P"], rec["D"], rec["W"]
        mine = dp_python(p, d, w) if len(p) <= 15 else dp_numpy(p, d, w)
        record(f"{iid}: saját DP-optimum = B optimuma", mine == rec["optimum"], f"saját {mine}, B {rec['optimum']}")


def check_runs(path="results/runs.json"):
    from . import runlog
    data = runlog.merge(json.load(open(path, encoding="utf-8")),
                        json.load(open("results/runs_random.json", encoding="utf-8")))
    insts = data["instances"]
    budget = data["meta"]["budget_evals"]
    bad = {"nem permutáció": 0, "final ≠ saját költség": 0, "best_so_far nem monoton": 0,
           "best_so_far[-1] ≠ final": 0, "költségvetés túllépve": 0, "átlag < legjobb": 0,
           "az optimum alatt (fitnesz-hiba!)": 0}
    seeds = {}
    for r in data["runs"]:
        rec = insts[r["instance"]]
        p, d, w = rec["P"], rec["D"], rec["W"]
        sol, h = r["solution"], r["history"]
        bad["nem permutáció"] += sorted(sol) != list(range(len(p)))
        bad["final ≠ saját költség"] += wl(sol, p, d, w) != r["final"]
        bs = h["best_so_far"]
        bad["best_so_far nem monoton"] += any(b > a + 1e-9 for a, b in zip(bs, bs[1:]))
        bad["best_so_far[-1] ≠ final"] += abs(bs[-1] - r["final"]) > 1e-9
        bad["költségvetés túllépve"] += r["evals_used"] > budget
        bad["átlag < legjobb"] += any(m < b - 1e-9 for m, b in zip(h["mean"], h["best"]))
        if rec["optimum"] is not None:
            bad["az optimum alatt (fitnesz-hiba!)"] += r["final"] < rec["optimum"] - 1e-9
        seeds.setdefault((r["variant"], r["instance"]), set()).add(r["seed"])
    for name, cnt in bad.items():
        record(f"runs.json ({len(data['runs'])} futás): {name}", cnt == 0, f"{cnt} hiba")
    by_inst = {}
    for (v, i), s in seeds.items():
        by_inst.setdefault(i, []).append((v, len(s), frozenset(s)))
    same = all(len({x[2] for x in lst if x[0] != "random"}) == 1 for lst in by_inst.values())
    record("runs.json: minden GA/EVL-változat ugyanazt a seed-listát kapta példányonként", same)
    record("runs.json: minden változatnál ≥ 30 futás példányonként", all(x[1] >= 30 for lst in by_inst.values() for x in lst))


def main():
    check_hand()
    insts = check_random_orders()
    check_reference(insts)
    check_edd_and_dp(insts)
    check_runs()
    failed = [n for n, ok, _ in RESULTS if not ok]
    print(f"\nÖsszesen {len(RESULTS)} ellenőrzés, {len(failed)} piros.")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
