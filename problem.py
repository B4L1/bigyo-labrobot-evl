"""Laborrobot-ütemezés súlyozott késéssel: adatok, fitnesz, DP-optimum, EDD.

B szerep (Csiki Balázs). Kristóf GA/EVL kódja innen importálja a cost()-ot.
"""
from dataclasses import dataclass
import numpy as np

# --- 10 feladatos referenciapéldány (P-N08, a gyakorlótér JS-kódjából) ---
P_REF = [5, 1, 7, 5, 2, 9, 9, 8, 1, 2]       # megmunkálási idők
D_REF = [38, 2, 11, 9, 5, 8, 8, 0, 31, 20]   # határidők
W_REF = [5, 3, 3, 4, 3, 1, 1, 1, 3, 3]       # súlyok
OPT_REF = 110                                 # pontos optimum (részhalmaz-DP)
EDD_REF = 433                                 # az EDD-sorrend költsége

# --- generátor-paraméterek (feltételezés: a referenciapéldány tartományai) ---
P_MIN, P_MAX = 1, 9          # megmunkálási idő
W_MIN, W_MAX = 1, 5          # súly
DUE_FRACTION = 0.8           # d ∈ [0, DUE_FRACTION · Σp]
SIZES = (10, 15, 20, 25)     # a projektben használt méretek
DP_MAX_N = 20                # 2^20 állapot fölött a DP nem fér bele


@dataclass(frozen=True)
class Instance:
    """Egy ütemezési példány: p = idő, d = határidő, w = súly (listák, hossz n)."""
    name: str
    p: tuple
    d: tuple
    w: tuple

    @property
    def n(self):
        return len(self.p)


def reference_instance():
    """A 10 feladatos referenciapéldány (optimum 110)."""
    return Instance("n10_ref", tuple(P_REF), tuple(D_REF), tuple(W_REF))


def make_instance(n, seed):
    """Példánygenerátor (B1).

    n == 10 esetén a rögzített referenciapéldányt adja (a seed ekkor nem számít),
    különben seed-elt NumPy-generátorral egyenletes egész p, w, d értékeket húz.
    """
    if n == len(P_REF):
        return reference_instance()
    rng = np.random.default_rng(seed)
    p = rng.integers(P_MIN, P_MAX + 1, size=n)
    w = rng.integers(W_MIN, W_MAX + 1, size=n)
    d_max = int(DUE_FRACTION * p.sum())
    d = rng.integers(0, d_max + 1, size=n)
    return Instance(f"n{n}_s{seed}", tuple(int(x) for x in p),
                    tuple(int(x) for x in d), tuple(int(x) for x in w))


def cost_batch(orders, inst):
    """Sok sorrend költsége egyszerre (NumPy). orders: (m, n) egész tömb → (m,) tömb.

    Ugyanaz, mint cost(), csak vektorizálva; a véletlen keresés (B5) ezzel gyors.
    """
    orders = np.asarray(orders)
    p, d, w = (np.asarray(a, dtype=np.int64)[orders] for a in (inst.p, inst.d, inst.w))
    finish = np.cumsum(p, axis=1)                                   # C_j sorrend szerint
    return (w * np.maximum(0, finish - d)).sum(axis=1)


def is_permutation(order, n):
    """Igaz, ha order a 0..n-1 számok egy permutációja."""
    return len(order) == n and sorted(order) == list(range(n))


def cost(order, inst):
    """Súlyozott késés: Σ w_j · max(0, C_j − d_j), C_j a befejezési idő (B2)."""
    t, total = 0, 0
    for j in order:
        t += inst.p[j]
        total += inst.w[j] * max(0, t - inst.d[j])
    return total


def dp_optimum(inst):
    """Bitmaszkos DP (B3): dp[S] = min_{j∈S} dp[S∖{j}] + w_j·max(0, T(S) − d_j).

    T(S) az S-beli feladatok összideje; j az S utolsó feladata.
    Visszaadja: (optimális költség, egy optimális sorrend).
    """
    n = inst.n
    if n > DP_MAX_N:
        raise ValueError(f"n = {n} > {DP_MAX_N}: a DP túl nagy")
    full = (1 << n) - 1
    total_time = [0] * (1 << n)
    for S in range(1, 1 << n):
        low = (S & -S).bit_length() - 1          # S legalsó bitje
        total_time[S] = total_time[S & (S - 1)] + inst.p[low]
    INF = float("inf")
    dp = [INF] * (1 << n)
    last = [-1] * (1 << n)
    dp[0] = 0
    for S in range(1, 1 << n):
        T = total_time[S]
        best, arg = INF, -1
        rest = S
        while rest:
            bit = rest & -rest
            j = bit.bit_length() - 1
            val = dp[S ^ bit] + inst.w[j] * max(0, T - inst.d[j])
            if val < best:
                best, arg = val, j
            rest ^= bit
        dp[S], last[S] = best, arg
    order, S = [], full                           # visszafejtés hátulról
    while S:
        j = last[S]
        order.append(j)
        S ^= 1 << j
    return dp[full], order[::-1]


def dp_optimum_np(inst):
    """NumPy-vektorizált bitmaszkos DP (B4), ugyanaz a rekurzió, mint dp_optimum-ban.

    Az állapotokat bitszám (|S|) szerinti rétegekben dolgozza fel: a k-adik réteg
    minden S-ére dp[S ∖ {j}] már kész, mert az a (k−1)-edik rétegben van.
    Egy rétegen belül feladatonként egyetlen vektorművelet fut.
    Visszaadja: (optimális költség, egy optimális sorrend).
    """
    n = inst.n
    if n > DP_MAX_N:
        raise ValueError(f"n = {n} > {DP_MAX_N}: a DP túl nagy")
    size = 1 << n
    masks = np.arange(size, dtype=np.int64)
    total_time = np.zeros(size, dtype=np.int64)                   # T(S)
    popcount = np.zeros(size, dtype=np.int64)                     # |S|
    for j in range(n):
        bit_j = (masks >> j) & 1
        total_time += bit_j * inst.p[j]
        popcount += bit_j
    order_by_layer = np.argsort(popcount, kind="stable")
    layer_start = np.searchsorted(popcount[order_by_layer], np.arange(n + 2))
    INF = np.iinfo(np.int64).max // 4
    dp = np.full(size, INF, dtype=np.int64)
    last = np.full(size, -1, dtype=np.int8)
    dp[0] = 0
    w = np.asarray(inst.w, dtype=np.int64)
    d = np.asarray(inst.d, dtype=np.int64)
    for k in range(1, n + 1):
        layer = order_by_layer[layer_start[k]:layer_start[k + 1]]
        T = total_time[layer]
        best = np.full(layer.size, INF, dtype=np.int64)
        arg = np.full(layer.size, -1, dtype=np.int8)
        for j in range(n):
            has_j = (layer >> j) & 1 == 1
            S = layer[has_j]
            cand = dp[S ^ (1 << j)] + w[j] * np.maximum(0, T[has_j] - d[j])
            better = cand < best[has_j]
            idx = np.flatnonzero(has_j)[better]
            best[idx] = cand[better]
            arg[idx] = j
        dp[layer] = best
        last[layer] = arg
    order, S = [], size - 1
    while S:
        j = int(last[S])
        order.append(j)
        S ^= 1 << j
    return int(dp[size - 1]), order[::-1]


def edd_order(inst):
    """EDD-heurisztika: határidő szerint növekvő sorrend, döntetlennél kisebb index előbb."""
    return sorted(range(inst.n), key=lambda j: (inst.d[j], j))
