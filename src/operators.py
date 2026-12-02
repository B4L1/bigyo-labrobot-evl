"""A szerep (Botos Kristóf-Gábor): genetikus operátorok permutációs ütemezéshez.

Minden operátor
  * érvényes permutációt ad (0..n-1, mindegyik egyszer),
  * új np.ndarray-t ad vissza, a szülő(ke)t nem módosítja,
  * a véletlent csak a kapott `rng` (np.random.Generator) adja, így seed-del reprodukálható.
"""
import numpy as np


def tournament_select(fitness, k, rng):
    """Versengő szelekció: k véletlen egyed közül a legkisebb költségű indexe.

    Csak az indexet adja vissza; a hívó másolatot készít az egyedről
    (lásd `select_parents`), így az elit egyed sosem mutálódik helyben.
    """
    cand = rng.integers(0, len(fitness), size=k)
    return int(cand[np.argmin(np.asarray(fitness)[cand])])


def select_parents(pop, fitness, count, k, rng):
    """`count` szülő versengő szelekcióval; minden szülő MÁSOLAT (A1)."""
    return [np.array(pop[tournament_select(fitness, k, rng)], copy=True)
            for _ in range(count)]


def pmx(parent1, parent2, rng):
    """Partially Mapped Crossover (A2): egy gyereket ad.

    Két vágáspont között parent1 szakasza kerül át; a parent2-nek a szakaszon
    belüli, de oda be nem került elemeit a leképezés követésével helyezzük el;
    a többi pozíció parent2-ből jön. Azonos szülőkből a szülőt kapjuk vissza.
    """
    p1, p2 = np.asarray(parent1), np.asarray(parent2)
    n = len(p1)
    a, b = sorted(int(x) for x in rng.choice(n + 1, size=2, replace=False))
    child = np.full(n, -1, dtype=p1.dtype)
    child[a:b] = p1[a:b]
    in_segment = np.zeros(n, dtype=bool)
    in_segment[p1[a:b]] = True
    pos_in_p2 = np.empty(n, dtype=np.int64)
    pos_in_p2[p2] = np.arange(n)
    for i in range(a, b):
        v = p2[i]
        if in_segment[v]:
            continue
        pos = i
        while a <= pos < b:                      # leképezés követése a szakaszon át
            pos = pos_in_p2[p1[pos]]
        child[pos] = v
    free = child == -1
    child[free] = p2[free]
    return child


def swap_mutation(parent, rng):
    """Csere mutáció (A3): két különböző pozíció tartalmát felcseréli (másolaton)."""
    child = np.array(parent, copy=True)
    if len(child) >= 2:
        i, j = rng.choice(len(child), size=2, replace=False)
        child[i], child[j] = child[j], child[i]
    return child


def update_vl(vl, pop, fitness, alpha, loser_frac):
    """EVL (A4): VL ← (1−α)·VL + α·ΔVL, új mátrixot ad (a bemenet marad).

    ΔVL az ECM (pozíció × feladat gyakorisági mátrix) a populáció leggyengébb
    `loser_frac` részéből, a vesztesek számával normálva (értékek 0..1).
    """
    pop = np.asarray(pop)
    n_losers = max(1, int(round(loser_frac * len(pop))))
    losers = pop[np.argsort(-np.asarray(fitness), kind="stable")[:n_losers]]
    n = pop.shape[1]
    delta = np.zeros((n, n))
    for pos in range(n):
        delta[pos] = np.bincount(losers[:, pos], minlength=n)
    delta /= n_losers
    return (1.0 - alpha) * np.asarray(vl) + alpha * delta


VL_EPS = 0.05    # kis alapsúly, hogy a nulla VL-értékű pozíciók is kiválaszthatók legyenek


def flee_mutation(parent, vl, k, rng):
    """EVL flee-mutáció (A4): k „menekülés” a virtuális vesztestől, valószínűségi választással.

    Egy menekülés: a még nem mozgatott pozíciók közül az `i` pozíciót
    ∝ vl[i, feladat] + VL_EPS súllyal sorsoljuk (a vesztes-szerű helyek
    valószínűbbek), majd `i` feladatát felcseréljük egy másik pozícióéval, amelyet
    ∝ (legrosszabb cserepár-VL − a cserepár VL-összege) + VL_EPS súllyal sorsolunk.
    Így legfeljebb 2k pozíció változik, a kimenet mindig permutáció (javítás nem
    kell), a szülő és a VL nem változik. A mohó (mindig a legrosszabb / legjobb)
    választás mérésünk szerint elveszti a diverzitást: lásd `flee_mutation_greedy`.
    """
    child = np.array(parent, copy=True)
    n = len(child)
    k = min(int(k), n // 2)
    moved = np.zeros(n, dtype=bool)
    for _ in range(k):
        free = np.flatnonzero(~moved)
        w = vl[free, child[free]] + VL_EPS
        i = int(rng.choice(free, p=w / w.sum()))
        cand = free[free != i]
        score = vl[cand, child[i]] + vl[i, child[cand]]
        w = (score.max() - score) + VL_EPS
        j = int(rng.choice(cand, p=w / w.sum()))
        child[i], child[j] = child[j], child[i]
        moved[i] = moved[j] = True
    return child


def flee_mutation_greedy(parent, vl, k, rng):
    """Mohó flee-változat (abláció): mindig a legvesztesebb pozíció és a legjobb cserepartner."""
    child = np.array(parent, copy=True)
    n = len(child)
    k = min(int(k), n // 2)
    moved = np.zeros(n, dtype=bool)
    for _ in range(k):
        free = np.flatnonzero(~moved)
        free = free[rng.permutation(len(free))]                    # véletlen döntetlen-feloldás
        i = int(free[np.argmax(vl[free, child[free]])])
        cand = free[free != i]
        score = vl[cand, child[i]] + vl[i, child[cand]]
        j = int(cand[np.argmin(score)])
        child[i], child[j] = child[j], child[i]
        moved[i] = moved[j] = True
    return child
