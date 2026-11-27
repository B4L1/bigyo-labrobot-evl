"""B6 – tulajdonság-alapú tesztek (hypothesis) az A szerep operátoraira.

B szerep (Csiki Balázs). Kristóf (A) kódját ELLENŐRZI, nem helyettesíti.

⚠ Feltételezett interfész (Kristóffal egyeztetendő, a terv nem rögzíti):
    pmx(parent1, parent2, rng)        -> child   vagy (child1, child2) tuple
    swap_mutation(parent, rng)        -> új sorrend (másolat)
    flee_mutation(parent, VL, k, rng) -> új sorrend (másolat); VL: n×n (pozíció × feladat)
  ahol a sorrend list vagy 1-D np.ndarray a 0..n-1 számokból, rng = np.random.Generator.
  Ha Kristóf más aláírást használ, elég egy lambdát átadni, pl.
      check_unary(lambda x, rng: kristof_swap(x, random.Random(int(rng.integers(1e9)))))

Mit ellenőriz (a terv 1.5 B6 és 1.6 pontja szerint):
  * érvényes permutáció jön ki (ugyanaz a hossz, minden feladat pontosan egyszer),
  * a szülő NEM változik (listán és NumPy-tömbön is; a leggyakoribb hiba a helyben cserélés),
  * a kimenet nem ugyanaz az objektum, mint a szülő (különben később elrontható),
  * határok: n = 1 és n = 2 is működik; azonos seed → azonos kimenet (reprodukálhatóság),
  * operátor-specifikus: csere → pontosan 0 vagy 2 pozíció változik; PMX azonos
    szülőkből a szülőt adja; flee → legfeljebb 2k pozíció változik.

Futtatás: a notebook B6 szakasza, vagy  `pytest src/test_operators.py`
(ez utóbbi a src/operators.py-ból tölti be Kristóf operátorait, ha már létezik).
"""
import copy

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

N_MAX = 25                       # a projekt legnagyobb példánya
SETTINGS = settings(max_examples=200, deadline=None,
                    suppress_health_check=[HealthCheck.too_slow])


# ---------- generátorok ----------
@st.composite
def perms(draw, n=None, n_min=1):
    """Egy véletlen permutáció, hol listaként, hol NumPy-tömbként."""
    if n is None:
        n = draw(st.integers(n_min, N_MAX))
    p = draw(st.permutations(range(n)))
    return np.array(p) if draw(st.booleans()) else list(p)


@st.composite
def parent_pair(draw, n_min=1):
    n = draw(st.integers(n_min, N_MAX))
    return draw(perms(n=n)), draw(perms(n=n))


seeds = st.integers(0, 2**32 - 1)


# ---------- segédek ----------
def is_perm(x, n):
    x = np.asarray(x)
    return x.ndim == 1 and len(x) == n and np.array_equal(np.sort(x), np.arange(n))


def children(out):
    """A keresztezés egy gyereket vagy (gyerek1, gyerek2) tuple-t adhat."""
    return list(out) if isinstance(out, tuple) else [out]


def changed_positions(a, b):
    return int((np.asarray(a) != np.asarray(b)).sum())


def _common_unary(op, parent, seed, *extra):
    before = copy.deepcopy(parent)
    out = op(parent, *extra, np.random.default_rng(seed))
    assert np.array_equal(np.asarray(parent), np.asarray(before)), "a szülő megváltozott"
    assert type(parent) is type(before)
    assert out is not parent, "a kimenet ugyanaz az objektum, mint a szülő"
    assert is_perm(out, len(before)), f"nem permutáció: {out}"
    again = op(copy.deepcopy(before), *extra, np.random.default_rng(seed))
    assert np.array_equal(np.asarray(out), np.asarray(again)), "azonos seed, más kimenet"
    return out, before


# ---------- tesztek (az első argumentum az operátor) ----------
@SETTINGS
@given(parent=perms(), seed=seeds)
def check_unary(op, parent, seed):
    """Bármely egyoperandusú (mutációs) operátor: érvényes, szülő változatlan."""
    _common_unary(op, parent, seed)


@SETTINGS
@given(parent=perms(), seed=seeds)
def check_swap(op, parent, seed):
    """Csere-mutáció: a fentiek + pontosan 0 vagy 2 pozíció változik."""
    out, before = _common_unary(op, parent, seed)
    assert changed_positions(out, before) in (0, 2), "a csere nem 0 vagy 2 pozíciót érintett"


@SETTINGS
@given(pair=parent_pair(), seed=seeds)
def check_crossover(op, pair, seed):
    """Keresztezés (PMX): érvényes gyerek(ek), mindkét szülő változatlan, reprodukálható."""
    p1, p2 = pair
    b1, b2 = copy.deepcopy(p1), copy.deepcopy(p2)
    out = op(p1, p2, np.random.default_rng(seed))
    assert np.array_equal(np.asarray(p1), np.asarray(b1)), "az 1. szülő megváltozott"
    assert np.array_equal(np.asarray(p2), np.asarray(b2)), "a 2. szülő megváltozott"
    kids = children(out)
    for c in kids:
        assert c is not p1 and c is not p2, "a gyerek ugyanaz az objektum, mint egy szülő"
        assert is_perm(c, len(b1)), f"nem permutáció: {c}"
    again = children(op(copy.deepcopy(b1), copy.deepcopy(b2), np.random.default_rng(seed)))
    assert all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(kids, again)), \
        "azonos seed, más kimenet"


@SETTINGS
@given(parent=perms(), seed=seeds)
def check_crossover_same_parents(op, parent, seed):
    """PMX azonos szülőkből: a gyerek a szülővel egyezik."""
    other = copy.deepcopy(parent)
    for c in children(op(parent, other, np.random.default_rng(seed))):
        assert np.array_equal(np.asarray(c), np.asarray(parent))


@st.composite
def flee_case(draw):
    parent = draw(perms())
    n = len(parent)
    vl = np.array(draw(st.lists(st.floats(0, 1), min_size=n * n, max_size=n * n))).reshape(n, n)
    k = draw(st.integers(0, n))
    return parent, vl, k


@SETTINGS
@given(case=flee_case(), seed=seeds)
def check_flee(op, case, seed):
    """EVL flee-mutáció: érvényes, szülő és VL változatlan, legfeljebb 2k pozíció mozdul (⚠)."""
    parent, vl, k = case
    vl_before = vl.copy()
    out, before = _common_unary(op, parent, seed, vl, k)
    assert np.array_equal(vl, vl_before), "a VL-mátrix megváltozott"
    assert changed_positions(out, before) <= 2 * k, f"k={k}, de {changed_positions(out, before)} pozíció változott"


CHECKS = {"crossover": [check_crossover, check_crossover_same_parents],
          "swap": [check_unary, check_swap],
          "unary": [check_unary],
          "flee": [check_flee]}


def run_checks(ops):
    """ops: {név: (fajta, függvény)} → {(név, teszt): "zöld" | "piros: …"}."""
    res = {}
    for name, (kind, fn) in ops.items():
        for chk in CHECKS[kind]:
            try:
                chk(fn)
                res[(name, chk.__name__)] = "zöld"
            except Exception as e:                    # hypothesis a minimális ellenpéldával áll meg
                msg = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__
                res[(name, chk.__name__)] = f"piros: {msg[:90]}"
    return res


# ---------- STAND-IN operátorok: NEM Kristóf kódja ----------
# Csak arra kellenek, hogy a tesztek most is lefuthassanak, és hogy a hibás
# változatokon (BAD_*) látszódjon: a tesztek tényleg elkapják a hibát.
def standin_swap(parent, rng):
    c = np.array(parent, copy=True)
    if len(c) >= 2:
        a, b = rng.choice(len(c), 2, replace=False)
        c[a], c[b] = c[b], c[a]
    return c


def standin_pmx(p1, p2, rng):
    p1, p2 = np.asarray(p1), np.asarray(p2)
    n = len(p1)
    a, b = sorted(rng.choice(n + 1, 2, replace=False)) if n >= 1 else (0, 0)
    child = np.full(n, -1)
    child[a:b] = p1[a:b]
    for i in range(a, b):                        # p2 szegmensbeli, de be nem került elemei
        v = p2[i]
        if v in child[a:b]:
            continue
        pos = i
        while a <= pos < b:                      # PMX-leképezés követése
            pos = int(np.flatnonzero(p2 == p1[pos])[0])
        child[pos] = v
    rest = child == -1
    child[rest] = p2[rest]
    return child


def standin_flee(parent, vl, k, rng):
    c = np.array(parent, copy=True)
    if k >= 2:
        badness = vl[np.arange(len(c)), c]             # mennyire "vesztes" a feladat a helyén
        pos = np.argsort(-badness, kind="stable")[:k]  # a k legrosszabb pozíció
        c[pos] = c[rng.permutation(pos)]
    return c


def bad_inplace_swap(parent, rng):                     # HIBÁS: a szülőt cseréli helyben
    if len(parent) >= 2:
        a, b = rng.choice(len(parent), 2, replace=False)
        parent[a], parent[b] = parent[b], parent[a]
    return np.array(parent)


def bad_onepoint_crossover(p1, p2, rng):               # HIBÁS: egypontos, nem permutáció
    cut = int(rng.integers(0, len(p1) + 1))
    return np.concatenate([np.asarray(p1)[:cut], np.asarray(p2)[cut:]])


def bad_flee_shuffle_all(parent, vl, k, rng):          # HIBÁS: k-tól függetlenül mindent kever
    return rng.permutation(np.asarray(parent))


STANDIN_OPS = {"pmx (stand-in)": ("crossover", standin_pmx),
               "csere (stand-in)": ("swap", standin_swap),
               "flee (stand-in)": ("flee", standin_flee)}
BAD_OPS = {"HIBÁS: helyben csere": ("swap", bad_inplace_swap),
           "HIBÁS: egypontos keresztezés": ("crossover", bad_onepoint_crossover),
           "HIBÁS: flee mindent kever": ("flee", bad_flee_shuffle_all)}


def kristof_ops():
    """Kristóf operátorai a src/operators.py-ból (⚠ feltételezett nevek). None, ha még nincs."""
    try:
        from . import operators as A
    except ImportError:
        return None
    found = {}
    for name, kind, attr in (("pmx", "crossover", "pmx"), ("csere", "swap", "swap_mutation"),
                             ("flee", "flee", "flee_mutation")):
        if hasattr(A, attr):
            found[name] = (kind, getattr(A, attr))
    return found or None


# ---------- pytest-belépési pont ----------
def test_operators_of_A():
    ops = kristof_ops() or STANDIN_OPS
    bad = {k: v for k, v in run_checks(ops).items() if v != "zöld"}
    assert not bad, bad
