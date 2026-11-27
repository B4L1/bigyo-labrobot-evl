"""B7 – statisztika a runs.json (v1.0) naplóból.

B szerep (Csiki Balázs). Csak olvassa a naplót; a származtatott mutatókat
(kiértékelés a célig, sikerarány, p-értékek) itt számoljuk, nem Kristóf naplózza.

Kis költség = jobb. Minden teszt kétoldali, α = 0,05, Holm-korrekcióval
a példányok (méretek) között.
"""
import numpy as np
from scipy.stats import binomtest, mannwhitneyu

ALPHA = 0.05
MIN_RUNS = 30                    # a terv szerint ≥ 30 futás változatonként


def target_of(I):
    """Célérték: DP-optimum, ha van, különben a legjobb ismert."""
    return I["optimum"] if I.get("optimum") is not None else I.get("best_known")


def runs_of(data, variant, instance):
    return [r for r in data["runs"] if r["variant"] == variant and r["instance"] == instance]


def finals(data, variant, instance):
    return np.array([r["final"] for r in runs_of(data, variant, instance)], float)


def evals_to_target(run, target):
    """Az első kiértékelésszám, ahol best_so_far ≤ cél; None, ha nem érte el."""
    for e, b in zip(run["history"]["evals"], run["history"]["best_so_far"]):
        if b <= target + 1e-9:
            return e
    return None


def ett_censored(data, variant, instance):
    """Kiértékelés a célig; aki nem érte el, budget + 1-et kap (a rangtesztnek ez elég)."""
    I, budget = data["instances"][instance], data["meta"]["budget_evals"]
    t = target_of(I)
    return np.array([e if (e := evals_to_target(r, t)) is not None else budget + 1
                     for r in runs_of(data, variant, instance)], float)


def a12(x, y):
    """Vargha–Delaney A: P(x < y) + ½·P(x = y), azaz mekkora eséllyel jobb x (kisebb).

    0,5 = nincs különbség; > 0,5 → x jobb. Határok: 0,56 kicsi, 0,64 közepes, 0,71 nagy.
    """
    u = mannwhitneyu(x, y, alternative="two-sided").statistic      # #(x > y) + ½·#(x = y)
    return 1.0 - u / (len(x) * len(y))


def holm(pvals):
    """Holm–Bonferroni korrigált p-értékek (ugyanabban a sorrendben)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def mwu(x, y):
    """Kétoldali Mann–Whitney p; ha minden érték azonos, 1,0 (nincs különbség)."""
    if np.all(x == x[0]) and np.all(y == x[0]):
        return 1.0
    return float(mannwhitneyu(x, y, alternative="two-sided").pvalue)


def summary(data):
    """Változatonként × példányonként: medián, IQR, átlag ± szórás, sikerarány, EDD-t veri."""
    rows = []
    insts = sorted(data["instances"], key=lambda i: data["instances"][i]["n"])
    for iid in insts:
        I = data["instances"][iid]
        t = target_of(I)
        for v in data["variants"]:
            rs = runs_of(data, v, iid)
            if not rs:
                continue
            f = finals(data, v, iid)
            q1, med, q3 = np.percentile(f, [25, 50, 75])
            hits = [e for r in rs if (e := evals_to_target(r, t)) is not None]
            rows.append({
                "példány": iid, "n": I["n"], "változat": v, "futás": len(rs),
                "elég futás": "igen" if len(rs) >= MIN_RUNS else f"nem (<{MIN_RUNS})",
                "medián": med, "IQR": q3 - q1, "átlag": f.mean(), "szórás": f.std(ddof=1) if len(f) > 1 else 0.0,
                "legjobb": f.min(), "cél": t,
                "eltérés % (medián)": 100 * (med - t) / t if t else np.nan,
                "célt elérte": f"{len(hits)}/{len(rs)}",
                "medián kiért. a célig": float(np.median(hits)) if hits else np.nan,
                "EDD-t veri": f"{int((f < I['edd_cost']).sum())}/{len(rs)}",
            })
    return rows


def compare(data, a, b, instances=None):
    """a vs b példányonként: Mann–Whitney a végső költségre és a célig tartó kiértékelésre.

    Holm-korrekció a példányok között, külön a két mutatóra. A12 > 0,5 → a jobb.
    """
    insts = instances or sorted({r["instance"] for r in data["runs"] if r["variant"] == a},
                                key=lambda i: data["instances"][i]["n"])
    rows = []
    for iid in insts:
        x, y = finals(data, a, iid), finals(data, b, iid)
        ex, ey = ett_censored(data, a, iid), ett_censored(data, b, iid)
        if len(x) == 0 or len(y) == 0:
            continue
        rows.append({"példány": iid, "a": a, "b": b,
                     "medián a": np.median(x), "medián b": np.median(y),
                     "p (költség)": mwu(x, y), "A12 (költség)": a12(x, y),
                     "medián kiért. a": np.median(ex), "medián kiért. b": np.median(ey),
                     "p (sebesség)": mwu(ex, ey), "A12 (sebesség)": a12(ex, ey)})
    for key in ("költség", "sebesség"):
        adj = holm([r[f"p ({key})"] for r in rows]) if rows else []
        for r, pa in zip(rows, adj):
            r[f"p Holm ({key})"] = pa
            if pa >= ALPHA:
                r[f"döntés ({key})"] = "nincs szignifikáns eltérés"
            else:
                r[f"döntés ({key})"] = f"{a if r[f'A12 ({key})'] > 0.5 else b} jobb"
    return rows


def beats_edd(data, variant, instance):
    """Előjelpróba: a futások többsége jobb-e az EDD-nél (egyoldali binomiális teszt).

    Az EDD-vel egyenlő futás nem számít győzelemnek.
    """
    f = finals(data, variant, instance)
    edd = data["instances"][instance]["edd_cost"]
    wins = int((f < edd).sum())
    p = binomtest(wins, len(f), 0.5, alternative="greater").pvalue
    return wins, len(f), float(p)


def ablation_pairs(data):
    """Ablációs változatok és az alapjuk: params.ablation_of (⚠ megállapodás, lásd notebook)."""
    V = data["variants"]
    return [(v, V[v]["params"]["ablation_of"]) for v in V
            if V[v].get("group") == "ablation" and V[v]["params"].get("ablation_of") in V]


def update_best_known(data):
    """Ahol nincs DP-optimum (n = 25): best_known = min(EDD, minden futás legjobbja)."""
    for iid, I in data["instances"].items():
        if I.get("optimum") is None:
            fs = [r["final"] for r in data["runs"] if r["instance"] == iid]
            I["best_known"] = min([I["edd_cost"], *fs])
    return data
