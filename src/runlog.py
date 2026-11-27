"""Segédfüggvények a runs.json (v1.0) írásához és ellenőrzéséhez.

Kristóf (A szerep) a GA/EVL ciklusában a `diversity()` és a `RunLogger`
osztályt használhatja; Bali (B/C) a `check()` függvénnyel ellenőrzi a
beérkező naplót, mielőtt ábrát vagy statisztikát készít belőle.

Csak a standard könyvtárat és a NumPy-t használja.
"""
import json
import math

import numpy as np

SCHEMA_VERSION = "1.0"


def cost(order, P, D, W):
    """Súlyozott késés (ugyanaz, mint a projektterv 1.1 pontjában)."""
    t, total = 0, 0
    for j in order:
        t += P[j]
        total += W[j] * max(0, t - D[j])
    return total


def schedule(order, P, D, W):
    """Gantt-hez: feladatonként (job, start, end, tardiness, weighted)."""
    t, rows = 0, []
    for j in order:
        start, t = t, t + P[j]
        late = max(0, t - D[j])
        rows.append({"job": j, "start": start, "end": t,
                     "tardiness": late, "weighted": W[j] * late})
    return rows


def diversity(pop):
    """Pozíciós diverzitás 0..1 között.

    A populáció két különböző egyedének átlagos normált pozíciós
    Hamming-távolsága: hány pozíción áll más feladat, osztva n-nel.
    0 = mindenki azonos, ~1 = teljesen eltérő sorrendek.

    A pozíció × feladat gyakorisági mátrixból O(N·n) időben számolható
    (ugyanaz a mátrix, mint az EVL ECM-je, csak a teljes populációra).
    """
    pop = np.asarray(pop)
    N, n = pop.shape
    if N < 2:
        return 0.0
    counts = np.zeros((n, n))
    for i in range(n):
        counts[i] = np.bincount(pop[:, i], minlength=n)
    same_pairs = (counts * (counts - 1)).sum()      # rendezett, különböző párok egyezései
    return float(1.0 - same_pairs / (N * (N - 1) * n))


class RunLogger:
    """Egy futás naplója. Generációnként egyszer hívd a `log()`-ot.

    Példa:
        lg = RunLogger("evl_a0.2", "n10_ref", seed)
        ... minden generáció végén:
        lg.log(gen, evals, pop_costs, pop)
        ... a futás végén:
        runs.append(lg.finish(best_order, best_cost, evals, time_sec))
    """

    def __init__(self, variant, instance, seed):
        self.variant, self.instance, self.seed = variant, instance, int(seed)
        self.h = {"gen": [], "evals": [], "best": [], "best_so_far": [],
                  "mean": [], "diversity": []}
        self._bsf = math.inf

    def log(self, gen, evals, pop_costs, pop=None, k=None):
        b = float(min(pop_costs))
        self._bsf = min(self._bsf, b)
        self.h["gen"].append(int(gen))
        self.h["evals"].append(int(evals))
        self.h["best"].append(b)
        self.h["best_so_far"].append(self._bsf)
        self.h["mean"].append(float(np.mean(pop_costs)))
        self.h["diversity"].append(None if pop is None else round(diversity(pop), 5))
        if k is not None:
            self.h.setdefault("k", []).append(int(k))

    def finish(self, solution, final, evals_used, time_sec=None):
        run = {"variant": self.variant, "instance": self.instance, "seed": self.seed,
               "history": self.h, "final": float(final),
               "solution": [int(x) for x in solution], "evals_used": int(evals_used)}
        if time_sec is not None:
            run["time_sec"] = round(float(time_sec), 4)
        return run


def check(data, schema_path=None):
    """Tartalmi ellenőrzés. Hibalistát ad vissza (üres = rendben).

    Ha a `jsonschema` csomag elérhető és megadod a séma útvonalát,
    először szerkezeti ellenőrzést is futtat.
    """
    errs = []
    if schema_path:
        try:
            import jsonschema
            with open(schema_path, encoding="utf-8") as f:
                jsonschema.validate(data, json.load(f))
        except ImportError:
            pass
        except Exception as e:  # jsonschema.ValidationError
            return [f"séma: {getattr(e, 'message', e)}"]

    meta, inst, var = data["meta"], data["instances"], data["variants"]
    budget, seeds = meta["budget_evals"], set(meta["seeds"])
    for iid, I in inst.items():
        n = I["n"]
        if not (len(I["P"]) == len(I["D"]) == len(I["W"]) == n):
            errs.append(f"{iid}: P/D/W hossza nem n={n}")
        if "edd_order" in I and "edd_cost" in I:
            c = cost(I["edd_order"], I["P"], I["D"], I["W"])
            if c != I["edd_cost"]:
                errs.append(f"{iid}: edd_cost={I['edd_cost']}, újraszámolva {c}")

    seen = {}
    for r_i, r in enumerate(data["runs"]):
        tag = f"runs[{r_i}] ({r['variant']}/{r['instance']}/seed {r['seed']})"
        if r["variant"] not in var:
            errs.append(f"{tag}: ismeretlen változat"); continue
        if r["instance"] not in inst:
            errs.append(f"{tag}: ismeretlen példány"); continue
        if r["seed"] not in seeds:
            errs.append(f"{tag}: a seed nincs a meta.seeds listában")
        key = (r["variant"], r["instance"], r["seed"])
        if key in seen:
            errs.append(f"{tag}: duplikált futás")
        seen[key] = True

        I, h = inst[r["instance"]], r["history"]
        n = I["n"]
        if sorted(r["solution"]) != list(range(n)):
            errs.append(f"{tag}: a solution nem 0..{n-1} permutációja")
        else:
            c = cost(r["solution"], I["P"], I["D"], I["W"])
            if abs(c - r["final"]) > 1e-9:
                errs.append(f"{tag}: final={r['final']}, de cost(solution)={c}")
        L = len(h["gen"])
        for k in ("evals", "best", "best_so_far", "mean", "diversity", "k"):
            if k in h and len(h[k]) != L:
                errs.append(f"{tag}: history.{k} hossza {len(h[k])} ≠ {L}")
        if L == 0:
            errs.append(f"{tag}: üres history"); continue
        if any(b <= a for a, b in zip(h["gen"], h["gen"][1:])) or \
           any(b < a for a, b in zip(h["evals"], h["evals"][1:])):
            errs.append(f"{tag}: gen/evals nem növekvő")
        if any(b > a + 1e-9 for a, b in zip(h["best_so_far"], h["best_so_far"][1:])):
            errs.append(f"{tag}: best_so_far nő (nem lehet)")
        if any(bs > b + 1e-9 for b, bs in zip(h["best"], h["best_so_far"])):
            errs.append(f"{tag}: best_so_far > best valamelyik generációban")
        if abs(h["best_so_far"][-1] - r["final"]) > 1e-9:
            errs.append(f"{tag}: final ≠ best_so_far[-1]")
        if r["evals_used"] > budget or h["evals"][-1] > budget:
            errs.append(f"{tag}: túllépte a költségvetést ({r['evals_used']} > {budget})")
        if r["evals_used"] < h["evals"][-1]:
            errs.append(f"{tag}: evals_used < history.evals[-1]")
        opt = I.get("optimum")
        if opt is not None and r["final"] < opt - 1e-9:
            errs.append(f"{tag}: final={r['final']} kisebb az optimumnál ({opt}) – a DP vagy a cost hibás")
        d = [x for x in h["diversity"] if x is not None]
        if any(x < -1e-9 or x > 1 + 1e-9 for x in d):
            errs.append(f"{tag}: diversity 0..1-en kívül")

    # azonos seed-lista minden (változat, példány) párra
    by = {}
    for (v, i, s) in seen:
        by.setdefault((v, i), set()).add(s)
    for (v, i), ss in by.items():
        if var[v]["algo"] != "RANDOM" and ss != seeds:
            hiany = sorted(seeds - ss)
            if hiany:
                errs.append(f"{v}/{i}: hiányzó seedek: {hiany[:10]}{'…' if len(hiany) > 10 else ''}")
    return errs


def load(path, schema_path=None):
    """Betölt és ellenőriz; hibánál ValueError."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    errs = check(data, schema_path)
    if errs:
        raise ValueError(f"{path}: {len(errs)} hiba\n  " + "\n  ".join(errs[:30]))
    return data


def merge(*datas):
    """Több runs.json összefésülése (pl. méretenként külön fájl)."""
    out = {"schema_version": SCHEMA_VERSION, "meta": datas[0]["meta"],
           "instances": {}, "variants": {}, "runs": []}
    for d in datas:
        if d["meta"]["budget_evals"] != out["meta"]["budget_evals"]:
            raise ValueError("eltérő budget_evals a fájlok között")
        out["instances"].update(d["instances"])
        out["variants"].update(d["variants"])
        out["runs"].extend(d["runs"])
    return out


if __name__ == "__main__":
    import sys
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    for p in sys.argv[1:] or [os.path.join(here, "runs_example.json")]:
        with open(p, encoding="utf-8") as f:
            errs = check(json.load(f), os.path.join(here, "runs.schema.json"))
        print(f"{p}: {'OK' if not errs else str(len(errs)) + ' hiba'}")
        for e in errs:
            print("  -", e)
