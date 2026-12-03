"""A szerep (Botos Kristóf-Gábor): A5 paramétervizsgálat + A6 futtatás -> results/runs.json.

Futtatás a repó gyökeréből:  python -m src.experiments
Minden változat ugyanazt a SEEDS listát, ugyanazokat a példányokat és ugyanazt a
BUDGET_EVALS fitneszhívás-költségvetést kapja (azonos seed -> azonos kezdőpopuláció).
A véletlen keresés futásait Bali készítette (results/runs_random.json); ezeket
`runlog.merge` fésüli össze a GA/EVL-futásokkal.
"""
import json
import platform
import sys
from datetime import datetime, timezone
from functools import partial

import numpy as np
import scipy

from . import runlog
from .baseline import instance_record
from .ga import run_evl, run_ga
from .operators import flee_mutation_greedy
from .problem import SIZES, dp_optimum_np, make_instance

SEEDS = list(range(42, 72))     # Bali seed-listája (30 futás)
GEN_SEED_BASE = 1000            # a példánygenerátor seedje: GEN_SEED_BASE + n
BUDGET_EVALS = 10_000           # fitneszhívás futásonként, minden változatra azonos
RANDOM_PATH = "results/runs_random.json"
OUT_PATH = "results/runs.json"

# változat -> (algo, címke, csoport, params, futtató függvény)
VARIANTS = {
    "ga":          ("GA",  "GA (PMX + csere)", "main", {}, run_ga),
    "evl":         ("EVL", "EVL α=0,2, W=50%", "main", {"alpha": 0.2, "loser_frac": 0.5}, run_evl),
    "evl_a0.05":   ("EVL", "EVL α=0,05", "alpha_sweep", {"alpha": 0.05}, partial(run_evl, alpha=0.05)),
    "evl_a0.5":    ("EVL", "EVL α=0,5", "alpha_sweep", {"alpha": 0.5}, partial(run_evl, alpha=0.5)),
    "evl_W25":     ("EVL", "EVL W=25%", "memory_sweep", {"loser_frac": 0.25}, partial(run_evl, loser_frac=0.25)),
    "evl_W75":     ("EVL", "EVL W=75%", "memory_sweep", {"loser_frac": 0.75}, partial(run_evl, loser_frac=0.75)),
    "ga_noelite":  ("GA",  "GA elitizmus nélkül", "ablation",
                    {"elite": 0, "ablation_of": "ga", "off": "elitizmus"}, partial(run_ga, elite=0)),
    "evl_noelite": ("EVL", "EVL elitizmus nélkül", "ablation",
                    {"elite": 0, "ablation_of": "evl", "off": "elitizmus"}, partial(run_evl, elite=0)),
    "evl_noecm":   ("EVL", "EVL ECM nélkül (véletlen csere)", "ablation",
                    {"use_ecm": False, "ablation_of": "evl", "off": "ECM"}, partial(run_evl, use_ecm=False)),
    "evl_greedy":  ("EVL", "EVL mohó flee", "ablation",
                    {"flee": "greedy", "ablation_of": "evl", "off": "valószínűségi választás"},
                    partial(run_evl, flee=flee_mutation_greedy)),
}


def build(sizes=SIZES, seeds=SEEDS, budget=BUDGET_EVALS):
    """Lefuttat minden változatot minden méretre; visszaad egy runs.json-szótárat (GA/EVL)."""
    insts = {n: make_instance(n, GEN_SEED_BASE + n) for n in sizes}
    records = {insts[n].name: instance_record(
        insts[n], optimum=dp_optimum_np(insts[n])[0] if insts[n].n <= 20 else None,
        gen_seed=None if n == 10 else GEN_SEED_BASE + n) for n in sizes}
    runs = []
    for v, (_, _, _, _, fn) in VARIANTS.items():
        for n in sizes:
            for s in seeds:
                runs.append(fn(insts[n], budget, s, variant=v))
    variants = {v: {"algo": a, "label": lab, "group": grp, "params": p}
                for v, (a, lab, grp, p, _) in VARIANTS.items()}
    meta = {"project": "BIGYO-labrobot-EVL", "author": "Botos Kristóf-Gábor (A)",
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "seeds": seeds, "budget_evals": budget,
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "scipy": scipy.__version__}}
    return {"schema_version": runlog.SCHEMA_VERSION, "meta": meta, "instances": records,
            "variants": variants, "runs": runs}


def main():
    """Lefuttatja az A-kísérletet; a runs.json csak a GA/EVL-futásokat tartalmazza (A6).

    A véletlen keresés (results/runs_random.json, B szerep) külön fájl: Bali notebookja és a
    csapat_A.ipynb is `runlog.merge`-dzsel fésüli össze betöltéskor. Itt csak az ELLENŐRZÉS
    miatt fésüljük össze, kiírni nem.
    """
    data = build()
    with open(RANDOM_PATH, encoding="utf-8") as f:
        rnd = json.load(f)
    errs = runlog.check(runlog.merge(data, rnd), "runs_schema/runs.schema.json")
    assert not errs, errs[:10]
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print(f"{len(data['runs'])} GA/EVL-futás -> {OUT_PATH}, runlog.check() az összefésült adaton: 0 hiba", file=sys.stderr)


if __name__ == "__main__":
    main()
