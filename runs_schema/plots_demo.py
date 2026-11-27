"""Bizonyíték, hogy a runs.json v1.0 elég a C szerep ábráihoz és a B7 statisztikához.

Kimenet: demo_out/ mappa (curves.png, diversity.png, boxplot.png, gantt.png, stats.csv)
Futtatás:  python plots_demo.py [runs.json]
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import mannwhitneyu

from runlog import load, schedule

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "demo_out")


def on_grid(run, key, grid):
    """Lépcsős (előre vitt) értékek közös kiértékelés-rácson."""
    ev = np.asarray(run["history"]["evals"])
    y = np.asarray([np.nan if v is None else v for v in run["history"][key]], float)
    idx = np.searchsorted(ev, grid, side="right") - 1
    return np.where(idx >= 0, y[np.clip(idx, 0, None)], np.nan)


def evals_to_target(run, target):
    for e, b in zip(run["history"]["evals"], run["history"]["best_so_far"]):
        if b <= target:
            return e
    return None


def main(path):
    d = load(path, os.path.join(HERE, "runs.schema.json"))
    os.makedirs(OUT, exist_ok=True)
    V, I, R = d["variants"], d["instances"], d["runs"]
    budget = d["meta"]["budget_evals"]
    grid = np.linspace(max(r["history"]["evals"][0] for r in R), budget, 200)
    inst_ids = sorted(I, key=lambda i: I[i]["n"])
    lab = lambda v: V[v].get("label", v)

    # 1) tanulási görbe: best_so_far mediánja + IQR sáv, kiértékelések szerint
    fig, axes = plt.subplots(1, len(inst_ids), figsize=(5 * len(inst_ids), 3.6), squeeze=False)
    for ax, iid in zip(axes[0], inst_ids):
        for v in V:
            rs = [r for r in R if r["variant"] == v and r["instance"] == iid]
            if not rs:
                continue
            Y = np.array([on_grid(r, "best_so_far", grid) for r in rs])
            med = np.nanmedian(Y, 0)
            ln, = ax.plot(grid, med, label=lab(v))
            ax.fill_between(grid, *np.nanpercentile(Y, [25, 75], 0), alpha=.2, color=ln.get_color())
            if V[v]["algo"] != "RANDOM":
                M = np.array([on_grid(r, "mean", grid) for r in rs])
                ax.plot(grid, np.nanmedian(M, 0), ls=":", color=ln.get_color(), lw=1)
        ref = I[iid].get("optimum") or I[iid].get("best_known")
        if ref is not None:
            ax.axhline(ref, color="k", lw=.8, ls="--", label="optimum")
        ax.axhline(I[iid]["edd_cost"], color="grey", lw=.8, ls="-.", label="EDD")
        ax.set(title=f"{iid} (n={I[iid]['n']})", xlabel="fitneszkiértékelések", ylabel="súlyozott késés")
        ax.set_yscale("log")
    axes[0][0].legend(fontsize=7)
    fig.suptitle("Legjobb eddig (folytonos, medián + IQR) és populációátlag (pontozott)", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "curves.png"), dpi=110); plt.close(fig)

    # 2) diverzitás
    fig, axes = plt.subplots(1, len(inst_ids), figsize=(5 * len(inst_ids), 3.2), squeeze=False)
    for ax, iid in zip(axes[0], inst_ids):
        for v in V:
            rs = [r for r in R if r["variant"] == v and r["instance"] == iid
                  and any(x is not None for x in r["history"]["diversity"])]
            if rs:
                Y = np.array([on_grid(r, "diversity", grid) for r in rs])
                ax.plot(grid, np.nanmedian(Y, 0), label=lab(v))
        ax.set(title=iid, xlabel="fitneszkiértékelések", ylabel="pozíciós diverzitás", ylim=(0, 1))
    axes[0][0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "diversity.png"), dpi=110); plt.close(fig)

    # 3) boxplot: végső költség, optimumtól való eltérés %-ban, méretenként
    main_v = [v for v in V if V[v].get("group") in ("main", "baseline")]
    fig, ax = plt.subplots(figsize=(1.6 * len(inst_ids) * len(main_v), 3.6))
    pos, data, ticks, tl = 0, [], [], []
    for iid in inst_ids:
        ref = I[iid].get("optimum") or I[iid].get("best_known")
        for v in main_v:
            f = np.array([r["final"] for r in R if r["variant"] == v and r["instance"] == iid])
            data.append(100 * (f - ref) / ref); ticks.append(pos); tl.append(f"{lab(v)}\n{iid}"); pos += 1
        pos += .6
    ax.boxplot(data, positions=ticks, widths=.6)
    ax.set_xticks(ticks, tl, fontsize=7); ax.set_ylabel("eltérés az optimumtól (%)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "boxplot.png"), dpi=110); plt.close(fig)

    # 4) Gantt: a legjobb futás megoldása vs. EDD a legnagyobb példányon
    iid = inst_ids[-1]; Ii = I[iid]
    best = min((r for r in R if r["instance"] == iid and V[r["variant"]]["algo"] != "RANDOM"),
               key=lambda r: r["final"])
    fig, axes = plt.subplots(2, 1, figsize=(9, 4), sharex=True)
    for ax, (name, order) in zip(axes, [(f"{lab(best['variant'])} (seed {best['seed']})", best["solution"]),
                                        ("EDD", Ii["edd_order"])]):
        rows = schedule(order, Ii["P"], Ii["D"], Ii["W"])
        for k, s in enumerate(rows):
            ax.barh(0, s["end"] - s["start"], left=s["start"],
                    color="#d9534f" if s["tardiness"] else "#5cb85c", edgecolor="w")
            ax.text((s["start"] + s["end"]) / 2, 0, str(s["job"]), ha="center", va="center", fontsize=7, color="w")
        tot = sum(s["weighted"] for s in rows)
        ax.set(yticks=[], title=f"{name}: költség {tot}"); ax.title.set_fontsize(9)
    axes[-1].set_xlabel("idő (piros = késik)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "gantt.png"), dpi=110); plt.close(fig)

    # 5) statisztika: medián, IQR, sikerarány, kiértékelések a célig, Mann–Whitney GA vs EVL
    rows = []
    for iid in inst_ids:
        ref = I[iid].get("optimum") or I[iid].get("best_known")
        finals = {}
        for v in V:
            rs = [r for r in R if r["variant"] == v and r["instance"] == iid]
            if not rs:
                continue
            f = np.array([r["final"] for r in rs]); finals[v] = f
            ett = [evals_to_target(r, ref) for r in rs]
            hit = [e for e in ett if e is not None]
            q1, q3 = np.percentile(f, [25, 75])
            rows.append({"instance": iid, "variant": v, "runs": len(rs),
                         "median": np.median(f), "IQR": q3 - q1, "mean": round(f.mean(), 2),
                         "std": round(f.std(ddof=1), 2), "hit_opt": f"{len(hit)}/{len(rs)}",
                         "median_evals_to_opt": np.median(hit) if hit else "",
                         "beats_EDD": f"{int((f < I[iid]['edd_cost']).sum())}/{len(rs)}"})
        ga = [v for v in finals if V[v]["algo"] == "GA"]
        evl = [v for v in finals if V[v]["algo"] == "EVL"]
        for g in ga:
            for e in evl:
                p = mannwhitneyu(finals[g], finals[e], alternative="two-sided").pvalue
                rows.append({"instance": iid, "variant": f"MWU {g} vs {e}", "median": "", "IQR": "",
                             "runs": "", "mean": "", "std": "", "hit_opt": "", "median_evals_to_opt": "",
                             "beats_EDD": f"p={p:.3g}"})
    with open(os.path.join(OUT, "stats.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "runs_example.json"))
