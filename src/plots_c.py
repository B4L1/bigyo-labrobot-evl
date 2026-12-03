"""C szerep – ábrák a runs.json (v1.0) naplóból: Gantt, tanulási és diverzitásgörbe,
boxplot, sikerarány a kiértékelések függvényében.

C szerep (Csiki Balázs). Minden ábra csak a naplót olvassa (A ellenőrzi: a görbék
a naplózott számokból jönnek).

Arculat: ugyanaz a paletta és betűtípus (IBM Plex), mint a dashboardon és a diákon.
"""
import copy
import glob
import json
import os

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, Polygon
import numpy as np

from . import runlog, stats_b as sb

# --- arculat (közös a dashboarddal és a diákkal) ---
INK, INK2, LINE, PAPER = "#142229", "#56666e", "#dde4e2", "#ffffff"
GA_C, EVL_C, ABL_C, RND_C = "#2a64d6", "#e2702a", "#0fa889", "#8b979d"
LATE, ONTIME, ONTIME_INK = "#d43f52", "#c7d8f7", "#1b3c80"
OPT_C, EDD_C = INK, "#8b5e3c"
ALGO_COLOR = {"GA": GA_C, "EVL": EVL_C, "RANDOM": RND_C}

_HERE = os.path.dirname(os.path.abspath(__file__))
for _f in glob.glob(os.path.join(_HERE, "..", "assets", "fonts", "*.ttf")):
    font_manager.fontManager.addfont(_f)
_FAMILY = ["IBM Plex Sans", "DejaVu Sans"]
_MONO = ["IBM Plex Mono", "DejaVu Sans Mono"]

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 170, "font.size": 9, "font.family": "sans-serif",
    "font.sans-serif": _FAMILY, "figure.facecolor": PAPER, "axes.facecolor": PAPER,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": LINE, "grid.linewidth": .7,
    "axes.edgecolor": "#b9c4c2", "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titleweight": "semibold", "axes.titlesize": 10, "axes.labelsize": 8.5,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "ytick.left": False, "legend.frameon": False, "legend.fontsize": 8,
})


def _mono(size=8, **kw):
    return dict(family=_MONO, size=size, **kw)


# ---------------------------------------------------------------- adat
def load_data(results_dir="results", budget=None, seeds=None, instances=None):
    """Kristóf `results/runs.json`-ja (v1.0). Ha a naplóban nincs véletlen keresés, a B5 `runs_random.json`-ját hozzáfésüli.

    Visszaad: (DATA, is_demo); az `is_demo` mindig False, csak a régi hívásokkal való kompatibilitás miatt marad.
    """
    real = os.path.join(results_dir, "runs.json")
    if not os.path.exists(real):
        raise FileNotFoundError(f"{real} hiányzik: futtasd le a kísérleteket (notebook 10. szakasz, python -m src.experiments)")
    data = runlog.load(real)
    if not any(V["algo"] == "RANDOM" for V in data["variants"].values()):
        data = runlog.merge(data, runlog.load(os.path.join(results_dir, "runs_random.json")))
    sb.update_best_known(data)
    errs = runlog.check(data)
    if errs:
        raise ValueError(errs[:5])
    return data, False


def inst_ids(data):
    return sorted(data["instances"], key=lambda i: data["instances"][i]["n"])


# ablációs változatok: rögzített sorrend a naplóbeli megjelenés szerint (nem rangsor szerint)
ABL_SLOTS = [ABL_C, "#d9579a", "#7357d8", "#c99100"]
ABL_SLOTS_DARK = ["#16b394", "#e8649f", "#9a85ef", "#d6a21a"]
# paramétervizsgálat: az EVL narancsának világos→sötét skálája (kisebb érték = világosabb)
SWEEP_RAMP = ["#f6b48a", EVL_C, "#a8461a"]
SWEEP_RAMP_DARK = ["#f6b48a", "#e2702a", "#b9541f"]


def _sweep_key(V):
    p = V.get("params", {})
    return p.get("alpha", p.get("loser_frac"))


def sweep_groups(data):
    """{csoport: [változatok érték szerint, a fő EVL a megfelelő helyen]} az *_sweep csoportokra."""
    V = data["variants"]
    base = next((v for v in V if V[v]["algo"] == "EVL" and V[v].get("group") == "main"), None)
    out = {}
    for g in sorted({V[v].get("group") for v in V if str(V[v].get("group", "")).endswith("_sweep")}):
        mem = [v for v in V if V[v].get("group") == g]
        key = "alpha" if "alpha" in V[mem[0]]["params"] else "loser_frac"
        vs = mem + ([base] if base else [])
        out[g] = sorted(vs, key=lambda v: V[v]["params"].get(key, 0))
    return out


def color_of(data, v, dark=False):
    V = data["variants"]
    me = V[v]
    if me["algo"] == "RANDOM":
        return RND_C
    g = me.get("group", "main")
    if g == "ablation":
        abl = [x for x in V if V[x].get("group") == "ablation"]
        slots = ABL_SLOTS_DARK if dark else ABL_SLOTS
        return slots[abl.index(v) % len(slots)]
    if g.endswith("_sweep"):
        vs = sweep_groups(data)[g]
        ramp = SWEEP_RAMP_DARK if dark else SWEEP_RAMP
        return ramp[min(vs.index(v), len(ramp) - 1)]
    if dark:
        return {"GA": "#5b8ff0", "EVL": "#e2702a"}.get(me["algo"], "#9a85ef")
    return ALGO_COLOR.get(me["algo"], "#7357d8")


def main_variants(data, with_baseline=True):
    V = data["variants"]
    gs = ("main", "baseline") if with_baseline else ("main",)
    return [v for v in V if V[v].get("group", "main") in gs]


def label_of(data, v):
    return data["variants"][v].get("label", v)


def short_label(data, v):
    return (label_of(data, v).replace(" (szintetikus)", "").replace("DEMO-", "")
            .replace(" elitizmus nélkül", " elit nélkül").replace("Véletlen keresés", "véletlen")
            .replace(" (PMX + csere)", "").replace(" (véletlen csere)", "").replace("α=0,2, W=50%", "α=0,2 W=50%"))


def on_grid(run, key, grid):
    """Lépcsős (előre vitt) értékek egy közös kiértékelés-rácson."""
    ev = np.asarray(run["history"]["evals"])
    y = np.asarray([np.nan if v is None else v for v in run["history"][key]], float)
    idx = np.searchsorted(ev, grid, side="right") - 1
    return np.where(idx >= 0, y[np.clip(idx, 0, None)], np.nan)


def _header(fig, title, sub=None):
    h = fig.get_figheight()
    fig.text(.012, 1 - .06 / h, title, ha="left", va="top", fontsize=12, weight="semibold", color=INK)
    if sub:
        fig.text(.012, 1 - .32 / h, sub, ha="left", va="top", fontsize=8.5, color=INK2)


def stamp(fig, is_demo):
    """Szintetikus adatnál átlós vízjel + figyelmeztető címke a jobb felső sarokban."""
    if not is_demo:
        return
    fig.text(.5, .47, "SZINTETIKUS DEMÓ", fontsize=50, color=LATE, alpha=.09, ha="center",
             va="center", rotation=18, weight="bold", zorder=100)
    fig.text(.988, .985, " DEMÓADAT · nem Kristóf futásai ", ha="right", va="top", fontsize=7.5,
             weight="semibold", color="white", family=_MONO,
             bbox=dict(boxstyle="round,pad=.35", fc=LATE, ec="none"))


def _save(fig, out, name):
    if out:
        os.makedirs(out, exist_ok=True)
        fig.savefig(os.path.join(out, name), bbox_inches="tight", pad_inches=.15)
    return fig


def _legend(fig, data, vs, y=-.02, extra=()):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=color_of(data, v), lw=2.4,
                ls=(0, (4, 2)) if data["variants"][v]["algo"] == "RANDOM" else "-") for v in vs]
    l = [label_of(data, v) for v in vs]
    for handle, lab in extra:
        h.append(handle); l.append(lab)
    fig.legend(h, l, loc="upper center", ncol=len(l), bbox_to_anchor=(.5, y), handlelength=2.2,
               columnspacing=1.6)


# ---------------------------------------------------------------- C1 Gantt
def best_run(data, iid):
    """A legjobb GA/EVL-futás (fő változatok közül) az adott példányon."""
    V = data["variants"]
    rs = [r for r in data["runs"] if r["instance"] == iid and V[r["variant"]]["algo"] != "RANDOM"
          and V[r["variant"]].get("group", "main") == "main"]
    return min(rs, key=lambda r: (r["final"], r["evals_used"]))


def _gantt_row(ax, y, rows, D, h=.56):
    for s in rows:
        late = s["tardiness"] > 0
        x0, w = s["start"], s["end"] - s["start"]
        ax.add_patch(FancyBboxPatch((x0 + .12, y - h / 2), max(w - .24, .05), h,
                                    boxstyle="round,pad=0,rounding_size=.35", mutation_aspect=.12,
                                    fc=LATE if late else ONTIME, ec="none"))
        if w >= 2:
            ax.text(x0 + w / 2, y, str(s["job"]), ha="center", va="center",
                    color="white" if late else ONTIME_INK, **_mono(7.5, weight="semibold"))
        if late:   # határidő-jel: kis háromszög a sáv fölött + vékony vonal a befejezésig
            d = D[s["job"]]
            top = y + h / 2 + .05
            ax.add_patch(Polygon([[d - .45, top + .13], [d + .45, top + .13], [d, top]], closed=True,
                                 fc=INK, ec="none"))


def gantt(data, iid, is_demo=False, out=None):
    """C1: a legjobb EA-ütemezés és az EDD egymás alatt, közös időtengelyen, késő feladat pirossal."""
    I = data["instances"][iid]
    P, D, W = I["P"], I["D"], I["W"]
    best = best_run(data, iid)
    lines = [(short_label(data, best["variant"]), f"seed {best['seed']}", best["solution"]),
             ("EDD", "határidő szerint", I["edd_order"])]
    fig, ax = plt.subplots(figsize=(10.5, 2.9))
    fig.subplots_adjust(left=.17, right=.99, top=.74, bottom=.2)
    total = sum(P)
    for k, (name, sub, order) in enumerate(lines):
        rows = runlog.schedule(order, P, D, W)
        y = (len(lines) - 1 - k) * 1.15
        _gantt_row(ax, y, rows, D)
        tot = sum(s["weighted"] for s in rows)
        nlate = sum(s["tardiness"] > 0 for s in rows)
        ax.text(-total * .015, y + .14, name, ha="right", va="center", fontsize=10, weight="semibold", color=INK)
        ax.text(-total * .015, y - .2, f"{sub} · költség {tot:g} · {nlate} késik", ha="right", va="center",
                color=INK2, **_mono(7.5))
    ax.set_ylim(-.55, (len(lines) - 1) * 1.15 + .75)
    ax.set_xlim(0, total)
    ax.set_yticks([])
    ax.grid(axis="x", visible=True); ax.grid(axis="y", visible=False)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    for t in ax.get_xticklabels():
        t.set_fontfamily(_MONO)
    ax.set_xlabel("idő (időegység)")
    ref = I.get("optimum")
    kind = f"DP-optimum {ref}" if ref is not None else f"legjobb ismert {I['best_known']:g}"
    _header(fig, f"Ütemezés, {iid} (n = {I['n']})",
            f"Legjobb talált sorrend vs. EDD · {kind} · piros = késik, fekete háromszög = a késő feladat határideje")
    stamp(fig, is_demo)
    return _save(fig, out, f"gantt_{iid}.png")


# ---------------------------------------------------------------- C2 görbék
def _grid(data):
    R, budget = data["runs"], data["meta"]["budget_evals"]
    return np.linspace(min(r["history"]["evals"][0] for r in R), budget, 250)


def _ref_lines(ax, I, x_end):
    t = sb.target_of(I)
    kind = "DP-optimum" if I.get("optimum") is not None else "legjobb ismert"
    tr = matplotlib.transforms.blended_transform_factory(ax.transAxes, ax.transData)
    ax.axhline(t, color=OPT_C, lw=.9, ls=(0, (5, 3)))
    ax.text(1.01, t, f"{'opt.' if kind == 'DP-optimum' else 'ism.'}\n{t:g}", transform=tr, ha="left",
            va="center", color=INK, linespacing=1, **_mono(7))
    ax.axhline(I["edd_cost"], color=EDD_C, lw=.9, ls=(0, (1, 2)))
    if ax.get_ylim()[1] >= I["edd_cost"]:
        ax.text(1.01, I["edd_cost"], f"EDD\n{I['edd_cost']}", transform=tr, ha="left", va="center",
                color=EDD_C, linespacing=1, **_mono(7))


def curves(data, is_demo=False, out=None, variants=None, logy=False):
    """C2: legjobb eddig (medián + IQR sáv a futásokon) és populációátlag (pontozott)."""
    V, R, I = data["variants"], data["runs"], data["instances"]
    variants = variants or [v for v in V if V[v].get("group") in ("main", "baseline")]
    grid = _grid(data)
    ids = inst_ids(data)
    fig, axes = plt.subplots(2, (len(ids) + 1) // 2, figsize=(10.5, 6.6), squeeze=False)
    fig.subplots_adjust(left=.07, right=.95, top=.86, bottom=.1, hspace=.42, wspace=.2)
    for ax, iid in zip(axes.flat, ids):
        tops = [I[iid]["edd_cost"]]
        for v in variants:
            rs = [r for r in R if r["variant"] == v and r["instance"] == iid]
            if not rs:
                continue
            c = color_of(data, v)
            rnd = V[v]["algo"] == "RANDOM"
            Y = np.array([on_grid(r, "best_so_far", grid) for r in rs])
            med = np.nanmedian(Y, 0)
            ax.fill_between(grid, *np.nanpercentile(Y, [25, 75], 0), color=c, alpha=.16, lw=0)
            ax.plot(grid, med, color=c, lw=2.2, ls=(0, (4, 2)) if rnd else "-", solid_capstyle="round")
            ax.plot(grid[-1], med[-1], "o", ms=4.5, color=c, mec=PAPER, mew=1.2)
            tops.append(med[len(grid) // 10])
            if not rnd:
                M = np.array([on_grid(r, "mean", grid) for r in rs])
                ax.plot(grid, np.nanmedian(M, 0), color=c, lw=.8, ls=(0, (1, 1.6)), alpha=.8)
        if logy:
            ax.set_yscale("log")
        else:
            lo = sb.target_of(I[iid])
            ax.set_ylim(lo - .08 * (max(tops) - lo), max(tops) * 1.1)
        _ref_lines(ax, I[iid], grid[-1])
        ax.set_title(f"{iid}  ·  n = {I[iid]['n']}", loc="left", pad=6)
        ax.set_xlabel("fitneszkiértékelések")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:,.0f}".replace(",", " ")))
    for ax in axes[:, 0]:
        ax.set_ylabel("súlyozott késés")
    for ax in axes.flat[len(ids):]:
        ax.set_visible(False)
    from matplotlib.lines import Line2D
    _legend(fig, data, variants, y=.035,
            extra=[(Line2D([], [], color=INK2, lw=.8, ls=(0, (1, 1.6))), "populációátlag")])
    _header(fig, "Tanulási görbék", "A „legjobb eddig” mediánja 30 futáson, sáv = IQR (25–75%); "
                                    "a vékony pontozott vonal a populációátlag")
    stamp(fig, is_demo)
    return _save(fig, out, "gorbek.png")


def diversity(data, is_demo=False, out=None):
    """C2: pozíciós diverzitás (0 = egyforma populáció) mediánja + IQR."""
    V, R = data["variants"], data["runs"]
    grid = _grid(data)
    ids = inst_ids(data)
    fig, axes = plt.subplots(1, len(ids), figsize=(10.5, 3.1), squeeze=False, sharey=True)
    fig.subplots_adjust(left=.07, right=.99, top=.74, bottom=.28, wspace=.08)
    shown = []
    for ax, iid in zip(axes[0], ids):
        for v in main_variants(data, False):
            rs = [r for r in R if r["variant"] == v and r["instance"] == iid
                  and any(x is not None for x in r["history"]["diversity"])]
            if not rs:
                continue
            Y = np.array([on_grid(r, "diversity", grid) for r in rs])
            c = color_of(data, v)
            ax.fill_between(grid, *np.nanpercentile(Y, [25, 75], 0), color=c, alpha=.15, lw=0)
            ax.plot(grid, np.nanmedian(Y, 0), color=c, lw=2)
            if v not in shown:
                shown.append(v)
        ax.set(ylim=(0, 1), xlabel="kiértékelések")
        ax.set_title(f"n = {data['instances'][iid]['n']}", loc="left")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x/1000:g}k"))
    axes[0][0].set_ylabel("pozíciós diverzitás")
    _legend(fig, data, shown, y=.06)
    _header(fig, "Diverzitás", "Átlagos normált pozíciós Hamming-távolság a populációban (0 = mindenki azonos)")
    stamp(fig, is_demo)
    return _save(fig, out, "diverzitas.png")


# ---------------------------------------------------------------- C3 boxplot
def _boxes(ax, data, iid, vs, rng, labels=None, edd_line=True, show_title=True):
    """Egy panel: változatonként doboz (IQR) + medián + minden futás pontként, % eltérés a céltól."""
    I = data["instances"][iid]
    ref = sb.target_of(I)
    data_ = [100 * (sb.finals(data, v, iid) - ref) / ref for v in vs]
    for k, (d, v) in enumerate(zip(data_, vs), start=1):
        c = color_of(data, v)
        q1, med, q3 = np.percentile(d, [25, 50, 75])
        iqr = q3 - q1
        lo, hi = d[d >= q1 - 1.5 * iqr].min(), d[d <= q3 + 1.5 * iqr].max()
        ax.plot([k, k], [lo, hi], color=c, lw=1.2, alpha=.7)
        ax.add_patch(FancyBboxPatch((k - .28, q1), .56, max(q3 - q1, 1e-6),
                                    boxstyle="round,pad=0,rounding_size=.08", fc=c, alpha=.22, ec=c, lw=1.2))
        ax.plot([k - .28, k + .28], [med, med], color=c, lw=2.4, solid_capstyle="butt")
        ax.scatter(k + rng.uniform(-.2, .2, len(d)), d, s=7, color=c, alpha=.55, lw=0, zorder=3)
    edd = 100 * (I["edd_cost"] - ref) / ref
    top = max(np.max(x) for x in data_)
    if edd_line and edd <= 1.25 * top:          # az EDD-vonal csak akkor, ha nem nyomja össze a dobozokat
        ax.axhline(edd, color=EDD_C, ls=(0, (1, 2)), lw=1)
        ax.text(len(vs) + .5, edd, "EDD", ha="right", va="bottom", color=EDD_C, **_mono(7))
    ax.set_xlim(.4, len(vs) + .6)
    ax.set_ylim(bottom=-max(.6, .06 * top), top=max(top * 1.08, 1))
    labels = labels or [short_label(data, v).replace(" elit", "\nelit").replace(" ECM", "\nECM")
                        .replace(" mohó", "\nmohó") for v in vs]
    ax.set_xticks(range(1, len(vs) + 1), labels, fontsize=7.5)
    ax.tick_params(axis="x", length=0)
    if show_title:
        kind = "optimum" if I.get("optimum") is not None else "legjobb ismert"
        ax.set_title(f"n = {I['n']}", loc="left", pad=16)
        ax.text(0, 1.02, f"{kind} {ref:g} · EDD +{edd:.0f}%", transform=ax.transAxes, color=INK2, **_mono(7))


def boxplot(data, is_demo=False, out=None):
    """C3: GA vs. EVL (+ véletlen keresés) végső költsége, eltérés a céltól (%), méretenként."""
    V = data["variants"]
    order = {"GA": 0, "EVL": 1, "RANDOM": 3}
    vs = sorted(main_variants(data), key=lambda v: order.get(V[v]["algo"], 2))
    ids = inst_ids(data)
    fig, axes = plt.subplots(1, len(ids), figsize=(10.5, 3.9), squeeze=False)
    fig.subplots_adjust(left=.07, right=.99, top=.76, bottom=.12, wspace=.22)
    rng = np.random.default_rng(0)
    for ax, iid in zip(axes[0], ids):
        _boxes(ax, data, iid, vs, rng, labels=[{"GA": "GA", "EVL": "EVL", "RANDOM": "véletlen"}.get(data["variants"][v]["algo"], short_label(data, v)) for v in vs])
    axes[0][0].set_ylabel("eltérés a céltól (%) · kisebb = jobb")
    _header(fig, "Végső költség méretenként: GA vs. EVL",
            "30 futás változatonként; pont = egy futás, doboz = IQR, vastag vonal = medián")
    stamp(fig, is_demo)
    return _save(fig, out, "boxplot.png")


def ablation(data, is_demo=False, out=None):
    """B7/C3: abláció – minden alapváltozat mellett a kikapcsolt komponensű változatai."""
    pairs = sb.ablation_pairs(data)                # [(ablált, alap)]
    if not pairs:
        return None
    vs = []
    for base in dict.fromkeys(b for _, b in pairs):
        vs += [base] + [a for a, b in pairs if b == base]
    ids = inst_ids(data)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.4), squeeze=False)
    fig.subplots_adjust(left=.07, right=.99, top=.86, bottom=.08, wspace=.14, hspace=.5)
    rng = np.random.default_rng(1)
    for ax, iid in zip(axes.flat, ids):
        _boxes(ax, data, iid, vs, rng, edd_line=False)
        # elválasztó az alapváltozat-csoportok között
        k = 0
        for base in dict.fromkeys(b for _, b in pairs):
            k += 1 + sum(1 for _, b in pairs if b == base)
            if k < len(vs):
                ax.axvline(k + .5, color=LINE, lw=1.2)
    for ax in axes[:, 0]:
        ax.set_ylabel("eltérés a céltól (%)")
    offs = ", ".join(sorted({data["variants"][a]["params"].get("off", a) for a, _ in pairs}))
    _header(fig, "Abláció: egy-egy komponens kikapcsolva",
            f"Minden csoportban az első doboz az alapváltozat; kikapcsolt komponensek: {offs}")
    stamp(fig, is_demo)
    return _save(fig, out, "ablacio.png")


def sweep(data, is_demo=False, out=None):
    """A5 (C-vel): EVL paramétervizsgálat (α és W) végső költsége méretenként."""
    groups = sweep_groups(data)
    if not groups:
        return None
    V = data["variants"]
    ids = inst_ids(data)
    names = {"alpha_sweep": ("α", "alpha", "W = 50%"), "memory_sweep": ("W", "loser_frac", "α = 0,2")}
    fig, axes = plt.subplots(len(groups), len(ids), figsize=(10.5, 3.3 * len(groups) + .6), squeeze=False)
    fig.subplots_adjust(left=.09, right=.99, top=.86, bottom=.08, wspace=.22, hspace=.62)
    rng = np.random.default_rng(2)
    for r, (g, vs) in enumerate(groups.items()):
        sym, key, fixed = names.get(g, (g, None, ""))
        labels = []
        for v in vs:
            x = V[v]["params"].get(key)
            x = x if x is not None else _sweep_key(V[v])
            labels.append(f"{sym} = {x:g}".replace(".", ",") if key != "loser_frac" else f"W = {x * 100:g}%")
        for ax, iid in zip(axes[r], ids):
            _boxes(ax, data, iid, vs, rng, labels=labels, edd_line=False, show_title=(r == 0))
        axes[r][0].set_ylabel(f"{sym}-vizsgálat ({fixed})\neltérés a céltól (%)")
    _header(fig, "EVL paramétervizsgálat (A5)",
            "Narancs skála: világos = kisebb érték; a középső doboz az alapbeállítás (α = 0,2, W = 50%)")
    stamp(fig, is_demo)
    return _save(fig, out, "parameterek.png")


# ---------------------------------------------------------------- sebesség
def success_curve(data, is_demo=False, out=None):
    """A futások hány %-a érte el a célt (optimum / legjobb ismert) adott kiértékelésszámig."""
    V, I = data["variants"], data["instances"]
    vs = main_variants(data, False)
    grid = _grid(data)
    ids = inst_ids(data)
    fig, axes = plt.subplots(1, len(ids), figsize=(10.5, 3.1), squeeze=False, sharey=True)
    fig.subplots_adjust(left=.07, right=.99, top=.74, bottom=.28, wspace=.08)
    for ax, iid in zip(axes[0], ids):
        t = sb.target_of(I[iid])
        for v in vs:
            rs = sb.runs_of(data, v, iid)
            if not rs:
                continue
            e = np.array([x if (x := sb.evals_to_target(r, t)) is not None else np.inf for r in rs])
            ax.step(grid, 100 * (e[None, :] <= grid[:, None]).mean(1), where="post",
                    color=color_of(data, v), lw=2)
        ax.set(ylim=(-3, 103), xlabel="kiértékelések")
        ax.set_title(f"n = {I[iid]['n']}", loc="left")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x/1000:g}k"))
    axes[0][0].set_ylabel("célt elért futások (%)")
    _legend(fig, data, vs, y=.06)
    _header(fig, "Sikerarány", "A futások hány százaléka érte el az optimumot (n = 25: a legjobb ismertet) "
                               "adott kiértékelésszámig")
    stamp(fig, is_demo)
    return _save(fig, out, "sikerarany.png")


def all_figures(data, is_demo, out="results/abrak"):
    """Minden C-ábra egy hívással (a notebook és a jelentés is ezt használja)."""
    figs = {"gorbek": curves(data, is_demo, out), "diverzitas": diversity(data, is_demo, out),
            "boxplot": boxplot(data, is_demo, out), "sikerarany": success_curve(data, is_demo, out),
            "ablacio": ablation(data, is_demo, out), "parameterek": sweep(data, is_demo, out)}
    figs = {k: f for k, f in figs.items() if f is not None}
    for iid in inst_ids(data):
        figs[f"gantt_{iid}"] = gantt(data, iid, is_demo, out)
    return figs
