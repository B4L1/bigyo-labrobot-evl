"""C4 – offline HTML dashboard a runs.json naplóból (egyetlen fájl, internet nélkül fut).

C szerep (Csiki Balázs). Használat:
    from src.dashboard_c import write_dashboard
    write_dashboard(DATA, is_demo, "dashboard/index.html")
    open_dashboard("dashboard/index.html")      # notebookban beágyazza, különben böngészőben nyitja

Parancssorból (újragenerálja a runs.json-ból és megnyitja):
    python -m src.dashboard_c
"""
import html as _html
import json
import os
import sys

import numpy as np

from . import stats_b as sb
from .plots_c import color_of, inst_ids, label_of, main_variants, on_grid, short_label, sweep_groups

GRID_POINTS = 120


VIEW_LABELS = {"main": "Fő összevetés", "ablation": "Abláció", "alpha_sweep": "α-söprés", "memory_sweep": "W-söprés"}


def views(data):
    """Nézetek: fő (GA, EVL, véletlen), abláció (alapok + ablált), söprések. A színek nézetenként."""
    V = data["variants"]
    mains = main_variants(data, False)
    out = [("main", main_variants(data, True))]
    abl = [v for v in V if V[v].get("group") == "ablation"]
    if abl:
        out.append(("ablation", mains + abl))
    for g, vs in sweep_groups(data).items():
        out.append((g, vs))
    res = []
    for g, vs in out:
        def cols(v, dark):
            if g.endswith("_sweep") and V[v].get("group") != g:
                return _sweep_mid(data, g, dark)
            return color_of(data, v, dark)
        res.append({"id": g, "label": VIEW_LABELS.get(g, g),
                    "vars": [{"v": v, "color": cols(v, False), "color_dark": cols(v, True)} for v in vs]})
    return res


def _sweep_mid(data, g, dark):
    from .plots_c import SWEEP_RAMP, SWEEP_RAMP_DARK
    vs = sweep_groups(data)[g]
    base = next(v for v in vs if data["variants"][v].get("group") == "main")
    ramp = SWEEP_RAMP_DARK if dark else SWEEP_RAMP
    return ramp[min(vs.index(base), len(ramp) - 1)]


def payload(data, is_demo):
    V, I, R = data["variants"], data["instances"], data["runs"]
    budget = data["meta"]["budget_evals"]
    grid = np.linspace(min(r["history"]["evals"][0] for r in R), budget, GRID_POINTS)
    out = {"demo": bool(is_demo), "budget": budget, "grid": [int(g) for g in grid],
           "note": data["meta"].get("notes", ""), "instances": {}, "variants": {}, "agg": {}, "runs": {}}
    for v in V:
        out["variants"][v] = {"label": label_of(data, v), "algo": V[v]["algo"],
                              "group": V[v].get("group", "main"), "color": color_of(data, v),
                              "short": short_label(data, v),
                              "color_dark": color_of(data, v, dark=True)}
    out["views"] = views(data)
    for iid in inst_ids(data):
        J = I[iid]
        t = sb.target_of(J)
        out["instances"][iid] = {"n": J["n"], "P": J["P"], "D": J["D"], "W": J["W"],
                                 "edd_order": J["edd_order"], "edd_cost": J["edd_cost"], "target": t,
                                 "kind": "DP-optimum" if J.get("optimum") is not None else "legjobb ismert"}
        out["agg"][iid], out["runs"][iid] = {}, {}
        for v in V:
            rs = sb.runs_of(data, v, iid)
            if not rs:
                continue
            Y = np.array([on_grid(r, "best_so_far", grid) for r in rs])
            M = np.array([on_grid(r, "mean", grid) for r in rs])
            q1, med, q3 = np.nanpercentile(Y, [25, 50, 75], 0)
            rnd = lambda a: [None if np.isnan(x) else round(float(x), 1) for x in a]
            out["agg"][iid][v] = {"med": rnd(med), "q1": rnd(q1), "q3": rnd(q3),
                                  "mean": rnd(np.nanmedian(M, 0)) if V[v]["algo"] != "RANDOM" else None}
            out["runs"][iid][v] = [{"seed": r["seed"], "final": r["final"], "solution": r["solution"],
                                    "ett": sb.evals_to_target(r, t), "bsf": rnd(Y[k])}
                                   for k, r in enumerate(rs)]
    return out


def write_dashboard(data, is_demo, path="dashboard/index.html"):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    js = json.dumps(payload(data, is_demo), ensure_ascii=False, separators=(",", ":"))
    html = TEMPLATE.replace("/*__DATA__*/null", js.replace("</", "<\\/"))
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return path


def _in_notebook():
    try:
        return get_ipython().__class__.__name__ in ("ZMQInteractiveShell", "Shell")  # noqa: F821
    except NameError:
        return False


def open_dashboard(path="dashboard/index.html", height=1750):
    """Megnyitja a dashboardot: Colabban/Jupyterben beágyazva (izolált iframe), különben a böngészőben."""
    path = os.path.abspath(path)
    if _in_notebook():
        from IPython.display import display
        with open(path, encoding="utf-8") as f:
            doc = _html.escape(f.read(), quote=True)
        display({"text/html": f'<iframe srcdoc="{doc}" style="width:100%;height:{height}px;border:1px solid #d4dedb;'
                     f'border-radius:12px" title="Laborrobot-ütemező dashboard"></iframe>'}, raw=True)
        print("Fájl:", path, "(önálló megnyitás: dupla kattintás a böngészőben, internet nem kell)")
    else:
        import webbrowser
        webbrowser.open("file://" + path)
        print("Megnyitva a böngészőben:", path)
    return path


def main(results_dir="results", path="dashboard/index.html"):
    from .plots_c import load_data
    data, is_demo = load_data(results_dir)
    write_dashboard(data, is_demo, path)
    open_dashboard(path)


if __name__ == "__main__":
    main(*sys.argv[1:3])


TEMPLATE = r"""<!doctype html>
<html lang="hu"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>Laborrobot-ütemező eredmények</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap">
<style>
/* Elrendezés: műszerpult. Sötét fejléc-sáv (a robot kezelőpanelje) a példányválasztóval,
   alatta mérőszám-csempék, majd a Gantt teljes szélességben, végül görbék és eloszlások két oszlopban. */
:root {
  --bg: #eef2f1; --surface: #ffffff; --surface-2: #f5f8f7; --ink: #142229; --ink-2: #56666e; --ink-3: #8a989d;
  --line: #dde4e2; --line-2: #c9d3d1;
  --band: #0f2a33; --band-2: #17404c; --band-ink: #e8f1f2; --band-ink-2: #9fbcc2; --band-accent: #5fd0c0;
  --ga: #2a64d6; --evl: #e2702a; --abl: #0fa889; --rnd: #8b979d;
  --late: #d43f52; --late-ink: #ffffff; --ontime: #c7d8f7; --ontime-ink: #1b3c80;
  --opt: #142229; --edd: #8b5e3c;
  --warn: #d43f52; --warn-bg: #fdeef0; --warn-ink: #8c1d2c;
  --shadow: 0 1px 2px rgba(20,34,41,.06), 0 4px 16px rgba(20,34,41,.05);
  --sans: "IBM Plex Sans", "Segoe UI", system-ui, -apple-system, Roboto, Arial, sans-serif;
  --mono: "IBM Plex Mono", ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #0b1418; --surface: #121e23; --surface-2: #16242a; --ink: #e5eef0; --ink-2: #9aabb1; --ink-3: #6c7d83;
  --line: #22333a; --line-2: #2d434b;
  --band: #08191f; --band-2: #12313b; --band-ink: #e5eef0; --band-ink-2: #8fb0b7; --band-accent: #5fd0c0;
  --ga: #5b8ff0; --evl: #e2702a; --abl: #16b394; --rnd: #8d9aa0;
  --late: #ef5d70; --late-ink: #1a0a0d; --ontime: #24447f; --ontime-ink: #dbe6fb;
  --opt: #e5eef0; --edd: #c79a74;
  --warn: #ef5d70; --warn-bg: #2a1217; --warn-ink: #ffc2ca;
  --shadow: 0 1px 2px rgba(0,0,0,.3), 0 4px 16px rgba(0,0,0,.25); color-scheme: dark } }
:root[data-theme="dark"] {
  --bg: #0b1418; --surface: #121e23; --surface-2: #16242a; --ink: #e5eef0; --ink-2: #9aabb1; --ink-3: #6c7d83;
  --line: #22333a; --line-2: #2d434b;
  --band: #08191f; --band-2: #12313b; --band-ink: #e5eef0; --band-ink-2: #8fb0b7; --band-accent: #5fd0c0;
  --ga: #5b8ff0; --evl: #e2702a; --abl: #16b394; --rnd: #8d9aa0;
  --late: #ef5d70; --late-ink: #1a0a0d; --ontime: #24447f; --ontime-ink: #dbe6fb;
  --opt: #e5eef0; --edd: #c79a74;
  --warn: #ef5d70; --warn-bg: #2a1217; --warn-ink: #ffc2ca;
  --shadow: 0 1px 2px rgba(0,0,0,.3), 0 4px 16px rgba(0,0,0,.25); color-scheme: dark }

* { box-sizing: border-box }
body { margin: 0; background: var(--bg); color: var(--ink); font: 14px/1.5 var(--sans); -webkit-font-smoothing: antialiased }
.wrap { max-width: 1240px; margin: 0 auto; padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)) }
.mono, .num { font-family: var(--mono); font-variant-numeric: tabular-nums }

/* fejléc-sáv */
.band { background: var(--band); color: var(--band-ink); margin-top: calc(-1 * env(safe-area-inset-top, 0px)); padding-top: env(safe-area-inset-top, 0px) }
.band .wrap { padding-block: 28px 22px; display: grid; grid-template-columns: 1fr auto; gap: 20px 32px; align-items: end }
.kicker { font: 500 11px/1 var(--mono); letter-spacing: .14em; text-transform: uppercase; color: var(--band-accent); margin: 0 0 10px }
h1 { font-size: clamp(24px, 3.4vw, 34px); line-height: 1.1; margin: 0; font-weight: 600; letter-spacing: -.01em; text-wrap: balance }
.byline { margin: 8px 0 0; color: var(--band-ink-2); font-size: 13.5px }
.plate { display: flex; flex-direction: column; gap: 8px; align-items: flex-start }
.plate-label { font: 500 11px/1 var(--mono); letter-spacing: .12em; text-transform: uppercase; color: var(--band-ink-2) }
.sizes { display: flex; gap: 8px; flex-wrap: wrap }
.size { width: 56px; height: 56px; border-radius: 50%; border: 1.5px solid var(--band-2); background: transparent; color: var(--band-ink);
  font: 600 15px/1 var(--mono); cursor: pointer; display: grid; place-items: center; transition: background .15s, border-color .15s }
.size small { display: block; font: 500 9px/1 var(--mono); color: var(--band-ink-2); margin-bottom: 3px; letter-spacing: .06em }
.size:hover { border-color: var(--band-accent) }
.size[aria-pressed="true"] { background: var(--band-accent); border-color: var(--band-accent); color: var(--band) }
.size[aria-pressed="true"] small { color: var(--band) }
.size:focus-visible, .chip:focus-visible, .btn:focus-visible, select:focus-visible { outline: 2px solid var(--band-accent); outline-offset: 2px }


main.wrap { padding-block: 22px 48px; display: flex; flex-direction: column; gap: 18px }

/* csempék */
.tiles { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px }
.tile { background: var(--surface); border: 1px solid var(--line); border-radius: 12px; padding: 14px 16px; box-shadow: var(--shadow); min-width: 0 }
.tile .lab { font: 500 11px/1.2 var(--mono); letter-spacing: .08em; text-transform: uppercase; color: var(--ink-2); display: flex; gap: 7px; align-items: center }
.tile .val { font: 600 30px/1.1 var(--mono); margin-top: 8px; font-variant-numeric: tabular-nums }
.tile .sub { color: var(--ink-2); font-size: 12.5px; margin-top: 4px }
.gap { font: 500 12px/1 var(--mono); padding: 3px 6px; border-radius: 4px; background: var(--surface-2); color: var(--ink-2); border: 1px solid var(--line) }
.dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; flex: none }

/* szűrők */
.filters { display: flex; flex-wrap: wrap; gap: 8px; align-items: center }
.filters .plate-label { color: var(--ink-2); margin-right: 4px }
.chip { display: inline-flex; gap: 8px; align-items: center; padding: 6px 12px 6px 10px; border-radius: 999px; border: 1px solid var(--line-2);
  background: var(--surface); color: var(--ink); font: 500 13px/1 var(--sans); cursor: pointer }
.chip[aria-pressed="false"] { color: var(--ink-3); background: transparent; border-style: dashed }
.chip[aria-pressed="false"] .dot { opacity: .3 }
.spacer { flex: 1 }
.btn { font: 500 13px/1 var(--sans); color: var(--ink); background: var(--surface); border: 1px solid var(--line-2); border-radius: 8px; padding: 7px 12px; cursor: pointer }
.btn.primary { background: var(--ink); color: var(--bg); border-color: var(--ink) }
select { font: 500 13px/1.2 var(--sans); color: var(--ink); background: var(--surface); border: 1px solid var(--line-2); border-radius: 8px; padding: 6px 8px; max-width: 100% }

/* kártyák */
.grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 18px }
.card { background: var(--surface); border: 1px solid var(--line); border-radius: 14px; padding: 18px 20px 16px; box-shadow: var(--shadow); min-width: 0 }
.figtag { font: 600 10.5px/1 var(--mono); letter-spacing: .08em; text-transform: uppercase; color: var(--band); background: var(--band-accent);
  padding: 4px 8px; border-radius: 999px; white-space: nowrap }
.card-head { display: flex; gap: 12px; align-items: baseline; justify-content: space-between; flex-wrap: wrap; margin-bottom: 10px }
h2 { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; font-size: 16px; margin: 0; font-weight: 600; letter-spacing: -.005em }
.hint { color: var(--ink-2); font-size: 12.5px }
.ctrl { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; color: var(--ink-2); font-size: 12.5px }
svg { display: block; width: 100%; height: auto; overflow: visible }
svg text { fill: var(--ink-2); font: 11px var(--mono) }
svg .t-ink { fill: var(--ink) }
.legend { display: flex; gap: 16px; flex-wrap: wrap; color: var(--ink-2); font-size: 12.5px; margin-top: 8px }
.legend span { display: inline-flex; gap: 6px; align-items: center }
.sw { width: 14px; height: 10px; border-radius: 3px; display: inline-block }
table { border-collapse: collapse; width: 100%; font-size: 13px }
th, td { text-align: right; padding: 8px 8px; border-bottom: 1px solid var(--line); white-space: nowrap }
th:first-child, td:first-child { text-align: left }
th { color: var(--ink-2); font: 500 11px/1.2 var(--mono); letter-spacing: .06em; text-transform: uppercase }
td.num { font-family: var(--mono) }
.bar { height: 6px; border-radius: 3px; background: var(--surface-2); position: relative; min-width: 48px; overflow: hidden }
.bar i { position: absolute; inset: 0 auto 0 0; border-radius: 3px }
.tablewrap { overflow-x: auto }
#tip { position: fixed; pointer-events: none; background: var(--ink); color: var(--bg); border-radius: 8px; padding: 8px 10px; font-size: 12px; line-height: 1.45;
  box-shadow: 0 6px 24px rgba(0,0,0,.2); display: none; z-index: 20; max-width: 280px }
#tip b { font-weight: 600 }
#tip .dot { margin-right: 4px }
footer { color: var(--ink-3); font-size: 12px; display: flex; justify-content: space-between; gap: 12px; flex-wrap: wrap; padding-top: 6px }
@media (max-width: 860px) {
  .band .wrap { grid-template-columns: 1fr }
  .tiles { grid-template-columns: repeat(2, minmax(0, 1fr)) }
  .grid { grid-template-columns: 1fr }
  .size { width: 48px; height: 48px }
}
@media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important } }
</style></head>
<body>
<header class="band">
  <div class="wrap">
    <div>
      <p class="kicker">BIGYÓ · csapatprojekt · súlyozott késés</p>
      <h1>Laborrobot-ütemező: GA kontra EVL</h1>
      <p class="byline">Csiki Balázs · Botos Kristóf-Gábor &nbsp;·&nbsp; <span class="mono" id="meta"></span></p>
    </div>
    <div class="plate">
      <span class="plate-label">Példány (kísérletek száma)</span>
      <div class="sizes" id="sizes" role="group" aria-label="Példány"></div>
    </div>
  </div>
</header>

<main class="wrap">
  <section class="tiles" id="tiles" aria-label="Összefoglaló"></section>

  <div class="filters">
    <label class="ctrl"><span class="plate-label">Nézet</span><select id="view" aria-label="Nézet"></select></label>
    <span class="plate-label">Változatok</span>
    <div id="chips" style="display:flex;gap:8px;flex-wrap:wrap"></div>
    <span class="spacer"></span>
    <button class="btn" id="themeBtn" type="button">Téma: auto</button>
  </div>

  <section class="card">
    <div class="card-head">
      <h2><span class="figtag" data-base="C1 · Gantt-diagram" id="tagGantt"></span>Ütemezés: kiválasztott futás vs. EDD</h2>
      <div class="ctrl"><label for="runSel">Futás</label><select id="runSel"></select></div>
    </div>
    <div id="gantt" class="tablewrap"></div>
    <div class="legend">
      <span><i class="sw" style="background:var(--ontime)"></i>időben kész</span>
      <span><i class="sw" style="background:var(--late)"></i>késik</span>
      <span><svg width="12" height="10" viewBox="0 0 12 10" style="width:12px"><path d="M1 1h10L6 9z" fill="var(--ink)"/></svg>a késő feladat határideje</span>
      <span class="hint">Vidd az egeret egy feladatra a részletekért.</span>
    </div>
  </section>

  <div class="grid">
    <section class="card">
      <div class="card-head"><h2><span class="figtag" data-base="C2 · Tanulási görbe" id="tagCurve"></span>Tanulási görbe</h2><span class="hint">legjobb eddig · medián + IQR · 30 futás</span></div>
      <div id="curves"></div><p class="hint" id="curvesNote" style="margin:6px 0 0"></p>
    </section>
    <section class="card">
      <div class="card-head"><h2><span class="figtag" data-base="C2 · Visszajátszás" id="tagReplay"></span>Visszajátszás</h2>
        <div class="ctrl"><button class="btn primary" id="playBtn" type="button">▶ Lejátszás</button></div></div>
      <div id="replay"></div>
      <div class="hint" id="playInfo" style="margin-top:6px"></div>
    </section>
    <section class="card">
      <div class="card-head"><h2><span class="figtag" data-base="C3 · Boxplot" id="tagBox"></span>Végső költség</h2><span class="hint">egy pont = egy futás · kattints a Gantt-hoz</span></div>
      <div id="box"></div>
    </section>
    <section class="card">
      <div class="card-head"><h2><span class="figtag" data-base="B8 · Táblázat" id="tagTbl"></span>Összesítés</h2><span class="hint">kisebb = jobb</span></div>
      <div class="tablewrap"><table id="tbl"></table></div>
    </section>
  </div>
  <footer><span>Forrás: <span class="mono">results/runs.json</span> (v1.0), a C notebook generálja.</span><span id="foot"></span></footer>
</main>
<div id="tip" role="status"></div>
<script>
const DATA = /*__DATA__*/null;
const $ = s => document.querySelector(s);
const NS = "http://www.w3.org/2000/svg";
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const IDS = Object.keys(DATA.instances);
const VIEWS = DATA.views || [{id: "main", label: "Összes", vars: Object.keys(DATA.variants).map(v => ({v, color: DATA.variants[v].color, color_dark: DATA.variants[v].color_dark}))}];
let viewIx = 0; try { viewIx = Math.max(0, VIEWS.findIndex(w => w.id === localStorage.getItem("view"))); } catch (e) {}
const viewVars = () => VIEWS[viewIx].vars.map(x => x.v);
const S = {inst: IDS.find(i => DATA.instances[i].n === 20) || IDS[IDS.length - 1], vars: new Set(viewVars()), run: null};
const isDark = () => { const t = document.documentElement.getAttribute("data-theme");
  return t ? t === "dark" : matchMedia("(prefers-color-scheme: dark)").matches; };
const col = v => { const x = VIEWS[viewIx].vars.find(y => y.v === v) || DATA.variants[v]; return isDark() ? x.color_dark : x.color; };
const ordered = () => viewVars().filter(v => S.vars.has(v));
const isRnd = v => DATA.variants[v].algo === "RANDOM";
$("#meta").textContent = `${DATA.budget.toLocaleString("hu-HU")} kiértékelés / futás`;

function el(tag, attrs = {}, parent) { const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; }
function svg(w, h, label) { return el("svg", {viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": label}); }
const tip = $("#tip");
function showTip(ev, html) { tip.innerHTML = html; tip.style.display = "block";
  const r = tip.getBoundingClientRect(); let x = ev.clientX + 14, y = ev.clientY + 14;
  if (x + r.width > innerWidth - 8) x = ev.clientX - r.width - 14; if (y + r.height > innerHeight - 8) y = ev.clientY - r.height - 14;
  tip.style.left = x + "px"; tip.style.top = y + "px"; }
function hideTip() { tip.style.display = "none"; }
const fmt = x => x == null || Number.isNaN(x) ? "–" : (Math.round(x * 10) / 10).toLocaleString("hu-HU");
const median = a => { const s = [...a].sort((x, y) => x - y), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
const pct = (a, p) => { const s = [...a].sort((x, y) => x - y), i = (s.length - 1) * p, lo = Math.floor(i);
  return s[lo] + (s[Math.ceil(i)] - s[lo]) * (i - lo); };
const gapPct = (v, t) => t ? (v - t) / t * 100 : 0;
const gapTxt = (v, t) => { const g = gapPct(v, t); return Math.abs(g) < .05 ? "= cél" : `+${fmt(g)}%`; };
function niceTicks(lo, hi, n = 5) { const step0 = (hi - lo) / n, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => s >= step0); const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(6)); return out; }
function schedule(order, I) { let t = 0; return order.map(j => { const st = t; t += I.P[j];
  const late = Math.max(0, t - I.D[j]); return {job: j, start: st, end: t, late, w: I.W[j] * late}; }); }

// ---------- fejléc + szűrők
function buildSizes() { const box = $("#sizes"); box.innerHTML = "";
  for (const iid of IDS) { const b = document.createElement("button"); b.className = "size"; b.type = "button";
    b.innerHTML = `<span><small>n</small>${DATA.instances[iid].n}</span>`; b.title = iid; b.setAttribute("aria-pressed", iid === S.inst);
    b.setAttribute("aria-label", `${DATA.instances[iid].n} feladatos példány (${iid})`);
    b.onclick = () => { S.inst = iid; S.run = null; render(); }; box.appendChild(b); } }
const VIEW_TAG = {main: "", ablation: "B7 abláció", alpha_sweep: "A5 α-söprés", memory_sweep: "A5 W-söprés"};
function drawTags() { document.querySelectorAll(".figtag").forEach(e => {
  const x = VIEW_TAG[VIEWS[viewIx].id], b = e.dataset.base; e.textContent = x && !b.startsWith("C1") && !b.startsWith("B8") ? `${b} · ${x}` : b; }); }
function buildViews() { const sel = $("#view"); if (sel.options.length) { sel.value = viewIx; return; }
  VIEWS.forEach((w, k) => { const o = document.createElement("option"); o.value = k; o.textContent = w.label; sel.appendChild(o); });
  sel.value = viewIx; sel.parentElement.hidden = VIEWS.length < 2;
  sel.onchange = () => { viewIx = +sel.value; S.vars = new Set(viewVars()); S.run = null;
    try { localStorage.setItem("view", VIEWS[viewIx].id); } catch (e) {} render(); }; }
function buildChips() { const box = $("#chips"); box.innerHTML = "";
  for (const v of viewVars()) { const V = DATA.variants[v], b = document.createElement("button");
    b.className = "chip"; b.type = "button"; b.setAttribute("aria-pressed", S.vars.has(v));
    b.innerHTML = `<i class="dot" style="background:${col(v)}"></i>${V.label}`;
    b.onclick = () => { S.vars.has(v) ? S.vars.delete(v) : S.vars.add(v); render(); }; box.appendChild(b); } }

// ---------- csempék
function drawTiles() { const I = DATA.instances[S.inst], R = DATA.runs[S.inst];
  const best = v => R[v] ? Math.min(...R[v].map(r => r.final)) : null;
  const med = v => R[v] ? median(R[v].map(r => r.final)) : null;
  const hits = v => R[v] ? `${R[v].filter(r => r.ett != null).length}/${R[v].length}` : "–";
  const ga = Object.keys(DATA.variants).find(v => DATA.variants[v].algo === "GA" && DATA.variants[v].group === "main");
  const evl = Object.keys(DATA.variants).find(v => DATA.variants[v].algo === "EVL" && DATA.variants[v].group === "main");
  const tile = (lab, dot, val, sub) => `<div class="tile"><div class="lab">${dot ? `<i class="dot" style="background:${dot}"></i>` : ""}${lab}</div>
    <div class="val">${val}</div><div class="sub">${sub}</div></div>`;
  $("#tiles").innerHTML =
    tile(I.kind, "", fmt(I.target), I.kind === "DP-optimum" ? "bitmaszkos DP, pontos" : "a futások legjobbja (nincs DP)") +
    (ga ? tile("GA medián", col(ga), fmt(med(ga)), `<span class="gap">${gapTxt(med(ga), I.target)}</span> &nbsp;célt elérte ${hits(ga)}`) : "") +
    (evl ? tile("EVL medián", col(evl), fmt(med(evl)), `<span class="gap">${gapTxt(med(evl), I.target)}</span> &nbsp;célt elérte ${hits(evl)}`) : "") +
    tile("EDD-heurisztika", css("--edd"), fmt(I.edd_cost), `<span class="gap">${gapTxt(I.edd_cost, I.target)}</span> &nbsp;határidő szerinti sorrend`);
}

// ---------- futásválasztó
function eaRuns() { const out = []; const R = DATA.runs[S.inst];
  for (const v of viewVars()) if (R[v] && !isRnd(v)) R[v].forEach(r => out.push({v, ...r}));
  return out.sort((a, b) => a.final - b.final || a.seed - b.seed); }
function buildRunSel() { const sel = $("#runSel"); const runs = eaRuns(); sel.innerHTML = "";
  runs.forEach((r, k) => { const o = document.createElement("option"); o.value = k;
    o.textContent = `${DATA.variants[r.v].short} · seed ${r.seed} · költség ${fmt(r.final)}${k === 0 ? " (legjobb)" : ""}`; sel.appendChild(o); });
  if (!S.run) S.run = runs[0];
  sel.value = runs.findIndex(r => r.v === S.run.v && r.seed === S.run.seed);
  sel.onchange = () => { S.run = runs[+sel.value]; drawGantt(); drawReplay(false); }; }

function wrapLabel(txt, max) { const out = []; let cur = "";
  for (const w of txt.split(" ")) { if (cur && (cur + " " + w).length > max) { out.push(cur); cur = w; } else cur = cur ? cur + " " + w : w; }
  if (cur) out.push(cur); return out.slice(0, 3); }
// ---------- Gantt
function drawGantt() { const I = DATA.instances[S.inst], total = I.P.reduce((a, b) => a + b, 0);
  const rows = [[`${DATA.variants[S.run.v].short} · seed ${S.run.seed}`, S.run.solution, col(S.run.v)], ["EDD · határidő szerint", I.edd_order, css("--edd")]];
  const W = 1180, L = 220, rowH = 66, top = 14, H = rows.length * rowH + top + 30;
  const sx = x => L + x / total * (W - L - 4);
  const s = svg(W, H, "Gantt-diagram");
  for (const t of niceTicks(0, total, 10)) { el("line", {x1: sx(t), x2: sx(t), y1: top - 6, y2: H - 26, stroke: css("--line"), "stroke-width": 1}, s);
    el("text", {x: sx(t), y: H - 8, "text-anchor": "middle"}, s).textContent = t; }
  rows.forEach(([name, order, c], k) => { const y = top + k * rowH + 12, sch = schedule(order, I);
    const cost = sch.reduce((a, r) => a + r.w, 0), nl = sch.filter(r => r.late).length;
    el("rect", {x: 0, y: y + 1, width: 4, height: 34, rx: 2, fill: c}, s);
    el("text", {x: 12, y: y + 14, class: "t-ink", style: "font: 600 14px var(--sans)"}, s).textContent = name;
    el("text", {x: 12, y: y + 32}, s).textContent = `költség ${fmt(cost)} · ${nl} késik`;
    sch.forEach(r => { const x0 = sx(r.start), x1 = sx(r.end), g = el("g", {style: "cursor:default"}, s);
      el("rect", {x: x0 + 1.5, y, width: Math.max(1, x1 - x0 - 3), height: 36, rx: 6, fill: r.late ? css("--late") : css("--ontime")}, g);
      if (x1 - x0 > 20) el("text", {x: (x0 + x1) / 2, y: y + 23, "text-anchor": "middle", style: `font:600 12px var(--mono);fill:${r.late ? css("--late-ink") : css("--ontime-ink")}`}, g).textContent = r.job;
      if (r.late) { const d = sx(I.D[r.job]); el("path", {d: `M${d - 5} ${y - 11}h10l-5 8z`, fill: css("--ink")}, g); }
      g.addEventListener("mousemove", e => showTip(e, `<b>Feladat ${r.job}</b><br>idő ${r.start}–${r.end} &nbsp;(p = ${I.P[r.job]})<br>határidő ${I.D[r.job]} · súly ${I.W[r.job]}<br>${r.late ? `késés ${r.late} × ${I.W[r.job]} = <b>${r.w}</b>` : "időben kész"}`));
      g.addEventListener("mouseleave", hideTip); }); });
  s.style.minWidth = "860px";
  $("#gantt").replaceChildren(s); }

// ---------- vonaldiagram
function lineChart(host, series, label) {
  const W = host.clientWidth && host.clientWidth < 500 ? 400 : 560, H = 310, L = 46, R = 70, T = 12, B = 34, g = DATA.grid, I = DATA.instances[S.inst];
  const ys = series.flatMap(se => [...(se.q3 || se.y)]).filter(v => v != null);
  const early = series.map(se => se.y[Math.floor(g.length / 10)]).filter(v => v != null);
  const yMax0 = Math.max(I.edd_cost, ...early) * 1.08, yMin0 = I.target - .06 * (yMax0 - I.target);
  const ticks = niceTicks(yMin0, yMax0, 5), yMin = Math.min(yMin0, ticks[0]), yMax = yMax0;
  const sx = x => L + (x - g[0]) / (DATA.budget - g[0]) * (W - L - R);
  const sy = y => T + (1 - (Math.min(Math.max(y, yMin), yMax) - yMin) / (yMax - yMin)) * (H - T - B);
  const s = svg(W, H, label);
  const cp = el("clipPath", {id: host.id + "-clip"}, el("defs", {}, s)); el("rect", {x: L, y: T, width: W - L - R, height: H - T - B}, cp);
  for (const v of ticks) { if (v < yMin || v > yMax) continue; const y = sy(v);
    el("line", {x1: L, x2: W - R, y1: y, y2: y, stroke: css("--line")}, s);
    el("text", {x: L - 8, y: y + 4, "text-anchor": "end"}, s).textContent = v.toLocaleString("hu-HU"); }
  for (const v of niceTicks(0, DATA.budget, 4)) el("text", {x: sx(Math.max(v, g[0])), y: H - B + 18, "text-anchor": "middle"}, s).textContent = v ? `${v / 1000}k` : "0";
  el("text", {x: (L + W - R) / 2, y: H - 2, "text-anchor": "middle"}, s).textContent = "fitneszkiértékelés";
  const ref = (v, lab, dash, c) => { if (v > yMax) return; const y = sy(v);
    el("line", {x1: L, x2: W - R, y1: y, y2: y, "stroke-dasharray": dash, stroke: c}, s);
    el("text", {x: W - R + 6, y: y + 4, style: `fill:${c}`}, s).textContent = `${lab} ${fmt(v)}`; };
  ref(I.target, I.kind === "DP-optimum" ? "opt." : "ism.", "5 4", css("--opt")); ref(I.edd_cost, "EDD", "1.5 3", css("--edd"));
  const P = (arr, n) => { let d = "", on = false; arr.slice(0, n).forEach((v, i) => { if (v == null) { on = false; return; }
    d += `${on ? "L" : "M"}${sx(g[i]).toFixed(1)},${sy(v).toFixed(1)}`; on = true; }); return d; };
  const plot = el("g", {"clip-path": `url(#${host.id}-clip)`}, s);
  series.forEach(se => { const n = se.n ?? g.length;
    if (se.q1) { const up = se.q3.slice(0, n).map((v, i) => `${sx(g[i]).toFixed(1)},${sy(v).toFixed(1)}`);
      const lo = se.q1.slice(0, n).map((v, i) => `${sx(g[i]).toFixed(1)},${sy(v).toFixed(1)}`).reverse();
      el("polygon", {points: up.concat(lo).join(" "), fill: se.color, opacity: .14}, plot); }
    if (se.mean) el("path", {d: P(se.mean, n), fill: "none", stroke: se.color, "stroke-width": 1, "stroke-dasharray": "1.5 2.5", opacity: .8}, plot);
    el("path", {d: P(se.y, n), fill: "none", stroke: se.color, "stroke-width": se.thin ? 1.5 : 2.4, "stroke-linejoin": "round", "stroke-linecap": "round",
      "stroke-dasharray": se.dash || "", opacity: se.thin ? .7 : 1}, plot);
    const li = Math.min(n, g.length) - 1; if (!se.thin && se.y[li] != null) el("circle", {cx: sx(g[li]), cy: sy(se.y[li]), r: 4.5, fill: se.color, stroke: css("--surface"), "stroke-width": 2}, s); });
  const cross = el("line", {y1: T, y2: H - B, stroke: css("--ink-3"), "stroke-dasharray": "2 3", style: "display:none"}, s);
  const hit = el("rect", {x: L, y: T, width: W - L - R, height: H - T - B, fill: "transparent"}, s);
  hit.addEventListener("mousemove", e => { const r = s.getBoundingClientRect(), x = (e.clientX - r.left) / r.width * W;
    let i = Math.round((x - L) / (W - L - R) * (g.length - 1)); i = Math.max(0, Math.min(g.length - 1, i));
    cross.setAttribute("x1", sx(g[i])); cross.setAttribute("x2", sx(g[i])); cross.style.display = "";
    showTip(e, `<b>${g[i].toLocaleString("hu-HU")} kiértékelés</b><br>` + series.filter(se => i < (se.n ?? g.length)).map(se =>
      `<i class="dot" style="background:${se.color}"></i>${se.name}: <b>${fmt(se.y[i])}</b>${se.q1 ? ` <span style="opacity:.7">(IQR ${fmt(se.q1[i])}–${fmt(se.q3[i])})</span>` : ""}`).join("<br>")); });
  hit.addEventListener("mouseleave", () => { cross.style.display = "none"; hideTip(); });
  host.replaceChildren(s); }
function drawCurves() { const A = DATA.agg[S.inst], vs = ordered().filter(v => A[v]), few = vs.length <= 3;
  $("#curvesNote").textContent = few ? "pontozott: populációs átlag" : "az átlaggörbék 3-nál több változatnál rejtve";
  lineChart($("#curves"), vs.map(v => ({name: DATA.variants[v].short, color: col(v),
    y: A[v].med, q1: A[v].q1, q3: A[v].q3, mean: few ? A[v].mean : null, dash: isRnd(v) ? "6 4" : ""})), "Tanulási görbe"); }
let timer = null;
function drawReplay(play) { clearInterval(timer); const g = DATA.grid, r = S.run, V = DATA.variants[r.v];
  const base = {name: `${V.short} seed ${r.seed}`, color: col(r.v), y: r.bsf};
  const med = {name: `${V.short} medián`, color: css("--ink-3"), y: DATA.agg[S.inst][r.v].med, thin: true, dash: "4 3"};
  const info = () => `végső költség <b class="mono">${fmt(r.final)}</b> · ` + (r.ett != null ? `célt elérte ${r.ett.toLocaleString("hu-HU")} kiértékelésnél` : "a célt nem érte el");
  if (!play) { lineChart($("#replay"), [med, base], "Visszajátszás"); $("#playInfo").innerHTML = info(); $("#playBtn").textContent = "▶ Lejátszás"; return; }
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) { drawReplay(false); return; }
  $("#playBtn").textContent = "■ Leállítás"; let n = 1;
  timer = setInterval(() => { n += 2; const i = Math.min(n, g.length) - 1; lineChart($("#replay"), [med, {...base, n}], "Visszajátszás");
    $("#playInfo").innerHTML = `<span class="mono">${g[i].toLocaleString("hu-HU")}</span> kiértékelés · legjobb eddig <b class="mono">${fmt(r.bsf[i])}</b>`;
    if (n >= g.length) drawReplay(false); }, 40); }
$("#playBtn").onclick = () => timer && $("#playBtn").textContent.startsWith("■") ? drawReplay(false) : drawReplay(true);

// ---------- eloszlás
function drawBox() { const I = DATA.instances[S.inst], R = DATA.runs[S.inst];
  const vs = ordered().filter(v => R[v]);
  const W = $("#box").clientWidth && $("#box").clientWidth < 500 ? 400 : 560, H = 324, L = 46, B = 54, T = 12, Rm = 70;
  const all = vs.flatMap(v => R[v].map(r => r.final)); if (!all.length) { $("#box").innerHTML = '<p class="hint">Válassz legalább egy változatot.</p>'; return; }
  const yMax = Math.max(...all) + (Math.max(...all) - I.target) * .08 + 1, yMin = Math.min(I.target, ...all) - (yMax - I.target) * .04;
  const sy = y => T + (1 - (y - yMin) / (yMax - yMin)) * (H - T - B), bw = (W - L - Rm) / vs.length;
  const s = svg(W, H, "Végső költség eloszlása");
  for (const v of niceTicks(yMin, yMax, 5)) { if (v < yMin) continue; const y = sy(v);
    el("line", {x1: L, x2: W - Rm, y1: y, y2: y, stroke: css("--line")}, s);
    el("text", {x: L - 8, y: y + 4, "text-anchor": "end"}, s).textContent = v.toLocaleString("hu-HU"); }
  const ref = (v, lab, dash, c) => { if (v > yMax) return; const y = sy(v);
    el("line", {x1: L, x2: W - Rm, y1: y, y2: y, "stroke-dasharray": dash, stroke: c}, s);
    el("text", {x: W - Rm + 6, y: y + 4, style: `fill:${c}`}, s).textContent = `${lab} ${fmt(v)}`; };
  ref(I.target, I.kind === "DP-optimum" ? "opt." : "ism.", "5 4", css("--opt")); ref(I.edd_cost, "EDD", "1.5 3", css("--edd"));
  vs.forEach((v, k) => { const f = R[v].map(r => r.final), cx = L + bw * (k + .5), c = col(v);
    const q1 = pct(f, .25), q3 = pct(f, .75), md = median(f), w = Math.min(64, bw * .5);
    el("rect", {x: cx - w / 2, y: sy(q3), width: w, height: Math.max(2, sy(q1) - sy(q3)), rx: 6, fill: c, opacity: .16}, s);
    el("line", {x1: cx - w / 2, x2: cx + w / 2, y1: sy(md), y2: sy(md), stroke: c, "stroke-width": 3, "stroke-linecap": "round"}, s);
    R[v].forEach((r, i) => { const jit = ((i * 7919) % 101) / 100 - .5;
      const dot = el("circle", {cx: cx + jit * w * .9, cy: sy(r.final), r: 3.6, fill: c, stroke: css("--surface"), "stroke-width": 1.2,
        style: isRnd(v) ? "cursor:default" : "cursor:pointer", opacity: .9}, s);
      dot.addEventListener("mousemove", e => showTip(e, `<i class="dot" style="background:${c}"></i>${DATA.variants[v].short} · seed ${r.seed}<br>költség <b>${fmt(r.final)}</b> (${gapTxt(r.final, I.target)})${isRnd(v) ? "" : "<br>kattints: Gantt + visszajátszás"}`));
      dot.addEventListener("mouseleave", hideTip);
      if (!isRnd(v)) dot.addEventListener("click", () => { S.run = {v, ...r}; buildRunSel(); drawGantt(); drawReplay(false);
        $("#gantt").scrollIntoView({behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "center"}); }); });
    const t = el("text", {x: cx, y: H - B + 20, "text-anchor": "middle", class: "t-ink", style: "font:500 12px var(--sans)"}, s);
    wrapLabel(DATA.variants[v].short, Math.max(6, Math.floor(bw / 7))).forEach((ln, i) => {
      const ts = el("tspan", {x: cx, dy: i ? 14 : 0}, t); ts.textContent = ln; }); });
  $("#box").replaceChildren(s); }

function drawTable() { const I = DATA.instances[S.inst], R = DATA.runs[S.inst];
  const rows = viewVars().filter(v => R[v]).map(v => { const f = R[v].map(r => r.final);
    return {v, med: median(f), iqr: pct(f, .75) - pct(f, .25), best: Math.min(...f), hit: R[v].filter(r => r.ett != null).length, n: f.length, edd: f.filter(x => x < I.edd_cost).length}; });
  const gmax = Math.max(...rows.map(r => gapPct(r.med, I.target)), 1);
  let h = "<thead><tr><th>változat</th><th>medián</th><th style='text-align:left'>eltérés</th><th>IQR</th><th>cél</th><th>&lt; EDD</th></tr></thead><tbody>";
  for (const r of rows) { const g = gapPct(r.med, I.target);
    h += `<tr><td><i class="dot" style="background:${col(r.v)};margin-right:8px"></i>${DATA.variants[r.v].short}</td><td class="num">${fmt(r.med)}</td>
      <td><div style="display:flex;gap:8px;align-items:center"><div class="bar" style="flex:1"><i style="width:${Math.max(2, g / gmax * 100)}%;background:${col(r.v)}"></i></div><span class="num" style="min-width:52px;text-align:right">${gapTxt(r.med, I.target)}</span></div></td>
      <td class="num">${fmt(r.iqr)}</td><td class="num">${r.hit}/${r.n}</td><td class="num">${r.edd}/${r.n}</td></tr>`; }
  $("#tbl").innerHTML = h + "</tbody>"; }

function render() { buildSizes(); buildViews(); drawTags(); buildChips(); drawTiles(); buildRunSel(); drawGantt(); drawCurves(); drawReplay(false); drawBox(); drawTable();
  $("#foot").textContent = `${S.inst} · ${DATA.instances[S.inst].n} feladat`; }
const themes = ["auto", "light", "dark"]; let th = 0;
try { th = Math.max(0, themes.indexOf(localStorage.getItem("theme") || "auto")); } catch (e) {}
function applyTheme() { const t = themes[th]; if (t === "auto") document.documentElement.removeAttribute("data-theme");
  else document.documentElement.setAttribute("data-theme", t); $("#themeBtn").textContent = "Téma: " + {auto: "auto", light: "világos", dark: "sötét"}[t];
  try { localStorage.setItem("theme", t); } catch (e) {} }
$("#themeBtn").onclick = () => { th = (th + 1) % 3; applyTheme(); render(); };
matchMedia("(prefers-color-scheme: dark)").addEventListener?.("change", () => render());
let rz; addEventListener("resize", () => { clearTimeout(rz); rz = setTimeout(() => { drawCurves(); drawReplay(false); drawBox(); }, 150); });
applyTheme(); render();
</script>
</body></html>
"""
