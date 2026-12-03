# Laborrobot-ütemező virtuális vesztessel (EVL)

BIGYÓ csapatprojekt – Csiki Balázs, Botos Kristóf-Gábor.

Súlyozott késés minimalizálása laborrobot-ütemezési feladaton: klasszikus GA (PMX + csere) vs. EVL.

| Szerep | Ki | Mit |
|---|---|---|
| A – algoritmus | Botos Kristóf-Gábor | GA és EVL, operátorok, paraméterkísérletek |
| B – példányok, optimum, statisztika | Csiki Balázs | generátor, bitmaszkos DP optimum, EDD/véletlen alapvonal, hipotézistesztek |
| C – ábrák, jelentés | Csiki Balázs | Gantt, konvergenciagörbék, boxplotok, jelentés, előadás |

## Tartalom

- `notebook.ipynb` – **a csapatprojekt egyetlen notebookja** (A+B+C: példányok, DP optimum, GA, EVL, kísérlet, statisztika, `EXPECTED`, ábrák, dashboard), valódi adaton lefuttatva
- `problem.py` – közös költségfüggvény és példányok (`from problem import cost`)
- `src/` – a B szerep modulai (alapvonalak, statisztika, operátortesztek, runlog) és az A szerepé: `operators.py` (versengő szelekció, PMX, csere, EVL: `update_vl`, `flee_mutation`), `ga.py` (`run_ga`, `run_evl`), `experiments.py` (A5–A6 kísérletek), `plots_a.py`
- `results/` – példányok, véletlen keresés (`runs_random.json`, B), az A-futások (`runs.json`, 1200 GA/EVL-futás) és az A5 ábra
- `dashboard/index.html` – az offline dashboard (egyetlen fájl, internet nélkül fut)
- `jelentes/` – a csapatjelentés (`csapat_jelentes.md`, `.pdf`) és ábrái
- `elonezet/` – a bemutató PDF-je (`bemutato.pdf`) és a dashboard képernyőképei
- `results/abrak/` – a notebook ábrái (PNG)
- `keresztellenorzes_jegyzokonyv.md` – a keresztellenőrzések jegyzőkönyve (részben kitöltendő)
- `runs_schema/` – a futásnapló közös formátuma (runs.json v1.0): séma, `runlog.py` segédmodul, példa naplók és ábrák
- `requirements.txt`

## Futtatás

```bash
pip install -r requirements.txt
jupyter notebook notebook.ipynb   # fentről lefelé, „Futtatás mind”; kész results/runs.json mellett ≈ 40 s; az utolsó cella megnyitja a dashboardot
python -m src.dashboard_c         # csak a dashboard: újragenerálja a naplóból és megnyitja a böngészőben
python -m src.experiments      # a teljes A5–A6 kísérlet újrafuttatása (≈ 6 perc) -> results/runs.json
pytest src/test_operators.py   # B tesztjei az A operátoraira
python -m src.crosscheck_a     # A független újraszámítása B adataira, fitneszére és naplóira (26 ellenőrzés)
```

Colabban: `!git clone https://github.com/B4L1/bigyo-labrobot-evl.git` (privát repó, hozzáférés szükséges).
