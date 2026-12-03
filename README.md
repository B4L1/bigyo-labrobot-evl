# Laborrobot-ütemező virtuális vesztessel (EVL)

BIGYÓ csapatprojekt – Csiki Balázs, Botos Kristóf-Gábor.

Súlyozott késés minimalizálása laborrobot-ütemezési feladaton: klasszikus GA (PMX + csere) vs. EVL.

| Szerep | Ki | Mit |
|---|---|---|
| A – algoritmus | Botos Kristóf-Gábor | GA és EVL, operátorok, paraméterkísérletek |
| B – példányok, optimum, statisztika | Csiki Balázs | generátor, bitmaszkos DP optimum, EDD/véletlen alapvonal, hipotézistesztek |
| C – ábrák, jelentés | Csiki Balázs | Gantt, konvergenciagörbék, boxplotok, jelentés, előadás |

## Tartalom

- `csapat_B.ipynb` – a B szerep notebookja (példánygenerátor, DP optimum, EDD, tesztek)
- `csapat_A.ipynb` – az A szerep notebookja (GA, EVL, paramétervizsgálat, statisztika, `EXPECTED`, elvárt–kapott táblázat)
- `problem.py` – közös költségfüggvény és példányok (`from problem import cost`)
- `src/` – a B szerep modulai (alapvonalak, statisztika, operátortesztek, runlog) és az A szerepé: `operators.py` (versengő szelekció, PMX, csere, EVL: `update_vl`, `flee_mutation`), `ga.py` (`run_ga`, `run_evl`), `experiments.py` (A5–A6 kísérletek), `plots_a.py`
- `results/` – példányok, véletlen keresés (`runs_random.json`, B), az A-futások (`runs.json`, 1200 GA/EVL-futás) és az A5 ábra
- `keresztellenorzes_jegyzokonyv.md` – a keresztellenőrzések jegyzőkönyve (részben kitöltendő)
- `runs_schema/` – a futásnapló közös formátuma (runs.json v1.0): séma, `runlog.py` segédmodul, szintetikus példa és demó ábrák
- `requirements.txt`

## Futtatás

```bash
pip install -r requirements.txt
jupyter notebook csapat_B.ipynb
jupyter notebook csapat_A.ipynb
python -m src.experiments      # a teljes A5–A6 kísérlet újrafuttatása (≈ 6 perc) -> results/runs.json
pytest src/test_operators.py   # B tesztjei az A operátoraira
python -m src.crosscheck_a     # A független újraszámítása B adataira, fitneszére és naplóira (26 ellenőrzés)
```

Colabban: `!git clone https://github.com/B4L1/bigyo-labrobot-evl.git` (privát repó, hozzáférés szükséges).
