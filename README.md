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
- `problem.py` – közös költségfüggvény és példányok (`from problem import cost`)
- `src/` – a notebook által generált modulok (alapvonalak, statisztika, operátortesztek, runlog)
- `results/` – példányok és véletlen keresés futásai
- `runs_schema/` – a futásnapló közös formátuma (runs.json v1.0): séma, `runlog.py` segédmodul, szintetikus példa és demó ábrák
- `requirements.txt`

## Futtatás

```bash
pip install -r requirements.txt
jupyter notebook csapat_B.ipynb
```

Colabban: `!git clone https://github.com/B4L1/bigyo-labrobot-evl.git` (privát repó, hozzáférés szükséges).
