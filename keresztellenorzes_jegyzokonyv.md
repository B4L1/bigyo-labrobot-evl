# Keresztellenőrzési jegyzőkönyv

A feladatleírás szerint rögzítjük, hogy **ki, mit, mikor ellenőrzött, mit talált, és hogyan javítottuk**.
Csapat: Csiki Balázs (B+C szerep), Botos Kristóf-Gábor (A szerep).

## Módszer és eszközök (a teljes őszinteség kedvéért)

- **Papíros (kézi) számolás:** Kristóf végezte, a lenti 2. sorban.
- **Független szkriptes újraszámolás:** a `src/crosscheck_a.py` a súlyozott késést, az EDD-sorrendet és a részhalmaz-DP-t
  **saját kóddal** számolja újra (nem Bali `src/problem.py`-jának eredményét használja), és csak utána veti össze B értékeivel.
  A szkriptet és a futtatásokat Kristóf kérésére **Claude (MI-asszisztens)** írta és futtatta egy felhős Linux-környezetben
  (Python 3.13). Bárki újrafuttathatja: `python -m src.crosscheck_a` a repó gyökeréből (kb. 2 másodperc).
- A szkript ellenőrzési képességét is próbáltuk: Bali `cost()`-ját szándékosan elrontva a szkript pirosat jelzett.

## Ellenőrzések

| # | Ki ellenőrzött | Mit | Mikor | Mit talált | Hogyan javítottuk | Állapot |
|---|---|---|---|---|---|---|
| 1 | B (Csiki Balázs) → A kódja | A (Kristóf) operátorai: `hypothesis`-tesztek (érvényes permutáció, a szülő és a VL változatlan, azonos seed → azonos kimenet, n = 1 és 2, legfeljebb 2k pozíció változik); a tesztek a 3 szándékosan hibás operátort elkapják | 2026-12-03 (Bali tesztjei a felhős környezetben futottak, a `csapat_A` és `csapat_B` notebook részeként) | 5/5 teszt zöld; mind a 3 szándékosan hibás operátort elkapják. Hiba nem volt. | – | Bali tesztjei lefutottak; **Bali saját gépén történő megerősítése nyitott** |
| 2 | A (Kristóf) → B fitnesze | A `cost()` a `hand4` kézi példán (p = 3,2,4,1; d = 4,3,6,5; w = 2,1,3,2). **Kristóf papíron** kiszámolta a sorrendek költségét, és az EDD-költséget a 10 feladatos referenciapéldányon | 2026-12-03 | Kézi eredmények: `[0,1,2,3]` = 21, `[1,0,3,2]` = 16, `[0,3,2,1]` = 13; a 10 feladatos EDD-költség 433. Mind egyezik Bali `cost()` és EDD kimenetével. Hiba nem volt. | – | **Kész** |
| 3 | A (Kristóf, szkripttel) → B fitnesze | `cost()` független újraszámolása: `hand4` mind a 24 sorrendje (optimum 13, sorrend `[0,3,2,1]`), valamint 4 példány × 2000 véletlen sorrend | 2026-12-03 | A saját újraszámolás és B `cost()`-ja 0 eltérést ad. | – | **Kész** |
| 4 | A (Kristóf, szkripttel) → B adatai | A 10 feladatos példány összevetése a feladatoldal saját JavaScript-generátorával (`rngFrom(77)`, a kódot lefuttattuk, és Python-portját is megírtuk); az EDD-költségek minden méreten (433, 550, 541, 1343); a DP-optimum független újraszámolása (110, 223, 258; n = 25-re nincs DP) | 2026-12-03 | Az oldal generátora ugyanazt adja (p, d, w, optimum 110), mint Bali referenciaadata és a naplózott példány. Az EDD-költségek és a DP-optimumok egyeznek B értékeivel. Hiba nem volt. | – | **Kész** |
| 5 | A (Kristóf, szkripttel) → B naplói (`runs.json`, a C ábráinak forrása) | 1320 futás konzisztenciája: minden megoldás érvényes permutáció; a naplózott `final` = a megoldás saját újraszámolt költsége; a `best_so_far` monoton; a költségvetés nincs túllépve; az átlag nem kisebb a legjobbnál; **nincs futás az optimum alatt**; azonos seed-lista; ≥ 30 futás változatonként | 2026-12-03 | Mind a 9 ellenőrzés 0 hibát ad. | – | **Kész** (ez a C-ábrák *adatforrásának* ellenőrzése; az ábrák ellenőrzése a 7. sor) |
| 6 | Mindketten: „Futtatás mind”, B-notebook tiszta másolatban (felhős Linux, Python 3.13), A oldalról | `csapat_B.ipynb` futtatása Kristóf `results/runs.json`-jával | 2026-12-03 | **HIBA:** a B7 cella leállt, mert duplikált futásokat talált. Ok: Kristóf `experiments.py`-ja a véletlen keresés (Bali) futásait is beleírta a `results/runs.json`-ba, Bali notebookja viszont a `runs_random.json`-t még egyszer hozzáfésüli. A terv szerint a `runs.json`-ban csak az A-futások lehetnek. | Kristóf kijavította: a `runs.json` csak a 1200 GA/EVL-futást tartalmazza, a véletlen keresés külön fájlban marad, betöltéskor `runlog.merge` fésüli össze (`src/experiments.py`, `csapat_A.ipynb`, README; commit: „Javítás: a results/runs.json csak a GA/EVL-futásokat tartalmazza…”). Újrafuttatás után a `csapat_B.ipynb` hibátlanul lefut (10 s), és a `csapat_A.ipynb` is. | **Javítva és ellenőrizve** |
| 7 | A (Kristóf) | Reprodukálhatóság: az A-kísérlet (1200 futás) újrafuttatása tiszta másolatban, ugyanazokkal a seedekkel | 2026-12-03 | A megoldások, a végső költségek, a görbék és a diverzitás **bitre azonosak** a mentettel (0 eltérő futás). | – | **Kész** |
| 8 | A (Kristóf) → C ábrái | A görbék a naplózott számokból jönnek-e, helyesek-e a tengelyek és az egységek (a költség = súlyozott késés, az x tengely kiértékelés/generáció, a boxplot = a futások `final` értékei) | _kitöltendő_ | _kitöltendő_ | _kitöltendő_ | **Nyitott:** a valódi ábrák a `runs.json`-ból még nem készültek el (jelenleg szintetikus demó-ábrák vannak) |
| 9 | Bali és Kristóf: „Futtatás mind” a saját (másik) gépükön | `notebook.ipynb` (az egyesített, egyetlen notebook) teljes lefuttatása (pl. Colabban); Colabban a repó klónozásához hozzáférés kell | _kitöltendő_ | _kitöltendő_ | _kitöltendő_ | **Nyitott** (a 6. sorban rögzített futás felhős környezetben történt, ez nem helyettesíti Bali és Kristóf saját gépes futtatását) |

## Összefoglaló

- **Talált hiba:** 1 (6. sor, a `runs.json` tartalma), kijavítva, újraellenőrizve.
- **Bali adataiban és fitnesz-függvényében hiba nem volt** (2.–5. sor).
- **Nyitott tételek:** Bali tesztjeinek megerősítése a saját gépén (1. sor), a C-ábrák ellenőrzése (8. sor), a „Futtatás mind” a csapattagok saját gépén (9. sor).
