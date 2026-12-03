---
title: "Laborrobot-ütemező virtuális vesztessel (EVL)"
subtitle: "BIGYÓ csapatprojekt · rövid jelentés"
lang: hu
---

**Szerzők:** Csiki Balázs (B: adat és validáció, C: vizualizáció és bemutató) · Botos Kristóf-Gábor (A: algoritmus)
**Notebook:** `notebook.ipynb` (egyetlen, fentről lefelé futtatható) · **Napló:** `results/runs.json` (v1.0, 1320 futás) · **Dashboard:** `dashboard/index.html`

*A ⚠ jel olyan döntést vagy feltételezést jelöl, amelyet a feladat nem rögzít, hanem mi választottunk.*

## 1. A probléma és a motiváció

Egy pipettázó laborrobot egyszerre csak egy kísérletet tud végrehajtani. Minden *j* kísérletnek van megmunkálási ideje (*p<sub>j</sub>*), határideje (*d<sub>j</sub>*) és fontossága (súlya, *w<sub>j</sub>*). A feladat olyan sorrendet találni, amelyben a **súlyozott késés** a lehető legkisebb:

<p style="text-align:center">költség(π) = Σ<sub>j</sub> w<sub>j</sub> · max(0, C<sub>j</sub> − d<sub>j</sub>), &nbsp; ahol C<sub>j</sub> a <i>j</i> befejezési ideje a π sorrendben.</p>

Ez az 1‖Σw<sub>j</sub>T<sub>j</sub> ütemezési feladat, ami NP-nehéz, ezért 20–25 kísérlet fölött már heurisztikára van szükség. A kérdésünk: a klasszikus permutációs GA (PMX + csere) vagy a virtuális vesztes elvén működő EVL találja meg jobban és gyorsabban a jó sorrendet?

## 2. Modell, adatok és referenciák

- **Ábrázolás:** a kísérletek permutációja; a fitnesz a fenti költség (kisebb = jobb).
- **Példányok:** a 10 feladatos referenciapéldány (P-N08) rögzített, a 15/20/25 feladatosakat seed-elt generátor adja (seed = 1000 + n) ⚠. Mind a négy a `results/instances.json`-ban van.
- **Pontos optimum:** bitmaszkos részhalmaz-DP, `dp[S] = min_j∈S dp[S∖{j}] + w_j·max(0, T(S) − d_j)`. 20 feladatig belefér (2²⁰ állapot, NumPy-jal 0,3 s), 25-nél a legjobb ismert eredményhez mérünk.
- **Alapvonalak:** EDD (legkorábbi határidő elöl) és véletlen keresés ugyanazzal a kiértékelési kerettel.

| példány | n | DP-optimum | EDD | EDD eltérése | véletlen keresés (medián, 30 futás) |
|---|---|---|---|---|---|
| n10_ref | 10 | **110** | 433 | +294% | 123 |
| n15_s1015 | 15 | **223** | 550 | +147% | 314 |
| n20_s1020 | 20 | **258** | 541 | +110% | 562 |
| n25_s1025 | 25 | – (legjobb ismert: 535) | 1343 | – | 1057,5 |

A DP 10 feladaton pontosan a feladatban megadott 110-et adja, az EDD-sorrend költsége 433, mindkettő egyezik a leírással. Az EDD itt gyenge alapvonal: a véletlen keresés n = 20 kivételével minden méreten megveri.

## 3. Módszerek és kísérleti beállítás

- **GA (A szerep, Kristóf):** versengő szelekció másolattal (*k* = 3), PMX keresztezés (PC = 0,9), csere-mutáció (PM = 0,3 utódonként), elitizmus (1 egyed), populáció 20.
- **EVL (A szerep, Kristóf):** a leggyengébb W% egyedből pozíció × feladat gyakorisági mátrix (ECM); a virtuális vesztes `VL ← (1−α)·VL + α·ΔVL` (α = 0,2, W = 50%); a flee-mutáció *k* cserét végez a vesztestől „menekülve” (valószínűségi választás ∝ VL), *k* = ⌈0,1·n⌉-ről 1-re csökken a költségvetéssel. A flee csere-alapú, ezért mindig érvényes permutációt ad (javítás nem kell). Rekombináció nincs.
- **Kísérlet:** 4 példány × 10 GA/EVL-változat × **30 seed** (42–71) + véletlen keresés = 1320 futás; keret **10 000 fitneszkiértékelés** futásonként ⚠. Változatok: α ∈ {0,05; 0,2; 0,5}, W ∈ {25%; 50%; 75%}, és ablációk: elitizmus nélkül (GA és EVL), ECM nélkül (véletlen csere), mohó flee.
- **Statisztika:** medián + IQR, kétoldali Mann–Whitney U-próba, Holm-korrekció a méretek között, hatásméret: Vargha–Delaney A₁₂. „Gyorsaság” = hányadik kiértékelésnél érte el először a célt (DP-optimum / legjobb ismert); aki nem érte el, a keretnél rosszabb (cenzorált) értéket kap.

## 4. Validáció és keresztellenőrzés

- **B → A:** `hypothesis`-alapú tulajdonságtesztek Kristóf operátoraira (érvényes permutáció, a szülő nem változik, határesetek): mind az 5 zöld; a tesztek három szándékosan hibás operátort is elkapnak.
- **A → B:** Kristóf egy kézzel kiszámolt 4 feladatos példán ellenőrzi a `cost()`-ot (sorrend [0,1,2,3] → 21).
- **A → C:** Kristóf ellenőrzi, hogy a görbék a naplózott számokból jönnek, és helyesek a tengelyek; a notebook automatikusan nézi, hogy a Gantt-diagram költsége megegyezik a naplózott végső értékkel, és a görbe végpontja a végső költségek mediánja.
- **Újrafuttathatóság:** a notebook üres mappából, „Futtatás mind”-del végigfut (≈ 10 perc), és ugyanazt a `runs.json`-t adja vissza: mind az 1320 futás végső költsége és sorrendje megegyezik a beadott naplóéval. A ki-mit-mikor ellenőrzött listát a keresztellenőrzési jegyzőkönyv tartalmazza.

## 5. Eredmények

<figure><img src="abrak/gantt_n20_s1020.png"><figcaption>1. ábra. Gantt-diagram a 20 feladatos példányon: a legjobb talált ütemezés (fent, költség 258 = az optimum, 9 késő feladat) és az EDD (lent, 541, 17 késő). Piros = késik.</figcaption></figure>

<figure><img src="abrak/gorbek.png"><figcaption>2. ábra. Tanulási görbék: a „legjobb eddig” mediánja 30 futáson (sáv: IQR) és a populációátlag (pontozott), a kiértékelések függvényében. A GA és az EVL szinte együtt halad; a véletlen keresés (szürke) messze lemarad.</figcaption></figure>

<figure><img src="abrak/boxplot.png"><figcaption>3. ábra. Végső költség a céltól vett eltérésként (%), méretenként: GA, EVL és véletlen keresés.</figcaption></figure>

| példány | változat | medián | IQR | célt elérte | EVL vs. GA (p<sub>Holm</sub>, A₁₂) |
|---|---|---|---|---|---|
| n10_ref | GA / EVL | 110 / 110 | 0 / 0 | 25/30 / 28/30 | 0,78; 0,55 – nincs eltérés |
| n15_s1015 | GA / EVL | 230 / 230 | 7 / 8,8 | 11/30 / 10/30 | 0,80; 0,46 – nincs eltérés |
| n20_s1020 | GA / EVL | 270,5 / 273 | 27 / 24,8 | 3/30 / 0/30 | 0,80; 0,44 – nincs eltérés |
| n25_s1025 | GA / EVL | 541,5 / 545 | 10,5 / 9,5 | 9/30 / 3/30 | 0,10; 0,33 – nincs eltérés |

Egyik méreten sincs szignifikáns különbség a GA és az EVL között, sem a végső költségben, sem a célig szükséges kiértékelések számában. Mindkettő minden méreten szignifikánsan veri a véletlen keresést (p < 10⁻¹⁰) és az EDD-t (30/30 futás).

<figure><img src="abrak/ablacio.png"><figcaption>4. ábra. Abláció: minden alapváltozat mellett az egy-egy komponens nélküli társai (elitizmus, ECM, valószínűségi flee), méretenként.</figcaption></figure>

**Abláció.** Az elitizmus kikapcsolása az EVL-nél minden méreten sokat ront (n = 20: 273 → 402, n = 25: 545 → 708,5; A₁₂ ≥ 0,81), a GA-nál nem számít (A₁₂ 0,46–0,52). A mohó flee minden méreten rosszabb a valószínűségi változatnál (n = 20: 298,5 vs. 273; A₁₂ 0,68–0,83). Az ECM kikapcsolása (véletlen csere) nem ront: a költség statisztikailag azonos. Az α és a W értéke sem számít (nincs szignifikáns különbség).

## 6. Elvárt vs. kapott

| elvárt (terv 1.3) | kapott | teljesül-e |
|---|---|---|
| 10 feladaton mindkét módszer eléri a 110-et a futások többségében | GA 25/30, EVL 28/30 | igen |
| Nagyobb példányokon mindkettő jobb az EDD-nél | minden méreten 30/30 futás | igen |
| Az EVL legalább egy méretnél szignifikánsan jobb vagy gyorsabb | egyiknél sem (Holm után p ≥ 0,10) | **nem**, negatív eredmény |
| Mindkét EA veri a véletlen keresést (B5) | minden méreten, p < 10⁻¹⁰ | igen |

**Miért nem jobb az EVL?** Három okot látunk, amelyeket a mérések támogatnak, de külön nem teszteltünk: (1) 10–20 feladatnál a GA is megtalálja az optimumot, nincs hol különbséget tenni; (2) a „vesztestől tanulás” alig hat, mert az ECM és az α, W állítása sem változtat az eredményen; (3) az EVL diverzitása nagy (0,4–0,8, szemben a GA ≈ 0,1-es értékével), de rekombináció nélkül nem rakja össze a jó részleteket, így 25 feladatnál inkább lemarad. A diverzitásgörbén 5000 kiértékelésnél lépcső látszik: ott csökken a *k* menekülésszám 2-ről 1-re.

## 7. Korlátok és mit csinálnánk másképp

- A 15/20/25 feladatos példányok egy-egy seed-del generáltak; más határidő-szorosság (most d ≤ 0,8·Σp ⚠) más eredményt adhat.
- 25 feladatnál nincs pontos optimum, csak legjobb ismert érték (535), ami a futásainkból jön.
- Egy közös keret (10 000 kiértékelés) minden méretre: a nagy példányokon ez kevés lehet.
- A paramétereket (*k* kezdőértéke, W, α) ugyanezeken a példányokon, a seed-lista első 15 elemén (42–56) előzetesen kipróbáltuk, így a hangolás nem független a kiértékeléstől, és az EVL eredménye kissé optimista lehet.
- Következő lépés: kétmemóriás EVL (ECML/ECMS), több példány méretenként, a flee-mutáció *k* értékének adaptív beállítása.

## 8. Ki mit csinált

| | Csiki Balázs | Botos Kristóf-Gábor |
|---|---|---|
| Szerep | B (adat, DP, EDD, tesztek, statisztika) + C (ábrák, dashboard, jelentés, bemutató) | A (GA, EVL, operátorok, paraméterkísérletek) |
| Ellenőrizte | Kristóf operátorait (tulajdonságtesztek) | Csiki Balázs `cost()`-ját és ábráit |
