# Keresztellenőrzési jegyzőkönyv

A feladatleírás szerint: ki, mit, mikor ellenőrzött, mit talált, hogyan javítottuk.
Az „állapot” oszlop mondja meg, ami már megtörtént, és ami még a csapattagokra vár.
**Ide csak azt szabad beírni, amit a megnevezett ember valóban elvégzett.**

| # | Ki ellenőrzött | Mit | Mikor | Mit talált | Hogyan javítottuk | Állapot |
|---|---|---|---|---|---|---|
| 1 | B (Csiki Balázs) | A (Kristóf) operátorai: `hypothesis`-tesztek (érvényes permutáció, szülő/VL változatlan, azonos seed → azonos kimenet, n = 1 és 2, legfeljebb 2k pozíció): `pytest src/test_operators.py` | 2026-12-02 (automatikus futás a repóban) | 5/5 teszt zöld: PMX (2), csere (2), flee (1). Hiba nem volt. | – | **Bali futtassa le a saját gépén, és erősítse meg** |
| 2 | A (Kristóf) | B `cost()` és adatai: a notebook `hand4` kézi példája (p = 3,2,4,1; d = 4,3,6,5; w = 2,1,3,2), a `[0,1,2,3]` sorrend költsége 21 | _kitöltendő_ | _kitöltendő_ | _kitöltendő_ | **Kristóf számolja ki papíron, és írja be** (a notebook `HAND_EXPECTED` értéke: 21) |
| 3 | A (Kristóf) | C ábrái: a görbék a naplózott számokból jönnek-e, helyesek-e a tengelyek és az egységek | _kitöltendő_ | _kitöltendő_ | _kitöltendő_ | **Vár:** a C ábrák a valódi `results/runs.json`-ból még nem készültek el (jelenleg szintetikus demó-ábrák vannak) |
| 4 | Mindketten | „Futtatás mind” egy másik gépen/fiókban: `csapat_A.ipynb` és `csapat_B.ipynb` (Colabban a repó klónozásához hozzáférés kell) | _kitöltendő_ | _kitöltendő_ | _kitöltendő_ | **Vár** |
| 5 | A (Kristóf) | B DP-optimuma (110) és az EDD-költség (433) összevetése a feladatleírással | 2026-12-02 (automatikus futás) | 110 és 433, egyezik | – | **Kristóf erősítse meg** |
