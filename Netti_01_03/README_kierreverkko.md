# Kierteen mittaus neuroverkolla ja kierteen hidastumislaki

Käyttöön ympäristömuuttujalla `NETTI_KIERRE_VERKKO=1` (Unraid: kontin asetuksiin uusi muuttuja). Ilman sitä ohjelma toimii täsmälleen kuten ennen. Uusia riippuvuuksia ei ole (NumPy ja OpenCV).

| Tiedosto | Sisältö |
|---|---|
| `kierreverkko.py` | mittaus molemmissa päissä (`arvioi`) ja kierrosmäärä uudella lailla (`yhdista_laki`) |
| `kierreverkko_paino.npz` | verkko Hyvinkään kameroille |
| `kierreverkko_paino_matala.npz` | verkko matalalle kameralle (Turku, kiviprofiili `kahva_tumma`) |
| `kulmaverkko.py` | verkon laskenta (NumPy), sama kuin `Netti_01_01`:ssä |
| `netti_seuranta.py` | kytkentä: `kierto_laske`, `_paivita_kierre`, `_kauko_kierto_aloita` (törmäyksen jälkeiset ruudut pois) |

Jos verkko ei saa tulosta (liian vähän ruutuja, virhe), ohjelma käyttää nykyistä sapluunamittausta.

## Hidastumislaki

    d omega / dt = -C omega / v,   C = 0,0246 m/s^2,   v = kiven vauhti (m/s)

Kierre hidastuu siis 2,5 % / v sekunnissa: 1,2 %/s vauhdilla 2 m/s, 2,5 %/s vauhdilla 1 m/s ja 4,9 %/s vauhdilla 0,5 m/s. Aiempi oletus oli vakio 2,1 %/s.

* **Sovitus:** 1496 heittoa 19 Hyvinkään pelistä, kummankin pään kierre mitattu verkolla toisistaan riippumatta. 90 %:n väli 0,023-0,027 (pelit arpoen).
  Ensimmäinen arvo 0,022 (365 heittoa, 6 peliä) oli hieman liian pieni ja sen väli 0,0215-0,0235 liian kapea, koska se ei ottanut huomioon pelien välistä eroa.
* **Vakio vaihtelee peleittäin:** 0,017 (Kiiskinen-Vähälä, Junnut-Kojootit) - 0,041 (Hakala-Rissanen). Ero on todellinen: saman pelin alku- ja loppuosa antavat saman arvon (0,017/0,016, 0,027/0,029, 0,020/0,021, 0,017/0,020).
  Kun kumpikin pää on mitattu, `yhdista_laki` sovittaa vakion heittokohtaisesti, joten ero haittaa vain, kun toinen pää puuttuu.
* **Riippumaton tarkistus:** kaukopään 4-9 s ikkunoiden sisältä, ilman heittopäätä, C = 0,035 (0,029-0,043) pelissä 07, 0,017 pelissä 03, 0,018-0,023 peleissä 08, 11 ja Rantamäki-Ahrenberg ja 0,019 Turussa. Pelin 07 nopea hidastuminen
  näkyy siis myös pelkästä kaukopäästä.
* **Testi pelillä, joka ei ollut sovituksessa** (yksi peli kerrallaan sivussa; häviö, pienempi parempi): laki 0,81, paras vakioprosentti 0,89, vakio 2,1 %/s 0,92, pelikohtainen vakio 0,73.
* **Raja:** nopeilla kivillä (keskivauhti yli 2,4 m/s) mitattu hidastuminen on lakia pienempi (0,6 %/s, laki 0,9 %/s).

## Verkko ja opetus

Verkko on `Netti_01_01`:n `pieni`-rakenne (0,48 M parametria, 56 x 56 px top-down-leike, 60 kulmalokeroa, jakso 180 astetta), jatko-opetettu sen painoista. Merkinnät syntyvät itseopetuksella: ruutujen kulmajakaumiin sovitetaan
kiertorata hidastumislailla, päät sidotaan toisiinsa heikosti, ja rata antaa jokaisen ruudun kulman, myös silloin kun harja tai jalka peittää kahvan. Nykyisen koodin kulmia tai kierteitä ei käytetty opetuksessa.
Turussa kamera on matalammalla ja paikka heiluu, joten leike keskitetään kahvan värillisen kannen mukaan ja verkolla on omat painot.

| Aineisto (lopulliset painot) | Pelejä | Sarjoja | Ruutuja |
|---|---|---|---|
| Hyvinkää | 19: kaikki alkuperäiset videot 01-15, Immonen-Suuripää sekä Rantamäki-Häkkinen, Saarelainen-Rantamäki ja Rantamäki-Ahrenberg | 3565 | 259 065 |
| Turku | 2: `halli2_N6` ja `halli2_bLgm` kokonaan | 325 | 26 079 |

Käsitelty on kaikki pelit kokonaan; videoista on ohitettu vain heittojen väliset tauot. Opetukseen kelpaavat sarjat, joissa verkon ruutukulmat noudattavat yhtä kiertorataa. `halli2_bLgm`:stä kaukopää mitattiin vain noin joka viidennestä heitosta,
koska ohjelma kadotti muut kivet ennen sitä. Annotoituja `kivenseuranta_*.mp4`-videoita ei käytetty, koska niissä on grafiikkaa kivien päällä.

## Väärä kohde kaukopäässä

Pelissä Isoniemi-Wickström seuranta oli seitsemässä punaisen kiven heitossa kaukopäässä ihmisen päässä eikä kivessä, ja nykyinen koodi antoi osalle niistä silti kierteen. `kierreverkko.punaista` hylkää mittauksen, jos punaista kantta ei näy
missään vaiheessa. Koko ohjelmalla ajettuna (heitto hetkellä 1054 s): ennen 1,59 kierrosta "kahdesta mittauksesta", nyt 2,04 kierrosta heittopään mittauksesta. Vika on seurannassa, ei kierteen mittauksessa: myös kiven rata on noissa heitoissa väärä.

## Testit

Totuutta ei ole, joten mittari on päiden sopu: heitto- ja kaukopää mitataan eri kameroilla tietämättä toisistaan, ja niiden suhteen pitää noudattaa hidastumislakia. Nykykoodin luvut ovat pelien CSV-tiedostoista.

**Pelit, joita testattu verkko ei ollut nähnyt.** Testattu verkko on edellinen versio (opetettu 7 pelillä), koska lopullisen verkon opetuksessa ovat mukana kaikki pelit:

| Peli | Heittoja | Hajonta (ln-suhde): koodi -> verkko | Yli 25 % pielessä | Suunta eri päissä |
|---|---|---|---|---|
| 01 Kalpamaa-Kauste | 102 | 0,64 -> 0,15 | 67 % -> 22 % | 4 -> 1 |
| 02 Uusipaavalniemi-Vähälä | 110 | 0,78 -> 0,14 | 74 % -> 26 % | 7 -> 2 |
| 03 Kiiskinen-Vähälä | 75 | 0,25 -> 0,10 | 33 % -> 21 % | 3 -> 1 |
| 04 Äikiä-Siltanen | 111 | 0,38 -> 0,20 | 52 % -> 29 % | 1 -> 0 |
| 05 Isoniemi-Wickström | 73 | 0,35 -> 0,11 | 52 % -> 25 % | 0 -> 5 (väärä kohde, ks. yllä) |
| 06 Kiiskinen-Rantamäki | 91 | 0,31 -> 0,09 | 46 % -> 7 % | 2 -> 1 |
| 07 Hakala-Rissanen | 93 | 0,38 -> 0,22 | 55 % -> 47 % | 2 -> 3 |
| 08 Nilhamn-Kuosmanen - Isoniemi | 100 | 0,36 -> 0,14 | 49 % -> 20 % | 0 -> 2 |
| 09 Julkunen - Nilhamn-Kuosmanen | 88 | 0,22 -> 0,12 | 35 % -> 10 % | 0 -> 0 |
| 11 FiBa - Craig's Shoes | 93 | 0,26 -> 0,12 | 39 % -> 11 % | 0 -> 0 |
| 12 VHCC - Team Åland | 72 | 0,67 -> 0,17 | 68 % -> 19 % | 5 -> 1 |
| Rantamäki-Ahrenberg | 110 | 0,21 -> 0,09 | 29 % -> 4 % | 0 -> 1 |
| **Yhteensä** | **1118** | **0,36 -> 0,13** | **50 % -> 20 %** | **24 -> 17** |

Pelin 07 luku johtuu pääosin siitä, että kierre hidastui siinä lähes kaksi kertaa niin nopeasti kuin muissa peleissä.

**Auttoiko lisäaineisto?** Hyvin vähän. Verkko, jonka opetukseen lisättiin viisi uutta peliä, ja edellinen verkko mitattiin samoilla 597 heitolla seitsemästä pelistä, joita kumpikaan ei ollut nähnyt: yli 25 % pielessä 17,6 % vs 18,9 %,
keskivirhe 0,165 vs 0,168 (eron 90 %:n väli -0,000...0,007). Turussa sama koe (`halli2_N6` 2200 s alkaen, 61 heittoa): 46 % vs 49 %, suunta väärin 2 vs 5, mutta hajonta 0,34 vs 0,29, eli selvää eroa ei ole. Koodi samoilla heitoilla: 57 %, 7 ja 0,42.

* **Lopullisia painoja** ei voi testata riippumattomasti, koska kaikki pelit ovat opetuksessa.
* **Ihmisen merkitsemät 39 kulmaa:** keskivirhe 1,1 astetta. Merkinnät ovat mukana opetuksessa, joten tämä ei ole riippumaton testi.
* **Nopeus:** 0,5-1,8 s / mittaus (nykyinen 2,7-4,0 s) samalla koneella.

## Rajoitukset

* Törmäys kaukopäässä muuttaa kierrettä. Jos ohjelma ei tunnista törmäystä, päät ovat ristiriidassa (`kierre_lahde = ristiriita`, `kierre_varma = 0`).
* Turku on selvästi Hyvinkäätä epävarmempi, ja syy on pääosin heittopäässä: kivi näkyy siellä vain 0,8 s (Hyvinkäällä 1,1-1,4 s, kaukopäässä 6 s). Laskettu epävarmuus oli Turun heittopäässä 1,5 kertaa liian pieni, joten se kerrotaan nyt
  (`LAHI_SD_MATALA`) ja kaukopää saa enemmän painoa. Hyvinkäällä laskettu epävarmuus vastaa toteutunutta hajontaa (suhde 0,9-1,0).
* Ohjelma kadottaa Turun toisessa videossa (`halli2_bLgm`, 1280 x 720) noin neljä kiveä viidestä ennen kaukopäätä, joten niistä kierre saadaan vain heittopäästä.
* Kaukopään väärä kohde (ihmisen pää) tunnistetaan vain punaisilla kivillä.
* Uuden hallin tai kameran tarkkuutta ei ole mitattu.
