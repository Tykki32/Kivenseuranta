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

    d omega / dt = -C omega / v,   C = 0,022 m/s^2,   v = kiven vauhti (m/s)

Kierre hidastuu siis 2,2 % / v sekunnissa: 1,1 %/s vauhdilla 2 m/s, 2,2 %/s vauhdilla 1 m/s ja 4,4 %/s vauhdilla 0,5 m/s. Aiempi oletus oli vakio 2,1 %/s.

* **Sovitus:** 365 heittoa kuudesta Hyvinkään pelistä, kummankin pään kierre mitattu verkolla toisistaan riippumatta. C = 0,0225 (90 %:n väli 0,0215-0,0235), eksponentti omegalle 0,88 (0,71-1,01), joten verrannollisuus omegaan riittää.
* **Ristiinvalidointi peliryhmien välillä** (sovitus toisilla kolmella pelillä, testi toisilla; Huber-kustannus, pienempi parempi): laki 194 ja 86, paras vakioprosentti 226 ja 94, vakio 2,1 %/s 239 ja 115.
* **Riippumaton tarkistus:** kaukopään 3-9 s ikkunoiden sisältä (141 sarjaa, ei heittopään tietoa) C = 0,018 (0,014-0,022).
* Vakiomäärä sekunnissa (p = 0) sopii selvästi huonommin (296 vs 194).
* **Raja:** hyvin nopeilla kivillä (yli 2,5 m/s) mitattu hidastuminen on lakia pienempi (0,3-0,5 %/s, 33 heittoa).

## Verkko ja opetus

Verkko on `Netti_01_01`:n `pieni`-rakenne (0,48 M parametria, 56 x 56 px top-down-leike, 60 kulmalokeroa, jakso 180 astetta), jatko-opetettu sen painoista. Merkinnät syntyvät itseopetuksella: ruutujen kulmajakaumiin sovitetaan
kiertorata hidastumislailla, päät sidotaan toisiinsa heikosti, ja rata antaa jokaisen ruudun kulman, myös silloin kun harja tai jalka peittää kahvan. Nykyisen koodin kulmia tai kierteitä ei käytetty opetuksessa.
Turussa kamera on matalammalla ja paikka heiluu, joten leike keskitetään kahvan värillisen kannen mukaan ja verkolla on omat painot.

| Aineisto (lopulliset painot) | Pelejä | Sarjoja | Ruutuja |
|---|---|---|---|
| Hyvinkää | 7 (Matarmaa, Saarelainen, Rantamäki-Lehtinen, Rantamäki-Häkkinen, Immonen-Suuripää, Sennut-Poistolaari, Junnut-Kojootit; kaksi viimeistä osittain) | 1118 | 79 704 |
| Turku | 2 (`halli2_N6`, `halli2_bLgm` 0-100 min) | 262 | 22 773 |

## Testit

**Lopullisten painojen riippumaton testi:** kaksi peliä, joita ei käytetty missään vaiheessa (Julkunen-Nilhamn-Kuosmanen ja Kiiskinen-Vähälä, 121 heittoa): hajonta 0,24 -> 0,11, yli 25 % pielessä 35 % -> 17 %.

Totuutta ei ole, joten mittari on päiden sopu: heitto- ja kaukopää mitataan eri kameroilla tietämättä toisistaan, ja niiden suhteen pitää noudattaa hidastumislakia. Taulukossa on edellinen opetuskierros, jonka verkot eivät olleet nähneet testipelejä (tai Turun testijaksoa).
Nykykoodin luvut ovat pelien CSV-tiedostoista (Hyvinkää: ajot 4.-11.11.2026, Turku 28.12.2026).

| Testi | Heittoja | Hajonta (ln-suhde): koodi -> verkko | Yli 25 % pielessä | Suunta eri päissä |
|---|---|---|---|---|
| Saarelainen | 65 | 0,40 -> 0,14 | 52 % -> 14 % | 2 -> 0 |
| Sennut-Poistolaari | 53 | 0,19 -> 0,07 | 36 % -> 8 % | 2 -> 0 |
| Junnut-Kojootit | 54 | 0,16 -> 0,14 | 20 % -> 17 % | 1 -> 1 |
| **Hyvinkää yhteensä** | **172** | **0,24 -> 0,12** | **37 % -> 13 %** | **5 -> 1** |
| Turku (`halli2_N6`, 2200 s alkaen) | 61 | 0,44 -> 0,27 | 61 % -> 46 % | 7 -> 5 |

* **Ihmisen merkitsemät 39 kulmaa:** keskivirhe 3,5 -> 1,8 astetta (mediaani 2,7 -> 1,4). Merkinnät olivat osin mukana opetuksessa, joten tämä ei ole riippumaton testi.
* **Nopeus:** 0,5-1,8 s / mittaus (nykyinen 2,7-4,0 s) samalla koneella.
* **Turun lopullisia painoja** ei ole testattu riippumattomasti: molemmat Turun pelit ovat opetuksessa.

## Rajoitukset

* Törmäys kaukopäässä muuttaa kierrettä. Jos ohjelma ei tunnista törmäystä, päät ovat ristiriidassa (`kierre_lahde = ristiriita`, `kierre_varma = 0`).
* Turku on selvästi Hyvinkäätä epävarmempi: aineistoa on kaksi peliä.
* Uuden hallin tai kameran tarkkuutta ei ole mitattu.
