# Kierteen mittaus neuroverkolla ja kierteen hidastumislaki

Käyttöön ympäristömuuttujalla `NETTI_KIERRE_VERKKO=1` (Unraid: kontin asetuksiin uusi muuttuja). Ilman sitä kierre mitataan täsmälleen kuten ennen. Uusia riippuvuuksia ei ole (NumPy ja OpenCV).

| Tiedosto | Sisältö |
|---|---|
| `kierreverkko.py` | mittaus molemmissa päissä (`arvioi`) ja kierrosmäärä uudella lailla (`yhdista_laki`) |
| `kierreverkko_paino.npz` | verkon painot, samat Hyvinkäälle ja Turkuun (vanhaa tiedostoa `kierreverkko_paino_matala.npz` ei enää käytetä, sen voi poistaa) |
| `kulmaverkko.py` | verkon laskenta (NumPy), sama kuin `Netti_01_01`:ssä |
| `netti_seuranta.py` | kytkentä: `kierto_laske`, `_paivita_kierre`, `_kauko_kierto_aloita` (törmäyksen jälkeiset ruudut pois) |
| `kalibrointi_netti.py` | tyhjän hackin tunnistus sietää Turun jään sävyn, naarmut ja sumeat ruudut; pesän rengas löytyy, vaikka kuvassa on sininen pressu tai renkaassa on kiinni jotain sinistä (treenipeli 7.12.2026: aiemmin kalibrointi epäonnistui eikä yhtään heittoa löytynyt). **Tämä on käytössä aina**, myös ilman muuttujaa |

Jos verkko ei saa tulosta (liian vähän ruutuja, virhe), ohjelma käyttää nykyistä sapluunamittausta.

## Hidastumislaki

    d |omega| / dt = -(A + B |omega|) / v,   A = 0,57,   B = 0,0157      (omega astetta/s, v = kiven vauhti m/s)

Vauhdilla 1 m/s kierre hidastuu 2,2 % sekunnissa, kun kierre on 90 astetta/s, ja 3,5 % sekunnissa, kun se on 30 astetta/s; vauhdilla 2 m/s puolet näistä. Alkuperäinen oletus oli vakio 2,1 %/s.

* **Sovitus** (`laki12.py`): 1056 heittoa 12 Hyvinkään pelistä, joita mittaava verkko ei ollut nähnyt. Tosi alkukierre on tuntematon ja integroidaan pois, molemmissa päissä on mittausvirhe ja laki saa vaihdella heitoittain (hajonta 25 %),
  joten tulos ei riipu siitä, kumpaan suuntaan päitä verrataan.
* **Testi pelillä, joka ei ollut sovituksessa** (yksi peli kerrallaan sivussa, log-uskottavuus / heitto): vakio %/s -8,396, vain B (hidastuminen verrannollinen kierteeseen) -8,285, vain A -8,341, A + B -8,223. A + B on parempi kuin vain B
  yhteensä 66 yksikköä (90 %:n väli pelit arpoen 18-118), 8 pelissä 12:sta.
* **Käytännössä ero vain B -malliin (B = 0,0246) on pieni:** korrelaatio lasketun ja mitatun kaukopään kierteen välillä on 0,86 molemmilla (vakio 2,1 %/s 0,85; ilman 12 poikkeavaa heittoa 0,95) ja tyypillinen ero 4,2 ja 4,4 astetta/s.
* **Korjaus:** 30.12. illan versio (A = 0,87, B = 0,0102) yliarvioi hitaiden kierteiden hidastumisen, koska sovitus vastasi laskentaa kaukopäästä heittopäähän. Sen "15 % yli 25 % pielessä" päti vain siihen suuntaan; toiseen suuntaan luku oli 21 %.
* **Pelkästä kaukopäästä** (980 sarjaa, ei heittopäätä) näkyy sama ilmiö: suhteellinen hidastuminen vauhdilla 1 m/s on 3,5 %/s kierteellä 15-25 astetta/s ja 1,6 %/s yli 70 astetta/s.
* `yhdista_laki` sovittaa kertoimen heittokohtaisesti (hajonta 30 %), kun kumpikin pää on mitattu. Jos vain toinen pää on varma, käytetään vain sitä (epävarma kaukopää on Turussa usein väärä kohde).

## Verkko ja opetus

Yksi verkko molemmille halleille: `Netti_01_01`:n `pieni`-rakenne (0,48 M parametria, 56 x 56 px leike, 60 kulmalokeroa, jakso 180 astetta). Verkko näkee aina yhden kuvan kerrallaan; kuvat yhdistää kierteeksi tavallinen laskenta.
Nykyisen koodin kulmia tai kierteitä ei käytetty opetuksessa.

**Merkinnät (`opeta3.py`)**

* **Kaukopää:** kivi näkyy 3-8 s, joten kiertorata sovitetaan sarjan omiin kulmiin. Vain varmat sarjat kelpaavat.
* **Heittopää:** kierre lasketaan saman kiven kaukopäästä hidastumislailla, ja verkon lukemasta otetaan vain alkukulma. Tämä poistaa järjestelmällisen kulmavirheen: kahva on koholla ja kamera katsoo vinosti, joten itseopetettu verkko luki
  kulman liian lähelle radan suuntaa (Turku enintään 7 astetta, Hyvinkään peli 02 enintään 3 astetta; `harha2.py`). Heittopäässä kivi kääntyy näkyvissä vain noin 60 astetta, joten virhe vääristi kierrettä jopa neljänneksen.
* **"En näe kahvaa" (`kielteiset.py`):** liu'un ruudut, joissa käsi on kahvalla, sekä käsin merkityt väärät kohteet opetetaan tasajakaumana. Epävarma ruutu ei vaikuta sovitukseen.
* **Kuvien muuntelu:** siirto (hajonta 3-4 px), peilaus, koko, kirkkaus, sumennus, peittävä viiva. Kuvaa ei kierretä, koska vinosta kuvattu, käännetty kuva ei vastaa kääntynyttä kahvaa.
* **Turun leike** keskitetään kahvan värillisen kannen mukaan. Aiemmassa versiossa leike liukui nopean kiven päältä ikkunan alussa ja lopussa (jopa 40 px); korjattu (`_tasoita`).

| Aineisto | Pelejä | Ruutuja (heittopää / kaukopää / ei kahvaa) |
|---|---|---|
| Hyvinkää | 16 (kaikki paitsi testipelit 02, 06 ja 09) | 42 466 / 99 851 / 17 564 |
| Turku | 9: treenipeli 6.12. (`N6_-KcwwhIg`) ja 8 peliä syys-joulukuulta 2026, 40 min kustakin (yhdestä vain "ei kahvaa" -ruutuja) | 7 967 / 18 870 / 3 098 |

**Rikkinäistä videota `halli2_bLgm` ei ole käytetty missään vaiheessa**, ei myöskään lähtöpainoissa. Samoin pois on jätetty `CDUwn4cXWyw` (kamerat koko ajan noin 1,7 s eri ajassa).

## Väärä kohde kaukopäässä

Pelissä Isoniemi-Wickström seuranta oli seitsemässä punaisen kiven heitossa kaukopäässä ihmisen päässä eikä kivessä, ja nykyinen koodi antoi osalle niistä silti kierteen. `kierreverkko.punaista` hylkää mittauksen, jos punaista kantta ei näy
missään vaiheessa. Koko ohjelmalla ajettuna (heitto hetkellä 1054 s): ennen 1,59 kierrosta "kahdesta mittauksesta", nyt 2,04 kierrosta heittopään mittauksesta. Vika on seurannassa, ei kierteen mittauksessa: myös kiven rata on noissa heitoissa väärä.

## Testit

Totuutta ei ole, joten mittari on päiden sopu: heitto- ja kaukopää mitataan eri kameroilla tietämättä toisistaan, ja niiden suhteen pitää noudattaa hidastumislakia. Kaikki testipelit ovat sellaisia, joita verkko ei ole nähnyt.

| Testipeli (molemmat päät varmoja) | Heittoja | Suunta eri | Yli 25 % pielessä | Tyypillinen ero |
|---|---|---|---|---|
| Turku, treenipeli 7.12.2026 (`jwE8dAViw2s`, 1080p, 60 min) | 33 | 0 | 0 % | 4,3 astetta/s |
| Turku, Kalmari - Sinnemäki 20.11.2026 (`THeEAsTpjXo`, 720p) | 55 | 1 | 20 % | 5,6 astetta/s |

| Hyvinkään testipeli (kaikki heitot) | Heittoja | Aiempi verkko: yli 25 % / ero | Tämä verkko: yli 25 % / ero |
|---|---|---|---|
| 02 Uusipaavalniemi-Vähälä | 111 | 22 % / 6,8 | 16 % / 5,3 |
| 06 Kiiskinen-Rantamäki | 92 | 6 % / 5,0 | 3 % / 3,8 |
| 09 Julkunen - Nilhamn-Kuosmanen (alkuosa) | 62 | 3 % / 4,3 | 5 % / 4,5 |
| Yhteensä | 265 | 12 % / 5,6 | 9 % / 4,5 |

Hyvinkään luvut on laskettu kaukopäästä heittopäähän kuten ennenkin; heittopäästä kaukopäähän (kuva `kierre_tulokset.png`) verkko 11 % ja nykyinen koodi 54 %.

**Nykyinen koodi samoista ruuduista** (treenipeli 7.12., samat 33 heittoa, päät toisistaan riippumatta; `koodi_jw.py`):

| | Suunta eri | Yli 25 % pielessä | Tyypillinen ero | Aika / mittaus |
|---|---|---|---|---|
| Nykyinen koodi | 4 | 76 % | 24 astetta/s | 1,6 s |
| Verkko | 0 | 0 % | 4,2 astetta/s | 0,4 s |

**Kiertosuunta verrattuna tähtäykseen** (kivi tähdätään kaarron vastaiselle puolelle; ei riipu kahvasta): Kalmari - Sinnemäki heittopää 87 / 90 ja kaukopään varmat 44 / 44, treenipeli 7.12. heittopää 43 / 45 ja kaukopään varmat 28 / 29.

**Mikä auttoi** (Kalmari - Sinnemäki, molemmat päät varmoja, yli 25 % pielessä / keskimääräinen ero):

| Vaihe | Yli 25 % | Ero astetta/s | Varmoja heittoja |
|---|---|---|---|
| Yhteinen verkko, korjattu rajaus | 39 % | 11,2 | 38 |
| + "en näe kahvaa" | 44 % | 9,8 | 48 |
| + heittopään merkinnät kaukopäästä (ja yksi 1080p-peli) | 33 % | 9,2 | 45 |
| + kolme uutta 1080p-peliä | 24 % | 8,3 | 50 |
| + kaksi peliä lisää | 20 % | 7,6 | 55 |
| + yhdeksän Hyvinkään peliä | 20 % | 7,2 | 55 |

* Eivät muuttaneet tulosta mitattavasti: kuvan kierron poisto, värin arvonta, kirkkauden ja kontrastin tasaus sekä Kalmari - Sinnemäen lisääminen opetukseen (viimeinen kierros).
* **Epävarmuus:** Turun heittopään toteutunut hajonta on 0,8 (1080p) ja 1,2 (720p) kertaa laskettu; kerroin `LAHI_SD_MATALA` on 1,1.

**Koko ohjelma** (`netti_live.py`, treenipeli 7.12., 1500-1900 s alkuperäisestä videosta): verkon kanssa kaikki viisi mitattua heittoa olivat varmoja ja kierrosmäärän epävarmuus oli 0,08-0,19 kierrosta. Ilman verkkoa varmoja oli kaksi viidestä
ja epävarmuus 0,11-1,50 kierrosta. Myös Hyvinkään pätkä (peli 06) ajettiin läpi virheittä.

## Rajoitukset

* Törmäys kaukopäässä muuttaa kierrettä. Jos ohjelma ei tunnista törmäystä, päät ovat ristiriidassa (`kierre_lahde = ristiriita`, `kierre_varma = 0`).
* 720p-kuvassa keltaisen kiven kahva erottuu heittopäässä huonosti. 1080p on selvästi parempi.
* Osassa Turun peleistä toisella joukkueella on siniset kivet. Seuranta ei tunnista niitä lainkaan.
* Heittopään merkinnät perustuvat hidastumislakiin. Jos laki olisi väärin, sama virhe siirtyisi osittain verkkoon, eikä päiden sopu paljastaisi sitä. Laki on sovitettu ennen tätä opetusta aiemmalla verkolla.
* Muutamissa Turun videoissa kamerat ovat eri ajassa: `halli2_bLgm`:ssä ero kasvaa yli 6 minuuttiin, `CDUwn4cXWyw`:ssä se on vakio 1,7 s. Hog-hog-ajat ovat niissä väärin.
* Kaukopään väärä kohde (ihmisen pää) tunnistetaan suoraan vain punaisilla kivillä; muuten se jää yleensä epävarmaksi.
* Docker-konttia tai palvelinta ei ole kokeiltu verkon kanssa.
