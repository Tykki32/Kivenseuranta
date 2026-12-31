# Kierteen mittaus neuroverkolla ja kierteen hidastumislaki

Käyttöön ympäristömuuttujalla `NETTI_KIERRE_VERKKO=1` (Unraid: kontin asetuksiin uusi muuttuja). Ilman sitä kierre mitataan täsmälleen kuten ennen. Uusia riippuvuuksia ei ole (NumPy ja OpenCV).

| Tiedosto | Sisältö |
|---|---|
| `kierreverkko.py` | mittaus molemmissa päissä (`arvioi`) ja kierrosmäärä uudella lailla (`yhdista_laki`) |
| `kierreverkko_paino.npz` | verkko Hyvinkään kameroille |
| `kierreverkko_paino_matala.npz` | verkko matalalle kameralle (Turku, kiviprofiili `kahva_tumma`) |
| `kulmaverkko.py` | verkon laskenta (NumPy), sama kuin `Netti_01_01`:ssä |
| `netti_seuranta.py` | kytkentä: `kierto_laske`, `_paivita_kierre`, `_kauko_kierto_aloita` (törmäyksen jälkeiset ruudut pois) |
| `kalibrointi_netti.py` | tyhjän hackin tunnistus sietää Turun jään sävyn, naarmut ja sumeat ruudut. **Tämä on käytössä aina**, myös ilman muuttujaa |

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

Verkko on `Netti_01_01`:n `pieni`-rakenne (0,48 M parametria, 56 x 56 px top-down-leike, 60 kulmalokeroa, jakso 180 astetta), jatko-opetettu sen painoista. Merkinnät syntyvät itseopetuksella: ruutujen kulmajakaumiin sovitetaan
kiertorata hidastumislailla, päät sidotaan toisiinsa heikosti, ja rata antaa jokaisen ruudun kulman, myös silloin kun harja tai jalka peittää kahvan. Nykyisen koodin kulmia tai kierteitä ei käytetty opetuksessa.
Turussa kamera on matalammalla ja paikka heiluu, joten leike keskitetään kahvan värillisen kannen mukaan ja verkolla on omat painot.

| Aineisto (lopulliset painot) | Pelejä | Sarjoja | Ruutuja |
|---|---|---|---|
| Hyvinkää | 19: kaikki alkuperäiset videot 01-15, Immonen-Suuripää sekä Rantamäki-Häkkinen, Saarelainen-Rantamäki ja Rantamäki-Ahrenberg | 3565 | 259 065 |
| Turku | 3: `halli2_N6` ja `halli2_bLgm` kokonaan (jälkimmäisestä päät yhdistetty vain ensimmäisiltä 15 minuutilta) sekä `THeEAsTpjXo` hetkeen 5000 s asti (69 heittoa) | 403 | 32 426 |

Käsitelty on kaikki pelit kokonaan (`THeEAsTpjXo`:n loppu, 54 heittoa, on jätetty testiksi); videoista on ohitettu vain heittojen väliset tauot. Opetukseen kelpaavat sarjat, joissa verkon ruutukulmat noudattavat yhtä kiertorataa. `halli2_bLgm`:stä kaukopää mitattiin vain noin joka viidennestä heitosta,
koska videon puoliskot ovat eri ajassa (ks. Rajoitukset). Annotoituja `kivenseuranta_*.mp4`-videoita ei käytetty, koska niissä on grafiikkaa kivien päällä.

## Väärä kohde kaukopäässä

Pelissä Isoniemi-Wickström seuranta oli seitsemässä punaisen kiven heitossa kaukopäässä ihmisen päässä eikä kivessä, ja nykyinen koodi antoi osalle niistä silti kierteen. `kierreverkko.punaista` hylkää mittauksen, jos punaista kantta ei näy
missään vaiheessa. Koko ohjelmalla ajettuna (heitto hetkellä 1054 s): ennen 1,59 kierrosta "kahdesta mittauksesta", nyt 2,04 kierrosta heittopään mittauksesta. Vika on seurannassa, ei kierteen mittauksessa: myös kiven rata on noissa heitoissa väärä.

## Testit

Totuutta ei ole, joten mittari on päiden sopu: heitto- ja kaukopää mitataan eri kameroilla tietämättä toisistaan, ja niiden suhteen pitää noudattaa hidastumislakia. Nykykoodin luvut ovat pelien CSV-tiedostoista.

**Pelit, joita testattu verkko ei ollut nähnyt.** Testattu verkko on edellinen versio (opetettu 7 pelillä), koska lopullisen verkon opetuksessa ovat mukana kaikki pelit. Koodi ja verkko on arvioitu samalla uudella lailla:

Yli 25 % pielessä, laskettuna molempiin suuntiin (heittopäästä kaukopäähän / kaukopäästä heittopäähän):

| Peli | Heittoja | Koodi | Verkko | Suunta eri päissä: koodi -> verkko |
|---|---|---|---|---|
| 01 Kalpamaa-Kauste | 102 | 71 / 64 % | 26 / 21 % | 4 -> 1 |
| 02 Uusipaavalniemi-Vähälä | 110 | 74 / 70 % | 24 / 23 % | 7 -> 2 |
| 03 Kiiskinen-Vähälä | 75 | 39 / 33 % | 23 / 20 % | 3 -> 0 |
| 04 Äikiä-Siltanen | 111 | 56 / 47 % | 31 / 23 % | 1 -> 0 |
| 05 Isoniemi-Wickström | 73 | 52 / 45 % | 19 / 14 % | 0 -> 4 |
| 06 Kiiskinen-Rantamäki | 91 | 45 / 43 % | 7 / 7 % | 2 -> 0 |
| 07 Hakala-Rissanen | 93 | 52 / 47 % | 39 / 28 % | 2 -> 3 |
| 08 Nilhamn-Kuosmanen - Isoniemi | 100 | 49 / 43 % | 15 / 13 % | 0 -> 2 |
| 09 Julkunen - Nilhamn-Kuosmanen | 88 | 38 / 32 % | 8 / 5 % | 0 -> 0 |
| 11 FiBa - Craig's Shoes | 93 | 41 / 38 % | 14 / 10 % | 0 -> 0 |
| 12 VHCC - Team Åland | 72 | 75 / 67 % | 29 / 19 % | 5 -> 1 |
| Rantamäki-Ahrenberg | 110 | 28 / 25 % | 4 / 4 % | 0 -> 1 |
| **Yhteensä** | 1118 | 52 / 46 % | 20 / 15 % | 24 -> 14 |

**Mistä loput ristiriidat tulevat?**

* Heitoissa, jotka ohjelma merkitsee varmoiksi (1054), osuus on 17 / 13 %. Raja on suhteellinen, joten se on tiukka hitaille kierteille: ero päiden välillä on tyypillisesti 5 astetta/s.
* Heittopään kulmista ei löytynyt järjestelmällistä virhettä (kulma, puoli, etäisyys; peli kerrallaan sivussa), eikä ikkunan rajaaminen auta. Kivi näkyy siellä noin 1,4 s, ja kulmat ovat noin 1-2 asteen tarkkoja.
* Yksittäisissä heitoissa syynä on heittäjän käsi kahvassa koko ikkunan ajan, osuma toiseen kiveen, jota ohjelma ei tunnistanut, tai kahvan peittyminen kaukopäässä. Keltaiset kivet ovat osassa peleistä selvästi huonompia (peli 01: 33 % / punaiset 10 %).
* **Vaikutus kierrosmäärään:** kahdesta päästä mitattuna ilmoitettu epävarmuus on tyypillisesti 3,7 % (noin 0,08 kierrosta). Pelkästä heittopäästä ennustettuna ero kahden pään tulokseen on tyypillisesti 4,2 %
  (vakio 2,1 %/s: 5,8 %, vain B -malli: 4,1 %).

**Auttoiko lisäaineisto?** Hyvin vähän. Verkko, jonka opetukseen lisättiin viisi uutta peliä, ja edellinen verkko mitattiin samoilla 597 heitolla seitsemästä pelistä, joita kumpikaan ei ollut nähnyt: yli 25 % pielessä 17,6 % vs 18,9 %,
keskivirhe 0,165 vs 0,168 (eron 90 %:n väli -0,000...0,007). Turussa sama koe (`halli2_N6` 2200 s alkaen, 61 heittoa): 46 % vs 49 %, suunta väärin 2 vs 5, mutta hajonta 0,34 vs 0,29, eli selvää eroa ei ole. Koodi samoilla heitoilla: 57 %, 7 ja 0,42.

* **Lopullisia painoja** ei voi testata riippumattomasti, koska kaikki pelit ovat opetuksessa.
* **Ihmisen merkitsemät 39 kulmaa:** keskivirhe 1,1 astetta. Merkinnät ovat mukana opetuksessa, joten tämä ei ole riippumaton testi.
* **Nopeus:** 0,5-1,8 s / mittaus (nykyinen 2,7-4,0 s) samalla koneella.

## Riippumaton testi Turussa: `THeEAsTpjXo` (Kalmari - Sinnemäki, 20.11.2026)

Peli otettiin mukaan vasta, kun Turun verkko oli valmis. 123 heittoa: heittopää mitattiin 113:sta ja kaukopää 92:sta.

**Kiertosuunta verrattuna tähtäykseen.** Kivi tähdätään kaarron vastaiselle puolelle, joten liukusuoran osuma kaukopään T-viivalla (vähintään 40 cm sivussa) kertoo suunnan ilman kahvaa (`suunta_tahtays.py`):

| Mittaus | Suunta sama kuin tähtäyksestä |
|---|---|
| Nykyinen koodi, heittopään kahva | 66 / 91 = 73 % |
| Nykyinen koodi, kaukopään kahva | 58 / 75 = 77 % |
| Verkko, heittopää, kaikki | 86 / 91 = 95 % |
| Verkko, heittopää, varmat | 74 / 77 = 96 % |
| Verkko, kaukopää, varmat | 40 / 40 = 100 % |

Nykyisen ohjelman lopullinen suunta on kahvamittaustaan parempi, koska se käyttää Turussa samaa tähtäystä ja kaartoa: palvelimen CSV:n suunta on sama kuin verkon 71 heitossa 79:stä.

**Päiden sopu** (66 heittoa, joissa kaukopään kohde on oikea kivi; 26 kohdetta oli kenkä, takki tai käsi, eikä verkko merkinnyt niistä yhtäkään varmaksi):

| | Suunta eri päissä eri | Yli 25 % pielessä | Tyypillinen ero | Korrelaatio |
|---|---|---|---|---|
| Nykyinen koodi | 45 % | 92 % | 59 astetta/s | 0,00 |
| Verkko | 12 % | 47 % | 11 astetta/s | 0,88 |
| Verkko, varma molemmissa päissä (45) | 4 % | 40 % | 9 astetta/s | 0,93 |

**Kierrosmäärä** (palvelimen CSV, 79 heittoa, joissa verkko on varma ainakin toisessa päässä): ero verkkoon on tyypillisesti 0,9 kierrosta ja yli yhden kierroksen 43 %:ssa heitoista, kun kierroksia on tyypillisesti 1,7.
Turku on siis edelleen selvästi Hyvinkäätä epätarkempi. Nopeus 0,7 s / mittaus (nykyinen 2,2 s).

**Rikkinäinen `halli2_bLgm` opetuksessa.** Verkko, joka ei ole nähnyt sitä missään vaiheessa, oli tällä pelillä hieman huonompi, ei parempi: keskivirhe 19,3 vs 16,8 astetta/s (eron 90 %:n väli -0,2...5,2), heittopään suunta 82 / 91 vs 86 / 91.
Video on siksi yhä mukana, mutta ilman pareja, joissa kaukopään kivi on eri heitosta.

**Uusi peli opetuksessa.** Alkuosalla (0-5000 s) jatko-opetettu verkko ja edellinen verkko mitattiin loppuosalla (34 heittoa): keskivirheen ero 0,3 astetta/s (90 %:n väli -2,3...0,9), eli eroa ei näy. Käytössä on jatko-opetettu verkko
(heittopään varmat suunnat 43 / 43, kaukopään 24 / 24 loppuosalla).

**Koko ohjelma** (`netti_live.py`, 3580-3960 s): kytkin pois antaa heitoissa 55 ja 60 samat kierteet kuin palvelin, kytkin päällä heiton 60 päät sopivat yhteen (-82 ja -68 astetta/s, 2,89 +- 0,15 kierrosta; ilman verkkoa +130 ja -27 astetta/s, 1,22 kierrosta).

## Rajoitukset

* Törmäys kaukopäässä muuttaa kierrettä. Jos ohjelma ei tunnista törmäystä, päät ovat ristiriidassa (`kierre_lahde = ristiriita`, `kierre_varma = 0`).
* Turku on selvästi Hyvinkäätä epävarmempi, ja syy on pääosin heittopäässä: kivi näkyy siellä vain 0,8 s (Hyvinkäällä 1,1-1,4 s, kaukopäässä 6 s). Laskettu epävarmuus oli Turun heittopäässä 1,5 kertaa liian pieni, joten se kerrotaan nyt
  (`LAHI_SD_MATALA`) ja kaukopää saa enemmän painoa. Hyvinkäällä laskettu epävarmuus vastaa toteutunutta hajontaa (suhde 0,9-1,0).
* **Turun toisessa videossa (`halli2_bLgm`) vasen iso kamera jää jälkeen muusta kuvasta.** Alussa (0-15 min) puoliskot ovat samassa ajassa, sen jälkeen ero kasvaa tasaisesti noin 6 s / 100 s: 93 s kohdassa 0:40, 216 s kohdassa 1:13 ja 368 s kohdassa 1:53.
  Mitattu vertaamalla isoa kuvaa saman pesän yläkameraan (tarkistettu kivien paikoista); kohdan 2:09 jälkeen vasen yläkamera puuttuu, joten eroa ei voi enää mitata. Oikea kamera ja sen yläkamera pysyvät samassa ajassa koko videon (ero enintään noin 1,5 s).
  Videosta ei siis saa hog-hog-aikoja, ja ohjelman kaukopäästä löytämä kivi on 15 minuutin jälkeen eri heitosta. Vika on tallenteessa, ei seurannassa.
* Muissa 20 pelissä puoliskot ovat samassa ajassa: ero 0,00-0,14 s; samoin `THeEAsTpjXo` (0,12 s) (heitot vasemmalta oikealle ja oikealta vasemmalle erikseen, mitattu aika verrattuna matkaan ja vauhteihin).
* Kaukopään väärä kohde (ihmisen pää) tunnistetaan vain punaisilla kivillä.
* Uuden hallin tai kameran tarkkuutta ei ole mitattu. Docker-konttia tai palvelinta ei ole kokeiltu verkon kanssa.
