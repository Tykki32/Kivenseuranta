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

    d |omega| / dt = -(A + B |omega|) / v,   A = 0,87,   B = 0,0102      (omega astetta/s, v = kiven vauhti m/s)

Vauhdilla 1 m/s kierre hidastuu 2,0 % sekunnissa, kun kierre on 90 astetta/s, ja 3,9 % sekunnissa, kun se on 30 astetta/s; vauhdilla 2 m/s puolet näistä. Alkuperäinen oletus oli vakio 2,1 %/s, ja 30.12. aamun malli (A = 0, B = 0,0246) antoi saman
prosentin kaikille kierteille.

* **Sovitus:** 1514 heittoa 19 Hyvinkään pelistä, kummankin pään kierre mitattu verkolla toisistaan riippumatta, virhe sallittu molemmissa päissä. 90 %:n välit (pelit arpoen) A 0,76-1,03 ja B 0,008-0,012.
* **Testi pelillä, joka ei ollut sovituksessa** (yksi peli kerrallaan sivussa): log-uskottavuus / heitto -2,665, aamun malli -2,862, pelkkä A -2,740. Ero on 298 yksikköä koko aineistossa. Vauhdin eksponentiksi tuli 0,95-0,97, joten 1/v sopii.
  Kitka, kiven väri ja kierteen suunta eivät selitä jäännöstä.
* **Pelkästä kaukopäästä** (980 sarjaa, ei heittopäätä) näkyy sama: suhteellinen hidastuminen vauhdilla 1 m/s on 3,5 %/s kierteellä 15-25 astetta/s ja 1,6 %/s yli 70 astetta/s. Taso on siellä noin neljänneksen lakia pienempi; syytä ei tiedetä.
* **Pelien välinen ero** kutistui: kerroin lakiin on 0,69-1,24 (aamun mallissa vakio vaihteli 0,017-0,041). Suurin osa pelin Hakala-Rissanen poikkeavasta arvosta johtui siis hitaista kierteistä, ei jäästä (kerroin nyt 1,2).
* `yhdista_laki` sovittaa kertoimen heittokohtaisesti (hajonta 30 %, jolla ilmoitettu epävarmuus vastaa toteutunutta: suhde 1,04), kun kumpikin pää on mitattu.

## Verkko ja opetus

Verkko on `Netti_01_01`:n `pieni`-rakenne (0,48 M parametria, 56 x 56 px top-down-leike, 60 kulmalokeroa, jakso 180 astetta), jatko-opetettu sen painoista. Merkinnät syntyvät itseopetuksella: ruutujen kulmajakaumiin sovitetaan
kiertorata hidastumislailla, päät sidotaan toisiinsa heikosti, ja rata antaa jokaisen ruudun kulman, myös silloin kun harja tai jalka peittää kahvan. Nykyisen koodin kulmia tai kierteitä ei käytetty opetuksessa.
Turussa kamera on matalammalla ja paikka heiluu, joten leike keskitetään kahvan värillisen kannen mukaan ja verkolla on omat painot.

| Aineisto (lopulliset painot) | Pelejä | Sarjoja | Ruutuja |
|---|---|---|---|
| Hyvinkää | 19: kaikki alkuperäiset videot 01-15, Immonen-Suuripää sekä Rantamäki-Häkkinen, Saarelainen-Rantamäki ja Rantamäki-Ahrenberg | 3565 | 259 065 |
| Turku | 2: `halli2_N6` ja `halli2_bLgm` kokonaan (jälkimmäisestä päät yhdistetty vain ensimmäisiltä 15 minuutilta) | 331 | 26 454 |

Käsitelty on kaikki pelit kokonaan; videoista on ohitettu vain heittojen väliset tauot. Opetukseen kelpaavat sarjat, joissa verkon ruutukulmat noudattavat yhtä kiertorataa. `halli2_bLgm`:stä kaukopää mitattiin vain noin joka viidennestä heitosta,
koska videon puoliskot ovat eri ajassa (ks. Rajoitukset). Annotoituja `kivenseuranta_*.mp4`-videoita ei käytetty, koska niissä on grafiikkaa kivien päällä.

## Väärä kohde kaukopäässä

Pelissä Isoniemi-Wickström seuranta oli seitsemässä punaisen kiven heitossa kaukopäässä ihmisen päässä eikä kivessä, ja nykyinen koodi antoi osalle niistä silti kierteen. `kierreverkko.punaista` hylkää mittauksen, jos punaista kantta ei näy
missään vaiheessa. Koko ohjelmalla ajettuna (heitto hetkellä 1054 s): ennen 1,59 kierrosta "kahdesta mittauksesta", nyt 2,04 kierrosta heittopään mittauksesta. Vika on seurannassa, ei kierteen mittauksessa: myös kiven rata on noissa heitoissa väärä.

## Testit

Totuutta ei ole, joten mittari on päiden sopu: heitto- ja kaukopää mitataan eri kameroilla tietämättä toisistaan, ja niiden suhteen pitää noudattaa hidastumislakia. Nykykoodin luvut ovat pelien CSV-tiedostoista.

**Pelit, joita testattu verkko ei ollut nähnyt.** Testattu verkko on edellinen versio (opetettu 7 pelillä), koska lopullisen verkon opetuksessa ovat mukana kaikki pelit. Koodi ja verkko on arvioitu samalla uudella lailla:

| Peli | Heittoja | Koodi: yli 25 % pielessä | Verkko: yli 25 % pielessä | Suunta eri päissä: koodi -> verkko |
|---|---|---|---|---|
| 01 Kalpamaa-Kauste | 102 | 58 % | 26 % | 4 -> 1 |
| 02 Uusipaavalniemi-Vähälä | 110 | 68 % | 21 % | 7 -> 2 |
| 03 Kiiskinen-Vähälä | 75 | 33 % | 21 % | 3 -> 0 |
| 04 Äikiä-Siltanen | 111 | 49 % | 23 % | 1 -> 0 |
| 05 Isoniemi-Wickström | 73 | 45 % | 12 % | 0 -> 4 (väärä kohde, ks. yllä) |
| 06 Kiiskinen-Rantamäki | 91 | 42 % | 6 % | 2 -> 0 |
| 07 Hakala-Rissanen | 93 | 46 % | 25 % | 2 -> 3 |
| 08 Nilhamn-Kuosmanen - Isoniemi | 100 | 41 % | 11 % | 0 -> 2 |
| 09 Julkunen - Nilhamn-Kuosmanen | 88 | 31 % | 7 % | 0 -> 0 |
| 11 FiBa - Craig's Shoes | 93 | 33 % | 6 % | 0 -> 0 |
| 12 VHCC - Team Åland | 72 | 67 % | 21 % | 5 -> 1 |
| Rantamäki-Ahrenberg | 110 | 24 % | 4 % | 0 -> 1 |
| **Yhteensä** | **1118** | **45 %** | **15 %** | **24 -> 14** |

Aamun lailla samat luvut olivat koodi 50 % ja verkko 20 %. Kun lain kertoimet sovitetaan ilman testattavaa peliä, verkon luku on 14,8 %. Hajonta (ln-suhde) on 0,31 -> 0,12.

**Mistä loput 15 % tulevat?**

* Heitoissa, jotka ohjelma merkitsee varmoiksi (1054), osuus on 12 %. Raja on suhteellinen, joten se on tiukka hitaille kierteille: ero päiden välillä on tyypillisesti 5 astetta/s.
* Heittopään kulmista ei löytynyt järjestelmällistä virhettä (kulma, puoli, etäisyys; peli kerrallaan sivussa), eikä ikkunan rajaaminen auta. Kivi näkyy siellä noin 1,4 s, ja kulmat ovat noin 1-2 asteen tarkkoja.
* Yksittäisissä heitoissa syynä on heittäjän käsi kahvassa koko ikkunan ajan, osuma toiseen kiveen, jota ohjelma ei tunnistanut, tai kahvan peittyminen kaukopäässä. Keltaiset kivet ovat osassa peleistä selvästi huonompia (peli 01: 33 % / punaiset 10 %).
* **Vaikutus kierrosmäärään:** kahdesta päästä mitattuna ilmoitettu epävarmuus on tyypillisesti 3,7 % (noin 0,08 kierrosta). Pelkästä heittopäästä ennustettuna ero kahden pään tulokseen on tyypillisesti 4,3 % (vakio 2,1 %/s: 5,8 %, aamun laki 4,2 %), eli
  uusi laki ei tarkenna kierrosmäärää enää käytännössä.

**Auttoiko lisäaineisto?** Hyvin vähän. Verkko, jonka opetukseen lisättiin viisi uutta peliä, ja edellinen verkko mitattiin samoilla 597 heitolla seitsemästä pelistä, joita kumpikaan ei ollut nähnyt: yli 25 % pielessä 17,6 % vs 18,9 %,
keskivirhe 0,165 vs 0,168 (eron 90 %:n väli -0,000...0,007). Turussa sama koe (`halli2_N6` 2200 s alkaen, 61 heittoa): 46 % vs 49 %, suunta väärin 2 vs 5, mutta hajonta 0,34 vs 0,29, eli selvää eroa ei ole. Koodi samoilla heitoilla: 57 %, 7 ja 0,42.

* **Lopullisia painoja** ei voi testata riippumattomasti, koska kaikki pelit ovat opetuksessa.
* **Ihmisen merkitsemät 39 kulmaa:** keskivirhe 1,1 astetta. Merkinnät ovat mukana opetuksessa, joten tämä ei ole riippumaton testi.
* **Nopeus:** 0,5-1,8 s / mittaus (nykyinen 2,7-4,0 s) samalla koneella.

## Rajoitukset

* Törmäys kaukopäässä muuttaa kierrettä. Jos ohjelma ei tunnista törmäystä, päät ovat ristiriidassa (`kierre_lahde = ristiriita`, `kierre_varma = 0`).
* Turku on selvästi Hyvinkäätä epävarmempi, ja syy on pääosin heittopäässä: kivi näkyy siellä vain 0,8 s (Hyvinkäällä 1,1-1,4 s, kaukopäässä 6 s). Laskettu epävarmuus oli Turun heittopäässä 1,5 kertaa liian pieni, joten se kerrotaan nyt
  (`LAHI_SD_MATALA`) ja kaukopää saa enemmän painoa. Hyvinkäällä laskettu epävarmuus vastaa toteutunutta hajontaa (suhde 0,9-1,0).
* **Turun toisessa videossa (`halli2_bLgm`) vasen iso kamera jää jälkeen muusta kuvasta.** Alussa (0-15 min) puoliskot ovat samassa ajassa, sen jälkeen ero kasvaa tasaisesti noin 6 s / 100 s: 93 s kohdassa 0:40, 216 s kohdassa 1:13 ja 368 s kohdassa 1:53.
  Mitattu vertaamalla isoa kuvaa saman pesän yläkameraan (tarkistettu kivien paikoista); kohdan 2:09 jälkeen vasen yläkamera puuttuu, joten eroa ei voi enää mitata. Oikea kamera ja sen yläkamera pysyvät samassa ajassa koko videon (ero enintään noin 1,5 s).
  Videosta ei siis saa hog-hog-aikoja, ja ohjelman kaukopäästä löytämä kivi on 15 minuutin jälkeen eri heitosta. Vika on tallenteessa, ei seurannassa.
* Muissa 20 pelissä puoliskot ovat samassa ajassa: ero 0,00-0,14 s (heitot vasemmalta oikealle ja oikealta vasemmalle erikseen, mitattu aika verrattuna matkaan ja vauhteihin).
* Kaukopään väärä kohde (ihmisen pää) tunnistetaan vain punaisilla kivillä.
* Uuden hallin tai kameran tarkkuutta ei ole mitattu.
