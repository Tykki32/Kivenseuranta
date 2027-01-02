# Kierteen mittaus neuroverkolla ja kierteen hidastumislaki

**Oletuksena käytössä** (2.1.2027 alkaen). Pois ympäristömuuttujalla `NETTI_KIERRE_VERKKO=0` (Unraid: kontin asetus *Kierre neuroverkolla*); silloin kierre mitataan täsmälleen kuten ennen (ainoa muutos on aikaperustan korjaus, ks. alla). Uusia riippuvuuksia ei ole (NumPy ja OpenCV).

| Tiedosto | Sisältö |
|---|---|
| `kierreverkko.py` | mittaus molemmissa päissä (`arvioi`) ja kierrosmäärä uudella lailla (`yhdista_laki`) |
| `kierreverkko_paino.npz` | verkon painot, samat Hyvinkäälle ja Turkuun (vanhaa tiedostoa `kierreverkko_paino_matala.npz` ei enää käytetä, sen voi poistaa) |
| `kivi_paino.npz` | toinen verkko: onko seurattu kohde kivi vai ei (ks. Ei kivi) |
| `kulmaverkko.py` | verkkojen laskenta (NumPy); pohjana `Netti_01_01`:n tiedosto |
| `kivi_netti.py` | kiven seurannan raja 900 cm -> 1150 cm, kun verkko on käytössä (`LANE_Y_CM`) |
| `netti_seuranta.py` | kytkentä: `kierto_laske`, `_paivita_kierre`, `_kauko_kierto_aloita` (törmäyksen jälkeiset ruudut pois) |
| `kalibrointi_netti.py` | tyhjän hackin tunnistus sietää Turun jään sävyn, naarmut ja sumeat ruudut; pesän rengas löytyy, vaikka kuvassa on sininen pressu tai renkaassa on kiinni jotain sinistä (treenipeli 7.12.2026: aiemmin kalibrointi epäonnistui eikä yhtään heittoa löytynyt). **Tämä on käytössä aina**, myös ilman muuttujaa |

Jos verkko ei saa tulosta (liian vähän ruutuja, virhe), ohjelma käyttää nykyistä sapluunamittausta.

## Hidastumislaki

    d |omega| / dt = -(A + B |omega|) / v^Q,   A = 0,64,   B = 0,0128,   Q = 0,9      (omega astetta/s, v = kiven vauhti m/s)

Vauhdilla 1 m/s kierre hidastuu 2,0 % sekunnissa, kun kierre on 90 astetta/s, ja 3,4 % sekunnissa, kun se on 30 astetta/s; vauhdilla 2 m/s noin puolet näistä.

**Sovitus 2.1.2027** (`tools/kierreverkko_opetus/hidastuminen/`): 2056 heittoa 39 pelistä (Hyvinkää ja Turku), joissa kahvan täysi kulma tunnetaan kummassakin päässä. Kiertymä päästä päähän on silloin luettu kulmista, ja mallin pitää osua sekä siihen että
kaukopään kierteeseen. Lisäksi 2131 kaukopään sarjan kulmat kuva kuvalta, koska niissä kivi hidastuu lähes pysähdyksiin. Jokainen malli testattiin peleillä, jotka eivät olleet sovituksessa.

* **Muoto pysyi.** Pelkästä päästä päähän -aineistosta A + B on selvästi parempi kuin pelkkä B (hidastuminen verrannollinen kierteeseen; ero 287 log-yksikköä), neliöjuurimalli (98) ja vakio %/s (1004). Vapaat eksponentit, kivikohtainen kitka tai kierteen neliö eivät paranna.
* **Vauhdin eksponentti 1 -> 0,9.** Hitaassa vauhdissa (alle 0,6 m/s) vanha laki jarrutti liikaa. Kaukopään sarjat yksinään pitävät parhaana noin 0,85:tä, päästä päähän -aineisto noin arvoa 1; 0,9 säilyttää jälkimmäisen tarkkuuden (-16232, vanha -16234) ja parantaa edellistä 459 yksikköä.
* **Kierrosmäärä hog-hog ei tarkentunut:** ennusteen hajonta ilman lukitusta 26 astetta vanhalla ja uudella. Suurin virhe on heittopään kierteen mittaus: kiertymästä taaksepäin laskettuun verrattuna hajonta on 2,8 astetta/s (ohjelman ilmoittama 2,5).
* **Heittojen välinen vaihtelu** hidastumisessa on noin 13 %. Suunta, väri, halli ja pelin vaihe eivät vaikuta havaittavasti (alle 3 %).
* **Jäiden välinen ero on todellinen mutta pieni:** hidastuminen 0,86-1,15-kertainen (hajonta noin 8 %); pelin toisesta puolikkaasta laskettu kerroin parantaa toista puolikasta 44 yksikköä. Ohjelma käyttää yhtä lakia kaikille.
* **Lukitus kulmiin** uudella lailla: 2017 / 2056 heittoa, todennäköisyys keskimäärin 0,995. Valtaosa heitoista on opetuspeleistä, joten luku on hieman toiveikas; lukituksen vakiot osuivat uudelleen sovitettuina lähes samoihin arvoihin.

**Kierrokset koko radalla (`koko_rata`, sarake `kierre_koko_rata`):** irrotus -> hog ja hog -> pysähtyminen lasketaan nyt samalla lailla. Aiemmin ne laskettiin eksponentiaalisella vaimenemisella, joka ei tiedä kiven pysähtyvän. 296 heitossa, joissa kivi näkyy lähes pysähtymiseen asti,
eksponentiaalinen antoi loppuosaan tyypillisesti 29 astetta liikaa ja laki 6 astetta (vertailukohta on viimeinen luettu kulma, jonka jälkeen kivi vielä liikkuu noin 0,5 s). Alkuosaa irrotuksesta hogiin ei ole tarkistettu erikseen.

* `yhdista_laki` sovittaa kertoimen heittokohtaisesti (hajonta 30 %), kun kumpikin pää on mitattu. Jos vain toinen pää on varma, käytetään vain sitä (epävarma kaukopää on Turussa usein väärä kohde).
* Aiempi sovitus (30.12.2026: A = 0,57, B = 0,0157, Q = 1; 1056 heittoa 12 pelistä) käytti vain päiden kierteitä, ei kiertymää.

## Verkko ja opetus

Yksi verkko molemmille halleille: `Netti_01_01`:n `pieni`-rakenne kaksinkertaisilla leveyksillä (1,9 M parametria, 56 x 56 px leike, 60 kulmalokeroa, jakso 180 astetta; käytössä oleva verkko: ks. Verkko 2.1.2027). Verkko näkee aina yhden kuvan kerrallaan; kuvat yhdistää kierteeksi tavallinen laskenta.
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

## Ei kivi (31.12.2026)

Kaukopään seuranta etsii kiven väristä, joten se tarttui joskus ihmiseen: vaaleisiin hiuksiin, hattuun, oranssiin tai keltaiseen takkiin, paljaaseen käsivarteen, raitapaidan nauhaan tai punaiseen pirunsarveen (peli 05). Vääriä kohteita oli
treenipelissä 7.12. 8 / 43 ja Kalmari - Sinnemäessä noin 24 / 90 kaukopään seurannasta, muissa peleissä vähän tai ei yhtään.

* **Verkko:** kulmaverkko hienosäädettynä yhteen vastaukseen, kivi vai ei (`eikivi2.py`, `eikivi4.py`). Merkinnät: sarjat, joissa kahvaa ei nähdä kääntymässä tasaisesti, katsottiin silmin (244 sarjaa, joista 72 vääriä). Pyörimätön kivi ja jalkojen
  taakse jäävä kivi ovat kiviä.
* **Testi peleillä, jotka eivät olleet opetuksessa** (neljä ryhmää): 64 / 72 väärää kohdetta tunnistettiin, 2060 selvästä kivestä ei hylätty yhtään, 74 vaikeasta 1. Viisi kahdeksasta ohi menneestä oli pirunsarvia. Toimitettu verkko on opetettu
  kaikilla, joten sen tunnistuskyvystä uusiin asusteisiin kertoo vain tämä testi.
* **Käyttö:** `Saapuminen._on_kivi` tarkistaa 3-6 kuvaa ennen kuin saapuva kivi hyväksytään. Jos kohde ei ole kivi, haku jatkuu (tapahtuma `ei_kivi`). `kierreverkko.arvioi` hylkää kierteen, jos seuranta osuu väärään kohteeseen myöhemmin.

## Pidempi mittausmatka (31.12.2026)

* **Heittopää:** osa pelaajista irrottaa kivestä aikaisin (39-86 % heitoista yli 0,3 s ennen ohjelman irrotushetkeä), joten mittaus alkaa 0,6 s aiemmin (`ALKU_ETU_S`); verkko jättää itse pois kuvat, joissa käsi on kahvalla. Lisäksi kivi seurataan
  kuvan reunaan asti (Turku noin 1120 cm, Hyvinkää noin 910 cm; ennen 800 cm).
* **Kaukopää:** pysähtyneen kiven kuvat jätetään pois (`PYSAHTYNYT_CM`). Lähes pyörimätön kivi voi olla varma tulos (`HIDAS_SD`).
* **Nopea kierre:** haku ulottuu tarvittaessa 1080 asteeseen sekunnissa (ennen 420). Hyvinkään pelissä 06 yksi kivi pyöri 465 astetta sekunnissa.
* **Sivuvaikutus:** pidempi seuranta muuttaa heittolinjan arviota muutaman sentin T-viivalla (10 heittoa: -7 ... +2 cm), mikä on arvion oman epävarmuuden luokkaa. Ilman kytkintä mikään ei muutu (CSV tavulleen sama).

| Treenipeli 7.12. (60 min), sama kulmaverkko | Aiempi paketti | Tämä paketti |
|---|---|---|
| Kaukopäässä väärä kohde | 8 / 43 | 2 / 47, molemmat hylätään mittauksessa |
| Molemmat päät varmoja | 32 heittoa | 36 heittoa |
| Tyypillinen / keskimääräinen ero päiden välillä (nämä 36 heittoa) | 4,7 / 4,9 astetta/s | 1,9 / 3,3 astetta/s |
| Heittopään tyypillinen epävarmuus | 8 astetta/s | 3 astetta/s |

Muissa testipeleissä uusia kuvia kauempaa ei vielä ole; niissä pelkkä aikaisempi aloitus muutti tyypillistä eroa näin: Kalmari - Sinnemäki 5,7 -> 5,3, Hyvinkää 06 3,2 -> 2,8, Hyvinkää 02 4,4 -> 4,5.

## Siniset kivet (Turku, 31.12.2026)

Turun peleissä toisella joukkueella voi olla siniset kivet. Verkon kanssa ohjelma etsii myös ne (`kivi_netti.kivivarit`, `sininen_maski`; pois `NETTI_SINISET=0`). Pesän rengas, viivat ja pressu ovat samanvärisiä, joten sininen luetaan vain taustasta
poikkeavista kohdista, ja saapuva kivi tarkistetaan "ei kivi" -verkolla. Kello näyttää pelin kaksi väriä (`pelin_varit`). Testi (`cszlyeuK7IE`, 22 min): 13 punaista ja 9 sinistä heittoa. Verkko, joka ei ollut nähnyt sinisiä kiviä, oli varma
kaikista 22:sta heittopäässä ja 18 / 19 kaukopäässä; tyypillinen ero päiden välillä oli punaisilla 3,0 ja sinisillä 5,6 astetta/s. Peleissä, joissa ei ole sinisiä, tulos ei muuttunut.

**Kalibrointi** hyväksytään myös, kun sinisen renkaan ulkoreunan edessä on esine (`renkaan_osumat`): vähintään 75 % reunasta kohdallaan ja kolme muuta rengasta enintään 0,6 cm:n virheellä. Aiemmin mestaruussarjan peli 29.11. hylättiin tästä syystä.

## Aikaperustan (kellon) korjaus 1.1.2027 – koskee ohjelmaa myös ilman neuroverkkoa

Ohjelma päätti videon ensimmäisistä 150 ruudusta (5 s), onko virrassa kopioruutuja (25 r/s -lähde 30 r/s -videossa). Jos Turun tallenne alkoi liikkumattomalla kuvalla, koko peli luettiin 25 r/s -lähteenä: aika venyi jopa 22 % ja nopeudet
jäivät 10–20 % liian pieniksi. Nyt kopioruutujen osuus lasketaan vain ruuduista, joissa kivi liikkuu (`Analyysi._paata_fps_lahde`, `KOPIO_OSUUS_LIIKE`). Testit vanhaa ohjelmaa vastaan:

| Peli | Tulos |
|---|---|
| `THeEAsTpjXo` 0–30 min (virhe oli) | lähihogin nopeus muuttui 14 heitossa 24:stä, tyypillisesti +20 %; matkan ja hog–hog-ajan sekä mitattujen nopeuksien yli 8 %:n ristiriidat 5 / 17 -> 0 / 17 |
| `5hqF4JGuYEo` 0–15 min (aito 25 r/s) | CSV täsmälleen sama (25 heittoa) |
| Hyvinkää 06 ja 07, 0–13 min | CSV täsmälleen sama (13 ja 9 heittoa) |

Epäilyttävien pelien haku (`tools/etsi_hidas_kello.py`) ja uusinta-ajo vanhoja tuloksia korvaamatta: [`UUSINTA_AJO.md`](UUSINTA_AJO.md).

Aiemmin analysoidut Turun pelit voi ajaa uudelleen; virheen tunnistaa siitä, että 21,945 m / `hog_hog_s` on selvästi suurempi kuin nopeuksien `nopeus_hog1_m_s` ja `nopeus_hog2_m_s` keskiarvo.

## Kahvan suunta ja tarkka kierrosmäärä (2.1.2027)

Kulmaverkko lukee kahvan kulman vain puolen kierroksen jaksolla. Uusi osa (`u1`, `u2` samassa painotiedostossa) kertoo, kummin päin kahva on, joten kulma tunnetaan nyt koko kierroksella. Kulmalukemat eivät muuttuneet, koska verkon muihin kerroksiin ei koskettu.

**Kierrosmäärä lukitaan kahvan kulmiin** (`yhdista_laki(..., kulmat=)`): kiertymä päästä päähän = kaukopään kulma - heittopään kulma - 180° (kamera katsoo vastakkaiseen suuntaan) + täydet kierrokset. Täydet kierrokset ratkaisee nopeuksista laskettu kiertymä.

* `kierre_lahde` on `kulmista`, kun lukitus onnistui, ja uudessa sarakkeessa `kierre_lukitus_p` on sen todennäköisyys. Alle 90 %:n varmuudella (`LUKITUS_P`) ei lukita, vaan tulos lasketaan kuten ennen.
* `kierre_sigma` pienenee tyypillisesti 0,06:sta noin 0,01:een kierrokseen.
* **Ristiriita estää lukituksen.** Jos päiden kierteet eivät sovi yhteen hidastumislailla (`RISTIRIITA_CHI2` = 9 eli 3 hajontaa), toisessa päässä on mitattu väärää kiveä, kivi on törmännyt tai siihen on koskettu. Kierrosmäärä lasketaan silloin heittopäästä, `kierre_lahde` on
  `ristiriita` ja epävarmuus kaksinkertainen. Aiemmin lukitus ohitti tämän tarkistuksen, ja väärän kiven kulma saattoi lukita kierrosmäärän.
* **Kaukopään kulma riittää, kun sen kierre on epävarma.** Jos heittopää on varma ja kaukopään lukemat istuvat samalle radalle, kierrosmäärä ennustetaan heittopäästä ja lukitaan kaukopään kulmaan. Epävarman kierteen pitää sopia ennusteeseen, ja kulman pitää osua noin 60 asteen
  päähän siitä, koska epävarma kohde voi olla väärä kivi (`LUKITUS_YLLATYS_EPAVARMA` = 0,15). `kierre_lahde` on silloin `kulmista (kauko epavarma)`, joten nämä heitot voi suodattaa erikseen.

| Vanha ja uusi lukitus (2.1.2027) | Vanha | Uusi |
|---|---|---|
| Kierot Heittäjät (`4hX6eJKux18`), 84 lukittua heittoa | 84 lukittua | 83 samaa kierrosmäärää, 1 ristiriita (98) |
| Kalmari (`THeEAsTpjXo`), 78 lukittua heittoa | 78 lukittua | 76 samaa, 2 ristiriitaa (13 ja 53) |
| Ahrenberg (`NettiVideotKoko5`), koko peli videosta, 124 heittoa | 117 lukittua | samat 117, kaikki kierrosmäärät ennallaan |
| Simuloitu, väärä kivi varmana kaukopäässä: lukitus yli 90° väärin | 34 % | 8 % |
| Simuloitu, oikea kivi mutta kierre epävarma: virheen hajonta | 42° (ei lukitu) | 8° (68 % lukittuu) |
| Simuloitu, väärä kivi ja kierre epävarma: virhe yli 90° | 4,9 % | 5,6 % |

Ahrenberg ajettiin kokonaan uudella versiolla, ja vanha lukitus laskettiin samoista mittauksista (neljä heittoa ajettiin myös vanhalla ohjelmalla: samat tulokset). Pelissä ei ollut yhtään ristiriitaa. Kaukopään kierre oli epävarma kahdessa heitossa, eikä kumpikaan
lukittunut, koska liian harva lukema istui samalle radalle. Kaukopään kulmaan perustuvasta lukituksesta ei siis ole vielä esimerkkiä oikeasta pelistä.

Kierot Heittäjät ja Kalmari on laskettu CSV-tiedostoista, joissa ei ole kulmia eikä mittaushetkiä: kulmat on palautettu lukitusta kierrosmäärästä ja hetket arvioitu kiven radasta. Simuloinnissa väärän kiven kierre ja kulma on arvottu, joten sen osuudet riippuvat tästä oletuksesta.

Ristiriitaiset heitot katsottiin videolta. Väärää kiveä ei löytynyt yhdestäkään, vaan kiven kierre oli muuttunut matkalla:

| Heitto | Kierre heittopäässä -> kaukopäässä (astetta/s) | Mitä videolla näkyy | Vanha -> uusi kierrosmäärä |
|---|---|---|---|
| Kierot 98 | 104 -> 7 | Pelaaja työntää kiveä harjalla kaukopäässä. Vanha lukitus oli perusteeton. | 2,57 ± 0,02 -> 4,07 ± 0,34, ristiriita |
| Kalmari 13 | 47 -> 76 | Kierre kasvoi matkalla, joten kiveen on todennäköisesti koskettu kuvan ulkopuolella (kosketusta ei näy). Vanhan lukituksen kierrosluku ei ole varma. | 2,77 ± 0,02 -> 1,9 ± 0,4, ristiriita |
| Kalmari 53 | 50 -> 10 ja pian lähes 0 | Kierre pysähtyi melkein kokonaan ennen kiven pysähtymistä. Vanha lukitus oli todennäköisesti oikein. | 1,39 ± 0,02 -> 1,8 ± 0,3, ristiriita |

Tarkistus siis merkitsee epävarmaksi myös joitakin oikeita lukituksia, kun kierre on hidastunut poikkeuksellisen nopeasti.

**Opetus** (`tools/kierreverkko_opetus/suunta/`): heittopäässä kahvan heittäjän puoleinen pää osoittaa kierteen alussa aina heittäjään päin (-90 ... 90°, käyttäjän sääntö; tyypillisesti 42° pyörimissuunnan vastaisella puolella). Kaukopää opetettiin vain heitoista, joissa hidastumismalli ja pelkästä
heittopäästä oppinut verkko olivat samaa mieltä (1 233 heittoa, 51 eri mieltä) tai verkko oli yksimielinen ja malli epävarma (220). 36 peliä, 120 000 muunneltua kuvaa.

| Testi: 9 peliosaa, joita verkko ei ole nähnyt | Heittopää | Kaukopää |
|---|---|---|
| Suunta oikein, yksittäiset kuvat | 98,6 % | 98,2 % |
| Suunta oikein, heitot | 521 / 523 | 303 / 304 |

Kolmessa poikkeavassa heitossa väärässä oli silmin katsottuna merkintä, ei verkko (06 h465, `THeE` h325, 02 h219). Kun kummankin pään suunta luettiin vain verkolla, kiertymä erosi nopeuksista lasketusta alle 90° 97,8 %:ssa ja yli 135° 0,5 %:ssa 411 heitosta. Väärin päin luettu kahva näkyisi noin 180° erona.
Kierrosmäärä lukittuu 407 heitossa 411:stä, ja arvioitu todennäköisyys on keskimäärin 99 %. Todellista kierrosmäärää ei ole mitattu mistään, joten luku perustuu poikkeamien jakaumaan.

## Verkko 2.1.2027 (iso7) – KÄYTÖSSÄ

Rakenne sama kuin ennen, leveydet kaksinkertaiset (1,9 M parametria). Opetus Colabin L4:llä 2,5 h, 340 000 kuvaa, kukin noin 368 kertaa. Opetuskoodi: `tools/kierreverkko_opetus/colab/`.

* **Merkinnät:** kulmasta palkitaan ja rangaistaan vain kuvissa, joiden oikea kulma tiedetään heiton käyrältä, ja silloin aina samalla tavalla: varma oikea on paras, "en näe" keskellä ja varma väärä huonoin.
* **Keinotekoiset peitot:** jalka, käsivarsi tai harja kahvan päällä. Tavoite riippuu siitä, kuinka iso osa kahvasta jää näkyviin. Aiemmissa opetuksissa harjakuvan tavoite oli aina "en näe", mikä teki verkosta turhan aran.
* **Värit:** 45 %:ssa kuvista satunnaiset värit tai harmaasävy, 30 %:ssa selvästi eri valoisuus.

Testi peleillä, joita verkko ei ole nähnyt (02, 06, 09, 7.12. Turku, `Nru4oxJjcR4`, `mlPgS6GWABg`, `THeEAsTpjXo`); noin 74 000 kuvaa, joiden oikea kulma tiedetään. Käyrä on sovitettu kolmannen verkon lukemiin:

| | pieni5 | **iso7** |
|---|---|---|
| Varmoja lukemia (raja 0,7) | 96,6 % | 97,7 % |
| Tyypillinen virhe | 1,60° | 1,52° |
| Varmoista yli 15° pielessä | 0,24 % | 0,19 % |
| Varmoja, kun kahvasta näkyy 40–80 % (keinotekoinen peitto) | 43 % | 82 % |
| Varmoja, kun kahvasta näkyy alle 10 % | 5 % | 2 % |
| Harmaasävykuvista varmoja | 56 % | 96 % |
| Heittoja, joissa molemmat päät varmoja | 395 | 401 |
| Päiden ero samoissa 393 heitossa, keskiarvo | 4,63 °/s | 4,70 °/s |

Kuvakohtainen parannus on selvä kaikissa ryhmissä. Päiden ero ei muuttunut (muutos -0,07, 95 % väli -0,20 ... 0,07): se tulee lähinnä heittojen omasta vaihtelusta, ei lukemisesta. Laskenta on noin kaksi kertaa hitaampaa (noin 3,5 s heittoa kohti, pieni verkko 1,8 s).

## Kulmaverkko 1.1.2027 (pitkä opetus näytönohjaimella, korvattu 2.1.2027)

Samankokoinen verkko (0,48 M parametria) opetettiin Colabin T4:llä 305 000 kuvalla (36 aineistoa, kukin kuva 77 kertaa) ja vuorotellen hidastumismallin kanssa. Testipelit eivät olleet opetuksessa (02, 06, 09, 7.12. Turku, `Nru4oxJjcR4`,
`mlPgS6GWABg`, `THeEAsTpjXo`). Vertailussa myös kaksi kertaa leveämpi verkko (1,9 M parametria, 2,4 kertaa hitaampi), jota ei otettu käyttöön, koska sen hyöty jäi pieneksi.

| | Aiempi | Pieni (1.1.2027) | Leveämpi |
|---|---|---|---|
| Yhden kuvan kulmavirhe, vapaa kivi | 1,6° | 1,3° | 1,2° |
| Yhden kuvan kulmavirhe, 0,6 s ennen irrotusta | 4,0° | 2,8° | 2,7° |
| Molemmista päistä varma mittaus (heittoja) | 380 | 388 | 389 |
| Päiden välinen ero, samat 369 heittoa (keskiarvo) | 4,5 °/s | 4,3 °/s | 4,4 °/s |

Päiden välinen ero ei enää johdu verkosta: kolmen verkon virheet samoissa heitoissa korreloivat 0,80–0,94, ja verkkokohtainen osa on noin 2 °/s. Katselusuunta ja kulmasta riippuva lukuharha (alle 1°) eivät selitä loppua (noin 4,4 °/s).
"Ei kivi" -tarkistus käyttää edelleen omaa verkkoaan (`kivi_paino.npz`).

## Testit (aiempi paketti, aiempi kulmaverkko)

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

* **31.12. illan opetuskierrokset eivät parantaneet kulmaverkkoa**, joten se on sama kuin aiemmin. Kokeiltiin vaihemallia (käsi / välivaihe / vapaa, `opeta5.py`) sekä viittä uutta peliä ja sinisiä kiviä. Tyypillinen ero (varmat heitot, nykyinen ->
  uusin): treenipeli 7.12. 1,9 -> 2,1, `Nru4oxJjcR4` 4,2 -> 4,6, Kalmari - Sinnemäki 5,5 -> 4,9, Hyvinkää 06 2,8 -> 2,9, 02 4,5 -> 5,0, 09 3,8 -> 3,9 astetta/s.
* Eivät muuttaneet tulosta mitattavasti: kuvan kierron poisto, värin arvonta, kirkkauden ja kontrastin tasaus sekä Kalmari - Sinnemäen lisääminen opetukseen (viimeinen kierros).
* **Epävarmuus:** Turun heittopään toteutunut hajonta on 0,8 (1080p) ja 1,2 (720p) kertaa laskettu; kerroin `LAHI_SD_MATALA` on 1,1.

**Koko ohjelma** (`netti_live.py`, treenipeli 7.12., 1500-1900 s alkuperäisestä videosta): verkon kanssa kaikki viisi mitattua heittoa olivat varmoja ja kierrosmäärän epävarmuus oli 0,08-0,19 kierrosta. Ilman verkkoa varmoja oli kaksi viidestä
ja epävarmuus 0,11-1,50 kierrosta. Myös Hyvinkään pätkä (peli 06) ajettiin läpi virheittä.

## Kierteen alku heittopäässä

Pelaaja pitää kahvaa ensin lähes paikallaan ja antaa kierteen vasta irrotuksessa. Mittaus alkaa siksi kulmien taitteesta (`kierreverkko.arvioi`), ei enää kiinteästi 0,6 s ennen ohjelman irrotushetkeä:

1. Kierre sovitetaan ensin selvästi irrotuksen jälkeisiin kuviin.
2. `kierteen_alku` hakee kulmista hetken, josta alkaen kierre on tasainen (haku alkaa `ALKU_HAKU_S` = 2 s ennen irrotushetkeä). Sitten kierre sovitetaan uudelleen siitä alkaen.
3. Ellei selvää taitetta ole, alku siirtyy aikaisemmaksi niin kauan kuin kulmat osuvat samalle radalle (`irti_radan_mukaan`).
4. `alku_pois` siirtää alkua myöhemmäksi, jos ensimmäiset lukemat ovat yhtenäisesti sivussa radasta.

Ellei tulos ole varma, mittaus alkaa kuten ennen. Käytetty alku on tuloksessa `t_irti`. Painoissa on myös tulos "käsi kahvalla" (`h/w`, `h/b`), mutta ohjelma ei käytä sitä: yhdestä kuvasta ei näe, onko kierre jo alkanut.

**Verkko 1.1.2027 (pieni5, korvattu 2.1.2027).** Opetus Colabissa: heittopään merkinnät heiton omasta kierteestä (kaukopään arvo vain ennakkona), heitot ilman kaukopäätä mukaan, käsi kahvalla kolmantena tuloksena. Yhdeksän pelin osaa, joita verkko ei ole nähnyt:

| | Edellinen verkko | Uusi verkko, `LUKU_RAJA` 0,7 |
|---|---|---|
| Vapaa heittopää: varmoja kuvia / niistä yli 15 astetta pielessä | 98,8 % / 0,25 % | 97,8 % / 0,15 % |
| Kaukopää: varmoja kuvia / niistä yli 15 astetta pielessä | 95,3 % / 1,18 % | 93,3 % / 0,65 % |
| Heitot, joissa molemmat päät varmoja (uusi alun haku mukana) | 390 | 395 |
| Päiden ero samoissa 389 heitossa, mediaani / keskiarvo (raja 40) | 3,61 / 4,77 astetta/s | 3,44 / 4,57 astetta/s |

Päiden eron muutos ei ole tilastollisesti merkitsevä (parannus 0,20, 95 % väli -0,03 ... 0,41). **Tunnettu heikkous:** kun käsivarsi peittää kahvan kokonaan (käyttäjän arvioimat Turun 20.11. heitot 125, 175, 287, 307, 313 ja 371), verkko lukee rajalla 0,5
käsivarren suunnan varmana 38 %:ssa heiton alun kuvista (edellinen verkko 0 %), rajalla 0,7 enää 5 %:ssa.

## Rajoitukset

* Törmäys kaukopäässä muuttaa kierrettä. Jos ohjelma ei tunnista törmäystä, päät ovat ristiriidassa (`kierre_lahde = ristiriita`, `kierre_varma = 0`). Kierrosmäärä lasketaan silloin varmasta heittopäästä, koska kaukopäässä kivi on voinut törmätä tai vaihtua. Kahdeksassa testipelissä (388 heittoa, molemmat päät varmoja)
  ristiriitaisia oli 8, ja niihin kuuluivat kaikki yli 40 astetta/s erot (3). Muissa 380 heitossa ero oli alle 10 astetta/s 93 %:ssa ja suurimmillaan 23 astetta/s.
* 720p-kuvassa keltaisen kiven kahva erottuu heittopäässä huonosti. 1080p on selvästi parempi.
* Heittopään merkinnät perustuvat hidastumislakiin. Jos laki olisi väärin, sama virhe siirtyisi osittain verkkoon, eikä päiden sopu paljastaisi sitä. Laki on sovitettu ennen tätä opetusta aiemmalla verkolla.
* Muutamissa Turun videoissa kamerat ovat eri ajassa: `halli2_bLgm`:ssä ero kasvaa yli 6 minuuttiin, `CDUwn4cXWyw`:ssä se on vakio 1,7 s ja `THeEAsTpjXo`:ssa 0,28 s. Hog-hog-ajat ovat niissä väärin. Vakion aikaeron löytää ja korjaa `tools/kameroiden_aikaero.py` (ohje: [`UUSINTA_AJO.md`](UUSINTA_AJO.md), kohta 6).
* Uudenlainen asuste voi yhä huijata "ei kivi" -verkkoa, kunnes siitä on kuvia opetuksessa.
* Docker-konttia ei ole kokeiltu verkon kanssa live-käytössä. Sama seuranta ja "ei kivi" -verkko pyörivät palvelimella kivien leikkauksessa (`leikkaa_kivet2.py`).
