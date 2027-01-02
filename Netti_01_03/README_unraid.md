# Kivenseuranta – palvelinversio (Netti_01_03): Unraid / Docker

> **Netti_01_03** on `Netti_01_02`:n jatkoversio, jossa muistin- ja prosessorinkäyttöä on pienennetty (analyysin tulokset samat). Se rakennetaan omaksi kuvakseen
> `kivenseuranta:01_03`, joten edellinen toimiva versio (`Netti_01_02`, kuva `kivenseuranta:latest`) säilyy: paluu vanhaan = kontin *Repository*-kenttään takaisin `kivenseuranta:latest`.

Tämä kansio on `Netti_01_01`:n **palvelimella ajettava versio**: sama analyysi (kiven tunnistus, liuku, irroitus, nopeus, kierre, joukkueiden kello), mutta ilman ikkunaa. Ohjelma pakataan
Docker-kuvaksi, jota Unraid (tai mikä tahansa Linux-palvelin, jossa on Docker) ajaa kontissa. Tulokset (CSV ja kuvallinen mp4) kirjoitetaan jakokansioon, ja kuvaa, lokia ja tiedostoja
voi katsoa selaimella osoitteessa `http://PALVELIN:63884`.

Analyysin algoritmit ovat täsmälleen samat kuin `Netti_01_01`:ssä; heittojen CSV on koeajossa tavu tavulta sama kuin natiivissa C++-ajossa (ks. [Testaus](#testaus)). Algoritmien dokumentaatio on
tiedostossa [`README_netti.md`](README_netti.md), tämä tiedosto kertoo vain palvelinajosta.

**Mitä on testattu ja mitä ei.** Kuva rakennettiin ja ajettiin oikeassa Docker-ympäristössä (Ubuntu 24.04 -pohja, Python 3.12, Docker 29): rakennus, kaikki testit kontissa (vanha testisarja, 494 tarkistusta, ja
palvelinversion 151 tarkistusta), videoleikkeen analyysi (tiedosto, `--nopea` ja reaaliaika), selainnäkymä, kansion valvonta, PUID/PGID, `docker stop` kesken ajon (tallenne ja CSV valmistuvat)
sekä virhetilanteet. **Ei testattu:** ajoa itse Unraid-koneella, YouTube-yhteyttä (testiympäristön verkko esti youtube.com:n; yt-dlp, deno ja ffmpeg on varmistettu kuvassa) eikä
GPU-koodausta. Ne ovat ensimmäisen oikean käyttökerran riskikohdat; ohjeet niiden selvittämiseen ovat alla.

---

## 1. Pikaohje (Unraid)

Nimet ovat vapaita; tässä oppaassa kaikki on nimetty `kivenseuranta`: jakokansio (share) `kivenseuranta`, Docker-kuva `kivenseuranta:01_03` ja kontti `kivenseuranta`. Erillistä rakennuskansiota ei tarvita.

1. **Luo jakokansio.** Unraidin web-käyttöliittymä → *Shares* → *Add Share* → nimeksi `kivenseuranta`. Levyksi käy array tai cache. Varmista, että SMB-jako (*Export*) on päällä ja että oma käyttäjäsi
   saa kirjoittaa siihen. Isot mp4-tiedostot kannattaa pitää levyryhmän jaossa.
2. **Kopioi ohjelma omalta koneeltasi.** Avaa Windowsin Resurssienhallinnassa `\\PALVELIN\kivenseuranta` (PALVELIN = Unraidin nimi, oletus `Tower`, tai IP-osoite) ja kopioi sinne koko kansio `Netti_01_03`
   sellaisenaan. Tarkista, että tiedosto `\\PALVELIN\kivenseuranta\Netti_01_03\Dockerfile` löytyy suoraan (ei sisäkkäistä `Netti_01_03`-kansiota). Rakennuksen jälkeen kansion voi poistaa; sitä tarvitaan
   vain päivityksissä.
3. **Rakenna kuva** Unraidin terminaalissa (oikean yläkulman `>_`); ensimmäisellä kerralla muutama minuutti, lataa noin 1 Gt:
   ```bash
   cd /mnt/user/kivenseuranta/Netti_01_03
   docker build -t kivenseuranta:01_03 .
   ```
   Lopuksi `docker images kivenseuranta` näyttää kuvan.
4. **Kopioi mallipohja Unraidiin** (samassa terminaalissa):
   ```bash
   mkdir -p /boot/config/plugins/dockerMan/templates-user
   cp /mnt/user/kivenseuranta/Netti_01_03/unraid/kivenseuranta.xml /boot/config/plugins/dockerMan/templates-user/my-kivenseuranta.xml
   ```
5. **Lisää kontti:** *Docker*-välilehti → *Add Container* → *Template*-valikosta `kivenseuranta` (*User templates*; päivitä sivu, jos sitä ei näy). Jätä **Lähde (NETTI_LAHDE)** tyhjäksi, niin kontti valvoo kansiota
   `video` ja linkkilistaa `youtube.txt`. Paina *Apply*. Jos Unraid yrittää ensin ladata kuvaa verkosta ja antaa virheen `pull access denied`, se on odotettua, koska kuva on paikallinen; kontin pitäisi silti
   syntyä. (Vaihtoehto: [`docker-compose.yml`](docker-compose.yml) Compose Managerilla tai `docker compose up -d`.)
6. **Kokeile.** Ensimmäisen käynnistyksen jälkeen share-kansioon ilmestyvät kansiot `video`, `ulos` ja `kalibroinnit`. Kopioi videotiedosto kansioon `video`; analyysi alkaa noin 1–2 minuutin kuluttua, kun
   tiedosto on pysynyt muuttumattomana 30 s. **YouTube-linkit** kirjoitetaan tekstitiedostoon `youtube.txt` (jakokansion juuressa), yksi per rivi: kontin ei tarvitse käynnistyä uudelleen
   ([Käyttö c](#3-käyttö-tavallisimmat-tilanteet)). Selainnäkymä (`http://PALVELIN:63884`; *Docker*-välilehden kontin kuvake → *WebUI*) on auki ajon aikana ja valvonnan odotuksen aikana (silloin sivu kertoo, ettei analyysia ole käynnissä, ja siitä pääsee
   [pelaajatilastoon](#6-tulokset-ja-selainnäkymä)); portti on hetken kiinni jokaisen ajon alussa (YouTube-videolla kalibroinnin ajan).
   Portti on valittu harvinaiseksi, ettei se törmää tavallisiin palveluihin ([Asetukset](#2-asetukset-ympäristömuuttujat)). Lokin näet kontin kuvakkeesta (*Logs*); tulokset tulevat kansioon `ulos`.
7. **Käynnistys koneen mukana:** *Docker*-välilehdellä kontin kohdalta *Autostart* päälle.

**Jos mallipohja ei toimi**, samat asetukset yhdellä komennolla:

```bash
docker run -d --name kivenseuranta --restart unless-stopped --stop-timeout 90 \
  --log-opt max-size=20m --log-opt max-file=5 \
  -p 63884:63884 -v /mnt/user/kivenseuranta:/data \
  -e PUID=99 -e PGID=100 -e TZ=Europe/Helsinki \
  kivenseuranta:01_03
```

Lähteeksi voi antaa myös kiinteän YouTube-tunnuksen tai -osoitteen asetuksella `NETTI_LAHDE` ([YouTube](#5-youtube)), mutta helpompaa on linkkilista `youtube.txt`.

---

## 2. Asetukset (ympäristömuuttujat)

Kaikki ovat valinnaisia. Tyhjä arvo tarkoittaa samaa kuin asettamatta jättäminen (Unraidin mallipohja välittää myös tyhjät). Luvuissa desimaalipilkku kelpaa.

| Muuttuja | Oletus | Merkitys |
|---|---|---|
| `NETTI_LAHDE` | kansio `/data/video` ja linkkilista `/data/youtube.txt` (valvonta) | Mitä analysoidaan: **YouTube-tunnus tai -osoite**, suora virran osoite (`http`/`https`/`rtsp`/`m3u8`), **videotiedosto** (`/data/video/peli.mp4` tai pelkkä `peli.mp4`), **kansio** tai **kuvio** (`/data/video/*.mp4`). Kiinteä YouTube-lähde vaatii kontin asetusten muuttamisen aina, kun osoite vaihtuu; vaihtuville osoitteille käytä linkkilistaa (jätä tämä tyhjäksi) |
| `NETTI_LINKIT` | `/data/youtube.txt` | Linkkilista: tekstitiedosto, jossa on yksi YouTube-tunnus tai verkko-osoite per rivi (`#` aloittaa kommentin). Luetaan joka valvontakierroksella, joten uuden linkin lisäys ei vaadi uudelleenkäynnistystä. Toimii vain kansion valvonnassa. `ei` = pois käytöstä |
| `NETTI_JATKUVA` | kansiolle 1, muulle 0 | Valvonta: kun ajo päättyy (video valmis, live-lähetys loppui, YouTube-lähetystä ei vielä ole), odotetaan `NETTI_ODOTUS_S` s ja yritetään uudelleen. Kansiossa uudet videot ja linkkilistan uudet linkit analysoidaan, valmiit eivät toistu |
| `NETTI_VIDEO` | 1 | Tallenna kuvallinen mp4 (`ulos/kivenseuranta_*.mp4`). 0 = vain CSV |
| `NETTI_CSV` | 1 | Tallenna heittojen tiedot CSV:hen |
| `NETTI_KIERRE_VERKKO` | 1 | Kierteen mittaus neuroverkolla (ks. `README_kierreverkko.md`). `0` = aiempi sapluunamittaus: kevyempi, mutta ei sinisiä kiviä, "ei kivi" -tarkistusta eikä kierrosmäärän lukitusta kahvan kulmiin |
| `NETTI_VIIVE` | 10 | Kuva tulee tämän verran (s) analyysin perässä (vaikuttaa näkymään ja tallenteen piirtoon) |
| `NETTI_KANSIO` | – | Kalibrointikansio (nimi tai polku), jota käytetään sellaisenaan; ohittaa `NETTI_KALIBROINTI`:n ([Kalibrointi](#4-kalibrointi)) |
| `NETTI_KALIBROINTI` | uusi | Ilman `NETTI_KANSIO`:ta: `uusi` = jokainen video kalibroidaan aina uudelleen omista ruuduistaan (tiedosto noin 1 min, YouTube noin 0,5–2 min, YouTube-live 2–10 min ennen analyysia). `valitse` = käytetään ensimmäistä videoon sopivaa vanhaa kalibrointia ja uusi tehdään vain, jos mikään ei sovi |
| `NETTI_PAINOTETTU` | 1 | Kalibroinnin taustakuva (moodikuva) painotettuna mediaanina: ohjelman mukana oleva yleinen tyhjän jään kuva (`vertailukuva_yleinen.png`) sovitetaan videoon, ja alun 2 minuutin ruuduista jätetään pois ihmiset, kivet ja niiden ympäristö pikseleittäin. Lisää kalibrointiin noin 30 s. 0 = tavallinen mediaani kuten ennen |
| `NETTI_NOPEA` | 1 | Tiedostolle: ajetaan niin nopeasti kuin ehtii (tulos ei riipu ajoituksesta). 0 = reaaliaikaa (esim. kun halutaan katsoa selaimessa kuin lähetystä) |
| `NETTI_ALKU`, `NETTI_LOPPU` | – | Tiedostolle: aloitus ja lopetus videossa (s) |
| `NETTI_AANI` | auto | Ääni tallenteeseen: `auto` (YouTube: oma ääniraita, tiedosto: tiedoston ääni), `ei`, tai polku / osoite. Live-lähetyksen ääntä ei liitetä |
| `NETTI_KOODEKKI` | cpu | `cpu` = H.264 prosessorilla (libx264), `auto` / `gpu` = kokeilee laitteistokooderia ([GPU](#7-resurssit-ja-suorituskyky)) |
| `NETTI_X264_PRESET` | superfast | `ultrafast` = kevein prosessorille ja suurin tiedosto; `veryfast` = pienempi tiedosto |
| `NETTI_PUSKURI` | auto | Kuvan viivepuskuri (kuva näytetään `NETTI_VIIVE` sekuntia analyysin perässä): `auto` / `yuv` = YUV 4:2:0, puolet muistista; `bgr` = kuva sellaisenaan: noin 1 Gt enemmän muistia analyysia kohden, mutta noin 5–7 % vähemmän prosessoria (ei muunnosta kumpaankaan suuntaan). Tulokset ovat samat |
| `NETTI_SAIKEET` | automaattinen | Tarkan sovituksen työprosessit (oletus: käytettävät ytimet − 1, enintään 3) |
| `NETTI_LATAUS` | automaattinen | YouTube / virta: esilatauspuskurin pituus (s). Oletus 30; alle 10 Gt:n muistilla 15, alle 6 Gt:lla 8. Puskurissa on pakattu video sellaisenaan (30 s ≈ 10–40 Mt) |
| `NETTI_KIRI` | 10 | YouTube-videolle: katso `python netti_live.py --help` (`--kiri`) |
| `NETTI_KIINNIOTTO` | 300 | Kun kone ei ehdi (esim. kaksi analyysia rinnakkain alkutreenin aikana), kuva ja analyysi saavat jäädä jälkeen enintään näin monta sekuntia ja ottavat sen kiinni kevyempinä hetkinä; kaikki ruudut analysoidaan. Jälkeen jäänyt video odottaa pakattuna eikä kasvata muistia: live-lähetyksessä muistissa enintään 64 Mt, loput levyllä tallennekansiossa (noin 1 Mt / s, poistuu itsestään). Live-lähetyksessä rajan yli ruutuja ohitetaan analyysista. 0 = pois |
| `NETTI_PURKU` | auto | Analysoitavan videon purku: `auto` = näytönohjaimella (VA-API), jos kontilla on `--device=/dev/dri` ja näytönohjain purkaa videon (H.264), muuten prosessorilla; `gpu` = sama, mutta varoitus lokiin, jos ei onnistu; `cpu` = aina prosessorilla. Tulos on tavu tavulta sama ([GPU](#7-resurssit-ja-suorituskyky)) |
| `NETTI_YT_FORMAATTI` | – | yt-dlp-formaattivalitsin, esim. `bestvideo[height<=1080][protocol=https][vcodec^=avc1]` |
| `NETTI_EI_KIERRETTA`, `NETTI_EI_KELLOA`, `NETTI_HILJAA` | 0 | Ei kierteen mittausta / ei joukkueiden kelloa kuvassa / vähemmän tulostetta |
| `NETTI_WEB_PORTTI` | 63884 | Selainnäkymän portti **kontin sisällä**; 0 = ei selainnäkymää. Jos portti on palvelimella varattu, vaihda portin yhdistyksessä vain palvelimen puoli (Unraid: *Host Port*, compose: `ports`-rivin vasen luku) ja jätä tämä ennalleen. Tämän muuttaminen on tarpeen vain, jos kontti ajetaan `host`-verkossa (silloin kontin portti on palvelimen portti) |
| `NETTI_RINNAKKAIN` | 1 | Montako analyysia yhtä aikaa (1–4) kansion ja linkkilistan valvonnassa: jonon seuraava video tai linkki käynnistyy heti, kun paikka vapautuu. Selainnäkymän yläreunan välilehdistä (`1: …`, `2: …`) valitaan katsottava analyysi (osoite `/ajo/<n>/`; etusivu avaa ensimmäisen käynnissä olevan). Jokainen analyysi saa muistista oman osuutensa. Yksi reaaliaikainen analyysi vie noin 1,5–3 ydintä ja 3–3,5 Gt muistia; jos kone ei ehdi, kuva jää jälkeen (lokissa `ohitettu (myohassa)`). Yksittäinen video tai kiinteä YouTube-lähde ajetaan aina yksinään |
| `NETTI_HLS` | 1 | Selaimen kelattava video (videosoitin, Live-nappi, ääni paikallisesta tiedostosta) tallenteen koodauksesta; vaatii tallenteen (`NETTI_VIDEO=1`). Tallenne kasvaa noin 10 %. 0 = vanha kuvanäkymä ([Selainnäkymä](#6-tulokset-ja-selainnäkymä)) |
| `NETTI_WEB_LEVEYS`, `NETTI_WEB_FPS`, `NETTI_WEB_LAATU` | 1920, 8, 75 | Selaimeen menevän kuvan leveys (px), enimmäistaajuus katsojaa kohden ja JPEG-laatu. Oletus 1920 = analysoitu kuva sellaisenaan (sama resoluutio kuin lähdevideosta luettu, ei pienennystä); pienempi leveys (esim. 1280) keventää verkkoa ja prosessoria. Kuva pakataan vain, kun joku katsoo. Taajuus on kuvien enimmäismäärä sekunnissa myös viiveensäädön puskuriin ([Selainnäkymä](#6-tulokset-ja-selainnäkymä)): suurempi arvo (esim. 15) tekee liikkeestä tasaisemman mutta kuormittaa verkkoa ja prosessoria enemmän |
| `NETTI_WEB_KAYTTAJA`, `NETTI_WEB_SALASANA` | – | Salasana selainnäkymään (HTTP Basic; kumpikin pakollinen) |
| `NETTI_ODOTUS_S` | 60 | Valvonta: odotus ajojen välillä. Lähdettä, joka ei ole vielä saatavilla (lähetys ei ole alkanut), yritetään tällä välillä niin kauan, että se onnistuu (ei luovuteta) |
| `NETTI_VAKAUS_S` | 30 | Valvonta: tiedoston on oltava muuttumatta näin kauan ennen analyysia (kopiointi voi olla kesken) |
| `NETTI_SULKU_S` | 60 | `docker stop`: näin kauan ajo saa viimeistellä tallenteen, ennen kuin se tapetaan |
| `NETTI_LISAVALITSIMET` | – | Mikä tahansa `netti_live.py`:n valitsin, esim. `--kiri 0 --lataus 15` |
| `YTDLP_PAIVITA` | 0 | 1 = päivitä yt-dlp kontin käynnistyessä (YouTube muuttuu usein; tarvitsee verkon) |
| `YTDLP_KEKSIT` | – | Polku `cookies.txt`-tiedostoon, jos YouTube vaatii kirjautumisen ([YouTube](#5-youtube)) |
| `PUID`, `PGID`, `UMASK` | 99, 100, 022 | Kenen oikeuksilla ajetaan ja luotavien tiedostojen oikeudet (Unraid: `nobody:users`) |
| `TZ` | Europe/Helsinki | Aikavyöhyke (lokin ja tiedostonimien aikaleimat) |

Kansiot (kontissa): `/data/video` (syötteet), `/data/ulos` (tulokset), `/data/kalibroinnit` (omat kalibroinnit). Ne voi siirtää muuttujilla `NETTI_VIDEO_KANSIO`, `NETTI_ULOS_KANSIO` ja
`NETTI_KALIBROINNIT`.

Ylimääräiset valitsimet voi antaa myös kontin komentona: `docker run … kivenseuranta:01_03 --alku 600 --loppu 900`. Kaikki valitsimet: `docker run --rm kivenseuranta:01_03 python /app/netti_live.py --help`.
Asetukset ja lopullinen komento näkee ajamatta: `docker run --rm -e NETTI_LAHDE=… kivenseuranta:01_03 --nayta`.

---

## 3. Käyttö: tavallisimmat tilanteet

**a) Videotiedoston analyysi (kertaajo).** Laita tiedosto kansioon `video`.

```bash
docker run --rm -v /mnt/user/kivenseuranta:/data -p 63884:63884 \
  -e NETTI_LAHDE=peli.mp4 -e NETTI_JATKUVA=0 \
  kivenseuranta:01_03
```

Tulokset (videotiedostolle; YouTube-linkille nimessä on videon nimi, ks. [Tulokset](#6-tulokset-ja-selainnäkymä)): `ulos/kivenseuranta_peli_<aika>.mp4`, `ulos/heitot_peli_<aika>.csv` ja `ulos/heitot_peli_<aika>_kivet.csv`. Compose / Unraid: aseta `NETTI_LAHDE`, `NETTI_JATKUVA=0` ja kontin
*Restart* = `no`, muuten Docker käynnistää kontin uudelleen ajon päätyttyä.

**b) Kansion valvonta (oletus).** Ei `NETTI_LAHDE`-asetusta, Restart = `unless-stopped`. Pudota videoita kansioon `video`; jokainen analysoidaan kerran. Valmiit kirjataan tiedostoon
`ulos/kasitellyt.json` (tiedosto, koko ja muokkausaika), joten uudelleenkäynnistys ei aja niitä uudestaan; jos haluat ajaa videon uudelleen, poista sen rivi (tai koko tiedosto). Analyysi, joka
epäonnistuu kolme kertaa, jää pois (rikkinäinen tiedosto ei silmukoi ikuisesti).

**c) YouTube-linkit ilman uudelleenkäynnistystä (linkkilista).** Kun kontti valvoo kansiota (kohta b, oletus), se lukee myös tekstitiedostoa `youtube.txt` jakokansion juuresta
(`\\PALVELIN\kivenseuranta\youtube.txt`; Windowsin Muistio kelpaa). Kirjoita tai liimaa tiedostoon YouTube-osoite tai -tunnus, yksi per rivi, ja tallenna: kontti huomaa uuden rivin noin minuutissa, eikä sitä
tarvitse käynnistää uudelleen eikä sen asetuksia muuttaa. Esimerkki:

```text
# Matarmaan peli
https://www.youtube.com/watch?v=hnTTLqHr5x8
https://youtu.be/abcdefghijk   # toinen peli (kommentti rivin lopussa)
```

* Videot ja linkit käsitellään **yksi kerrallaan**: ensin kansion `video` tiedostot, sitten linkit tiedoston järjestyksessä. Jos jokin ajo on käynnissä (pitkä live-lähetys voi kestää tunteja), uusi rivi odottaa
  vuoroaan ja huomataan ajon päätyttyä.
* Jokainen linkki ajetaan **kerran**; sama video eri osoitemuodoissa (tunnus, `watch?v=`, `youtu.be`) lasketaan samaksi. Valmiit kirjataan tiedostoon `ulos/kasitellyt.json` (rivi `lista:yt_<tunnus>`), joten
  uudelleenkäynnistys ei aja niitä uudestaan. Vanhat rivit voi jättää tiedostoon muistilistaksi. Ajaaksesi videon uudelleen poista sen rivi tiedostosta `kasitellyt.json` (tekstieditorilla; muut rivit jäävät).
* Linkki voi olla valmis video, käynnissä oleva live-lähetys (analysoidaan reaaliajassa ja ajo päättyy lähetyksen mukana) tai tuleva lähetys. Jos lähetys ei ole vielä alkanut tai haku epäonnistuu
  (ajo päättyy alle 2 minuutissa), kontti yrittää uudelleen **minuutin välein niin kauan, että se onnistuu**: ajastetun lähetyksen voi lisätä listaan vaikka päiviä etukäteen. Rikkinäinen tai poistettu
  linkki yrittää siis ikuisesti: poista se tiedostosta `youtube.txt`. Odotus ei täytä lokia: ensimmäinen epäonnistuminen tulostuu kokonaan, sen jälkeen lokiin tulee tunnin välein yksi rivi
  (`<tunnus>: ei vielakaan saatavilla (N yritysta … alkaen, 60 s valein): <virhe>`) ja heti, jos virhe muuttuu. Jos analyysi sen sijaan alkaa mutta kaatuu, sama linkki jää pois kymmenen
  kaatumisen jälkeen (lokiin merkintä), jottei rikkinäinen video silmukoi ikuisesti.
* Rivi on joko verkko-osoite (muu teksti sen perässä ohitetaan; esim. `rtsp://…` ja `https://….m3u8` kelpaavat myös) tai YouTube-tunnus **yksin rivillä**. Muut rivit ohitetaan, ja lokiin tulee niistä yksi huomautus.
* Kanavan live-osoitteen (`…/@KANAVA/live`) voi lisätä, mutta sekin ajetaan vain kerran. Jos haluat, että kontti odottaa kanavan jokaista uutta lähetystä, käytä kiinteää lähdettä (kohta d).
* Polun voi vaihtaa muuttujalla `NETTI_LINKIT` (`ei` = linkkilista pois). Linkkilista toimii vain kansion valvonnassa, ei silloin kun `NETTI_LAHDE` on yksittäinen YouTube-osoite tai tiedosto tai ajo on kertaajo.

**d) Kiinteä YouTube-video tai live-lähetys (`NETTI_LAHDE`).** Osoite annetaan kontin asetuksella, joten sen vaihtaminen vaatii asetuksen muuttamisen (Unraid: Edit → Apply; kuvaa ei tarvitse rakentaa uudelleen).

```bash
docker run --rm -v /mnt/user/kivenseuranta:/data -p 63884:63884 \
  -e NETTI_LAHDE=hnTTLqHr5x8 -e NETTI_JATKUVA=0 \
  kivenseuranta:01_03
```

Live-lähetyksen odotus: `NETTI_LAHDE=https://www.youtube.com/@KANAVA/live`, `NETTI_JATKUVA=1`, Restart = `unless-stopped`. Kontti yrittää uudelleen minuutin välein (lokiin tunnin välein
yksi rivi, kuten linkkilistalla), analysoi lähetyksen ja jatkaa odottamaan seuraavaa. Tavallinen YouTube-**video** (ei live) analysoidaan valvonnassa vain kerran.

**e) Katso tallenne kuin lähetystä.** Tiedostolle `NETTI_NOPEA=0`: video etenee reaaliajassa ja selainnäkymä näyttää kuvan viiveellä (`NETTI_VIIVE`; selaimessa viivettä voi lisätä napeilla, ks. [Selainnäkymä](#6-tulokset-ja-selainnäkymä)).

**f) Apuohjelmat kontissa.** Nopeusmittaus, tarkistukset ja testit:

```bash
docker run --rm -v /mnt/user/kivenseuranta:/data kivenseuranta:01_03 python /app/tools/mittaa_nopeus.py /data/video/peli.mp4 --alku 300 --loppu 360
docker run --rm kivenseuranta:01_03 testaa
docker run --rm -it -v /mnt/user/kivenseuranta:/data kivenseuranta:01_03 bash
```

---

## 4. Kalibrointi

Kalibrointi ja taustakuva kuuluvat yhteen kameran asentoon: väärä kalibrointi antaa vinot paikat ja huonon seurannan. Kuvassa on valmiina kolme kalibrointikansiota (`tulokset`,
`tulokset_nettivideo2`, `tulokset_nettivideo3`: videot 1–3), mutta **oletuksena jokainen video kalibroidaan uudelleen omista ruuduistaan** (`NETTI_KALIBROINTI=uusi`). Syy: sama rata eri viikkoina
kuvattuna ei aina sovi vanhaan kalibrointiin (kamera on voinut siirtyä), eikä sopivuustarkistus kerro, oliko vanha kalibrointi alun perinkään hyvä. Kun `NETTI_KANSIO` on tyhjä:

* **tiedosto (`/data/video`):** video kalibroidaan (noin minuutti) kansioon `/data/kalibroinnit/tulokset_auto_<videon nimi>` ennen analyysia (osa-numero `_osa_NN` ei lasketa nimeen). Lokissa lukee
  `Kalibroidaan video uudelleen … kansioon …`, kalibroinnin laatuluvut (`tarkennus … RMS … cm`, kokeessa noin 0,6 cm) ja lopuksi `tarkistus: … sopii`; menetelmä on kuvattu tiedostossa
  [`README_netti.md`](README_netti.md).
* **YouTube-video (ei live):** sama kalibrointi tehdään suoraan virrasta (ruudut haetaan hakemalla virrasta): noin 0,5–2 min ennen analyysin alkua (selainnäkymä avautuu vasta sen jälkeen), kansio
  `/data/kalibroinnit/tulokset_auto_yt_<tunnus>`. Jos virta jumittaa, kunkin vaiheen aikaraja on 900 s. Videota luetaan mahdollisimman vähän: molempien puoliskojen ruudut haetaan kerralla (ei erikseen vasenta ja oikeaa), haku tehdään neljällä lukijalla rinnakkain ja tarkistuksen vertailukuvat luetaan taustalla jo kalibroinnin aikana (ennen 72 hakua peräkkäin, nyt 48 rinnakkain; tulokset samat kuin ennen), ks. [`README_netti.md`](README_netti.md).
* **Jos uusi kalibrointi epäonnistuu** (renkaita tai viivoja ei löydy mediaanikuvasta, virta jumittaa): käytetään videoon sopivaa vanhaa kansiota, ellei sellaista ole, lähintä vanhaa kansiota (poikkeama
  lokissa: `ikkunasiirtyma p90 px vasen/oikea`, raja 1,5), ja lokiin tulee `VAROITUS: kalibrointi ei sovi tahan videoon, joten heittoja ei todennakoisesti tunnisteta`. Silloin lataa video ja pudota se kansioon
  `video` (tiedosto kalibroidaan itse, tarvittaessa koko videon mediaanikuvalla) tai kalibroi käsin (`python /app/tools/uusi_kalibrointi.py VIDEO --ulos /data/kalibroinnit/oma` ja `NETTI_KANSIO=oma`).
* **Live-lähetys (YouTube):** kuvaa ei voi hakea taaksepäin, joten virtaa luetaan eteenpäin ennen analyysia: kalibrointi 2 min ja taustakuva tarvittaessa pidempään, kunnes ruutuja, joissa molemmat hackit ovat tyhjiä, on tarpeeksi (enintään 10 min, ks.
  alla), kansio `/data/kalibroinnit/tulokset_auto_yt_<tunnus>`. Analyysi ja selainnäkymä alkavat vasta sen jälkeen, ja analyysi alkaa siitä kohdasta lähetystä (alkua ei analysoida). Tarkistusta ei
  tehdä (siihen tarvittaisiin ruutuja koko videon yli). Jos kalibrointi epäonnistuu, käytetään kansiota `tulokset` (vanhoja kansioita ei voi verrata live-virtaan). `NETTI_KANSIO` ohittaa
  kalibroinnin (analyysi alkaa heti), samoin `NETTI_KALIBROINTI=valitse` (silloin käytetään kansiota `tulokset`).
* **`NETTI_KALIBROINTI=valitse`** palauttaa vanhan tavan: videon kuvaa verrataan kunkin kansion (`tulokset*`, `/data/kalibroinnit/*`) taustakuvaan, käytetään **ensimmäistä** sopivaa (ikkunasiirtymän p90 < 1,5 px) ja
  uusi kalibrointi tehdään vain, jos mikään ei sovi. Se on nopeampi, kun kamera on varmasti samassa asennossa, mutta sopivuustarkistus on herkkä yksittäiselle huonolle ikkunalle, se valitsee ensimmäisen eikä
  parhaan sopivan, ja se ei kerro, oliko valittu kalibrointi alun perinkään hyvä.
* `NETTI_KANSIO` (kansion nimi tai polku) ohittaa molemmat: sitä kansiota käytetään sellaisenaan.

**Taustakuva ja hack.** Seuranta tunnistaa heiton alun hackissa lepäävästä kivestä vertaamalla kuvaa taustakuvaan (moodikuva = ruutujen mediaani). Jos kivi tai heittäjä on ollut hackissa yli
puolet taustakuvan ruuduista (esim. videon alussa ennen peliä), se jää taustaan, eikä samaan kohtaan laskettua kiveä enää tunnisteta (Julkunen – Nilhamn-Kuosmanen: keltainen kivi oikean pään
hackissa taustassa, 14 heittoa puuttui). Siksi kalibrointi tehdään 2 ensimmäisen minuutin mediaanista, ja sen jälkeen taustakuva tehdään uudelleen ruuduista, joissa **molemmat hackit ovat
tyhjiä yhtä aikaa**: silloin kukaan ei heitä eikä seiso pesässä tai hackilla. Kalibroi siis pelin alusta tai harjoituksen aikana, ei kesken pelin (kesken pelin pesissä on kiviä). Hackien
tyhjyys tarkistetaan sekunnin välein: hack (noin ±55 cm keskilinjasta, hackin takaa pesän takaosaan) on tyhjä, kun ruudun ei-jään ala (jalkatuet ja viivat, tyhjänä noin 1 500 cm²) on enintään
300 cm² suurempi kuin pienimmillään (kivi tai heittäjä lisää tuhansia cm²). Jokaisesta jaksosta, jonka ajan molemmat hackit ovat tyhjiä, taustakuvaan otetaan niin monta ruutua kuin 5 s välein
mahtuu, jakson keskeltä. Ruutuja luetaan 30 s kerrallaan lisää, kunnes niitä on 8 (4 minuutin jälkeen 4 riittää; enintään 10 min). Jos ruutujen mediaanin hackissa on kiven kahva (kivi ei
liikkunut koko aikana), sen pään taustakuvaa ei vaihdeta. Julkunen: molemmat hackit tyhjiä 132–135, 171, 179 ja 250–264 s, taustakuva ruuduista 133, 171, 179, 252, 257, 262 s (valmis 270 s:ssa).
Loki: `tausta: 0-270 s: valmis: kaikki hackit tyhjia 21 s (4 jaksoa), mediaaniin 6 ruutua`, `tausta: tyhjat jaksot … mediaanin ruudut …` ja `tausta (oikea): moodikuva kirjoitettu 6 ruudun
mediaanista`. Ellei ruutuja kerry, lokiin tulee `VAROITUS: tausta (…) ei ole varmasti puhdas` (alle 4 ruutua: taustakuva silti, jos ruutuja on vähintään 3; muuten vain hackin alue sen pään omista
tyhjän hackin ruuduista).

Jokaisesta kalibroidusta videosta jää kansio `/data/kalibroinnit/tulokset_auto_…` (noin 4 Mt); saman videon uusinta-ajo kirjoittaa sen uudelleen. Vanhat kansiot voi poistaa, jos et tarvitse niitä (`NETTI_KANSIO`-viittaukset
tai `valitse`-tila käyttävät niitä).

Oman kalibrointikansion voi luoda myös käsin (`python /app/tools/uusi_kalibrointi.py VIDEO --ulos /data/kalibroinnit/oma`) ja ottaa käyttöön `NETTI_KANSIO=oma`.

---

## 5. YouTube

* Helpoin tapa antaa YouTube-osoite on linkkilista `youtube.txt` ([Käyttö c](#3-käyttö-tavallisimmat-tilanteet)): ei uudelleenkäynnistystä.
* Kuvassa ovat `yt-dlp`, sen JavaScript-ajuri (`deno`) ja `yt-dlp-ejs`; YouTuben muutokset rikkovat yt-dlp:n aika ajoin. **Ensimmäinen keino kaikkiin YouTube-ongelmiin: `YTDLP_PAIVITA=1`**
  (päivittää yt-dlp:n joka käynnistyksellä) tai kuvan uudelleenrakennus (`docker build --no-cache …`).
* Virheilmoitus *Sign in to confirm you're not a bot* tai ikärajaviesti: YouTube vaatii kirjautumisen. Vie selaimesta (kirjautuneena) evästeet Netscape-muodossa tiedostoon
  `/mnt/user/kivenseuranta/cookies.txt` (jakokansion juureen, **ei** kansioon `ulos`; esim. selainlaajennus "Get cookies.txt") ja aseta `YTDLP_KEKSIT=/data/cookies.txt`. Tiedostoa ei muuteta (ohjelma käyttää kopiota). Käytä mieluiten erillistä
  tiliä: evästeet antavat pääsyn tiliin.
* Live-virralle yt-dlp antaa HLS-osoitteen, jota OpenCV lukee; jos katko pitää lähetyksen, ohjelma yrittää avata virran uudelleen viisi kertaa.
* **Juuri päättynyt lähetys (DASH) ladataan ensin tiedostoksi.** Kun live on loppunut, YouTube antaa tallenteen jonkin aikaa (yt-dlp: `post_live`) vain DASH-paloina (`yt-dlp -F`: PROTO `dash`),
  joita OpenCV ei lue, ja paras kuva on usein AV1, jota OpenCV:n FFmpeg ei pura (lokiin `[av1 @ …] Your platform doesn't support hardware accelerated AV1 decoding`). Ohjelma tunnistaa tämän:
  video ladataan yt-dlp:llä (1080p H.264, muuten VP9, ei AV1; ääni mukaan, kun tallennetaan video) kansioon `ulos/lataukset/yt_<tunnus>.mp4` ja analysoidaan kuten tiedosto (kalibrointi ja ääni
  tiedostosta, kiri kuten YouTube-videolla). Loki näyttää latauksen edistymisen 15 s välein; 3 tunnin 1080p-peli on noin 4 Gt. Valmis tiedosto poistetaan, kun video on analysoitu loppuun;
  keskeytetyn ajon lataus jää, ja seuraava yritys jatkaa sitä. Valinnat: `--yt-lataus-kansio KANSIO`, `--yt-pida-lataus` (`NETTI_LISAVALITSIMET`). Tavalliset YouTube-videot ja live-lähetykset
  luetaan suoraan kuten ennenkin. Huom: niin kauan kuin YouTube käsittelee tallennetta, lataus voi kattaa vain lähetyksen viimeiset noin 2 tuntia (yt-dlp:n mukaan); tarkista kesto
  (`docker exec kivenseuranta yt-dlp -O "%(live_status)s %(duration_string)s" OSOITE`).
* Reaaliaikainen live-analyysi vaatii, että kone jaksaa analysoida 30 ruutua sekunnissa ([Resurssit](#7-resurssit-ja-suorituskyky)); muuten kuvan viive kasvaa ja ruutuja ohitetaan.

---

## 6. Tulokset ja selainnäkymä

`ulos/`:

| Tiedosto | Sisältö |
|---|---|
| `kivenseuranta_<videon nimi>_<lähde>_<aika>.mp4` | Alkuperäinen kuva piirroksineen (liuku- ja irroituslinjat, tietopaneeli, joukkueiden kello) lähdevideon aikajanalla ja mittasuhteilla (1920 × 1080). Linjat näkyvät heti heiton alusta, koska analyysi on `NETTI_VIIVE` s kuvaa edellä. Noin 1,5 Gt tunnissa |
| `heitot_<videon nimi>_<lähde>_<aika>.csv` | Yksi rivi heittoa kohti: viivaestimaatti, nopeus, hidastuvuus, kierre, hog–hog-aika, kaukopään pysähtyminen, kiven vakiot, kello. Viimeiset sarakkeet kertovat, mihin arvoihin voi luottaa (esim. `kulku` = `poikkeava`: kivi pysähtyi matkalle tai poltettiin, `kalibrointi_laatu`, `hog_hog_lahde` = `mitattu` tai `malli`). Sarakkeiden selitykset: [`README_netti.md`](README_netti.md) |
| `heitot_<videon nimi>_<lähde>_<aika>_kivet.csv` | Kivikohtaiset vakiot (kitkataso A, kaarto kappa) |
| `kasitellyt.json` | Valvonnan muisti (vain valvontatilassa): valmiit videot ja linkit, epäonnistuneiden yritykset |
| `lataukset/` | Tilapäinen: YouTube-video, jota ei voi lukea suoraan (juuri päättynyt lähetys), ladataan tänne ennen analyysia ja poistetaan, kun se on analysoitu ([YouTube](#5-youtube)) |

**Pelaajakohtainen tilasto selaimessa.** Sivun oikeassa yläkulmassa on nappi **Pelaajatilasto**. Se avaa ikkunan, jossa
1. **valitaan heitto-CSV** (lista näyttää kansion `ulos` heitto-CSV:t uusin ensin; `_kivet.csv`, `_pelaajat.csv` ja muut CSV:t jätetään pois). Jos haluat laskea muualta saadun CSV:n, kopioi se ensin kansioon `ulos`;
2. kirjoitetaan **kummankin joukkueen pelaajamäärä** (`4`, `3`, `2` tai kivijako `2,3,3`; oletus 4) ja valitaan tarvittaessa **Hidastuvuus** (*liukuvaiheen*, oletus, tai *vapaan lennon*) ja **Ohita vajaat päät**; valinnat muistetaan selaimessa;
3. painetaan **Laske** (tai Enter kentässä): ikkunaan tulee taulukko pelaajaa kohti, kuten Excelissä: ryhmät **Myötä** (myötäpäivään pyörivät kivet) ja **Vasta** (vastapäivään pyörivät), kummassakin **Liuku**, **Heitto** ja **Tönäisy**,
   sekä **Hidastuvuus** (kaikki heitot); kustakin luvusta **Mediaani** ja **STD**. Tunnisteiden perässä ovat pelaajan heittomäärät (`heittoja`, `n myötä`, `n vasta`), ja hiiren osoitin luvun päällä kertoo, montako heittoa sen laskentaan käytettiin.

Luvut tarkoittavat:

| Luku | Mitä se on (CSV:n sarake) |
|---|---|
| **Myötä / Vasta** | Kierron suunta, sama kuin kuvan paneelin *Kierre*: **+ = myötäpäivään (Myötä), − = vastapäivään (Vasta)**; sarakkeen `kierre` etumerkki. Jos `kierre` puuttuu, suunta päätellään sarakkeista `irroitus_delta_cm`, `heitto_T_cm` ja `liuku_T_cm`. Heitto, jonka suuntaa ei tiedetä, ei ole Myötä- eikä Vasta-luvuissa (huomautus kertoo määrän) |
| **Liuku**, **Heitto** | Kuvan paneelin arvot (cm): liukulinjan ja irroituslinjan osuma kaukopään T-viivalla **merkistä** (maalimerkki = kipparin harjanpää), + = kierteestä ulospäin (`liuku_merkista_cm`, `heitto_merkista_cm`). Heitolta, jolta merkki puuttuu, ei ole lukua. Vanhassa CSV:ssä näitä sarakkeita ei ole: silloin luvut ovat keskiviivasta (`liuku_T_cm`, `heitto_T_cm`; + = heittäjän oikealle) ja ikkuna huomauttaa siitä |
| **Tönäisy** | Nopeus irroituksen jälkeen − nopeus ennen irroitusta (m/s; `nopeus_jalkeen_m_s` − `nopeus_ennen_m_s`) |
| **Hidastuvuus** | *Liukuvaiheen* (oletus): hidastuvuus liu'un aikana ennen irroitusta (m/s²; `liun_hidastuvuus_m_s2`). *Vapaan lennon*: hidastuvuus hog-viivalta hog-viivalle (`hidastuvuus_hog_hog_m_s2`): vain heitot, joiden kivi mitattiin kummallakin viivalla. Vanhassa CSV:ssä saraketta ei ole: silloin käytetään lyhyeltä matkalta irroituksen jälkeen luettua arvoa (`hidastuvuus_m_s2`, vain vakaat heitot ja arvot 0–0,25 m/s²), joka ei kerro jäästä, ja ikkuna huomauttaa siitä. Ei jaeta suunnan mukaan |

STD on otoskeskihajonta (n − 1, kuten Excelin STDEV.S); yhdestä arvosta ei synny hajontaa. **Kopioi Exceliin** kopioi taulukon kolmine otsikkoriveineen (Myötä / Vasta, suureet, Mediaani / STD) leikepöydälle (liitä suoraan Exceliin; desimaalipilkku),
**Lataa CSV (Excel)** lataa saman `…_pelaajat.csv`-tiedostona (puolipiste, desimaalipilkku, UTF-8 BOM; lopussa n-sarakkeet: monestako heitosta kukin luku laskettiin). Ikkunan sulkee **Sulje**, Esc tai napsautus ikkunan ulkopuolelle.
Laskenta ei kirjoita mitään levylle, ja se lukee vain kansion `ulos` heitto-CSV:itä. Tilaston voi laskea myös kesken ajon (CSV päivittyy heiton valmistuttua; kesken oleva pää näkyy huomautuksena). Laskentasäännöt (joukkue = kiven väri,
pelaaja = kivinumero) ovat samat kuin komentorivityökalussa: `docker exec -it kivenseuranta python /app/tools/pelaajatilasto.py /data/ulos/heitot_<…>.csv --pelaajia 4` tulostaa taulukon ja tallentaa sen samaan kansioon (`…_pelaajat.csv`;
`--fi` = Excelille puolipiste ja desimaalipilkku; joukkueittain `--keltainen 4 --punainen 3`, ilman niitä ohjelma kysyy; `--hidastuvuus vapaa` = vapaan lennon hidastuvuus). Kuvaus ja huomautukset: [`README_netti.md`](README_netti.md).
Käyttöliittymä on kokeiltu Chromiumilla (vaalea ja tumma teema, puhelimen kokoinen näkymä, leikepöytä, tiedostonimet joissa on heittomerkki, lainausmerkki tai HTML-merkkejä), ja tulokset täsmäävät komentorivityökalun tuloksiin;
ajoa Unraid-koneella ei ole kokeiltu.

**Tiedostojen nimet.** YouTube-lähteellä (`youtube.txt`, `NETTI_LAHDE`) videon nimi lisätään tiedostojen nimiin, jotta oikean pelin löytää helposti: yt-dlp kertoo nimen samalla kutsulla kuin virran osoitteen (ei lisäkutsuja), ja nimi näkyy
myös selainnäkymässä (sivun tilarivi ja välilehden otsikko) sekä lokissa (`Video: …`, `ajo paattyi (…)`). Esimerkki: `kivenseuranta_Matarmaa SM-finaali 2026_yt_hnTTLqHr5x8_20261104_163130.mp4`. `<lähde>` on `yt_<tunnus>` (YouTube),
tiedoston nimi (videotiedosto; sen nimi on jo mukana) tai `virta` (`--url`). Nimi siistitään tiedostonimeksi: kielletyt merkit (`< > : " / \ | ? *`), `%`, `$` ja emojit jätetään pois, välilyönnit yhdistetään, ja nimi lyhennetään enintään 80 merkkiin (120 tavuun).
Ääkköset säilyvät (Linux / SMB-jako); jos YouTube ei kerro nimeä, tiedostonimet ovat kuten ennen (`kivenseuranta_yt_<tunnus>_<aika>.mp4`).

CSV päivittyy ajon aikana heiton valmistuttua. Ajon päätyttyä tai pysäytyksen (`docker stop`, Unraidin Stop) yhteydessä tallenne suljetaan ja CSV kirjoitetaan valmiiksi.

**Selainnäkymä** (`http://PALVELIN:63884`): kuva, viiveen säätö, viimeiset lokirivit, ajon tila ja lista tulostiedostoista. Mp4 toistuu selaimessa ja CSV latautuu. Kuva pakataan vain, kun joku katsoo, joten näkymä ei kuormita ajoa, kun kukaan ei seuraa.

**Kelattava video (oletus, kun tallenne on päällä).** Selaimessa näkyy tavallinen videosoitin: videon voi pysäyttää ja kelata ajon alkuun asti, ja **Live**-nappi palaa uusimpaan kuvaan.
Videossa on myös ääni, kun lähde on paikallinen videotiedosto (`/data/video`); suoraan YouTubesta ajetussa videossa selaimen video on äänetön (ääni ladataan taustalla ja liitetään vasta valmiiseen mp4:ään), ja live-virrassa ääntä ei ole.
Selain aloittaa äänettömänä (selainten sääntö), ja äänen saa päälle soittimen kaiutinkuvakkeesta.
* **Viive:** analyysin oma viive (`NETTI_VIIVE`, oletus 10 s) ja noin 4–6 s videota, eli live-kohdassa yhteensä noin 14–16 s. Teksti soittimen alla kertoo sen, esim. `Live · viive noin 15 s (analyysi 10 s + video 5 s)`; kelattuna `0:45 uusimmasta`.
  Soitin toistaa aina 1× nopeudella; jos yhteys hetkeksi hidastuu, viive jää sen jälkeen suuremmaksi, ja **Live** palauttaa uusimpaan kohtaan.
* **Toteutus:** tallenteen ffmpeg-koodaus kirjoittaa samalla 2 s:n pätkät (HLS) kansioon `ulos/.hls`, joten erillistä koodausta ei ole eikä prosessorikuorma kasva. Pätkät poistetaan ajon lopussa (mp4 jää). Ajon aikana pätkät vievät
  levyä suunnilleen saman verran kuin tallenne. Koska pätkän alussa on oltava avainkuva, tallenne on noin 10 % suurempi kuin ennen. Pätkä on 2 s eikä 1 s, koska jokainen pyyntö maksaa Cloudflaren läpi 0,2–0,7 s
  koosta riippumatta: 1 s:n pätkillä lataus oli vain vähän toistoa nopeampi, ja soitin pysähtyi ajoittain lataamaan. `NETTI_HLS=0` palauttaa vanhan kuvanäkymän (alla), jota käytetään myös, kun tallennetta ei tehdä (`NETTI_VIDEO=0`).
* **Nopea ajo** (`NETTI_NOPEA=1`, tiedosto; YouTube-tallenteella kiri): video etenee oikealla nopeudella, ja analyysi etenee sitä nopeammin, joten video jää jälkeen uusimmasta kuvasta; **Live** hyppää uusimpaan.
  Videosoitin ei pysäytä YouTube-tallenteen kiriä (toisin kuin vanhan kuvanäkymän lisäviive).
* **Ajon päätyttyä** (analyysi valmistui ennen kuin video on katsottu) soitin jatkaa samasta kohdasta **valmiista tallenteesta** (mp4, jossa on myös ääni), tekstissä `Valmis tallenne · 12:34 / 45:00`.
  Seuraava ajo ei vaihdu kesken katselun: kun se on käynnissä, soittimen viereen tulee nappi **Uusi ajo**, ja loppuun katsottu tallenne vaihtuu käynnissä olevaan ajoon itsestään.
  Toisto jatkuu myös seuraavan ajon käynnistyessä, koska analyysi avaa selainportin heti (tilarivillä `Analyysi käynnistyy` kalibroinnin ajan). Aloitus-nappi toimii vain käynnissä olevan ajon videossa.
* **Aloitus** kelatussa kohdassa nollaa kellot siitä kohdasta, joka soittimessa näkyy.
* Soitin on [hls.js](https://github.com/video-dev/hls.js) (tiedosto `web/hls.light.min.js`, Apache-2.0); Safari (iPhone) käyttää omaa HLS-tukeaan.

**Kuvan viiveen säätö selaimessa** (vanha kuvanäkymä: `NETTI_HLS=0` tai ilman tallennetta). Kuvan alla on napit **−5 s**, **−1 s**, **+1 s** ja **+5 s** sekä teksti, esim. `Viive 15 s (10 + 5)`: kuvan kokonaisviive tuotannosta, suluissa analyysin oma viive (`NETTI_VIIVE`) ja selaimessa säädetty lisäviive.
Säätö muuttaa vain sitä, mitä tämä selain näyttää; analyysi, tallenne ja CSV eivät muutu, ja jokaisella selaimella (puhelin, tietokone) voi olla oma lisäviive.
* **Lisäviive 0 (oletus):** kuva seuraa tuotantoa kuten ennenkin, eli selain näyttää aina uusimman kuvan.
* **Lisäviive yli 0:** selain toistaa kuvaa **normaalilla nopeudella ja tasaisesti** valitun viiveen päässä uusimmasta kuvasta. Palvelin lähettää kuvat aikaleimattuina, ja selain pitää ne puskurissa ja piirtää ne aikaleimojen mukaan, joten
  tuotannon pieni epätasaisuus ei näy nykimisenä. Nappi siirtää kuvan heti: +5 s hyppää 5 s taaksepäin, −5 s eteenpäin; sen jälkeen toisto jatkuu normaalisti. Lisäviive on 0–30 s (perusviiveen alle ei voi mennä, koska
  analyysin piirrokset valmistuvat vasta perusviiveen jälkeen), ja valinta muistetaan selaimessa.
* **Puskuri:** palvelin pitää viimeiset 40 s kuvia valmiina ja selain vastaavasti 40 s. Jos historiaa ei vielä ole tarpeeksi (sivu juuri avattu tai lisäviivettä nostettu yli kertyneen historian) tai tuotanto pysähtyy hetkeksi, kuva pysähtyy ja teksti
  kertoo `puskuroidaan x / y s`; kuva jatkaa itsestään, kun puskuri on täynnä. Sivun uudelleenlataus tai lyhyt yhteyskatko ei hukkaa viivettä: palvelin antaa uudelleenyhteydessä tarvittavan historian (koodaus jatkuu minuutin viimeisen katsojan poistuttua).
  Syöte ei hukkaa kuvia, vaikka kone ruuhkautuisi hetkeksi (esim. heiton laskenta): kuvat valitaan syötteeseen heti kuvan piirtäjän säikeessä ja koodataan jonosta, ja tauon jälkeen viivästyneet kuvat tulevat perätysten täydellä tiheydellä. Siksi lisäviiveellä pieni tuotannon tauko ei näy pysähdyksenä eikä hyppynä; ilman lisäviivettä (0) kuva seuraa tuotantoa ja näyttää tauon sellaisenaan. Jos koodaaja ei silti ehdi mukaan, loki kertoo siitä (`selaimen syotteen koodaaja ei ehdi mukaan`) ja `/tila` laskee pudotetut kuvat (`syote_pudotettu`).
* **Kiri (YouTube-tallenne):** lisäviiveellä kuva etenee aina **oikealla nopeudella**. YouTube-tallenteen kiri (`NETTI_KIRI`; kuva ja analyysi etenevät latausnopeutta, esim. ~2×) pysäytetään, niin kauan kuin jollakin näkyvällä välilehdellä on
  lisäviive: selain ilmoittaa lisäviiveensä palvelimelle, ja analyysi etenee silloin kuvan vastapaineesta reaaliaikaisena (lokiin tulee `Selaimessa on lisaviive kaytossa: kiri tauolla …`). Lisäviive 0, piilossa oleva välilehti tai suljettu sivu
  vapauttaa kirin heti (`Selaimen lisaviive pois kaytosta: kiri sallittu`); jos sivun ilmoitukset loppuvat (esim. kone meni lepotilaan), lisäviive unohdetaan 20 s:ssa. **Huomaa:** kirin ollessa tauolla myös tallenne ja CSV valmistuvat vain reaaliajassa,
  eli nauhoituksen läpiajo kestää videon keston verran, kunnes lisäviive otetaan pois. Hetkeksi nopeutetun toiston saa takaisin asettamalla lisäviiveeksi 0.
* **Nopea ajo** (`NETTI_NOPEA=1`, tiedosto): kuvan vauhtia ei voi säätää; toisto seuraa ajon vauhtia ja lisäviive on videon aikaa (tekstissä `nopea ajo`). Tasaisen reaaliaikaisen toiston saa ajolla `NETTI_NOPEA=0`.
* **Hidas yhteys** (esim. katsoja internetin yli Cloudflaren tai muun käänteisen välityspalvelimen kautta, mobiiliyhteys): selain kuittaa saamansa kuvat, ja jos yhteys ei ehdi mukaan,
  palvelin **ohittaa yksittäisiä kuvia** niin, että matkalla on enintään noin 1 s kuvia. Hidas katsoja saa harvemmin kuvia (esim. 2–3 sekunnissa 8:n sijaan), mutta viive pysyy noin
  1–2 sekunnissa eikä kasva. Viivetekstiin tulee silloin `hidas yhteys: osa kuvista ohitetaan`, ja lokiin `web: katsojan yhteys ei ehdi mukaan …` (katsojan poistuessa `web: hidas katsoja poistui: …`,
  jossa näkyy toteutunut kuvamäärä ja Mbit/s). Ilman tätä välityspalvelin ottaisi kaikki kuvat vastaan ja puskuroisi ne, ja hitaan katsojan viive kasvaisi rajatta (mitattu: noin 0,85 s joka sekunti).
  Sivun alussa lähetettävä historia harvennetaan hitaalle yhteydelle samoin (perillä noin 2 s:ssa). Tarvittava nopeus täysillä kuvilla: 1920 px / laatu 75 noin 10 Mbit/s katsojaa kohden;
  `NETTI_WEB_LEVEYS=1280` ja `NETTI_WEB_LAATU=60` pienentävät sitä selvästi, jolloin hidaskin katsoja saa useamman kuvan sekunnissa.
* **Kuormitus:** kuvia lähtee enintään `NETTI_WEB_FPS` (oletus 8) sekunnissa; sama kuvamäärä on puskurissa, joten suurempi taajuus tarkoittaa tasaisempaa liikettä mutta enemmän verkkoa ja muistia (puskurin muisti on tavallisesti kymmeniä megatavuja, ylärajat palvelimella 400 Mt ja selaimessa 300 Mt).
* **Vanha selain:** jos selain ei tue tarvittavia toimintoja (`fetch`-virta, `createImageBitmap`), kuva näytetään entiseen tapaan MJPEG-virtana (`/video.mjpg`) ilman viiveen säätöä.

**Selainnäkymä ajojen välissä.** Valvonnan odotuksen aikana (ei uusia videoita, tai ajon päätyttyä ennen seuraavaa) sama sivu on silti auki: kuvaa ei ole, tilarivillä lukee *Ei analyysia käynnissä · valvonta odottaa uusia
videoita*, ja loki, tiedostolista ja Pelaajatilasto toimivat. Kun uusi ajo alkaa, valvoja sulkee tämän sivun ja analyysi avaa saman portin heti itse (portti on kiinni vain hetken); selain ottaa yhteyden uudelleen ilman päivitystä. Kalibroinnin ajan
(tiedosto noin 1 min, YouTube-video 0,5–2 min) tilarivillä lukee *Analyysi käynnistyy*, ja loki ja tiedostot toimivat; kuva alkaa näkyä, kun analyysi on käynnistynyt. Kertaajossa (`NETTI_JATKUVA=0`) kontti sammuu ajon jälkeen, eikä sivua ole. Jos portti on valvojan
käynnistyessä jo varattu, loki kertoo asiasta (`selainnakyma ajojen valissa ei kaynnistynyt`), mutta ajo ei kaadu.

**Turvallisuus:** selainnäkymässä ei ole oletuksena kirjautumista, ja se näyttää tulostiedostot. Käytä sitä kotiverkossa äläkä avaa porttia internetiin. `NETTI_WEB_KAYTTAJA` ja `NETTI_WEB_SALASANA`
lisäävät HTTP Basic -tunnistuksen (salasana kulkee salaamatta; internetiin vain TLS-päätteisen käänteisen välityspalvelimen takaa). Näkymä antaa vain
lukuoikeuden, ja vain tulostiedostoihin (`mp4`, `csv`, `json`, `txt`, `log` suoraan kansiossa `ulos`); pelaajatilasto lukee vain näistä heitto-CSV:t eikä kirjoita mitään. Lisää: [Tietoturva ja verkkoyhteydet](#11-tietoturva-ja-verkkoyhteydet).

---

## 7. Resurssit ja suorituskyky

* **Prosessori.** Reaaliaikainen analyysi (live, tai tiedosto `NETTI_NOPEA=0`) vaatii, että analyysi ehtii 30 ruutua sekunnissa; heiton aikana kuorma on suurimmillaan. Suositus vähintään 4 ydintä.
  Ohjelma lukee kontin ydinrajan (`--cpus`, CPU pinning / `cpuset`) ja mitoittaa työprosessit sen mukaan (loki: `N ydinta kaytossa`). Mittausreferenssi: testikoneella (4 ydintä, kontti) tiedoston
  analyysi `NETTI_NOPEA=1`-tilassa eteni noin 65 ruutua sekunnissa (2,2 × reaaliaika), ja reaaliaikainen tiedostoajo selainnäkymän kanssa pysyi kuvassa mukana alle 0,1 s viiveellä. Oman palvelimen
  riittävyyden voi mitata: `python /app/tools/mittaa_nopeus.py /data/video/peli.mp4 --alku 300 --loppu 360` (keskimääräisen ruudun ajan pitää olla alle 33 ms reaaliaikaan).
  Netti_01_03 vie noin 14 % vähemmän prosessoriaikaa kuin Netti_01_02 (mitattu: 150 s YouTube-tyyppinen ajo tallenteen ja selainvideon kanssa 265 → 229 prosessorisekuntia, tulokset samat):
  videon purku yhdellä säikeellä (`--dekoodaus-saikeet`, oletus 1 reaaliaikaajossa) ja virran ruudut ilman ylimääräistä värimuunnosta. Lisäksi tarkka sovitus (C++) on noin 20 %
  nopeampi ja kierteen, kahvan ja merkin maskit lasketaan vain kiven kohdalta: samassa ajossa vielä noin 6–10 % vähemmän (vuorottaiset mittaukset 241–256 → 226–230 prosessorisekuntia),
  heittotiheässä pelissä enemmän. Tulokset bitilleen samat (Turku ja kolme Hyvinkään peliä). Kokonaistyöstä noin 28 % on tallenteen koodausta (ffmpeg),
  loput analyysia, purkua, piirtoa ja laskentaprosesseja; keskimäärin noin 1,5 ydintä reaaliaikaista ajoa kohden.
* **Muisti.** Yksi ajo vie noin 3–3,5 Gt (Netti_01_02: YouTubella 7–8 Gt). Viivepuskuri (10 s viive + kirissä enintään 6 s etumatka) on YUV-muodossa: 0,1 Gt / s, enintään noin 1,5 Gt.
  YouTube / virta: esilatauspuskurissa on pakattu video sellaisenaan (ffmpeg kopioi virran, OpenCV purkaa sen vasta analyysin edellä): 30 s ≈ 10–40 Mt (ennen 2,8 Gt purettuina ruutuina).
  Tallennusjono (3 s) on YUV-muodossa (0,28 Gt). Laskentaprosessit vievät yhteensä noin 1 Gt. Ohjelma lukee kontin muistirajan (`--memory`); tiedostolle ja YouTubelle 4–6 Gt riittää.
  Jos kontti kuolee äkillisesti ilman virheilmoitusta, syy on yleensä muisti.
* **Levy.** Kuvallinen mp4 noin 1,5 Gt tunnissa (mitattu: 53 Mt / 130 s). Vanhoja tuloksia ei poisteta automaattisesti.
* **GPU-koodaus.** Oletuksena kuva koodataan prosessorilla (`libx264 superfast`, noin 1–1,5 ydintä; noin neljännes koko työstä). `NETTI_KOODEKKI=auto` kokeilee laitteistokooderia: ffmpeg (6.1) sisältää
  NVENC-, QSV- ja VAAPI-kooderit, mutta ne toimivat vain, jos ajurit ovat kontissa. **Intelin integroitu näytönohjain (VA-API, myös vanhat kuten i7-3770K / HD 4000):** ajurit ovat kuvassa;
  lisää kontille lisäparametri `--device=/dev/dri` (Unraid: *Extra Parameters*) ja muuttuja `NETTI_KOODEKKI=auto`. Tarkistus: `docker exec kivenseuranta vainfo` listaa `VAEntrypointEncSlice`
  -rivin H.264:lle, ja ajon lokissa lukee `Tallennus: … (ffmpeg (h264_vaapi))`. Laitteistokooderin tallenne on samalla laatutasolla isompi kuin libx264:n. **Nvidia:** Unraidin Nvidia-ajuriliitännäinen, kontin lisäparametri `--runtime=nvidia` ja muuttujat
  `NVIDIA_VISIBLE_DEVICES=all`, `NVIDIA_DRIVER_CAPABILITIES=all`. **Intel (QSV):** laite `/dev/dri` kontille ja Intelin media-ajurit kuvaan (eivät ole mukana). Ohjelma kokeilee kooderin ennen
  käyttöä ja putoaa prosessorikoodaukseen, jos se ei toimi; lokista näkee valinnan (`Tallennus: … (ffmpeg (...))`).
* **GPU-purku.** Analysoitava video puretaan oletuksena (`NETTI_PURKU=auto`) näytönohjaimella, kun kontilla on `--device=/dev/dri` (sama kuin GPU-koodauksessa): näytönohjain purkaa
  kaikki ruudut (60 fps:n videossa myös analyysin väliin jäävät), ja prosessori hakee vain analysoitavat ruudut ja muuntaa ne BGR:ksi samoin kuin OpenCV, joten tulokset ovat samat.
  Lokissa lukee `Videon purku: naytonohjain (VA-API /dev/dri/renderD128, h264 …)` tai syy, miksi purku tehdään prosessorilla (esim. HD 4000 ei pura VP9:ää). Tarkistus ja mittaus palvelimella:
  `docker exec kivenseuranta python tools/testaa_gpu_purku.py` (vertaa ruudut prosessoripurkuun ja mittaa prosessoriajan; `--youtube <linkki>` lataa testiin 20 s YouTube-videota).
* **Rajaa kontin käyttö** Unraidissa lisäparametreilla (`--cpus=4 --memory=8g`) tai CPU pinningillä.

---

## 8. Päivitys

* **Ohjelman päivitys:** kopioi uusi `Netti_01_03` palvelimelle **kokonaan, myös alikansio `tools/`** (osittain päivitetty kansio sekoittaa versioita: esim. uusi `netti_live.py` ja vanha `tools/uusi_kalibrointi.py`), aja
  `docker build -t kivenseuranta:01_03 .` uudelleen ja käynnistä kontti uudelleen (Unraid: *Force update* / poista ja luo kontti). Data (`/data`) säilyy. Tarkistus, että kuvan `tools/` on ajan tasalla:
  `docker exec kivenseuranta grep -c aikaraja_s /app/tools/uusi_kalibrointi.py` (0 = vanha tiedosto).
* **yt-dlp:** `YTDLP_PAIVITA=1` tai `docker build --no-cache`.
* Rakennus tarvitsee verkon (Ubuntun paketit, PyPI). Kuva on noin 1,1 Gt.

---

## 9. Vianetsintä

| Oire | Syy / korjaus |
|---|---|
| Kontti sammuu heti, loki: `asetusvirhe: …` | Virheellinen ympäristömuuttuja; viesti kertoo, mikä. Paluukoodi 2 |
| Loki: `ei analysoitavia videoita` (kertaajo) | Kansiossa ei ole videota; valvonnassa (`NETTI_JATKUVA=1`) kontti odottaa |
| Video ei käynnisty valvonnassa | Tiedosto on vielä muuttunut viimeisen `NETTI_VAKAUS_S` sekunnin aikana, tai se on jo `kasitellyt.json`:ssa |
| Linkkilistan rivi ei käynnisty | (1) Tiedoston nimen on oltava täsmälleen `youtube.txt` jakokansion juuressa; Windows voi piilottaa päätteen ja tallentaa nimellä `youtube.txt.txt`. (2) Kontin lähde-asetus (`NETTI_LAHDE`) on oltava tyhjä (tai kansio). (3) Rivi on osoite tai yksin rivillä oleva 11 merkin tunnus; muut rivit mainitaan lokissa. (4) Edellinen ajo on kesken: uusi rivi huomataan sen jälkeen. (5) Rivi on jo ajettu (`kasitellyt.json`) tai odottaa uutta yritystä (loki kertoo ajan) |
| Loki: `linkin analyysi epaonnistui 10 kertaa: ei yriteta enaa` (vanha versio, ajastettu lähetys) | Vanha versio luopui linkistä noin 1,5 tunnin odotuksen jälkeen. Nykyversio yrittää minuutin välein niin kauan, että lähetys alkaa, mutta jo pudotettu rivi on kirjattu tiedostoon `ulos/kasitellyt.json`: pysäytä kontti, avaa tiedosto ja poista linkin rivi (`lista:yt_<tunnus>`) tai muuta sen `"yrityksia": 10` → `0`, ja käynnistä kontti |
| `Permission denied` / tiedostot root-omisteisia | `PUID`/`PGID` eivät vastaa jakokansion omistajaa; Unraid: 99/100. Kontti vaihtaa vain kansioiden `ulos`, `video`, `kalibroinnit` omistajan, ei tiedostoja |
| Kontti ei käynnisty, Docker kertoo `port is already allocated` | Palvelimen portti on jo toisella kontilla tai palvelulla: vaihda portin yhdistyksessä palvelimen puoli (Unraid: *Host Port*) |
| Yhdellä katsojalla kuva nykii ja on paljon (jopa yli 30 s) muita jäljessä | Katsojan yhteys ei ehdi siirtää kuvaa (tyypillisesti internetin yli, Cloudflare tms. välissä). Päivitä uuteen versioon: hitaalle yhteydelle kuvia ohitetaan, joten viive pysyy noin 1–2 s:ssa (viivetekstissä `hidas yhteys: osa kuvista ohitetaan`). Tasaisempi kuva: kevennä kuvaa (`NETTI_WEB_LEVEYS=1280`, `NETTI_WEB_LAATU=60`). Tarkista myös katsojan lisäviive (viivetekstin sulkeissa, esim. `(10 + 30)`): se muistetaan selaimessa, ja −5 s -napit poistavat sen |
| Selainnäkymä ei aukea | Ajo on juuri vaihtumassa (portti on kiinni muutaman sekunnin), väärä portti osoitteessa, tai `host`-verkossa portti on varattu (loki: `Web-porttia … ei voitu avata` tai `selainnakyma ajojen valissa ei kaynnistynyt`) |
| Pelaajatilaston valitsimessa lukee `Ei heitto-CSV-tiedostoja` | Kansiossa `ulos` ei ole vielä heitto-CSV:tä (se syntyy ajon alussa ja täydentyy heitoittain), tai tiedosto ei ole `netti_live.py`:n heitto-CSV (otsikkorivillä on oltava mm. `vari`, `kivi_nro`, `liuku_T_cm`, `heitto_T_cm`, `nopeus_ennen_m_s`, `nopeus_jalkeen_m_s`) |
| Pelaajatilasto: `tools/pelaajatilasto.py puuttuu` | Ohjelmakansio on päivitetty vain osittain (alikansio `tools/` jäi kopioimatta): kopioi koko `Netti_01_03` ja rakenna kuva uudelleen. Muu sivu toimii |
| Pelaajatilaston huomautus `CSV:ssa ei ole merkistä laskettuja sarakkeita … vanha CSV` | CSV on tehty ohjelmaversiolla, joka ei vielä kirjannut maalimerkkiä (`liuku_merkista_cm`, `heitto_merkista_cm`): Liuku ja Heitto lasketaan silloin keskiviivasta (+ = heittäjän oikealle), ei merkistä. Uudella versiolla ajettu CSV sisältää sarakkeet |
| Pelaajatilaston huomautus `N heitolta puuttuu kierron suunta` (ja `n myötä` + `n vasta` < `heittoja`) | Kierron suuntaa ei saatu selville (sarake `kierre` tyhjä): heitot eivät ole Myötä- eikä Vasta-luvuissa, mutta ne ovat mukana Hidastuvuudessa. Samoin kuvan paneelissa Kierre-kohdassa on silloin `?` |
| Pelaajatilaston huomautus `vanha kalibrointi` tai CSV:n `kalibrointi_laatu` = `vara` | Kameran kalibrointi epäonnistui, ja käytössä on kansio, jonka ei tiedetä sopivan videoon. Paikat ja nopeudet voivat olla selvästi väärin: kalibroi video uudelleen (`tools/uusi_kalibrointi.py`) ja aja peli uudestaan |
| Pelaajatilaston huomautus `paa N: heittoja punainen 7 / 8` | Päässä N on vähemmän heittoja kuin joukkueen kivet (video alkoi tai loppui kesken päätä tai seuranta ohitti heiton): kivinumerot ja pelaajajako voivat olla siinä päässä väärin; **Ohita vajaat päät** jättää tällaiset päät pois |
| `YouTube-virran haku epäonnistui` | [YouTube](#5-youtube): päivitä yt-dlp, tarkista verkko; live-lähetys ei ehkä ole alkanut (valvonnassa kontti yrittää uudelleen) |
| `[av1 @ …] Your platform doesn't support hardware accelerated AV1 decoding` tai juuri päättynyt lähetys ei käynnisty | Vanha versio: YouTube antoi tallenteen vain DASH-paloina / AV1:nä, joita OpenCV ei lue. Nyt ohjelma lataa tällaisen videon ensin tiedostoksi (lokissa `video ladataan ensin tiedostoksi` ja `YouTube-lataus: …`, kansio `ulos/lataukset`), ks. [YouTube](#5-youtube). Rakenna kuva uudelleen ohjelman päivityksen jälkeen |
| `YouTube-videon lataus epäonnistui` | Levytila (`ulos/lataukset`, noin 1,3 Gt / tunti 1080p:nä), verkko tai yt-dlp: päivitä yt-dlp (`YTDLP_PAIVITA=1`). Keskeytynyt lataus jatkuu seuraavalla yrityksellä |
| Kuvan viive kasvaa / `Huom: piirto / ikkuna on N s jäljessä` | Kone ei jaksa reaaliaikaa: lisää ytimiä, `NETTI_X264_PRESET=ultrafast`, pienempi `NETTI_WEB_LEVEYS`, tiedostolle `NETTI_NOPEA=1` |
| Selainnäkymä sanoo `Ajo käynnissä`, mutta kuva ei etene (`viimeisin kuva N s sitten` kasvaa, sivulla `kuva ei etene`) | **Jumivahti** kirjoittaa lokiin 60 s kuluttua raportin `Jumivahti: ajo ei ole edennyt …` (ajon tila ja kaikkien säikeiden pinot): lähetä se, niin syy selviää. Raja: `NETTI_LISAVALITSIMET=--jumivahti 30` (`0` = pois). Aiemmin tämän aiheutti pitkä jono kopioruutuja (hiljainen tauko videolla: kuva ja analyysi odottivat toisiaan, korjattu), ja virran yhteyden katko näkyy raportissa kohdassa `lähteestä luettu viimeksi N s sitten` |
| YouTube-tallenteen analyysi etenee vain reaaliajassa (ei kiriä), vaikka `NETTI_KIRI` on käytössä | Selaimen lisäviive (+1 s / +5 s) pysäyttää kirin niin kauan kuin se on käytössä näkyvällä välilehdellä (loki: `Selaimessa on lisaviive kaytossa: kiri tauolla`). Aseta lisäviiveeksi 0 tai sulje / piilota välilehti |
| Lisäviiveellä kuva hyppää ja pysähtyy hetkeksi (esim. heiton laskennan kohdalla) | Kone on ruuhkassa: katso lokista `kuva N s myohassa` / `analyysi ei ehdi mukaan reaaliajassa` ja `selaimen syotteen koodaaja ei ehdi mukaan`. Lisää ytimiä tai pienennä kuvaa (`NETTI_WEB_LEVEYS`, `NETTI_WEB_LAATU`), `NETTI_X264_PRESET=ultrafast`. Pieni tauko (alle ~2 s) ei näy lisäviiveellä |
| Kuva pysähtyy ja viiveen kohdalla lukee `puskuroidaan x / y s` | Lisäviiveen mukaista historiaa ei ole vielä kertynyt (sivu juuri avattu, viivettä nostettu paljon tai tuotanto pysähtyi hetkeksi): kuva jatkuu itsestään, kun puskuri on täynnä. Nopeampi keino: −1 s / −5 s |
| Loki: `Tallennusvirhe (ffmpeg …)` | Tallenne keskeytyi (levy täynnä tai kooderi kaatui); analyysi, CSV ja selainnäkymä jatkavat. Tarkista levytila (`ulos`) ja aja uudelleen |
| Loki: `tarkka sovitus: Python` | C++-sovitin ei lataudu; kuvan rakennus katkeaa siihen, joten tätä ei pitäisi tulla. Python-varapolku on hitaampi eikä anna samoja tuloksia |
| Loki: `automaattinen kalibrointi epaonnistui (TypeError(… unexpected keyword argument 'aikaraja_s'))` tai `Huom: … uusi_kalibrointi.py on vanha versio` | Ohjelmakansio on päivitetty vain osittain (tyypillisesti alikansio `tools/` jäi kopioimatta): kopioi koko `Netti_01_03` (myös `tools/`) ja rakenna kuva uudelleen ([Päivitys](#8-päivitys)). Nykyversio kalibroi silti (ilman aikarajaa) ja kertoo, mikä tiedosto on vanha; aiemmat versiot kaatuivat tähän virheeseen ja käyttivät vanhaa kansiota |
| Kalibrointivaroitus `kalibrointi … ei sovi tähän videoon` | Kamera-asento on eri kuin kalibroinnissa: ks. [Kalibrointi](#4-kalibrointi) |
| Heittoja ei tunnisteta (tai vain osa) ja lokissa `VAROITUS: kalibrointi ei sovi tahan videoon` | Uusi kalibrointi ei onnistunut (renkaita tai viivoja ei löytynyt) ja käytetään vanhaa kansiota: katso lokista kalibroinnin viestit (`kalibrointi epaonnistui …`, `kaytetaan lahinta vanhaa kansiota … poikkeama …`) ja ks. [Kalibrointi](#4-kalibrointi) |
| Videon alussa pitkä viive ennen kuin kuva tulee (YouTube) | Video kalibroidaan ensin virrasta (noin 0,5–2 min, live-lähetys 2–10 min, lokissa `Kalibroidaan video uudelleen …` ja `tausta: …`); `NETTI_KANSIO` ohittaa kalibroinnin, `NETTI_KALIBROINTI=valitse` käyttää sopivaa vanhaa |
| Toisen pään heittoja puuttuu (usein saman joukkueen), lokissa `VAROITUS: tausta (vasen/oikea) ei ole varmasti puhdas` | Hackeissa oli kivi tai heittäjä lähes koko kalibroinnin ajan (10 minuutissa alle 4 ruutua, joissa molemmat hackit tyhjiä; usein video alkaa kesken pelin), ei tullut puhdasta taustaa: korjaa tausta käsin ruuduista, joissa hack on tyhjä: `docker exec kivenseuranta python /app/netti_tausta.py VIDEO --tyhja-oikea T0-T1 --ulos /data/kalibroinnit/tulokset_auto_…` (ks. [Kalibrointi](#4-kalibrointi)) |
| Kontti kuolee ilman virhettä | Muistin loppuminen: pienennä `NETTI_LATAUS` (8) tai anna kontille lisää muistia |
| Lokin käynnistysrivi | `N ydinta kaytossa (koneessa M…)`, `muistia X Gt`, lähde, valvonta, kansiot ja portti: tarkista, että rajat ovat odotetut |

Lokit: Unraidin Docker-välilehti → kontin *Logs*, tai `docker logs -f kivenseuranta`; selainnäkymän Loki-osa näyttää saman.

**Lokin koko.** Docker säilyttää kontin lokin levyllä, ja oletuksena se kasvaa rajatta. Mallipohja ja `docker-compose.yml` rajaavat sen: `--log-opt max-size=20m --log-opt max-file=5` (enintään
5 × 20 Mt; vanhin osa poistuu, joten `docker logs` näyttää viimeiset noin 100 Mt, mikä riittää useisiin peleihin). Vanhaan konttiin rajat lisätään *Edit* → oikean yläkulman *Basic View* →
*Advanced View* → **Extra Parameters**: `--stop-timeout 90 --log-opt max-size=20m --log-opt max-file=5` → *Apply* (kontti luodaan uudelleen, ja vanha loki häviää). Lokin nykyisen koon näkee:
`du -h $(docker inspect -f '{{.LogPath}}' kivenseuranta)`. Lähdettä odottava valvonta kirjoittaa vain muutamia kymmeniä rivejä vuorokaudessa (aiemmin noin 5 Mt).

---

## 10. Mitä eroaa `Netti_01_01`:stä

* **Uudet tiedostot:** `Dockerfile`, `entrypoint.sh`, `docker-compose.yml`, `unraid/kivenseuranta.xml`, `requirements.txt`, `.dockerignore`, `.gitattributes`, `netti_palvelin.py` (käynnistäjä,
  asetukset, valvonta), `netti_web.py` (selainnäkymä, kuvan viiveen säätö, pelaajatilasto ja ajojen välinen sivu; käyttää `tools/pelaajatilasto.py`:tä), `netti_ymparisto.py` (kontin ydin- ja muistirajat), `tools/testaa_palvelin.py`.
* **Muutetut tiedostot (vain palvelinominaisuudet):** `netti_live.py` (valitsimet `--web`, `--web-leveys`, `--web-fps`, `--web-laatu`, `--tila-tiedosto`; SIGTERM käsitellään kuten Ctrl-C; simulaation
  keskeytys viimeistelee kirjauksen; näyttörajapinta (`anna`, `nayta_heti`) saa kuvan ajan videossa, jota selaimen viiveensäätö tarvitsee, ja kuvan aikataulu (`KuvanAikataulu`) pysäyttää VOD-kirin, kun selaimessa on lisäviive; työprosessien oletusmäärä ja muistin tunnistus kontin rajoilla; oma kalibrointikansio `NETTI_KALIBROINNIT`; YouTube-evästeet), `kalibrointi_valinta.py` (oma
  kalibrointikansio), `netti_aani.py` (evästeet), `cpp/netti_fit.cpp` (vain `#include`-rivit: tarvitaan vain OpenCV:n `core` ja `imgproc`). Algoritmit, parametrit ja tulokset ovat ennallaan.
* **Mukana ei ole:** vanhat kameraohjelmat (`live.py`, `main.py` …), opetus- ja kehitystyökalut, kulmaverkon painot (niitä ei käytetä ajossa), ikkunanäkymä (`--nayttotila`) ei ole käytössä (OpenCV on ilman ikkunatukea); palvelimella
  käytetään `--web`-näkymää.
* Kuvan Python on 3.12 (Ubuntu 24.04) ja OpenCV `opencv-python-headless` (ei ikkunatukea).

---

## 11. Tietoturva ja verkkoyhteydet

**Lyhyesti.** Kontti on tavallinen rajattu sovelluskontti: se ei ole `privileged`, sillä ei ole `docker.sock`-liitosta, laitteita eikä `host`-verkkoa, ja se näkee vain yhden jakokansion (`/data`).
Analyysi ajetaan tavallisena käyttäjänä (`PUID`/`PGID`, Unraidissa `nobody:users`); root-oikeuksia käytetään vain käynnistyksen alussa kansioiden ja käyttäjän luontiin. Suurin käytännön riski on
**selainnäkymän portti**, jos se päätyy julkiseen verkkoon.

**Milloin kontti ottaa yhteyttä verkkoon**

| Tilanne | Minne | Mihin tarvitaan |
|---|---|---|
| `docker build` | Docker Hub (`ubuntu:24.04`), Ubuntun pakettipalvelimet, PyPI | kuvan rakennus |
| Videotiedoston analyysi | ei minnekään | ajo onnistuu täysin ilman verkkoa (testattu verkottomassa nimiavaruudessa) |
| YouTube-linkki tai live | YouTuben ja Googlen palvelimet (esim. `youtube.com`, `googlevideo.com`) | videon ja äänen haku (yt-dlp) |
| Muu verkko-osoite, `rtsp://` | itse antamasi osoite | virran luku |
| `YTDLP_PAIVITA=1` | PyPI | yt-dlp:n päivitys käynnistyksessä (oletus pois) |
| Selainnäkymä | vastaanottaa yhteyksiä portissa 63884 | katselu |

Ohjelmassa ei ole telemetriaa, eikä se lähetä tuloksia minnekään. Omassa koodissa ainoa verkkopalvelu on selainnäkymä; ulosmenevät yhteydet tekevät yt-dlp (YouTube), OpenCV / FFmpeg (annettu virta)
ja valinnaisesti pip. Kontin ulosmenevää liikennettä ei ole rajoitettu: se voi ottaa yhteyden mihin tahansa osoitteeseen, joka kirjoitetaan linkkilistaan tai asetukseen `NETTI_LAHDE`.

**Selainnäkymä.** Se kuuntelee kaikkia verkkorajapintoja (portti 63884), oletuksena ilman salasanaa ja ilman salausta (HTTP). Se näyttää kuvan, lokin (polut ja osoitteet), ajon tilan ja kansion `ulos`
tulostiedostot (`mp4`, `csv`, `json`, `txt`, `log`; vain luku). Se ei anna pääsyä muuhun jakokansioon, ei voi ajaa komentoja eikä ota vastaan tiedostoja; polkuhyökkäysten esto on testattu. Pelaajatilasto (`/tilasto`) hyväksyy vain kansion `ulos` suoraan alla olevan heitto-CSV:n nimen
(ei polkuja, piilotiedostoja eikä linkkejä), laskee tuloksen muistissa eikä kirjoita mitään levylle.
Älä silti avaa porttia internetiin.

**Suositukset (tärkeimmästä alkaen)**

1. **Älä avaa selainnäkymän porttia internetiin** (ei portinavausta reitittimessä, ei DMZ:tä, ei UPnP:tä). Etäkäyttöön VPN (esim. Unraidin WireGuard tai Tailscale).
2. **Aseta salasana** (`NETTI_WEB_KAYTTAJA` ja `NETTI_WEB_SALASANA`), jos kotiverkossa on laitteita, joihin et luota (vierasverkko, älylaitteet), tai poista selainnäkymä (`NETTI_WEB_PORTTI=0`).
   Salasana kulkee HTTP:ssä salaamatta ja näkyy kontin asetuksissa ja `docker inspect`-tulosteessa, joten se sopii vain kotiverkkoon.
3. **Rajaa jakokansion kirjoitusoikeus.** Kansioon `video` ja tiedostoon `youtube.txt` kirjoittava päättää, mitä kontti analysoi ja mihin osoitteisiin se ottaa yhteyttä.
4. **Analysoi vain luotettuja videoita ja osoitteita.** Videon purku (FFmpeg / OpenCV) on tyypillinen hyökkäyspinta, jossa on aika ajoin haavoittuvuuksia. YouTube ja omat tallenteet ovat tavallisesti
   turvallisia; tuntemattomalta saatu tiedosto tai `rtsp://`-osoite ei ole.
5. **Päivitä kuva silloin tällöin:** `docker build --no-cache -t kivenseuranta:01_03 .` tuo Ubuntun tietoturvapäivitykset (esim. ffmpeg). Python-kirjastot numpy, scipy ja opencv on kiinnitetty
   versioihin (`requirements.txt`), joten niiden päivitys vaatii tiedoston muuttamista; yt-dlp ja deno ovat rakennushetken uusimmat.
6. **YouTube-evästeet** (`YTDLP_KEKSIT`) antavat pääsyn Google-tiliin. Käytä erillistä tiliä, pidä `cookies.txt` jakokansion juuressa (ei kansiossa `ulos`, jonka tiedostoja selainnäkymä tarjoaa) ja rajaa
   sen oikeudet. Ohjelma käyttää tiedostosta kopiota (oikeudet 0600), joka poistetaan ajon päättyessä.
7. **`YTDLP_PAIVITA=1`** asentaa paketin PyPI:stä kontin root-oikeuksilla käynnistyksessä. Pidä se pois päältä (oletus), ellet tarvitse päivitystä.

**YouTuben JavaScript.** YouTube edellyttää nykyisin, että yt-dlp ratkaisee sivun JavaScript-haasteita. Se tehdään `deno`-ajurilla, joka ajaa koodin ilman tiedosto-, verkko- tai ympäristöoikeuksia:
yt-dlp antaa `deno`lle vain valitsimet `--no-prompt --no-remote ...` eikä yhtään `--allow-*`-lupaa. Kokeessa tällainen ajo ei päässyt lukemaan tiedostoa eikä avaamaan verkkoyhteyttä (`NotCapable`),
eikä `deno` ottanut itse yhteyttä verkkoon.

**Mitä tässä ei ole:** ulosmenevän liikenteen rajoitusta, selainnäkymän salausta (TLS), kirjautumisyritysten rajoitusta eikä riippuvuuksien hash-tarkistusta. Raskaamman eristyksen (esim. `--cap-drop`,
`--read-only`) vaikutusta ei ole testattu kokonaisella analyysiajolla, joten sitä ei suositella tässä.

---

## Testaus

```bash
docker run --rm kivenseuranta:01_03 testaa                      # koko testisarja (tools/testaa_vakiot.py), useita minuutteja
docker run --rm kivenseuranta:01_03 python /app/tools/testaa_palvelin.py   # palvelinversion testit (noin 2 minuuttia)
```

Palvelinversion testit kattavat: asetusten luku ja virheilmoitukset, lähteen tunnistus, komentorivin rakennus, kansion valvonta ja muisti, ajosilmukka (kertaajo, valvonta, uudelleenyritykset,
odottavan lähteen yritys minuutin välein ilman luovuttamista ja hiljainen loki, pysäytys), signaalit (lapsiprosessin viimeistely ja tappaminen), selainnäkymä (sivu, kuva, MJPEG, tila, loki, tiedostot, Range, polkuhyökkäysten esto, salasana, varattu portti), aikaleimattu kuvasyöte viiveensäätöä varten (kehysten muoto ja aikaleimat, harvennus, historia, rengaspuskurin rajat, koodaus vain katsojan ollessa paikalla, sydänkohta, aikaperustan vaihto; sivun JavaScriptin syntaksi), selaimen lisäviiveen ilmoitus palvelimelle (`/lisa`, sivun tunnus, vanheneminen, yhteyskatko) ja kirin pysäytys (`KuvanAikataulu`, `aja_reaaliaika`), sekä syötteen häviöttömyys (kuvat valitaan julkaisijan säikeessä ja koodataan jonosta: tauko + takaa-ajo, pitkä kiri, hidas koodaaja, aikaperustan vaihto), pelaajatilasto selaimessa (tiedostolista, laskenta, CSV-lataus,
virheelliset syötteet ja polkuhyökkäykset, aakkos- ja heittomerkkinimet, salasana) sekä ajojen välinen sivu (avaus ja sulku, saman portin luovutus analyysille myös pysyvien selainyhteyksien kanssa, ajosilmukan järjestys), kontin ydin- ja muistirajat sekä kalibrointikansioiden haku.

Rakennuksen ja ajon varmistus tässä kansiossa (Docker 29, Ubuntu 24.04): 130 s:n videoleike (kaksi kokonaista heittoa) analysoitiin kontissa; tuloksena syntynyt CSV on **tavu tavulta sama** kuin
saman leikkeen natiivi ajo C++-sovittimella (Python 3.13), mp4 on ehjä (3 901 ruutua, 130,03 s) ja `docker stop` kesken ajon sulki tallenteen ja CSV:n (paluukoodi 0, ~1 s).
