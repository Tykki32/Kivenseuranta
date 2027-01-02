# Liian pienten nopeuksien etsiminen ja pelien ajaminen uudelleen

Osassa Turun pelejä heittopään nopeudet jäivät 10–20 % liian pieniksi, koska tallenne alkoi pysäytyskuvalla (korjattu 1.1.2027, ks. [`README_kierreverkko.md`](README_kierreverkko.md), "Aikaperustan (kellon) korjaus").
Tässä ohjeessa etsitään nämä pelit ja ajetaan ne uudelleen **omaan kansioon `uusinta`**. Vanhoja tuloksia ei poisteta eikä korvata.

Polut ja nimet ovat kuten [`README_unraid.md`](README_unraid.md):ssä (`/mnt/user/kivenseuranta`, kuva `kivenseuranta:01_03`). Komennot ajetaan Unraidin terminaalissa.

## Mitä versioita virhe koskee

| Versio | Turun pelit |
|---|---|
| `Netti_01_03`, jossa korjaus on | kunnossa |
| `Netti_01_03` ennen korjausta | väärin, jos tallenne alkoi pysäytyskuvalla |
| `Netti_01_02`, koodi 25.12.2026 tai uudempi | **sama virhe**, väärin, jos tallenne alkoi pysäytyskuvalla. Ei korjattu |
| `Netti_01_02` ja `Netti_01_01`, vanhempi koodi | nopeudet tyypillisesti 15–25 % liian pieniä kaikissa Turun peleissä (seinäkelloa ei vielä käytetty) |

Väärin ovat heittopään radasta lasketut nopeudet (`nopeus_hog1_m_s`, `nopeus_ennen_m_s`, `nopeus_jalkeen_m_s`) ja niistä johdetut luvut, kuten hidastuvuudet ja kiven vakiot. Ylitysten hetket `hog1_s` ja `hog2_s` sekä nopeus kaukopään hog-viivalla luetaan suoraan ruutunumeroista, joten ne ovat oikein.

## 1. Rakenna korjattu kuva

Hae GitHubista uusin `Netti_01_03`, jossa on tiedosto `tools/etsi_hidas_kello.py`, ja kopioi se palvelimelle omaan kansioon `Netti_01_03_kello`. Palvelimella ennestään oleva `Netti_01_03` voi olla vanha versio ilman korjausta. Rakenna kuva uudella nimellä, niin käytössä oleva kuva säilyy:

```bash
cd /mnt/user/kivenseuranta/Netti_01_03_kello
docker build -t kivenseuranta:01_03_kello .
docker run --rm --entrypoint grep kivenseuranta:01_03_kello -c KOPIO_OSUUS_LIIKE /app/netti_seuranta.py
```

Viimeisen komennon pitää tulostaa suurempi luku kuin 0. Jos se tulostaa 0, kuvassa ei ole korjausta.

## 2. Etsi epäilyttävät pelit

Kansio liitetään vain luettavaksi (`:ro`), joten skripti ei voi muuttaa mitään:

```bash
docker run --rm --entrypoint python -v /mnt/user/kivenseuranta/ulos:/ulos:ro \
  kivenseuranta:01_03_kello /app/tools/etsi_hidas_kello.py /ulos --heitot
```

Skripti toimii myös ilman Dockeria millä tahansa koneella, jossa on Python: `python etsi_hidas_kello.py KANSIO`.

| Tila | Merkitys |
|---|---|
| `EPÄILYTTÄVÄ` | Vähintään 2 heittoa ja 10 % heitoista poikkeaa yli 8 %. Aja uudelleen |
| `TARKISTA` | Koko pelin mediaani on yli 4 % jompaankumpaan suuntaan, tai vähintään 2 heittoa ja 5 % heitoista poikkeaa. Jos mediaani on selvästi miinuksella, nopeudet ovat liian suuria ja vika on jokin muu kuin tämä |
| `ei arviota` | Alle 5 heittoa, joissa molempien hog-viivojen ylitys ja nopeus on mitattu |
| `ok` | Poikkeamaa ei näy. Yksittäisiä mittausvirheitä voi olla (`poikkeavia`-sarake) |

Poikkeama on hog–hog-ajasta laskettu keskinopeus verrattuna nopeuksien `nopeus_hog1_m_s` ja `nopeus_hog2_cm_s` keskiarvoon. Jos sarakkeessa `vastakk.` on yhtä paljon heittoja kuin poikkeavia, syy on luultavasti mittauksen hajonta eikä kello.
Skripti ei tunnista hallia, vaan käy läpi kaikki heitto-CSV:t. Peli, jossa vain muutama heitto on lievästi väärin, voi jäädä huomaamatta.

## 3. Tee uusinnalle oma kansio ja linkkilista

```bash
mkdir -p /mnt/user/kivenseuranta/uusinta
docker run --rm --entrypoint python -v /mnt/user/kivenseuranta/ulos:/ulos:ro \
  kivenseuranta:01_03_kello /app/tools/etsi_hidas_kello.py /ulos --linkit > /mnt/user/kivenseuranta/uusinta/youtube.txt
cat /mnt/user/kivenseuranta/uusinta/youtube.txt
```

Tarkista lista ja poista rivit, joita et halua ajaa. Lisää halutessasi `TARKISTA`-pelejä. Jos sama peli on ajettu monta kertaa, uusin arvioitu ajo ratkaisee. Jos `youtube.txt` on jo olemassa kansiossa `uusinta`, komento korvaa sen.

* **Omat videotiedostot:** kopioi alkuperäiset tallenteet kansioon `/mnt/user/kivenseuranta/uusinta/video`. Skripti ilmoittaa epäilyttävät CSV:t, joiden nimessä ei ole YouTube-tunnusta.
* **Ohjelman omat tallenteet** (`ulos/kivenseuranta_*.mp4`) eivät kelpaa lähteeksi, koska niihin on piirretty päälle. Jos video on poistettu YouTubesta eikä alkuperäistä ole, peliä ei voi ajaa uudelleen.
* **Kirjautumista vaativat videot:** kopioi `cookies.txt` kansioon `uusinta` ja lisää seuraavaan komentoon `-e YTDLP_KEKSIT=/data/cookies.txt`.

## 4. Aja pelit

```bash
docker run -d --name kivenseuranta_uusinta --stop-timeout 90 \
  -p 63895:63884 -v /mnt/user/kivenseuranta/uusinta:/data \
  -e PUID=99 -e PGID=100 -e TZ=Europe/Helsinki \
  kivenseuranta:01_03_kello
docker logs -f kivenseuranta_uusinta
```

Kontti näkee vain kansion `uusinta`, joten vanhat tulokset, kalibroinnit ja `kasitellyt.json` eivät voi muuttua. Kierre mitataan oletuksena neuroverkolla; `-e NETTI_KIERRE_VERKKO=0` palauttaa vanhan mittauksen. Lisää muut asetukset samoin kuin tavallisessa kontissasi, esim. `--device=/dev/dri`.
Jos tarvitset vain CSV:t, `-e NETTI_VIDEO=0` jättää mp4:n pois. Selainnäkymä on portissa 63895. Jos tulee virhe `port is already allocated`, aja `docker rm kivenseuranta_uusinta` ja vaihda komennossa luku 63895 johonkin vapaaseen porttiin.

Pelit ajetaan yksi kerrallaan. Tavallinen kontti kannattaa pysäyttää siksi aikaa, jos palvelin ei jaksa kahta analyysia. Kun lokissa ei ole enää ajettavaa:

```bash
docker stop kivenseuranta_uusinta && docker rm kivenseuranta_uusinta
```

Tulokset jäävät kansioon `uusinta/ulos`.

## 5. Tarkista tulos

```bash
docker run --rm --entrypoint python -v /mnt/user/kivenseuranta:/d:ro \
  kivenseuranta:01_03_kello /app/tools/etsi_hidas_kello.py /d/ulos /d/uusinta/ulos
```

Uudelleen ajetun pelin pitää olla `ok`. Jos se on yhä `EPÄILYTTÄVÄ`, syy on jokin muu kuin tämä virhe.
Livenä analysoidun pelin ajat (`alku_s`) ja heittojen numerot voivat erota uudesta ajosta, koska tallenne alkaa eri kohdasta.

Pelaajatilastoa varten kopioi uudet CSV:t kansioon `ulos`. Nimessä on ajon aika, joten ne eivät korvaa vanhoja.

## 6. Kameroiden aikaero ja hog–hog-ajat

Joissakin tallenteissa radan toisen pään kuva on toista jäljessä. Silloin hog–hog-aika on toiseen suuntaan heitetyillä kivillä liian lyhyt ja toiseen liian pitkä. Nopeudet ovat oikein, koska ne mitataan kummankin kameran omasta kuvasta.
Vika on tallenteessa, joten uusinta-ajo ei auta. Erillinen skripti kertoo aikaeron, eikä kirjoita mitään:

```bash
docker run --rm --entrypoint python -v /mnt/user/kivenseuranta/ulos:/ulos:ro \
  kivenseuranta:01_03 /app/tools/kameroiden_aikaero.py /ulos
```

| Tila | Merkitys |
|---|---|
| `AIKAERO` | Aikaero on vähintään 0,10 s ja pysyy pelin ajan samana. Ajat voi korjata |
| `VAIHTELEE` | Aikaero muuttuu pelin aikana yli 0,20 s, joten sitä ei voi korjata yhdellä luvulla |
| `KELLO VÄÄRIN` | Nopeudet ovat väärin (kohdat 1–5). Aja peli ensin uudelleen |
| `ei arviota` | Mitattuja heittoja on alle 20 tai jommastakummasta päästä alle 8 |
| `ok` | Aikaeroa ei ole, tai se on alle 0,10 s |

Lisää `--tallenna`, niin jokaisesta `AIKAERO`-pelistä syntyy uusi tiedosto `<nimi>_aikaero.csv`. Alkuperäinen CSV ei muutu, eikä olemassa olevaa tiedostoa korvata:

```bash
docker run --rm --user 99:100 --entrypoint python -v /mnt/user/kivenseuranta/ulos:/ulos \
  kivenseuranta:01_03 /app/tools/kameroiden_aikaero.py /ulos --tallenna /ulos
```

Uudessa tiedostossa `hog_hog_s` on korjattu. Lopussa ovat sarakkeet `hog_hog_alkup_s` (aika ennen korjausta) ja `kameroiden_aikaero_s`. Muut sarakkeet ovat ennallaan: `hog1_s`, `hog2_s` ja `pysahtyi_s` ovat videon aikoja, eikä kierteen tai miettimisajan lukuihin tehdä korjausta.

Jos skripti `etsi_hidas_kello.py` merkitsee pelin epäilyttäväksi ja poikkeavat heitot ovat kaikki samasta päästä, kyse voi olla aikaerosta eikä kellosta. Tarkista se tällä skriptillä ennen uusinta-ajoa.

## 7. Matkan tarkistus: väärä kivi, kello, kalibrointi tai aikaero

Hog-viivojen väli on aina 21,82 m. Skripti laskee saman matkan heiton nopeuksista ja hog–hog-ajasta ja kertoo, mitkä heitot ja pelit eivät täsmää. Se ei kirjoita mitään:

```bash
docker run --rm --entrypoint python -v /mnt/user/kivenseuranta/ulos:/ulos:ro \
  kivenseuranta:01_03 /app/tools/matkan_tarkistus.py /ulos --heitot
```

| Pelin tila | Merkitys |
|---|---|
| `KENTÄNPÄÄ` | Toisen tai molempien päiden kaikki matkat ovat yli 3 % väärin, tai päät eroavat toisistaan yli 3 %. Syy on kello (kohdat 1–5), kameroiden aikaero (kohta 6) tai kalibrointi |
| `RISTIRIITA` | Vain yksittäiset heitot poikkeavat. Peliä ei tarvitse ajaa uudelleen |
| `ei arviota` | Kummastakaan päästä ei ole kahdeksaa tarkistettua heittoa |
| `ok` | Kaikki tarkistetut heitot täsmäävät |

| Heiton tila | Merkitys |
|---|---|
| `SAMA KIVI` | Heitolle on kirjattu sama kaukopään ylitys kuin toiselle heitolle. Hog–hog-aika, kierre ja lepopaikka voivat olla toisen kiven |
| `poltettu` | Ohjelma on itse merkinnyt, että kivi pysähtyi matkalle tai poltettiin (`kulku` = `poikkeava`). Hog–hog-aika on jätetty tyhjäksi, eikä heitto ole virhe |
| `RISTIRIITA` | Matka on yli 12 % väärin. Jos se on liian pitkä, kaukopäässä on voitu mitata väärä kivi. Jos se on liian lyhyt, ylitysaika tai nopeus kauemmalla hog-viivalla on väärin |

Lisää `--tallenna /ulos` ja vaihda kansion liitoksesta pois `:ro`, niin jokaisesta pelistä syntyy uusi tiedosto `<nimi>_matka.csv`. Sen lopussa ovat sarakkeet `matka_ero_pros` ja `matka_tila`. Alkuperäinen CSV ei muutu, eikä olemassa olevaa tiedostoa korvata.

Tarkistus ei näe virhettä, joka ei muuta matkaa, kuten väärää lepopaikkaa.
