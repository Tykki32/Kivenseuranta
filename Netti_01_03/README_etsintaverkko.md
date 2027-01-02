# Etsintäverkko: kiven löytäminen neuroverkolla

**Tila: kokeilu omassa haarassa.** Ohjelma käyttää verkkoa vain, jos kansiossa on tiedosto `etsintaverkko.onnx` (tai sen polku on muuttujassa `NETTI_ETSINTAVERKKO_PAINOT`). Ilman sitä mikään ei muutu.
Pois päältä: `NETTI_ETSINTAVERKKO=0`.

## Mitä verkko tekee

Verkko katsoo yhtä kuvaa ja kertoo, missä kohdissa on kivi, kuinka varmasti ja minkä värinen kahva on. Taustakuvaa tai edellisiä kuvia se ei tarvitse.

Kuvatyyppejä on kaksi, ja ohjelma tunnistaa verkosta, kumpaa se käyttää:

- **Kameran kuva** (kierros 1): oikaistu kuva, joka kolmas pikseli. Kaukana olevat kivet ovat pieniä ja menevät osin päällekkäin.
- **Jää suoraan ylhäältä** (kierros 2, luokka `Jaa`): kuva on laskettu mittarilla jään tasoon, 2 cm pikseliä kohden. Kivi on aina 14,5 pikselin levyinen kohdasta, kamerasta ja hallista riippumatta, ja vierekkäiset kivet erottuvat toisistaan.

Verkkoja on kaksi:

- **Iso verkko** (`etsintaverkko.onnx`) käy läpi koko hakualueen ja ehdottaa kiviä.
- **Pieni verkko** (`kivitarkistus.onnx` tai `NETTI_TARKISTUSVERKKO_PAINOT`) katsoo ehdotuksen kohdalta täystarkkaa 72 x 72 pikselin ikkunaa: onko siinä kivi, ja missä kohdassa. Se on vapaaehtoinen, ja iso verkko toimii ilmankin.

Kiven lopullinen paikka lasketaan edelleen tarkalla sovituksella (B). Jos graniitti ei näy tarpeeksi sovitukseen (varjo, harjaajat, pesän värilliset renkaat), paikaksi kelpaa verkon oma paikka.

Verkkoja käytetään toisessa päässä neljässä kohdassa:

1. **Saapuminen:** kolmas hakukanava kahvan värin ja graniitin rinnalla. Rata hyväksytään, kun se kulkee tasaisesti kohti pesää ja joko tarkka sovitus tai erillinen "kivi / ei kivi" -verkko on samaa mieltä.
2. **Seuranta:** kun tarkkaa paikkaa ei ole saatu 15 ruutuun, kivi etsitään verkolla ennusteen ympäriltä.
3. **Pysähtyminen:** kun tarkka sovitus on epävarma ja pieni verkko varma, käytetään pienen verkon paikkaa. Sovitus voi punaisella tai sinisellä renkaalla osua 5–10 cm viereen.
4. **Lopullinen paikka asetelmasta** (`asetelma.py`): verkko katsoo toisen pään kuvaa puolen sekunnin välein. Kivi, joka on paikallaan heiton jälkeen mutta ei ollut siinä ennen heittoa, on heitetty kivi. Tämä ei tarvitse liikettä lainkaan, joten se toimii myös, kun harjaajat peittävät kiven tai seuranta katkeaa törmäyksessä. Törmäyksessä samanvärinen kivi on voinut siirtyä. Silloin heitetty kivi tunnistetaan kulustaan (verkon löydöt puolen sekunnin välein ketjuna) ja osuman suunnasta: siirretty kivi lähtee kosketuspisteestä poispäin, ei koskaan heittäjää kohti. Jos nämäkään eivät ratkaise, paikka jää avoimeksi.

Kaksi sääntöä estää hyppäämisen väärään kiveen: ohjelma muistaa, missä kiviä oli ennen heittoa, eikä kelpuuta niiden kohtia heitetyn kiven paikaksi, ja kivi ei voi olla kauempana kuin se on voinut edellisen varman havainnon jälkeen liukua.

## Opetus

| Vaihe | Tiedosto (`tools/etsintaverkko_opetus/`) |
|---|---|
| Kuvat ja ehdokkaat nykyisellä ohjelmalla | `keraa.py` |
| Verkon ehdotusten tarkistus täystarkasta videosta | `tarkista.py` |
| Merkinnät ja paketti | `merkitse.py` |
| Kaikki edellinen palvelimella yhdellä komennolla | `palvelimella.py` |
| Valmiin paketin kuvat uudelleen suoraan ylhäältä (`jaa.npz`, `jaa_kuvat.bin`) | `jaakuvat.py` |
| Ison verkon opetus (Colab: `colab/kivihaku1.ipynb`, ylhäältä näkyvät kuvat `--jaa 1`: `colab/kivihaku2.ipynb`) | `opeta.py` |
| Pienen tarkistus- ja paikannusverkon opetus | `opeta_pieni.py` |
| Painot ohjelman käyttämään muotoon | `vie.py` |
| Klikkauslista: kuvat, joista verkko on epävarma, ihmisen katsottavaksi | `klikkauslista.py`, sivu `klikkaussivu/` |
| Silmin katsotut korjaukset valmiiseen opetuspakettiin | `korjaa.py` |

Merkinnöissä on kolme lajia: kivi, ei kiveä ja "ei tiedetä". Viimeiset eivät vaikuta opetukseen. Verkon ehdotus, jota säännöt eivät ratkaise, on "ei tiedetä", kunnes joku on katsonut sen kuvasta: Hyvinkään pelien katsotut ehdotukset (kivi, ei kiveä, epäselvä) ovat tiedostossa `kasin_hyvinkaa.json`. Kiven paikka opitaan vain sovituksista, joissa on tarpeeksi kelvollisia pikseleitä: renkaiden päällä sovitus voi olla 5–10 cm pielessä.
