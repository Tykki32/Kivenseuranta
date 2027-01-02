# Etsintäverkko: kiven löytäminen neuroverkolla

**Tila: kokeilu omassa haarassa.** Ohjelma käyttää verkkoa vain, jos kansiossa on tiedosto `etsintaverkko.onnx` (tai sen polku on muuttujassa `NETTI_ETSINTAVERKKO_PAINOT`). Ilman sitä mikään ei muutu.
Pois päältä: `NETTI_ETSINTAVERKKO=0`.

## Mitä verkko tekee

Verkko katsoo yhtä kuvaa (oikaistu, joka kolmas pikseli) ja kertoo, missä kohdissa on kivi, kuinka varmasti ja minkä värinen kahva on. Taustakuvaa tai edellisiä kuvia se ei tarvitse.
Kiven lopullinen paikka lasketaan edelleen tarkalla sovituksella (B). Jos graniitti ei näy tarpeeksi sovitukseen (varjo, harjaajat, pesän värilliset renkaat), paikaksi kelpaa verkon oma paikka.

Verkkoa käytetään toisessa päässä kahdessa kohdassa:

1. **Saapuminen:** kolmas hakukanava kahvan värin ja graniitin rinnalla. Rata hyväksytään, kun se kulkee tasaisesti kohti pesää ja joko tarkka sovitus tai erillinen "kivi / ei kivi" -verkko on samaa mieltä.
2. **Seuranta:** kun tarkkaa paikkaa ei ole saatu kuuteen ruutuun, kivi etsitään verkolla ennusteen ympäriltä.

## Opetus

| Vaihe | Tiedosto (`tools/etsintaverkko_opetus/`) |
|---|---|
| Kuvat ja ehdokkaat nykyisellä ohjelmalla | `keraa.py` |
| Verkon ehdotusten tarkistus täystarkasta videosta | `tarkista.py` |
| Merkinnät ja paketti | `merkitse.py` |
| Kaikki edellinen palvelimella yhdellä komennolla | `palvelimella.py` |
| Ison verkon opetus (Colab: `colab/kivihaku1.ipynb`) | `opeta.py` |
| Pienen tarkistus- ja paikannusverkon opetus | `opeta_pieni.py` |
| Painot ohjelman käyttämään muotoon | `vie.py` |

Merkinnöissä on kolme lajia: kivi, ei kiveä ja "ei tiedetä". Viimeiset eivät vaikuta opetukseen. Verkon ehdotus, jota säännöt eivät ratkaise, on "ei tiedetä", kunnes joku on katsonut sen kuvasta: Hyvinkään pelien katsotut ehdotukset (kivi, ei kiveä, epäselvä) ovat tiedostossa `kasin_hyvinkaa.json`. Kiven paikka opitaan vain sovituksista, joissa on tarpeeksi kelvollisia pikseleitä: renkaiden päällä sovitus voi olla 5–10 cm pielessä.
