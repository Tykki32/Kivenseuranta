"""Palvelinajon kaynnistaja (kontin paaohjelma): lukee asetukset ymparistomuuttujista, rakentaa netti_live.py:n komentorivin ja ajaa sen lapsiprosessina.

    python netti_palvelin.py                  # asetukset ymparistomuuttujista (NETTI_*, ks. README_unraid.md)
    python netti_palvelin.py --kiri 0         # tuntemattomat valitsimet annetaan sellaisenaan netti_live.py:lle
    python netti_palvelin.py --nayta          # tulosta asetukset ja komento, ala aja

Lahde (NETTI_LAHDE):
  * YouTube-tunnus tai -osoite, tai suora virran osoite (http / https / rtsp / m3u8)  -> --youtube / --url
  * videotiedosto (/data/video/peli.mp4)                                             -> --lahde (oletuksena --nopea: ajetaan niin nopeasti kuin ehtii)
  * kansio tai kuvio (/data/video, /data/video/*.mp4)                                 -> kaikki sen videot yksi kerrallaan; NETTI_JATKUVA=1: kansiota valvotaan, uudet videot analysoidaan
                                                                                       (valmiit kirjataan tiedostoon <ulos>/kasitellyt.json eika niita ajeta uudelleen)
  Oletus (NETTI_LAHDE puuttuu): kansio /data/video valvontatilassa.

Linkkilista (kansion valvonnassa): tiedosto /data/youtube.txt (NETTI_LINKIT), yksi YouTube-tunnus tai verkko-osoite per rivi (# aloittaa kommentin). Tiedostoa luetaan jokaisella valvontakierroksella,
joten uuden linkin lisaaminen ei vaadi kontin uudelleenkaynnistysta; jokainen linkki ajetaan kerran (kirjataan kasitellyt.json:iin). Linkkia, joka ei ole saatavilla (ajastettu
lahetys ei ole alkanut), yritetaan NETTI_ODOTUS_S valein eika siita luovuta koskaan; analyysi, joka alkoi mutta paattyi virheeseen, yritetaan enintaan LINKKI_YRITYKSIA_MAX kertaa.

NETTI_JATKUVA=1 = valvonta: kun ajo paattyy (live-lahetys loppui, tai YouTube-lahetysta ei viela ole) odotetaan NETTI_ODOTUS_S sekuntia ja yritetaan uudelleen. Lahteen, joka ei ole
saatavilla, toistuva sama virhe kirjataan lokiin kokonaan vain ensimmaisella kerralla, sen jalkeen yhteenvetorivi kerran tunnissa (LapsenTuloste): loki ei kasva, vaikka lahetysta
odotettaisiin paivia.

NETTI_RINNAKKAIN=N (2-4; oletus 1) = kansion / linkkilistan valvonnassa enintaan N analyysia yhta aikaa: jonon seuraava lahde kaynnistyy heti, kun jokin paikka vapautuu (sama
lahde ei kaynnisty kahdesti). Analyysit kuuntelevat omissa sisaporteissaan (127.0.0.1); selaimen portissa (NETTI_WEB_PORTTI) on valityspalvelin (netti_web.Valityspalvelin), jonka sivulla
valilehdet valitsevat katsottavan analyysin (/ajo/<n>/). Kukin analyysi saa muistista oman osuutensa (NETTI_MUISTI_GT lapsiprosessille).

SIGTERM / SIGINT (docker stop): lapsiprosessi saa saman signaalin ja viimeistelee tallenteen ja CSV:n; jos se ei ehdi NETTI_SULKU_S sekunnissa, se tapetaan.
Vain standardikirjasto (+ netti_ymparisto.py)."""
import argparse
import collections
import glob
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time

import netti_ymparisto as ny

HERE = os.path.dirname(os.path.abspath(__file__))
VIDEOPAATTEET = (".mp4", ".mkv", ".mov", ".avi", ".webm", ".ts", ".m4v", ".mpg", ".mpeg")
YOUTUBE_TUNNUS = re.compile(r"^[A-Za-z0-9_-]{11}$")
VERKKO = re.compile(r"^(https?|rtsp|rtmps?|udp|tcp|srt)://", re.IGNORECASE)
TOTUUS = {"1", "true", "yes", "on", "kylla", "k", "y", "t"}
EPATOTUUS = {"0", "false", "no", "off", "ei", "e", "n", "f"}
NOPEA_EPAONNISTUMINEN_S = 120.0          # ajo, joka paattyy virheeseen nopeammin: lahde ei ole saatavilla (esim. ajastettu lahetys ei ole alkanut): yritetaan NETTI_ODOTUS_S valein,
                                         # linkista ei luovuta koskaan, ja toistuva sama virhe kirjataan lokiin vain HILJAINEN_ILMOITUS_S valein
HILJAINEN_ILMOITUS_S = 3600.0
YRITYKSIA_MAX = 3                        # tiedosto, jonka analyysi epaonnistuu nain monta kertaa, ohitetaan valvonnassa
LINKKI_YRITYKSIA_MAX = 10                # linkkilistan rivi, jonka analyysi alkoi mutta paattyi virheeseen nain monta kertaa, jaa pois (nopeat epaonnistumiset eivat laske: ks. yllä)
RINNAKKAIN_MAX = 4                       # NETTI_RINNAKKAIN: enintaan nain monta analyysia yhta aikaa
SISAPORTTI_ALKU = 39100                  # rinnakkaisajo: ajojen valin sivu tassa, analyysipaikka n portissa SISAPORTTI_ALKU + n (127.0.0.1; selain nakee ne valityspalvelimen kautta)
LISTALAJIT = ("youtube_lista", "url_lista")   # linkkilistan rivien lajit (youtube / url + "_lista"): ajetaan kerran, epaonnistuminen pidentaa odotusta rivikohtaisesti
OTSIKKO_PAIKKA = "{otsikko}"             # tulostiedoston nimessa: netti_live.py korvaa sen YouTube-videon nimella (sama merkkijono kuin netti_live.OTSIKKO_PAIKKA; testi varmistaa)
YOUTUBE_OSOITE = re.compile(r"youtube\.com|youtu\.be|youtube-nocookie\.com", re.IGNORECASE)
YT_TUNNUS_OSOITTEESTA = re.compile(r"(?:v=|youtu\.be/|/live/|/shorts/|/embed/)([A-Za-z0-9_-]{11})")


class AsetusVirhe(Exception):
    pass


_LOKI = threading.local()                # rinnakkaisajon paikka (saikeen oma): lokirivit "[palvelin 2] ..."
_TULOSTE_LUKKO = threading.Lock()


def loki(*a):
    paikka = getattr(_LOKI, "paikka", None)
    _kirjoita_lokiin(" ".join(str(x) for x in (f"[palvelin {paikka}]" if paikka else "[palvelin]",) + a) + "\n")


# ---------------------------------------------------------------------------------------------------------------------
# ASETUKSET
# ---------------------------------------------------------------------------------------------------------------------
def _totuus(env, nimi, oletus):
    arvo = env.get(nimi)
    if arvo is None or arvo.strip() == "":                         # tyhja = ei asetettu (Unraidin mallipohja valittaa myos tyhjat muuttujat kontille)
        return oletus
    a = arvo.strip().lower()
    if a in TOTUUS:
        return True
    if a in EPATOTUUS:
        return False
    raise AsetusVirhe(f"{nimi}={arvo!r}: odotettiin 1 tai 0 (kylla / ei)")


def _luku(env, nimi, oletus, tyyppi=float, alaraja=None, ylaraja=None):
    arvo = env.get(nimi)
    if arvo is None or arvo.strip() == "":
        return oletus
    try:
        x = tyyppi(arvo.strip().replace(",", "."))             # desimaalipilkku kelpaa
    except ValueError:
        raise AsetusVirhe(f"{nimi}={arvo!r}: odotettiin lukua")
    if (alaraja is not None and x < alaraja) or (ylaraja is not None and x > ylaraja):
        raise AsetusVirhe(f"{nimi}={arvo!r}: sallittu alue {alaraja} ... {ylaraja}")
    return x


def _teksti(env, nimi, oletus=None):
    arvo = env.get(nimi)
    return oletus if arvo is None or arvo.strip() == "" else arvo.strip()


class Asetukset:
    """Palvelinajon asetukset (ymparistomuuttujat NETTI_*); virheellinen arvo -> AsetusVirhe selkealla viestilla."""

    def __init__(self, env):
        self.data = _teksti(env, "NETTI_DATA", "/data")
        self.lahde = _teksti(env, "NETTI_LAHDE")
        self.video_kansio = _teksti(env, "NETTI_VIDEO_KANSIO", os.path.join(self.data, "video"))
        self.ulos_kansio = _teksti(env, "NETTI_ULOS_KANSIO", os.path.join(self.data, "ulos"))
        self.tyo_kansio = _teksti(env, "NETTI_TYOKANSIO", os.path.join(os.environ.get("TMPDIR", "/tmp"), "netti_tyo"))
        self.kansio = _teksti(env, "NETTI_KANSIO")                 # kalibrointikansio (nimi tai polku); tyhja = automaattinen (ks. kalibrointi)
        self.kalibrointi = _teksti(env, "NETTI_KALIBROINTI")       # ilman NETTI_KANSIO:ta: uusi (netti_live:n oletus) = video kalibroidaan aina uudelleen | valitse = ensimmainen sopiva vanha kalibrointi
        if self.kalibrointi is not None and self.kalibrointi.lower() not in ("uusi", "valitse"):
            raise AsetusVirhe(f"NETTI_KALIBROINTI={self.kalibrointi!r}: odotettiin uusi (kalibroidaan aina uudelleen) tai valitse (kaytetaan sopivaa vanhaa kalibrointia)")
        self.kalibrointi = self.kalibrointi.lower() if self.kalibrointi else None
        self.tallenna_video = _totuus(env, "NETTI_VIDEO", True)
        self.csv = _totuus(env, "NETTI_CSV", True)
        self.aani = _teksti(env, "NETTI_AANI", "auto")
        self.koodekki = _teksti(env, "NETTI_KOODEKKI", "cpu")      # palvelimella oletus libx264: laitteistokooderit vaativat ajurit kontissa (NETTI_KOODEKKI=auto kokeilee niita)
        self.preset = _teksti(env, "NETTI_X264_PRESET", "superfast")
        self.puskuri = _teksti(env, "NETTI_PUSKURI", "auto").lower()      # kuvan viivepuskuri: auto / yuv = YUV 4:2:0 (puolet muistista), bgr = kuva sellaisenaan (vahemman prosessoria)
        if self.puskuri not in ("auto", "yuv", "bgr", "jpeg"):
            raise AsetusVirhe(f"NETTI_PUSKURI={self.puskuri!r}: odotettiin auto, yuv tai bgr")
        self.viive = _luku(env, "NETTI_VIIVE", 10.0, float, 0.0, 120.0)
        self.saikeet = _luku(env, "NETTI_SAIKEET", None, int, 0, 64)
        self.nopea = _totuus(env, "NETTI_NOPEA", True)             # vain tiedostolahteelle
        self.alku = _luku(env, "NETTI_ALKU", None, float, 0.0)
        self.loppu = _luku(env, "NETTI_LOPPU", None, float, 0.0)
        self.lataus = _luku(env, "NETTI_LATAUS", None, float, 0.0, 600.0)
        self.kiri = _luku(env, "NETTI_KIRI", None, float, 0.0, 600.0)
        self.kiinniotto = _luku(env, "NETTI_KIINNIOTTO", None, float, 0.0, 3600.0)
        self.purku = _teksti(env, "NETTI_PURKU")                    # analysoitavan videon purku: auto (netti_live:n oletus: naytonohjain, jos toimii) / gpu / cpu
        if self.purku is not None and self.purku.lower() not in ("auto", "gpu", "cpu"):
            raise AsetusVirhe(f"NETTI_PURKU={self.purku!r}: odotettiin auto, gpu tai cpu")
        self.purku = self.purku.lower() if self.purku else None
        self.yt_formaatti = _teksti(env, "NETTI_YT_FORMAATTI")
        self.ei_kierretta = _totuus(env, "NETTI_EI_KIERRETTA", False)
        self.ei_kelloa = _totuus(env, "NETTI_EI_KELLOA", False)
        self.hiljaa = _totuus(env, "NETTI_HILJAA", False)
        self.web_portti = _luku(env, "NETTI_WEB_PORTTI", 63884, int, 0, 65535)
        self.rinnakkain = _luku(env, "NETTI_RINNAKKAIN", 1, int, 1, RINNAKKAIN_MAX)  # analyysia yhta aikaa (kansion / linkkilistan valvonta)
        self.web_leveys = _luku(env, "NETTI_WEB_LEVEYS", 1920, int, 160, 1920)       # selaimeen menevan kuvan leveys: 1920 = analysoitu kuva sellaisenaan (ei pienennysta)
        self.web_fps = _luku(env, "NETTI_WEB_FPS", 8.0, float, 0.5, 30.0)
        self.web_laatu = _luku(env, "NETTI_WEB_LAATU", 75, int, 10, 100)
        self.hls = _totuus(env, "NETTI_HLS", True)                 # selaimen kelattava video (HLS) tallenteen koodauksesta: palat kansioon <ulos>/.hls (poistetaan ajon lopussa)
        self.odotus_s = _luku(env, "NETTI_ODOTUS_S", 60.0, float, 1.0, 86400.0)
        self.vakaus_s = _luku(env, "NETTI_VAKAUS_S", 30.0, float, 0.0, 3600.0)       # valvonta: tiedoston on oltava muuttumatta tama aika (kopiointi kesken ei kelpaa)
        self.sulku_s = _luku(env, "NETTI_SULKU_S", 60.0, float, 1.0, 3600.0)
        try:
            self.lisa = shlex.split(env.get("NETTI_LISAVALITSIMET", ""))
        except ValueError as e:
            raise AsetusVirhe(f"NETTI_LISAVALITSIMET: {e}")
        self.laji, self.arvo = luokittele_lahde(self.lahde, self.video_kansio)
        jatkuva_oletus = self.lahde is None or self.laji == "tiedostot" and self.arvo.get("kokoelma", False)
        self.jatkuva = _totuus(env, "NETTI_JATKUVA", jatkuva_oletus)
        self.kasitellyt_polku = os.path.join(self.ulos_kansio, "kasitellyt.json")
        linkit = _teksti(env, "NETTI_LINKIT", os.path.join(self.data, "youtube.txt"))
        self.linkit_polku = None if linkit.lower() in ("ei", "0", "false", "off") else linkit        # linkkilista (vain kansion valvonnassa); "ei" = pois kaytosta


def luokittele_lahde(lahde, video_kansio):
    """(laji, arvo): ('youtube', ref) | ('url', osoite) | ('tiedostot', {'kuvio': ..., 'kokoelma': bool}). Puuttuva lahde = video-kansio (valvonta)."""
    if lahde is None:
        return "tiedostot", dict(kuvio=os.path.join(video_kansio, "*"), kokoelma=True, kansio=True)
    s = lahde.strip().strip('"').strip("'")
    if VERKKO.match(s):
        return ("youtube", s) if YOUTUBE_OSOITE.search(s) else ("url", s)
    polku = s if os.path.isabs(s) else os.path.join(video_kansio, s)
    if os.path.isdir(polku):
        return "tiedostot", dict(kuvio=os.path.join(glob.escape(polku), "*"), kokoelma=True, kansio=True)
    if os.path.isfile(polku):
        return "tiedostot", dict(kuvio=polku, kokoelma=False, kansio=False)
    if os.path.isfile(s):                                           # suhteellinen polku nykyisesta kansiosta
        return "tiedostot", dict(kuvio=os.path.abspath(s), kokoelma=False, kansio=False)
    if any(c in s for c in "*?["):
        return "tiedostot", dict(kuvio=polku, kokoelma=True, kansio=False)
    if YOUTUBE_TUNNUS.match(s):
        return "youtube", s
    raise AsetusVirhe(f"NETTI_LAHDE={lahde!r}: ei YouTube-tunnus / verkko-osoite eika olemassa oleva tiedosto, kansio tai kuvio (videot haetaan kansiosta {video_kansio})")


def tiedostot(arvo, nyt=None, vakaus_s=0.0):
    """Lahteen videotiedostot aakkosjarjestyksessa. kokoelma: vain videopaatteiset, ei piilotiedostoja, ei viela kopioitavana olevia (muuttumaton vakaus_s sekuntia)."""
    nyt = time.time() if nyt is None else nyt
    if not arvo["kokoelma"]:                                        # yksittainen tiedosto: sellaisenaan (nimessa voi olla kuvion merkkeja)
        return [arvo["kuvio"]] if os.path.isfile(arvo["kuvio"]) else []
    out = []
    for p in sorted(glob.glob(arvo["kuvio"])):
        if not os.path.isfile(p):
            continue
        if arvo["kokoelma"]:
            nimi = os.path.basename(p)
            if nimi.startswith(".") or not nimi.lower().endswith(VIDEOPAATTEET):
                continue
            try:
                st = os.stat(p)
            except OSError:
                continue
            if st.st_size <= 0 or nyt - st.st_mtime < vakaus_s:
                continue
        out.append(p)
    return out


def yt_tunnus(ref):
    """YouTube-videon 11 merkin tunnus tunnuksesta tai osoitteesta (watch?v=, youtu.be/, /live/, /shorts/, /embed/); None, jos sita ei loydy (esim. kanavan /live-osoite)."""
    m = YT_TUNNUS_OSOITTEESTA.search(ref) or re.fullmatch(r"([A-Za-z0-9_-]{11})", ref)
    return m.group(1) if m else None


def luokittele_rivi(s):
    """Linkkilistan rivin lahde: ('youtube', ref) | ('url', osoite) | None (ei tunnistettu)."""
    s = s.strip().strip('"').strip("'")
    if VERKKO.match(s):
        return ("youtube", s) if YOUTUBE_OSOITE.search(s) else ("url", s)
    if YOUTUBE_TUNNUS.match(s):
        return "youtube", s
    return None


def linkin_avain(laji, ref):
    """Linkin tunnus valvonnan muistia ja kaksoiskappaleiden poistoa varten: sama video eri osoitemuodoissa (tunnus, watch?v=, youtu.be) on sama linkki."""
    tunnus = yt_tunnus(ref) if laji == "youtube" else None
    return "yt_" + tunnus if tunnus else ref


def lue_linkit(polku, huomautetut=None):
    """Linkkilistan (esim. /data/youtube.txt) rivit: [(laji, ref)] tiedoston jarjestyksessa, sama video vain kerran. Tyhjat rivit, #-kommenttirivit ja rivin lopun ' #'-kommentti ohitetaan (osoitteen
    #t=-osa ei ala valilyonnilla, joten se sailyy). Rivi on joko verkko-osoite (perassa voi olla muuta tekstia) tai pelkka YouTube-tunnus; muut rivit ohitetaan ja ilmoitetaan lokiin kerran
    (huomautetut = jo ilmoitetut rivit). Puuttuva tiedosto = tyhja lista; Windowsin muistion BOM ja CRLF-rivinvaihdot kelpaavat."""
    if not polku:
        return []
    try:
        with open(polku, "r", encoding="utf-8-sig", errors="replace") as f:
            rivit = f.read().splitlines()
    except OSError:
        return []
    out, nahty = [], set()
    for rivi in rivit:
        rivi = re.split(r"\s+#", rivi.strip(), maxsplit=1)[0].strip()
        if not rivi or rivi.startswith("#"):
            continue
        osat = rivi.split()
        kohde = luokittele_rivi(osat[0])
        if kohde is not None and not VERKKO.match(kohde[1]) and len(osat) > 1:
            kohde = None                                    # 11 merkin sana, jonka perassa on tekstia: voi olla tavallinen sana, ei tunnus (tunnus on rivilla yksin tai osoitteen muodossa)
        if kohde is None:
            if huomautetut is not None and rivi not in huomautetut:
                huomautetut.add(rivi)
                loki(f"linkkilista {os.path.basename(polku)}: rivi ei ole YouTube-tunnus eika verkko-osoite, ohitetaan: {rivi[:80]!r}")
            continue
        avain = linkin_avain(*kohde)
        if avain in nahty:
            continue
        nahty.add(avain)
        out.append(kohde)
    return out


def tunniste(laji, arvo):
    """Lyhyt tunniste tulostiedostojen nimiin."""
    if laji == "youtube":
        tunnus = yt_tunnus(arvo)
        return "yt_" + tunnus if tunnus else "yt"
    if laji == "url":
        return "virta"
    return re.sub(r"[^0-9A-Za-z_-]+", "_", os.path.splitext(os.path.basename(arvo))[0])[:60].strip("_") or "video"


def valitse_lataus(muisti_gt):
    """YouTube / virta: esilatauspuskurin pituus (s) pienen muistin koneelle (None = netti_live:n oletus 30 s). Puskurin ruudut ovat pakattuja, ~3,1 Mt / ruutu: 30 s = 2,8 Gt."""
    if muisti_gt is None or muisti_gt >= 10.0:
        return None
    return 15.0 if muisti_gt >= 6.0 else 8.0


def rakenna_komento(a, laji, arvo, leima, tila_polku=None, muisti_gt=None, lisa=(), web=None):
    """netti_live.py:n komentorivi yhdelle ajolle. laji: youtube | url | tiedostot (tai linkkilistan rivi: youtube_lista | url_lista). web = (portti, osoite): rinnakkaisajon sisaportti
    (selain nakee ajon valityspalvelimen kautta); oletus NETTI_WEB_PORTTI kaikista osoitteista."""
    if laji in LISTALAJIT:
        laji = laji[:-len("_lista")]
    tag = tunniste(laji, arvo)
    nimi_osa = (OTSIKKO_PAIKKA + "_" if laji == "youtube" else "") + tag             # YouTube: netti_live.py korvaa paikan videon nimella, kun yt_dlp on kertonut sen (ilman nimea paikka poistuu)
    valitsin = {"youtube": "--youtube", "url": "--url", "tiedostot": "--lahde"}[laji]
    # lahde yhtena argumenttina (--youtube=ARVO): erillisena argumenttina viivalla alkava arvo (noin 1,6 % YouTube-tunnuksista alkaa viivalla) tulkittaisiin valitsimeksi ja ajo epaonnistuisi
    cmd = [sys.executable, "-u", os.path.join(HERE, "netti_live.py"), f"{valitsin}={arvo}", "--ei-ikkunaa"]
    if a.web_portti:
        if web is not None:
            cmd += ["--web", str(web[0]), "--web-osoite", web[1]]
        else:
            cmd += ["--web", str(a.web_portti)]
        cmd += ["--web-leveys", str(a.web_leveys), "--web-fps", f"{a.web_fps:g}", "--web-laatu", str(a.web_laatu)]
    if a.tallenna_video:
        cmd += ["--ulos", os.path.join(a.ulos_kansio, f"kivenseuranta_{nimi_osa}_{leima}.mp4"), "--koodekki", a.koodekki, "--x264-preset", a.preset, "--aani", a.aani]
        if a.web_portti and a.hls:
            cmd += ["--hls", os.path.join(a.ulos_kansio, ".hls")]
    if a.puskuri != "auto" and (a.tallenna_video or a.web_portti):
        cmd += ["--puskuri", a.puskuri]
    if a.csv:
        cmd += ["--csv", os.path.join(a.ulos_kansio, f"heitot_{nimi_osa}_{leima}.csv")]
    else:
        cmd += ["--ei-csv"]
    if a.kansio:
        cmd += ["--kansio", a.kansio]
    elif a.kalibrointi:
        cmd += ["--kalibrointi", a.kalibrointi]
    cmd += ["--viive", f"{a.viive:g}"]
    if a.saikeet is not None:
        cmd += ["--saikeet", str(a.saikeet)]
    if laji == "tiedostot":
        if a.nopea:
            cmd += ["--nopea"]
        if a.alku is not None:
            cmd += ["--alku", f"{a.alku:g}"]
        if a.loppu is not None:
            cmd += ["--loppu", f"{a.loppu:g}"]
    else:
        lataus = a.lataus if a.lataus is not None else valitse_lataus(muisti_gt)
        if lataus is not None:
            cmd += ["--lataus", f"{lataus:g}"]
        if a.kiri is not None:
            cmd += ["--kiri", f"{a.kiri:g}"]
    if a.kiinniotto is not None:
        cmd += ["--kiinniotto", f"{a.kiinniotto:g}"]
    if a.purku:
        cmd += ["--purku", a.purku]
    if a.yt_formaatti:
        cmd += ["--yt-formaatti", a.yt_formaatti]
    for lippu, paalla in (("--ei-kierretta", a.ei_kierretta), ("--ei-kelloa", a.ei_kelloa), ("--hiljaa", a.hiljaa)):
        if paalla:
            cmd.append(lippu)
    if tila_polku:
        cmd += ["--tila-tiedosto", tila_polku]
    return cmd + list(a.lisa) + list(lisa)


# ---------------------------------------------------------------------------------------------------------------------
# KASITELLYT (valvontatila)
# ---------------------------------------------------------------------------------------------------------------------
class Kasitellyt:
    """Valvonnan muisti (<ulos>/kasitellyt.json): mitka lahteet on jo analysoitu (tiedosto: koko + muokkausaika, jotta korvattu tiedosto ajetaan uudelleen) tai epaonnistunut liian monta kertaa."""

    def __init__(self, polku):
        self.polku = polku
        self._lukko = threading.RLock()                        # rinnakkaisajossa usea saie kirjaa
        try:
            with open(polku, "r", encoding="utf-8") as f:
                self.data = json.load(f)
            if not isinstance(self.data, dict):
                self.data = {}
        except (OSError, ValueError):
            self.data = {}

    @staticmethod
    def avain(laji, arvo):
        if laji in LISTALAJIT:                                 # linkkilistan rivi: sama video eri osoitemuodoissa on sama avain
            return "lista:" + linkin_avain(laji[:-len("_lista")], arvo)
        return ("yt:" if laji == "youtube" else "url:" if laji == "url" else "tiedosto:") + arvo

    @staticmethod
    def _sormenjalki(laji, arvo):
        if laji != "tiedostot":
            return {}
        try:
            st = os.stat(arvo)
            return dict(koko=st.st_size, muutettu=round(st.st_mtime, 3))
        except OSError:
            return {}

    def valmis(self, laji, arvo):
        r = self.data.get(self.avain(laji, arvo))
        if not r:
            return False
        if laji == "tiedostot" and r.get("sormenjalki") != self._sormenjalki(laji, arvo):
            return False                                       # tiedosto on vaihtunut
        raja = LINKKI_YRITYKSIA_MAX if laji in LISTALAJIT else YRITYKSIA_MAX
        return r.get("tila") == "ok" or (r.get("tila") == "virhe" and r.get("yrityksia", 0) >= raja)

    def odottaa(self, laji, arvo, nyt):
        """Linkkilistan rivi, jonka seuraava yritys on vasta myohemmin (epaonnistumisen jalkeinen odotus)."""
        r = self.data.get(self.avain(laji, arvo))
        return bool(r) and r.get("tila") == "virhe" and r.get("seuraava", 0) > nyt

    def kirjaa(self, laji, arvo, onnistui, nyt=None, odotus_s=60.0, nopea=False):
        """Kirjaa ajon tuloksen. Linkkilistan rivin epaonnistuminen asettaa seuraavan yrityksen ajan (odotus_s). nopea = linkki ei ollut saatavilla (ajo paattyi virheeseen alle
        NOPEA_EPAONNISTUMINEN_S:ssa): sita ei lasketa yrityksiin (ajastettua lahetysta odotetaan, kunnes se alkaa), vain ei_saatavilla-laskuriin."""
        with self._lukko:
            return self._kirjaa(laji, arvo, onnistui, nyt, odotus_s, nopea)

    def _kirjaa(self, laji, arvo, onnistui, nyt, odotus_s, nopea):
        a = self.avain(laji, arvo)
        r = self.data.get(a, {})
        if laji == "tiedostot" and r.get("sormenjalki") != self._sormenjalki(laji, arvo):
            r = {}                                             # uusi tiedosto samalla nimella: laskuri alusta
        odottaa = not onnistui and nopea and laji in LISTALAJIT
        yrityksia = 0 if onnistui else r.get("yrityksia", 0) + (0 if odottaa else 1)
        uusi = dict(tila="ok" if onnistui else "virhe", yrityksia=yrityksia, aika=time.strftime("%Y-%m-%d %H:%M:%S"), sormenjalki=self._sormenjalki(laji, arvo))
        if laji in LISTALAJIT:
            uusi["linkki"] = arvo
            if not onnistui:
                uusi["seuraava"] = (time.time() if nyt is None else nyt) + odotus_s
            if odottaa:
                uusi["ei_saatavilla"] = r.get("ei_saatavilla", 0) + 1
        r = uusi
        self.data[a] = r
        self.tallenna()
        return r

    def tallenna(self):
        with self._lukko:
            self._tallenna()

    def _tallenna(self):
        try:
            os.makedirs(os.path.dirname(self.polku), exist_ok=True)
            tmp = self.polku + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.data, f, ensure_ascii=False, indent=1, sort_keys=True)
            os.replace(tmp, self.polku)
        except OSError as e:
            loki(f"huom: {self.polku} ei voitu kirjoittaa ({e}); valvonta voi ajaa videon uudelleen kaynnistyksen jalkeen")


# ---------------------------------------------------------------------------------------------------------------------
# LAPSIPROSESSI JA SIGNAALIT
# ---------------------------------------------------------------------------------------------------------------------
class Pysaytys:
    """SIGTERM / SIGINT pyytaa lopettamaan: asettaa tapahtuman, jota silmukat ja lapsiprosessin odotus seuraavat."""

    def __init__(self):
        self.tapahtuma = threading.Event()
        self.signaali = None

    def asenna(self):
        for s in (signal.SIGTERM, signal.SIGINT):
            signal.signal(s, self._kasittele)

    def _kasittele(self, signum, frame):
        self.signaali = signum
        self.tapahtuma.set()

    def pyydetty(self):
        return self.tapahtuma.is_set()

    def nuku(self, sekuntia):
        """Keskeytettava odotus; True, jos lopetusta pyydettiin."""
        return self.tapahtuma.wait(sekuntia)


class LapsenTuloste:
    """Lapsiprosessin tuloste (stdout ja stderr) lokiin rivi kerrallaan. hiljaa = True (lahde, joka ei edellisella kerralla ollut saatavilla): rivit pidetaan muistissa puskuri_s ajon
    alusta; jos ajo paattyy sita ennen, kutsuja paattaa, tulostetaanko ne (lopeta(): toistuva sama virhe jatetaan pois, ettei loki kasva minuutin valein). Muuten (ja puskuri_s:n
    jalkeen) rivit tulostetaan heti. hanta = viimeiset ei-tyhjat rivit (virheen tunniste)."""
    HANTA = 6

    def __init__(self, kirjoita=None):
        self._kirjoita = kirjoita or _kirjoita_lokiin
        self._lukko = threading.Lock()
        self.aloita(False)

    def aloita(self, hiljaa=False, puskuri_s=NOPEA_EPAONNISTUMINEN_S):
        with self._lukko:
            self._pidossa = [] if hiljaa else None
            self._raja = time.monotonic() + puskuri_s
            self.hanta = collections.deque(maxlen=self.HANTA)

    def rivi(self, teksti):
        with self._lukko:
            r = teksti.rstrip("\n").split("\r")[-1].strip()
            if r:
                self.hanta.append(r)
            if self._pidossa is not None:
                if time.monotonic() < self._raja:
                    self._pidossa.append(teksti)
                    return
                self._vapauta()
            self._kirjoita(teksti)

    def tarkista(self):
        """Pidossa olevat rivit tulostetaan, kun puskuri_s on kulunut (ajo on kaynnissa: lahde on saatavilla), vaikka uusia riveja ei tulisi."""
        with self._lukko:
            if self._pidossa is not None and time.monotonic() >= self._raja:
                self._vapauta()

    def kirjoita(self, teksti):
        """Teksti lokiin samaa reittia kuin lapsen rivit (pidossa olleet rivit, kun ne paatetaan tulostaa)."""
        if teksti:
            with self._lukko:
                self._kirjoita(teksti)

    def virherivi(self):
        """Viimeisista riveista se, joka kertoo virheen (yt-dlp: ERROR ..., netti_live: ... epaonnistui ...), muuten viimeinen."""
        rivit = list(self.hanta)
        for avain in ("ERROR", "rror", "epaonnistui", "virhe"):
            for r in reversed(rivit):
                if avain in r:
                    return r
        return rivit[-1] if rivit else ""

    def _vapauta(self):
        pidossa, self._pidossa = self._pidossa, None
        if pidossa:
            self._kirjoita("".join(pidossa))

    def lopeta(self):
        """Ajon lopussa: pidossa olleet (tulostamattomat) rivit tekstina; hiljainen tila paattyy."""
        with self._lukko:
            pidossa, self._pidossa = self._pidossa or [], None
            return "".join(pidossa)


def _kirjoita_lokiin(teksti):
    with _TULOSTE_LUKKO:                                        # rinnakkaisajo: rivit eivat sekoitu keskenaan
        try:
            sys.stdout.write(teksti)
        except UnicodeEncodeError:
            sys.stdout.write(teksti.encode("ascii", "replace").decode("ascii"))
        sys.stdout.flush()


def _etuliitteella(paikka):
    """Rinnakkaisajon lapsen tuloste lokiin: jokainen rivi alkaa paikan numerolla ("[2] ...")."""
    def kirjoita(teksti):
        _kirjoita_lokiin("".join(f"[{paikka}] {r}" for r in teksti.splitlines(True)))
    return kirjoita


def _lue_tuloste(virta, tuloste):
    try:
        for rivi in iter(virta.readline, b""):
            tuloste.rivi(rivi.decode("utf-8", "replace"))
    except (OSError, ValueError):
        pass


def aja_lapsi(komento, pysaytys, sulku_s=60.0, env=None, cwd=None, tuloste=None):
    """Ajaa komennon ja odottaa sen loppuun; palauttaa paluukoodin. Lopetuspyynto valitetaan lapselle samana signaalina (se viimeistelee ajon); jos lapsi ei lopu sulku_s sekunnissa, se tapetaan.
    tuloste (LapsenTuloste): lapsen tuloste luetaan putkesta riveittain sen kautta (muuten lapsi kirjoittaa suoraan samaan stdoutiin)."""
    lukija = None
    if tuloste is None:
        lapsi = subprocess.Popen(komento, env=env, cwd=cwd)
    else:
        env = dict(os.environ if env is None else env, PYTHONUNBUFFERED="1")          # putkeen kirjoittava Python puskuroisi muuten lohkoittain (loki viivastyisi)
        lapsi = subprocess.Popen(komento, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        lukija = threading.Thread(target=_lue_tuloste, args=(lapsi.stdout, tuloste), daemon=True)
        lukija.start()
    try:
        return _odota_lapsi(lapsi, pysaytys, sulku_s, tuloste)
    finally:
        if lukija is not None:
            lukija.join(timeout=5.0)                            # loput rivit (lapsen lapset voivat pitaa putken auki: ei odoteta loputtomiin)
            try:
                lapsi.stdout.close()
            except OSError:
                pass


def _odota_lapsi(lapsi, pysaytys, sulku_s, tuloste):
    lahetetty = None
    while True:
        try:
            return lapsi.wait(timeout=0.25)
        except subprocess.TimeoutExpired:
            pass
        if tuloste is not None:
            tuloste.tarkista()
        if pysaytys.pyydetty():
            nyt = time.monotonic()
            if lahetetty is None:
                lahetetty = nyt
                nimi = signal.Signals(pysaytys.signaali).name if pysaytys.signaali else "SIGTERM"
                loki(f"{nimi}: pyydetaan ajoa viimeistelemaan (enintaan {sulku_s:.0f} s)")
                _laheta(lapsi, pysaytys.signaali or signal.SIGTERM)
            elif nyt - lahetetty > sulku_s:
                loki(f"ajo ei lopu {sulku_s:.0f} sekunnissa: tapetaan")
                _laheta(lapsi, signal.SIGKILL if hasattr(signal, "SIGKILL") else signal.SIGTERM)
                return lapsi.wait()


def _laheta(lapsi, signum):
    try:
        lapsi.send_signal(signum)
    except (ProcessLookupError, OSError):
        pass


def lue_tila(polku):
    try:
        with open(polku, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------------------------------------------------------------
# PAASILMUKKA
# ---------------------------------------------------------------------------------------------------------------------
def lahteet(a, kasitellyt=None, nyt=None, huomautetut=None):
    """Taman kierroksen ajettavat lahteet: [(laji, arvo)]. Kansion valvonnassa videotiedostojen jalkeen tulevat linkkilistan rivit (youtube_lista / url_lista); valvonnassa jo kasitellyt ja
    epaonnistumisen jalkeista odotusta pitavat jaavat pois."""
    if a.laji != "tiedostot":
        jono = [(a.laji, a.arvo)]
    else:
        jono = [("tiedostot", p) for p in tiedostot(a.arvo, nyt, a.vakaus_s if a.arvo["kokoelma"] else 0.0)]
        if a.arvo["kokoelma"] and a.jatkuva and a.linkit_polku:
            jono += [(laji + "_lista", ref) for laji, ref in lue_linkit(a.linkit_polku, huomautetut)]
    if kasitellyt is not None and a.jatkuva:
        t = time.time() if nyt is None else nyt
        jono = [(l, v) for l, v in jono if not kasitellyt.valmis(l, v) and not kasitellyt.odottaa(l, v, t)]
    return jono


def valmistele_kansiot(a):
    """Luo ulos- ja tyokansion ja varmistaa, etta ulos-kansioon voi kirjoittaa: (True, "") tai (False, syy). Selkea virhe heti eika vasta, kun tuntien analyysi ei pääse kirjoittamaan tulosta."""
    for k in (a.ulos_kansio, a.tyo_kansio):
        try:
            os.makedirs(k, exist_ok=True)
        except OSError as e:
            return False, f"kansiota {k} ei voi luoda ({e.strerror}); tarkista kansion oikeudet (kontti ajaa kayttajalla uid {os.getuid()}, PUID / PGID)"
    testi = os.path.join(a.ulos_kansio, f".kirjoitustesti_{os.getpid()}")
    try:
        open(testi, "w").close()
        os.remove(testi)
    except OSError as e:
        return False, f"kansioon {a.ulos_kansio} ei voi kirjoittaa ({e.strerror}); tarkista jakokansion oikeudet (kontti ajaa kayttajalla uid {os.getuid()}, PUID / PGID)"
    return True, ""


def palvele(a, pysaytys, ajuri=None, muisti_gt=None, kello=time.time, joutilas=None, tuloste=None):
    """Ajosilmukka. Palauttaa prosessin paluukoodin (0 = kaikki hyvin tai pysaytetty signaalilla; 2 = kansiot eivat kelpaa).
    joutilas (netti_web.JoutilasSivu tai None): selainnakyma ajojen valissa; avataan odotuksen ajaksi ja suljetaan ennen jokaista ajoa (analyysi avaa saman portin itse).
    tuloste (LapsenTuloste): lapsen tulosteen kasittely (testit: ajuri syottaa rivit itse)."""
    try:
        return _palvele(a, pysaytys, ajuri, muisti_gt, kello, joutilas, tuloste or LapsenTuloste())
    finally:
        if joutilas is not None:
            joutilas.pysayta()


def _virheen_tunniste(hanta):
    """Virheen tunniste lapsen viimeisista riveista: numerot pois (lahetys alkaa '5 tunnin' / '4 tunnin' paasta on sama virhe)."""
    return "\n".join(re.sub(r"\d+", "#", r) for r in list(hanta)[-3:])


def _lahteen_nimi(laji, arvo):
    return os.path.basename(arvo) if laji == "tiedostot" else str(arvo)[:100]


def _palvele(a, pysaytys, ajuri, muisti_gt, kello, joutilas, tuloste, paikka=None, paikat=None, web=None):
    """paikka, paikat (Paikat), web: rinnakkaisajon analyysipaikka (palvele_rinnakkain): lahde ajetaan vain, jos paikat.varaa sen tälle paikalle (muut paikat eivat aja sita),
    tilatiedosto ja tyokansio ovat paikan omat, kasitellyt ja odottavat lahteet yhteiset, selainportti web = (sisaportti, osoite)."""
    ajuri = ajuri or (lambda cmd, env=None, cwd=None: aja_lapsi(cmd, pysaytys, a.sulku_s, env, cwd, tuloste))

    def odota(sekuntia):
        """Keskeytettava odotus (True, jos lopetusta pyydettiin); odotuksen ajan selain nayttaa ajojen valin sivun, josta tyokalut (pelaajatilasto) ovat kaytettavissa."""
        if joutilas is not None:
            joutilas.kaynnista()
        return pysaytys.nuku(sekuntia)

    ok, syy = valmistele_kansiot(a)
    if not ok:
        print(f"[palvelin] virhe: {syy}", file=sys.stderr, flush=True)
        return 2
    tila_polku = os.path.join(a.tyo_kansio, "ajon_tila.json" if paikka is None else f"ajon_tila_{paikka}.json")
    tyo = a.tyo_kansio if paikka is None else os.path.join(a.tyo_kansio, f"ajo_{paikka}")
    os.makedirs(tyo, exist_ok=True)
    kasitellyt = paikat.kasitellyt if paikat is not None else Kasitellyt(a.kasitellyt_polku)
    odottavat = paikat.odottavat if paikat is not None else {}                                                  # Kasitellyt.avain -> lahde, joka ei edellisella kerralla ollut saatavilla: dict(n, alku, ilmoitettu, tunniste)
    paluu = 0
    viim_tyhja_ilmoitus = None
    huomautetut = set()                                             # linkkilistan jo ilmoitetut virheelliset rivit (ilmoitetaan kerran, ei joka kierroksella)
    while True:
        jono = lahteet(a, kasitellyt, kello(), huomautetut)
        if not jono:
            if not a.jatkuva:
                loki("ei analysoitavia videoita" + (f" (kansio {os.path.dirname(a.arvo['kuvio'])})" if a.laji == "tiedostot" else ""))
                return paluu or 3
            nyt = time.monotonic()
            if paikka in (None, 1) and (viim_tyhja_ilmoitus is None or nyt - viim_tyhja_ilmoitus > 1800):      # (rinnakkaisajossa vain ensimmainen paikka ilmoittaa)
                loki(f"valvonta: ei uusia videoita, tarkistetaan {a.odotus_s:.0f} s valein" + (f" ({os.path.dirname(a.arvo['kuvio'])}" + (f", linkkilista {a.linkit_polku}" if a.linkit_polku and a.arvo["kokoelma"] else "") + ")" if a.laji == "tiedostot" else ""))
                viim_tyhja_ilmoitus = nyt
            if odota(a.odotus_s):
                return 0
            continue
        hiljainen_kierros = True                                    # vain odottavia (ei saatavilla) lahteita: 'ei uusia videoita' -ilmoitusta ei toisteta joka minuutti
        for laji, arvo in jono:
            if pysaytys.pyydetty():
                return 0
            avain = Kasitellyt.avain(laji, arvo)
            if paikat is not None and not paikat.varaa(paikka, avain, laji, arvo, tila_polku, kello()):
                continue                                            # toinen paikka ajaa sita, se on jo valmis tai sen uusi yritys on vasta myohemmin
            tulos_ok = False
            try:
                leima = paikat.leima() if paikat is not None else time.strftime("%Y%m%d_%H%M%S")
                try:
                    os.remove(tila_polku)
                except OSError:
                    pass
                cmd = rakenna_komento(a, laji, arvo, leima, tila_polku, muisti_gt, web=web)
                w = odottavat.get(avain)
                if w is None:
                    loki("kaynnistetaan: " + " ".join(shlex.quote(x) for x in cmd[1:]))
                tuloste.aloita(hiljaa=w is not None)
                if joutilas is not None:
                    joutilas.pysayta()                                  # analyysi avaa selainportin itse
                t0 = time.monotonic()
                rc = ajuri(cmd, env=None, cwd=tyo)
                tulos_ok = rc == 0
                kesto = time.monotonic() - t0
                pidossa = tuloste.lopeta()
                if pysaytys.pyydetty():
                    tuloste.kirjoita(pidossa)
                    loki(f"pysaytetty (ajo paattyi koodiin {rc}, kesto {kesto:.0f} s)")
                    return 0
                tila = lue_tila(tila_polku) or {}
                paattyi = f"ajo paattyi{' (' + str(tila['otsikko'])[:120] + ')' if tila.get('otsikko') else ''}: koodi {rc}, kesto {kesto:.0f} s"
                if rc != 0:
                    paluu = rc
                nopea = a.jatkuva and laji != "tiedostot" and rc != 0 and kesto < NOPEA_EPAONNISTUMINEN_S
                hiljaa = False                                          # toistuva sama 'ei saatavilla' -virhe: ei rivia joka yrityksesta
                if nopea:
                    tunniste = _virheen_tunniste(tuloste.hanta)
                    if w is None:
                        odottavat[avain] = dict(n=1, alku=kello(), ilmoitettu=kello(), tunniste=tunniste)
                        loki(paattyi)
                        loki(f"lahde ei ole saatavilla (esim. ajastettu lahetys ei ole alkanut): yritetaan {a.odotus_s:.0f} s valein, kunnes se onnistuu; sama virhe kirjataan "
                             f"lokiin seuraavan kerran {HILJAINEN_ILMOITUS_S / 3600:g} tunnin kuluttua")
                    else:
                        w["n"] += 1
                        if tunniste != w["tunniste"]:
                            tuloste.kirjoita(pidossa)
                            loki(paattyi + f" (lahde ei vielakaan saatavilla, {w['n']}. yritys; virhe muuttui)")
                            w["tunniste"], w["ilmoitettu"] = tunniste, kello()
                        elif kello() - w["ilmoitettu"] >= HILJAINEN_ILMOITUS_S - 1e-6:
                            viim = tuloste.virherivi() or f"koodi {rc}"
                            loki(f"{_lahteen_nimi(laji, arvo)}: ei vielakaan saatavilla ({w['n']} yritysta {time.strftime('%d.%m. %H:%M', time.localtime(w['alku']))} alkaen, "
                                 f"{a.odotus_s:.0f} s valein): {viim[:200]}")
                            w["ilmoitettu"] = kello()
                    hiljaa = True
                else:
                    hiljainen_kierros = False
                    tuloste.kirjoita(pidossa)
                    if odottavat.pop(avain, None) is not None:
                        loki(f"lahde saatavilla {w['n'] + 1}. yrityksella")
                    loki(paattyi)
                if not a.jatkuva:
                    continue
                if laji in LISTALAJIT:                                  # linkkilistan rivi: ajetaan kerran; ei saatavilla -> yritetaan NETTI_ODOTUS_S valein loputtomiin, alkanut analyysi rajallinen maara
                    r = kasitellyt.kirjaa(laji, arvo, rc == 0, kello(), a.odotus_s, nopea=nopea)
                    if rc == 0:
                        loki("linkki analysoitu: sita ei ajeta uudelleen (poista rivi tiedostosta kasitellyt.json, jos haluat ajaa sen uudelleen)")
                    elif r["yrityksia"] >= LINKKI_YRITYKSIA_MAX:
                        loki(f"linkin analyysi alkoi mutta epaonnistui {r['yrityksia']} kertaa: ei yriteta enaa ({arvo[:80]})")
                    elif not hiljaa:
                        loki(f"linkin analyysi epaonnistui (yritys {r['yrityksia']} / {LINKKI_YRITYKSIA_MAX}): uusi yritys {a.odotus_s:.0f} s kuluttua")
                    continue
                if laji == "tiedostot":
                    r = kasitellyt.kirjaa(laji, arvo, rc == 0)
                    if rc != 0:
                        loki(f"analyysi epaonnistui ({os.path.basename(arvo)}, yritys {r['yrityksia']} / {YRITYKSIA_MAX})" + ("; ohitetaan jatkossa" if r["yrityksia"] >= YRITYKSIA_MAX else ""))
                elif rc == 0 and not tila.get("live", True):          # VOD valmis: ei toisteta (live-lahetys sen sijaan ajetaan uudelleen, kun seuraava alkaa)
                    kasitellyt.kirjaa(laji, arvo, True)
                if laji != "tiedostot":
                    if rc == 0 and kasitellyt.valmis(laji, arvo):
                        loki("lahde analysoitu kokonaan (ei live-lahetys): sita ei ajeta uudelleen")
                        continue
                    if not hiljaa:
                        loki(f"valvonta: uusi yritys {a.odotus_s:.0f} s kuluttua")
                    if odota(a.odotus_s):
                        return 0
            finally:
                if paikat is not None:
                    paikat.vapauta(paikka, avain, tulos_ok, kello())
        if not hiljainen_kierros:
            viim_tyhja_ilmoitus = None
        if not a.jatkuva:
            return paluu
        if a.laji == "tiedostot" and odota(a.odotus_s):                 # YouTube / virta: odotus on jo tehty ylempana
            return 0


# ---------------------------------------------------------------------------------------------------------------------
# RINNAKKAISAJO (NETTI_RINNAKKAIN > 1)
# ---------------------------------------------------------------------------------------------------------------------
class Paikat:
    """Rinnakkaisajon paikkojen yhteinen tila: mika lahde on kaynnissa missakin paikassa (sama lahde ei kaynnisty kahdesti), yhteinen kasitellyt-muisti ja ei saatavilla -lahteiden
    ilmoituslaskurit. Valvonnassa epaonnistunut tiedosto yritetaan uudelleen vasta NETTI_ODOTUS_S:n kuluttua (perakkaisajossa: seuraavalla kierroksella); ilman valvontaa kukin lahde
    ajetaan kerran."""

    def __init__(self, n, kasitellyt, odotus_s, jatkuva, kello=time.time):
        self.n, self.kasitellyt, self.odotus_s, self.jatkuva, self._kello = int(n), kasitellyt, float(odotus_s), bool(jatkuva), kello
        self.odottavat = {}
        self._lukko = threading.Lock()
        self._kaynnissa = {}                                        # Kasitellyt.avain -> paikka
        self._paikalla = {}                                         # paikka -> dict(nimi, alkoi, tila_polku)
        self._paattyi = {}                                          # Kasitellyt.avain -> (aika, onnistui)
        self._aloitetut = set()
        self._viim_leima = None

    def varaa(self, paikka, avain, laji, arvo, tila_polku=None, nyt=None):
        """True, jos lahde varattiin paikalle (paikka ajaa sen); False, jos se on toisen paikan ajossa, jo valmis tai odottaa uutta yritysta."""
        nyt = self._kello() if nyt is None else nyt
        with self._lukko:
            if avain in self._kaynnissa:
                return False
            if not self.jatkuva:
                if avain in self._aloitetut:
                    return False
            else:
                if self.kasitellyt.valmis(laji, arvo) or self.kasitellyt.odottaa(laji, arvo, nyt):
                    return False                                    # toinen paikka ajoi sen taman kierroksen aikana
                p = self._paattyi.get(avain)
                if p is not None and not p[1] and nyt - p[0] < self.odotus_s - 1e-6:
                    return False
            self._kaynnissa[avain] = paikka
            self._aloitetut.add(avain)
            self._paikalla[paikka] = dict(nimi=_lahteen_nimi(laji, arvo), alkoi=nyt, tila_polku=tila_polku)
            return True

    def vapauta(self, paikka, avain, onnistui, nyt=None):
        with self._lukko:
            self._kaynnissa.pop(avain, None)
            self._paikalla.pop(paikka, None)
            self._paattyi[avain] = (self._kello() if nyt is None else nyt, bool(onnistui))

    def kaynnissa(self):
        """{paikka: lahteen nimi} kaynnissa olevista ajoista."""
        with self._lukko:
            return {k: v["nimi"] for k, v in self._paikalla.items()}

    def ajot(self):
        """Selaimen valilehdet (netti_web.Valityspalvelin /ajot.json): [dict(n, kaynnissa, nimi)] paikoittain; nimi = YouTube-videon nimi (ajon tilatiedostosta) tai lahde."""
        with self._lukko:
            paikalla = {k: dict(v) for k, v in self._paikalla.items()}
        out = []
        for i in range(1, self.n + 1):
            r = paikalla.get(i)
            nimi = None
            if r is not None:
                t = lue_tila(r["tila_polku"]) if r.get("tila_polku") else None
                nimi = str((t or {}).get("otsikko") or r["nimi"])[:120]
            out.append(dict(n=i, kaynnissa=r is not None, nimi=nimi))
        return out

    def leima(self):
        """Aikaleima tulostiedostojen nimiin; eri paikoille aina eri (samalla sekunnilla kaynnistyvat ajot eivat kirjoita samaan tiedostoon)."""
        while True:
            with self._lukko:
                leima = time.strftime("%Y%m%d_%H%M%S")
                if leima != self._viim_leima:
                    self._viim_leima = leima
                    return leima
            time.sleep(0.2)


def rinnakkain_kaytossa(a):
    """Rinnakkaisajo vain, kun lahteita voi olla useita (kansio, kuvio tai linkkilista); yksittainen video, YouTube-lahetys tai virta ajetaan yksinaan."""
    return a.rinnakkain > 1 and a.laji == "tiedostot" and a.arvo.get("kokoelma", False)


def palvele_rinnakkain(a, pysaytys, ajuri_tehdas=None, muisti_gt=None, kello=time.time, valitys=True, porrastus_s=2.0):
    """Enintaan a.rinnakkain analyysia yhta aikaa: jokainen paikka ajaa omaa ajosilmukkaansa (_palvele) omassa saikeessaan ja varaa lahteensa yhteisesta jonosta (Paikat). Selaimen portissa
    on valityspalvelin (valitys=True ja NETTI_WEB_PORTTI): analyysi n nakyy osoitteessa /ajo/<n>/, ajojen valin sivu (tiedostot, pelaajatilasto) silloin, kun paikalla ei ole ajoa.
    ajuri_tehdas(paikka, tuloste, env) -> ajuri (testit); oletus aja_lapsi. Palauttaa paluukoodin kuten palvele."""
    n = int(a.rinnakkain)
    ok, syy = valmistele_kansiot(a)
    if not ok:
        print(f"[palvelin] virhe: {syy}", file=sys.stderr, flush=True)
        return 2
    paikat = Paikat(n, Kasitellyt(a.kasitellyt_polku), a.odotus_s, a.jatkuva, kello)
    osuus = None if muisti_gt is None else muisti_gt / n
    sisaportit = {i: SISAPORTTI_ALKU + i for i in range(1, n + 1)}
    palvelin = joutilas = None
    loki(f"rinnakkaisajo: enintaan {n} analyysia yhta aikaa" + (f", kullekin muistia {osuus:.1f} Gt" if osuus else "")
         + (f"; selain: portti {a.web_portti}, analyysi n osoitteessa /ajo/<n>/" if a.web_portti and valitys else ""))
    if a.web_portti and valitys:
        import netti_web as nw
        joutilas = nw.JoutilasSivu(SISAPORTTI_ALKU, a.ulos_kansio, loki_rivit=nw.asenna_lokipuskuri(), osoite="127.0.0.1", loki=loki)
        joutilas.kaynnista()
        palvelin = nw.Valityspalvelin(a.web_portti, sisaportit, SISAPORTTI_ALKU, paikat.ajot)
    tulokset = {}

    def saie(i):
        _LOKI.paikka = i
        tuloste = LapsenTuloste(kirjoita=_etuliitteella(i))
        env = dict(os.environ, NETTI_MUISTI_GT=f"{osuus:.2f}") if osuus else None
        if ajuri_tehdas is not None:
            ajuri = ajuri_tehdas(i, tuloste, env)
        else:
            def ajuri(cmd, env=None, cwd=None, _env=env, _tuloste=tuloste):             # lapsi saa paikan muistiosuuden (NETTI_MUISTI_GT)
                return aja_lapsi(cmd, pysaytys, a.sulku_s, _env, cwd, _tuloste)
        try:
            tulokset[i] = _palvele(a, pysaytys, ajuri, osuus, kello, None, tuloste, paikka=i, paikat=paikat,
                                   web=(sisaportit[i], "127.0.0.1") if a.web_portti else None)
        except Exception as e:
            loki(f"virhe: {e!r}")
            tulokset[i] = 1

    saikeet = []
    try:
        for i in range(1, n + 1):
            if i > 1 and pysaytys.nuku(porrastus_s):                # porrastus: ensimmaiset ajot eivat kalibroi ja kaynnista laskentaprosesseja samalla hetkella
                break
            t = threading.Thread(target=saie, args=(i,), name=f"paikka{i}", daemon=True)
            t.start()
            saikeet.append(t)
        for t in saikeet:
            while t.is_alive():
                t.join(0.5)                                         # (lyhyin valein: signaalinkasittelija toimii paasaikeessa)
    finally:
        if palvelin is not None:
            palvelin.sulje()
        if joutilas is not None:
            joutilas.pysayta()
    koodit = [tulokset.get(i, 0) for i in range(1, len(saikeet) + 1)]
    if koodit and all(k == 3 for k in koodit):
        return 3
    return next((k for k in koodit if k not in (0, 3)), 0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nayta", action="store_true", help="tulosta asetukset ja netti_live.py-komento, ala aja")
    omat, lisa = ap.parse_known_args(argv)
    try:
        a = Asetukset(os.environ)
    except AsetusVirhe as e:
        print(f"[palvelin] asetusvirhe: {e}", file=sys.stderr, flush=True)
        return 2
    muisti = ny.muisti_gt()
    loki(f"{ny.kuvaus()}; lahde: {a.laji} {a.arvo if a.laji != 'tiedostot' else a.arvo['kuvio']}; valvonta {'paalla' if a.jatkuva else 'pois'}; tulokset: {a.ulos_kansio}"
         + (f"; selain: portti {a.web_portti}" if a.web_portti else "; selainnakyma pois")
         + (f"; linkkilista: {a.linkit_polku}" + (" (loytyy)" if os.path.isfile(a.linkit_polku) else " (ei viela: luo tiedosto ja kirjoita siihen linkit)") if a.laji == "tiedostot" and a.arvo["kokoelma"] and a.jatkuva and a.linkit_polku else ""))
    if omat.nayta:
        jono = lahteet(a, None, None) or [(a.laji, a.arvo if a.laji != "tiedostot" else "<video>")]
        loki("komento: " + " ".join(shlex.quote(x) for x in rakenna_komento(a, jono[0][0], jono[0][1], time.strftime("%Y%m%d_%H%M%S"), None, muisti, lisa)))
        return 0
    a.lisa = list(a.lisa) + list(lisa)
    pysaytys = Pysaytys()
    pysaytys.asenna()
    if a.rinnakkain > 1 and not rinnakkain_kaytossa(a):
        loki(f"NETTI_RINNAKKAIN={a.rinnakkain}: rinnakkaisajo vain kansion / kuvion / linkkilistan valvonnassa; tama lahde ajetaan yksinaan")
    if rinnakkain_kaytossa(a):
        try:
            return palvele_rinnakkain(a, pysaytys, muisti_gt=muisti)
        except Exception as e:
            loki(f"virhe: {e!r}")
            raise
    joutilas = None
    if a.web_portti:                                               # selainnakyma ajojen valissakin: tiedostolista ja tyokalut (pelaajatilasto); loki nayttaa taman palvelimen rivit
        import netti_web as nw
        joutilas = nw.JoutilasSivu(a.web_portti, a.ulos_kansio, loki_rivit=nw.asenna_lokipuskuri(), loki=loki)
    try:
        return palvele(a, pysaytys, muisti_gt=muisti, joutilas=joutilas)
    except Exception as e:                                         # silmukan virhe ei saa jattaa konttia hiljaa hengittamaan
        loki(f"virhe: {e!r}")
        raise


if __name__ == "__main__":
    sys.exit(main())
