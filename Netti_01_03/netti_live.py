"""Reaaliaikainen kivenseuranta: kuva tulostuu VIIVE_S sekuntia analyysin perassa, ilman top-down-muunnosta.

    python netti_live.py --youtube hnTTLqHr5x8                     # YouTube (yt_dlp + OpenCV, kuten oma testikoodi), ikkuna taydella resoluutiolla, 'q' lopettaa
    python netti_live.py --youtube hnTTLqHr5x8 --ulos              # sama + tallennus tiedostoon kivenseuranta_<videon nimi>_<paivays>_<aika>.mp4 (tai --ulos oma.mp4); CSV heitot_<videon nimi>_<paivays>_<aika>.csv
    python netti_live.py --lahde netti.mp4                         # tiedosto reaaliajassa (nopeus kuten live-lahteessa)
    python netti_live.py --lahde netti.mp4 --nopea --ulos ulos.mp4 --ei-ikkunaa     # simulaatio: ajetaan niin nopeasti kuin ehtii, tulos kirjoitetaan tiedostoon
    python netti_live.py --youtube hnTTLqHr5x8 --web 63884 --ulos   # palvelin (Netti_01_03): ei ikkunaa, kuva selaimeen http://palvelin:63884; kayta yleensa netti_palvelin.py / Dockeria, ks. README_unraid.md

Toiminta (kaikissa tiloissa sama):
  * Jokainen saapuva ruutu analysoidaan heti (netti_seuranta.Analyysi): kopioruudut pois, kiven tunnistus hackista, kahvan vari + tarkka siluettisovitus
    kiven ymparilla, heiton tunnistus ja liun ja irroituksen viivaestimaatti, joka tarkentuu koko ajan; heiton jalkeen kiven kierre (netti_kierre) ja hog-hog-aika
    videon puoliskoista (kierrosmaara).
  * Tulostettava kuva on analyysia VIIVE_S (oletus 5 s) jäljessa (puskuri). Kun kivi alkaa liikkua tulosteessa, analyysi on jo nahnyt seuraavat
    VIIVE_S sekuntia: toisen paan (kaukopaa) kuvaan piirtyy heti liukulinja ja irroituslinja, ja heittopaassa kiven keskikohta piirtyy pisteina
    (live: piste tulee kun sen ruutu nayttyy), pistejoukko jaa nakyviin JALKI_S (10 s) heiton jalkeen. Tietopaneeli: kivi (vari + numero), liuku, heitto, irroitus,
    kierre, irroituksen etaisyys hog-viivaan, nopeudet ja hog-hog-aika.
  * Ruudut sailyvat alkuperaisen nakoisina (1920 x 1080), piirrokset heijastetaan kamerageometrialla (netti_geom.py).
  * Saikeistys: lukija + analyysi (saie 1), piirto (saie 2: JPEG-purku rinnakkain, piirrokset), tallennus (saie 3: ffmpeg-putki tai OpenCV) ja ikkuna (paasaie) toimivat
    toisistaan riippumatta: hidas ikkuna tai levy ei hidasta analyysia eika piirtoa, eika tallenteesta puutu ruutuja; ikkunassa nakyy aina tuorein ruutu.
"""
import argparse
import collections
import concurrent.futures
import csv
import io
import json
import math
import os
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import unicodedata

import cv2
import numpy as np

import aikaleimat
import netti_aani as na
import netti_geom as ng
import netti_kierre as nk
import netti_piirto as npi
import netti_seuranta as ns
import netti_ymparisto as ny

RUUTU_W, RUUTU_H = 1920, 1080
YOUTUBE_OLETUS = "hnTTLqHr5x8"


# ---------------------------------------------------------------------------------------------------------------------
# LAHTEET
# ---------------------------------------------------------------------------------------------------------------------
YT_FORMAATTI = "bestvideo[protocol=https][vcodec^=avc1]/bestvideo[protocol=https][vcodec!^=av01]/bestvideo[vcodec!^=av01]/bestvideo"       # oma testikoodi; AV1 vasta viimeisena (OpenCV:n FFmpeg ei pura sita)
OPENCV_PROTOKOLLAT = ("http", "https", "m3u8", "m3u8_native")      # yt_dlp:n protokollat, joiden osoitteen OpenCV (FFmpeg) lukee suoraan; DASH-paloista (http_dash_segments, esim. juuri paattynyt lahetys) ei
YT_LATAUS_VIDEO = "bestvideo[height<=1080][vcodec^=avc1]/bestvideo[height<=1080][vcodec^=vp09]/bestvideo[height<=1080][vcodec!^=av01]"     # tiedostoksi ladattavan videon kuva: H.264, muuten VP9, ei AV1
YT_LATAUS_KANSIO = "lataukset"    # ladattu YouTube-video tulostiedostojen kansion alikansioon (oletus; --yt-lataus-kansio)
YT_LATAUS_ILMOITUS_S = 15.0       # latauksen edistyminen lokiin enintaan nain usein (s)
YT_LATAUS_RINNAKKAIN = 4          # DASH-paloja ladataan rinnakkain (yt-dlp -N): juuri paattyneen lahetyksen palat (noin 5 s videota / pala) tulevat muuten yksi kerrallaan


YT_VALINTA_RUUTUJA = 12       # kalibrointikansion automaattinen valinta virrasta: mediaanikuva tasmalleen taman monesta ruudusta (haku virrassa on hidas)
YT_KALIBROINTI_AIKARAJA_S = 900   # YouTube-videon uusi kalibrointi virrasta: kunkin vaiheen enimmaisaika (s); jumiin jaanyt verkko ei saa pysayttaa ajoa ikuisesti

OTSIKKO_PAIKKA = "{otsikko}"  # tulostiedoston polussa (--ulos, --csv): korvataan videon nimella (YouTube); ilman nimea paikka poistuu yhdessa perassa olevan _-merkin kanssa (otsikko_polkuun)
OTSIKKO_MAX_MERKKEJA = 80     # videon nimi tiedostonimessa: enintaan nain monta merkkia ...
OTSIKKO_MAX_TAVUA = 120       # ... ja UTF-8-tavua (tiedostonimen raja on 255 tavua; nimessa on lisaksi etuliite, tunnus, aikaleima ja paate)


def puhdista_otsikko(otsikko, enint=200):
    """Videon nimi naytettavaksi (loki, selain): ohjaus- ja muotoilumerkit pois (esim. terminaalin ohjauskoodit lokissa), valilyonnit yhdeksi, pituus rajattu. Ei tekstia tai tyhja -> None."""
    if not isinstance(otsikko, str):
        return None
    teksti = "".join(" " if unicodedata.category(c) in ("Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp") else c for c in otsikko)
    return " ".join(teksti.split())[:enint].rstrip() or None


def siisti_otsikko(otsikko, ascii_vain=None, enint_merkkia=OTSIKKO_MAX_MERKKEJA, enint_tavua=OTSIKKO_MAX_TAVUA):
    """Videon nimi tiedostonimen osaksi (sopii Windowsiin, SMB-jakoon ja Linuxiin): kielletyt merkit (< > : " / \\ | ? * seka % ja $, jotka yt_dlp:n tiedostonimipohja ja ymparistomuuttujien laajennus tulkitsisivat), BMP:n ulkopuoliset merkit (emojit) ja ohjausmerkit pois, valilyonnit yhdeksi,
    alku- ja loppupisteet, -valit, -viivat ja -alaviivat pois, pituus rajattu (merkkeja ja UTF-8-tavuja). ascii_vain (oletus: Windows): aakkoset perusmerkeiksi (a, o) ja muut ei-ASCII-merkit pois,
    koska OpenCV:n VideoWriter (tallennus ilman ffmpegia) ei lue Windowsissa UTF-8-polkuja. Tyhja -> ''."""
    s = unicodedata.normalize("NFKC", puhdista_otsikko(otsikko, 10 ** 6) or "")
    if ascii_vain is None:
        ascii_vain = os.name == "nt"
    if ascii_vain:
        s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)).encode("ascii", "ignore").decode("ascii")
    s = "".join(" " if (c in '<>:"/\\|?*%$' or ord(c) > 0xFFFF or unicodedata.category(c).startswith("C")) else c for c in s)
    s = " ".join(s.split()).strip(" .")[:enint_merkkia]
    while s and len(s.encode("utf-8")) > enint_tavua:
        s = s[:-1]
    return s.strip(" ._-")


def otsikko_polkuun(polku, otsikko, ascii_vain=None):
    """Korvaa tulostiedoston polun {otsikko}-paikan videon nimella (siistittyna, ks. siisti_otsikko). Ilman nimea paikka poistetaan yhdessa perassa olevan erottimen (_) kanssa:
    kivenseuranta_{otsikko}_yt_X_1.mp4 -> kivenseuranta_Nimi_yt_X_1.mp4 tai kivenseuranta_yt_X_1.mp4. Polku ilman paikkaa ei muutu."""
    if not polku or OTSIKKO_PAIKKA not in polku:
        return polku
    nimi = siisti_otsikko(otsikko, ascii_vain)
    if nimi:
        return polku.replace(OTSIKKO_PAIKKA, nimi)
    return polku.replace(OTSIKKO_PAIKKA + "_", "").replace(OTSIKKO_PAIKKA, "")


def nimet_otsikolla(a, otsikko):
    """Tulostiedostojen (--ulos, --csv) nimiin videon nimi (YouTube); lahteilla, joilla nimea ei ole, paikka vain poistuu."""
    a.ulos = otsikko_polkuun(a.ulos, otsikko)
    a.csv = otsikko_polkuun(a.csv, otsikko)


def youtube_virta(ref, formaatti=YT_FORMAATTI):
    """YouTube-tunnus tai -osoite -> (virran URL, onko live) (ks. youtube_tiedot)."""
    t = youtube_tiedot(ref, formaatti)
    return t["url"], t["live"]


def opencv_lukee(info):
    """Voiko OpenCV (FFmpeg) lukea yt_dlp:n valitseman muodon osoitteen suoraan: tavallinen http(s)-tiedosto tai HLS (m3u8). Ei: DASH-palat (YouTube antaa vain niita esim. juuri paattyneesta
    lahetyksesta, jota se viela kasittelee: osoite on palojen pohja tai manifesti, eika OpenCV:n FFmpeg tunne DASHia) eika AV1 (OpenCV:n FFmpeg ei pura sita ilman laitteistotukea)."""
    protokolla = str(info.get("protocol") or "https")
    return protokolla in OPENCV_PROTOKOLLAT and not info.get("fragments") and not str(info.get("vcodec") or "").startswith("av01")


def youtube_tiedot(ref, formaatti=YT_FORMAATTI):
    """YouTube-tunnus tai -osoite -> dict(url=virran URL, live=onko live, otsikko=videon nimi tai None, luettava=voiko OpenCV lukea osoitteen suoraan (opencv_lukee), muoto=valittu muoto
    lokiin). Sama kuin oma testikoodi: yt_dlp hakee virran osoitteen (ja samalla videon nimen; ei lisakutsua), OpenCV (FFmpeg) lukee sen."""
    try:
        import yt_dlp
    except ImportError:
        raise SystemExit("yt_dlp puuttuu: pip install -U yt-dlp")
    url = ref if ("youtube.com" in ref or "youtu.be" in ref) else f"https://www.youtube.com/watch?v={ref}"
    ydl_opts = {
        "format": formaatti,
        "quiet": False,
        "noplaylist": True,
        "js_runtimes": {"deno": {}},
    }
    keksit = na.keksitiedosto()
    if keksit:                                            # palvelin: YouTube voi vaatia kirjautumisen ("Sign in to confirm you're not a bot"); YTDLP_KEKSIT = selaimesta viety cookies.txt
        ydl_opts["cookiefile"] = keksit
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            if info.get("height") and info["height"] > RUUTU_H:
                print(f"Huom: virran korkeus {info['height']} px > {RUUTU_H}; ruudut pienennetaan (kalibrointi on tehty {RUUTU_W} x {RUUTU_H}). "
                      f"Kevyempi: --yt-formaatti 'bestvideo[height<={RUUTU_H}][protocol=https][vcodec^=avc1]/bestvideo[height<={RUUTU_H}]'", file=sys.stderr)
            muoto = " ".join(str(x) for x in (info.get("format_id"), info.get("vcodec"), info.get("resolution"), info.get("protocol")) if x)
            return dict(url=info["url"], live=bool(info.get("is_live")), otsikko=puhdista_otsikko(info.get("title")), luettava=opencv_lukee(info), muoto=muoto)
    except Exception as e:                                # yt_dlp.utils.DownloadError ym.
        raise SystemExit(f"YouTube-virran haku epaonnistui ({url}): {e}\n"
                         "Tarkista verkko, paivita yt-dlp (pip install -U yt-dlp) ja etta JavaScript-ajuri (deno) on asennettu.")


def _tulosta(teksti):
    print(teksti, flush=True)


def yt_lataus_formaatti(video=YT_LATAUS_VIDEO, aani=True):
    """yt_dlp-formaattivalitsin tiedostoksi ladattavalle videolle: kuva (video) ja aani yhdistettyna (vaatii ffmpegin), muuten pelkka kuva."""
    return f"({video})+bestaudio[ext=m4a]/({video})+bestaudio/({video})" if aani else video


def latauksen_edistyminen(tulosta=None, vali_s=YT_LATAUS_ILMOITUS_S, kello=time.monotonic):
    """yt_dlp:n progress_hook: latauksen edistyminen lokiin enintaan vali_s sekunnin valein (yt_dlp:n oma edistymisrivi tulostuisi lokiin monta kertaa sekunnissa)."""
    tulosta = tulosta or _tulosta
    tila = dict(t=None)

    def koukku(d):
        if d.get("status") == "finished":
            tulosta(f"  ladattu {os.path.basename(str(d.get('filename') or ''))} ({(d.get('total_bytes') or d.get('downloaded_bytes') or 0) / 1e9:.2f} Gt)")
            tila["t"] = None
            return
        if d.get("status") != "downloading":
            return
        nyt = kello()
        if tila["t"] is not None and nyt - tila["t"] < vali_s:
            return
        tila["t"] = nyt
        ladattu = d.get("downloaded_bytes") or 0
        koko = d.get("total_bytes") or d.get("total_bytes_estimate")
        osat = [f"{ladattu / 1e9:.2f} / {koko / 1e9:.2f} Gt ({100.0 * ladattu / koko:.0f} %)" if koko else f"{ladattu / 1e9:.2f} Gt"]
        if d.get("speed"):
            osat.append(f"{d['speed'] / 1e6:.1f} Mt/s")
        if d.get("eta") is not None:
            osat.append(f"jaljella noin {max(1, round(d['eta'] / 60.0))} min")
        tulosta("  YouTube-lataus: " + ", ".join(osat))
    return koukku


def lataa_youtube(ref, kansio, video=YT_LATAUS_VIDEO, ffmpeg=None, aani=True, tulosta=None):
    """YouTube-video tiedostoksi kansio/yt_<tunnus>.mp4 (tai .mkv, jos aani ja kuva eivat sovi mp4:aan): kaytetaan, kun OpenCV ei voi lukea virtaa suoraan (opencv_lukee), esim. juuri paattynyt
    lahetys, jonka YouTube antaa vain DASH-paloina. yt_dlp osaa ladata kaikki muodot. Valmista tiedostoa ei ladata uudelleen, ja keskeytynyt lataus jatkuu (esim. kontin uudelleenkaynnistyksen
    jalkeen). Aani mukaan vain ffmpegin kanssa (yhdistaminen). Palauttaa tiedoston polun."""
    tulosta = tulosta or _tulosta
    try:
        import yt_dlp
    except ImportError:
        raise SystemExit("yt_dlp puuttuu: pip install -U yt-dlp")
    url = ref if ("youtube.com" in ref or "youtu.be" in ref) else f"https://www.youtube.com/watch?v={ref}"
    os.makedirs(kansio, exist_ok=True)
    aani = bool(aani and ffmpeg)
    ydl_opts = {
        "format": yt_lataus_formaatti(video, aani),
        "outtmpl": os.path.join(kansio, "yt_%(id)s.%(ext)s"),
        "merge_output_format": "mp4/mkv",
        "noplaylist": True,
        "noprogress": True,
        "progress_hooks": [latauksen_edistyminen(tulosta)],
        "concurrent_fragment_downloads": YT_LATAUS_RINNAKKAIN,
        "js_runtimes": {"deno": {}},
    }
    if ffmpeg:
        ydl_opts["ffmpeg_location"] = ffmpeg
    keksit = na.keksitiedosto()
    if keksit:
        ydl_opts["cookiefile"] = keksit
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
    except Exception as e:                                # yt_dlp.utils.DownloadError ym.
        raise SystemExit(f"YouTube-videon lataus epaonnistui ({url}): {e}\n"
                         "Tarkista verkko ja levytila, paivita yt-dlp (pip install -U yt-dlp) ja etta JavaScript-ajuri (deno) on asennettu.")
    polku = next((d.get("filepath") for d in (info.get("requested_downloads") or []) if d.get("filepath")), None) or info.get("filepath")
    if not polku or not os.path.isfile(polku):
        raise SystemExit(f"YouTube-videon lataus epaonnistui ({url}): ladattua tiedostoa ei loytynyt kansiosta {kansio}")
    return polku


def yt_lataus_kansio(a):
    """Kansio, johon YouTube-video ladataan: --yt-lataus-kansio tai tulostiedostojen (--ulos / --csv) kansion alikansio YT_LATAUS_KANSIO (palvelimella jakokansio, ei kontin levykuva)."""
    if a.yt_lataus_kansio:
        return a.yt_lataus_kansio
    ulos = a.ulos if a.ulos and a.ulos != "auto" else a.csv if a.csv and a.csv != "auto" else None
    return os.path.join(os.path.dirname(os.path.abspath(ulos)) if ulos else os.getcwd(), YT_LATAUS_KANSIO)


def youtube_tiedostoksi_tarvittaessa(a, tulosta=None):
    """YouTube-lahde (--youtube): yt_dlp:n tiedot yhdella kutsulla (kalibrointikansion valinta kayttaa samoja). Jos video ei ole live eika OpenCV voi lukea sen osoitetta (opencv_lukee: esim. juuri
    paattynyt lahetys, josta YouTube antaa vain DASH-paloja), video ladataan tiedostoksi ja ajetaan kuten tiedosto: a.lahde = ladattu tiedosto, a.youtube = None, a.youtube_ladattu = alkuperainen
    tunnus (esilatauspuskuri ja kiri kuten YouTube-videolla). Palauttaa (yt-tiedot tai None, ladatun tiedoston polku tai None)."""
    tulosta = tulosta or _tulosta
    if not a.youtube or a.lahde or a.url:
        return None, None
    yt = youtube_tiedot(a.youtube, a.yt_formaatti)
    if yt["live"] or yt["luettava"]:
        return yt, None
    kansio = yt_lataus_kansio(a)
    tulosta(f"YouTube antaa taman videon muodossa, jota OpenCV ei lue suoraan ({yt['muoto'] or 'tuntematon muoto'}; esim. juuri paattynyt lahetys, jota YouTube viela kasittelee): "
            f"video ladataan ensin tiedostoksi kansioon {kansio} (yt-dlp) ja analysoidaan sitten kuten tiedosto. Lataus voi kestaa minuutteja.")
    t0 = time.time()
    polku = lataa_youtube(a.youtube, kansio, ffmpeg=_etsi_ffmpeg(a.ffmpeg), aani=bool(a.ulos) and a.aani != "ei", tulosta=tulosta)       # aani vain tallenteeseen
    tulosta(f"Ladattu {polku} ({os.path.getsize(polku) / 1e9:.2f} Gt, {(time.time() - t0) / 60.0:.1f} min)")
    a.youtube_ladattu, a.lahde, a.youtube = a.youtube, polku, None
    return yt, polku


def valitse_aani(a, lahde):
    """Tallenteen aanilahde (netti_aani.Aanilahde) tai None. Aani liitetaan tallenteeseen lahdevideon aikajanalla (ruutu f <-> aani f / fps), joten se on aina samassa kohdassa kuin kuva
    (tulosteen viive vaikuttaa vain ikkunan nayttohetkeen, ei tiedoston aikajanaan). --aani ei = ei aanta; --aani POLKU / URL = oma aanilahde (sama aikajana kuin video). YouTube:
    aani ladataan taustasaikeessa heti tallenteen avautuessa (Kirjoittaja kaynnistaa latauksen), joten YouTuben hidas lataus ei viivasta lopetusta."""
    if a.aani == "ei":
        return None
    if lahde.live:
        print("Huom: live-virran aanta ei liiteta tallenteeseen (aani ja viivastetty kuva eivat pysyisi samassa kohdassa).", file=sys.stderr)
        return None
    alku = lahde.alku_s if lahde.tiedosto else 0.0
    if a.aani != "auto":
        if na.onko_youtube(a.aani):
            return na.Aanilahde("youtube", a.aani)
        return na.Aanilahde("verkko" if str(a.aani).startswith(("http://", "https://")) else "tiedosto", a.aani, alku)
    if a.youtube:
        return na.Aanilahde("youtube", a.youtube)
    if lahde.tiedosto:
        exe = _etsi_ffmpeg(a.ffmpeg)
        return na.Aanilahde("tiedosto", lahde.tiedosto, alku) if exe is not None and na.tiedot(exe, lahde.tiedosto)[1] else None
    return na.Aanilahde("verkko", a.url) if a.url else None


DEKOODAUS_SAIKEET_REAALIAIKA = 1   # FFmpegin dekoodaussaikeet reaaliaikaajossa: 1080p60 H.264 yhdella saikeella 3,2 ms / ruutu prosessoria, oletussaikeilla (4 ydinta) 3,9 ms (saikeiden
                                   # synkronointi; monen ytimen palvelimella enemman), ja purettu kuva on bitilleen sama. Yksi saie ehtii ~300 ruutua / s, kirissa tarvitaan ~150.
ANALYYSI_FPS_MAX = 40.0             # tata nopeammasta lahteesta (Turku: 60 fps) analysoidaan joka toinen ruutu: seurannan vakiot on viritetty 25-30 fps:lle (ruutumaarina) ja laskenta puolittuu


def harvennus(fps):
    """Analyysiin otetaan joka n:s ruutu: n = pienin, jolla fps / n <= ANALYYSI_FPS_MAX (60 fps -> 2)."""
    return max(1, int(math.ceil(fps / ANALYYSI_FPS_MAX - 1e-9)))


class PalaPuskuri:
    """Tavupalojen FIFO-jono: ensin muistiin (enintaan muistiraja tavua), sen jalkeen levylle nimettomaan valiaikaistiedostoon (kansio; None = vain muisti). Jarjestys sailyy: kun levylla on
    lukematonta dataa, uudet palat menevat levylle, ja luku ottaa ensin muistin (vanhimmat) ja sitten levyn. Levytiedosto tyhjennetaan, kun se on luettu loppuun. Ei lukitusta (kayttaja lukitsee)."""

    def __init__(self, muistiraja, kansio=None):
        self.muistiraja = int(muistiraja)
        self.kansio = kansio
        self._palat = collections.deque()
        self.muisti = 0                                  # muistissa olevat tavut
        self._levy = None                                # valiaikaistiedosto (luodaan tarvittaessa)
        self._kirj = self._luettu = 0                    # levytiedostoon kirjoitettu / siita luettu (tavua)
        self.levy_max = 0                                # suurin levylla ollut lukematon maara (tavua)
        self.levyvirhe = None

    @property
    def levy(self):
        return self._kirj - self._luettu

    @property
    def tavuja(self):
        return self.muisti + self.levy

    def __bool__(self):
        return self.tavuja > 0

    def _levylle(self, d):
        if self._levy is None:
            try:
                self._levy = tempfile.TemporaryFile(prefix="kivenseuranta_puskuri_", dir=self.kansio)
            except OSError as e:
                self.levyvirhe, self.kansio = repr(e), None
                return False
        try:
            self._levy.seek(self._kirj)
            self._levy.write(d)
        except (OSError, ValueError) as e:               # levy taynna tms.: loput muistiin (jarjestys sailyy: levylla oleva luetaan ennen niita, ks. ota)
            self.levyvirhe, self.kansio = repr(e), None
            return False
        self._kirj += len(d)
        self.levy_max = max(self.levy_max, self.levy)
        return True

    def lisaa(self, d):
        if not d:
            return
        if self.kansio is not None and (self.levy > 0 or self.muisti + len(d) > self.muistiraja) and self._levylle(d):
            return
        if self.levy > 0:                                # levylle kirjoitus epaonnistui: muistiin levyn jalkeen (merkitaan, etta luku ottaa levyn ensin)
            self._palat.append((True, d))
        else:
            self._palat.append((False, d))
        self.muisti += len(d)

    def ota(self, n):
        """Enintaan n tavua jonon alusta (b"" = tyhja)."""
        while self._palat and not self._palat[0][1]:
            self._palat.popleft()
        if self._palat and not (self._palat[0][0] and self.levy > 0):
            jalkeen, d = self._palat.popleft()
            if len(d) > n:
                self._palat.appendleft((jalkeen, d[n:]))
                d = d[:n]
            self.muisti -= len(d)
            return d
        if self.levy > 0:
            try:
                self._levy.seek(self._luettu)
                d = self._levy.read(min(n, self.levy))
            except (OSError, ValueError) as e:           # lukuvirhe: levylla ollut osa menetetaan (virta jatkuu muistissa olevasta)
                self.levyvirhe, self.kansio = repr(e), None
                self._kirj = self._luettu = 0
                return self.ota(n)
            if not d:                                    # tiedosto lyheni (ei pitaisi tapahtua): sama kuin lukuvirhe
                self._kirj = self._luettu = 0
                return self.ota(n)
            self._luettu += len(d)
            if self.levy == 0:                           # luettu loppuun: tiedosto tyhjaksi (tila vapaaksi)
                self._kirj = self._luettu = 0
                try:
                    self._levy.seek(0)
                    self._levy.truncate(0)
                except OSError:
                    pass
            return d
        return b""

    def tyhjenna(self):
        self._palat.clear()
        self.muisti = 0
        if self._levy is not None:
            try:
                self._levy.close()
            except OSError:
                pass
            self._levy = None
        self._kirj = self._luettu = 0


class PakattuVirta(io.BufferedIOBase):
    """Verkkovirran (YouTube / --url) esilatauspuskuri pakattuna: ffmpeg kopioi virran videon purkamatta (-c copy) Matroska-virraksi, lataussaie keraa sen muistiin enintaan raja_s sekuntia
    purun edelle, ja OpenCV purkaa sen tasta (cv2.VideoCapture(virta, CAP_FFMPEG, ...)). Purettu kuva on tavu tavulta sama kuin suoraan osoitteesta luettu (sama purkaja ja pakattu data), mutta
    30 s videota vie muistia ~20-40 Mt purettujen ruutujen 2,8 Gt:n (YUV) sijaan. Puskurin pituus (s) = ffmpegin kirjoittama videoaika (-progress out_time) - purettu videoaika (purettu_s,
    jonka Lahde paivittaa). Tyhja puskuri ladataan aina rajasta riippumatta (ei lukkiutumista avauksen alkuanalyysissa)."""

    PALA = 256 * 1024
    TAVURAJA = 400 * 1024 * 1024                         # muistin suoja
    MUISTIRAJA_LEVY = 64 * 1024 * 1024                   # levy_kansio annettu: muistissa enintaan tama, loput levylla (kiinniotto: live-virran jalkeen jaanyt osa)
    LEVYRAJA = 8 * 1024 ** 3                             # levyn suoja
    ALKURAJA = 8 * 1024 * 1024                           # ennen ffmpegin ensimmaista videoaikaa (avauksen alkuanalyysi lukee enintaan ~5 Mt)

    def __init__(self, exe, osoite, raja_s, levy_kansio=None, reaaliaika=False):
        """levy_kansio: puskurin yli MUISTIRAJA_LEVY menevä osa levylle tahan kansioon (None = vain muisti, enintaan TAVURAJA). reaaliaika: (testaus) ffmpeg lukee lahteen 1x nopeudella (-re), kuten live-virran."""
        super().__init__()
        self.raja_s = float(raja_s)
        self.purettu_s = 0.0                             # Lahde: purettu (analyysiin luettu) videoaika virran alusta
        self.ladattu_s = 0.0                             # ladattu videoaika: ffmpegin viimeisin ilmoitus (out_time, 0,5 s valein) + sen jalkeen luetut tavut ilmoitusten keskimaaraisella tavumaaralla
        self._ilmoitus = None                            # (out_time s, siihen mennessa luetut tavut)
        self._luettu = 0                                 # stdoutista luetut tavut yhteensa
        self.virheet = collections.deque(maxlen=6)       # ffmpegin virheilmoitukset (avaus epaonnistui: lokiin)
        self._palat = PalaPuskuri(self.MUISTIRAJA_LEVY if levy_kansio else self.TAVURAJA, levy_kansio)
        self._loppu = False
        self._ehto = threading.Condition()
        cmd = [exe, "-hide_banner", "-loglevel", "error", "-nostdin", "-nostats"] + (["-re"] if reaaliaika else []) + ["-i", osoite, "-map", "0:v:0", "-c", "copy", "-f", "matroska",
               "-progress", "pipe:2", "-stats_period", "0.5", "pipe:1"]
        self.p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        threading.Thread(target=self._lataa, name="pakattu-lataus", daemon=True).start()
        threading.Thread(target=self._edistyminen, name="pakattu-edistyminen", daemon=True).start()

    def puskuri_s(self):
        return max(0.0, self.ladattu_s - self.purettu_s)

    def _paivita_ladattu(self):
        """Ilmoitusten valilla ffmpeg ehtii kirjoittaa paljon (nopea yhteys, paikallinen tiedosto): ladattu aika arvioidaan luetuista tavuista ilmoituksen tavumaaralla videosekuntia kohden."""
        if self._ilmoitus is not None:
            t, n = self._ilmoitus
            self.ladattu_s = max(self.ladattu_s, t, t * self._luettu / n if n > 0 else t)

    def muisti_mt(self):
        return self._palat.muisti / 2 ** 20

    def levy_mt(self):
        return self._palat.levy / 2 ** 20

    def _taynna(self):
        if not self._palat:                              # tyhja puskuri ladataan aina (purkaja voi odottaa dataa: ei lukkiutumista avauksen alkuanalyysissa)
            return False
        if self._palat.muisti >= self.TAVURAJA or self._palat.levy >= self.LEVYRAJA:
            return True
        if self.ladattu_s <= 0:                          # ffmpeg ei ole viela kertonut videoaikaa (ensimmainen ilmoitus 0,5 s:n paasta; N/A): rajataan tavuina
            return self._palat.tavuja >= self.ALKURAJA
        return self.puskuri_s() >= self.raja_s

    def _lataa(self):
        try:
            while True:
                with self._ehto:
                    while self._taynna() and not self._loppu:
                        self._ehto.wait(0.1)
                    if self._loppu:
                        return
                d = self.p.stdout.read1(self.PALA)
                with self._ehto:
                    if not d:
                        self._loppu = True
                    else:
                        self._palat.lisaa(d)
                        self._luettu += len(d)
                        self._paivita_ladattu()
                    self._ehto.notify_all()
                if not d:
                    return
        except Exception as e:
            self.virheet.append(repr(e))
            with self._ehto:
                self._loppu = True
                self._ehto.notify_all()

    def _edistyminen(self):
        """ffmpegin -progress-rivit (out_time_us=...) ja virheilmoitukset stderrista."""
        try:
            for rivi in iter(self.p.stderr.readline, b""):
                r = rivi.decode("utf-8", "replace").strip()
                if r.startswith("out_time_us="):
                    try:
                        t = int(r.split("=", 1)[1]) / 1e6
                    except ValueError:
                        continue                         # N/A
                    with self._ehto:
                        if t > 0:
                            self._ilmoitus = (t, self._luettu)
                            self._paivita_ladattu()
                elif r and "=" not in r.split(" ", 1)[0]:
                    self.virheet.append(r)
        except Exception:
            pass

    # io.BufferedIOBase (OpenCV:n FFmpeg-taustaosa lukee taman kautta)
    def readable(self):
        return True

    def seekable(self):
        return False

    def read(self, size=-1):
        size = self.PALA if size is None or size <= 0 else int(size)
        with self._ehto:
            while not self._palat and not self._loppu:
                self._ehto.notify_all()
                self._ehto.wait(0.2)
            if not self._palat:
                return b""
            d = self._palat.ota(size)
            self._ehto.notify_all()
            return d

    def seek(self, offset, whence=0):
        return -1                                        # ei kelattava (poikkeus kaataisi OpenCV:n Python-sillan)

    def sulje(self):
        with self._ehto:
            self._loppu = True
            self._palat.tyhjenna()
            self._ehto.notify_all()
        try:
            self.p.kill()
            self.p.wait(timeout=5)
        except Exception:
            pass


# ---------------------------------------------------------------------------------------------------------------------
# VIDEON PURKU NAYTONOHJAIMELLA (VA-API): C++-moduuli netti_purku (cpp/netti_purku.cpp)
# ---------------------------------------------------------------------------------------------------------------------
PURKU_VALINNAT = ("auto", "gpu", "cpu")
PURKU_OHJELMISTO = "ohjelmisto"          # --purku-laite: (testaus) netti_purku purkaa prosessorilla: sama koodi ilman naytonohjainta
_netti_purku, _netti_purku_virhe = None, None
try:
    import netti_purku as _netti_purku
except Exception as _e:                   # moduulia ei ole kaannetty (Windows / kehityskone): purku prosessorilla
    _netti_purku_virhe = _e


def purku_laite(valinta=None):
    """(VA-API-laite tai None, syy). valinta: --purku-laite (None = ensimmainen /dev/dri/renderD*; PURKU_OHJELMISTO = testi ilman naytonohjainta -> "")."""
    if _netti_purku is None:
        return None, f"C++-moduuli netti_purku puuttuu ({_netti_purku_virhe})"
    if valinta == PURKU_OHJELMISTO:
        return "", None
    if valinta:
        return (valinta, None) if os.path.exists(valinta) else (None, f"laitetta {valinta} ei ole")
    try:
        laitteet = sorted(n for n in os.listdir("/dev/dri") if n.startswith("renderD"))
    except OSError:
        laitteet = []
    if not laitteet:
        return None, "naytonohjainta ei nay (/dev/dri/renderD*; kontille --device=/dev/dri)"
    return os.path.join("/dev/dri", laitteet[0]), None


class GpuKahva:
    """cv2.VideoCapture-yhteensopiva kahva (Lahteen tarvittavat: isOpened, grab, retrieve, read, get, set, release) videon purkuun naytonohjaimella (netti_purku.Purkaja).
    Naytonohjain purkaa videon; grab ei siirra kuvaa prosessorille (harvennuksen valiin jaavat ruudut), retrieve hakee ruudun ja muuntaa sen BGR:ksi samoin kuin OpenCV:
    tulos on tavu tavulta sama kuin cv2.VideoCapture:lla. lahde: tiedoston polku tai PakattuVirta. Avaus purkaa ensimmaisen ruudun: jos naytonohjain ei sita pura, poikkeus."""

    def __init__(self, lahde, laite):
        self.p = _netti_purku.Purkaja(lahde, laite)
        self.laite = laite

    def kuvaus(self):
        return (f"VA-API {self.laite}" if self.laite else "netti_purku prosessorilla (testi)") + f", {self.p.koodekki} {self.p.leveys}x{self.p.korkeus}"

    def isOpened(self):
        return self.p is not None

    def grab(self):
        p = self.p
        return p is not None and p.grab()

    def retrieve(self):
        p = self.p
        fr = None if p is None else p.retrieve()
        return fr is not None, fr

    def read(self):
        if not self.grab():
            return False, None
        return self.retrieve()

    def get(self, prop):
        p = self.p
        if p is None:
            return 0.0
        if prop == cv2.CAP_PROP_POS_MSEC:
            return 1000.0 * getattr(p, "aika_s", -1.0)                       # aikaleima (-1: moduuli on kaannetty ennen aikaleimoja, tai ruudulla ei ole sita)
        return {cv2.CAP_PROP_FPS: p.fps, cv2.CAP_PROP_FRAME_COUNT: p.ruutuja, cv2.CAP_PROP_FRAME_WIDTH: float(p.leveys),
                cv2.CAP_PROP_FRAME_HEIGHT: float(p.korkeus)}.get(prop, 0.0)

    def set(self, prop, arvo):
        return False

    def release(self):
        p, self.p = self.p, None
        if p is not None:
            p.sulje()


class Lahde:
    """Ruutujen lahde (tiedosto / YouTube) yhtena iteraattorina (ruutunumero, BGR-ruutu 1920 x 1080). Live-virrassa katkon jalkeen yritetaan avata uudelleen.
    pakattu_s > 0: verkkovirta luetaan pakattuun esilatauspuskuriin (PakattuVirta, enintaan pakattu_s sekuntia purun edelle); puskuri_s() = puskurissa oleva video (s).
    kiinniotto_s > 0 (live-virta): puskuri saa kasvaa enintaan kiinniotto_s + KIINNIOTTO_VARA_S sekuntiin, kun analyysi tai kuva on jaljessa, ja yli PakattuVirta.MUISTIRAJA_LEVY menevä osa
    on levylla (levy_kansio): virtaa luetaan koko ajan, joten jalkeen jaanyt osa ei katoa, vaikka live-lahetyksen palvelin ei sailyttaisi sita.
    testi_live: (testaus) --url-lahde kuten live-virta: ffmpeg lukee sen 1x nopeudella (-re).
    purku: auto / gpu = tiedosto ja pakattu verkkovirta puretaan naytonohjaimella (GpuKahva), jos se onnistuu, muuten OpenCV:lla; cpu = OpenCV (ks. --purku). purku_laite: --purku-laite."""

    def __init__(self, tiedosto=None, youtube=None, alku_s=0.0, loppu_s=None, yt_formaatti=YT_FORMAATTI, url=None, dekoodaus_saikeet=None, pakattu_s=0.0, ffmpeg=None,
                 kiinniotto_s=0.0, levy_kansio=None, testi_live=False, purku="cpu", purku_laite=None):
        self.tiedosto, self.youtube, self.yt_formaatti, self.url = tiedosto, youtube, yt_formaatti, url
        self.dekoodaus_saikeet = dekoodaus_saikeet            # FFmpegin dekoodaussaikeiden maara (None = FFmpegin oma: loogiset ytimet)
        self.pakattu_s = float(pakattu_s or 0.0)
        self.kiinniotto_s, self.levy_kansio, self.testi_live = float(kiinniotto_s or 0.0), levy_kansio, bool(testi_live and url)
        self.ffmpeg = ffmpeg
        self.virta = None                                     # PakattuVirta (verkkovirta pakattuun esilatauspuskuriin) tai None
        self.ruutuja = None                                   # tiedoston ruutumaara (lahteen ruutuina) tai None
        self._f = 0                                           # seuraavaksi annettava ruutu (puskuri_s)
        self.alku_s, self.loppu_s = alku_s, loppu_s
        self.otsikko = None                                   # videon nimi (YouTube: yt_dlp antaa sen virran osoitteen mukana); tulostiedostojen nimiin ja selainnakymaan
        self.live = False
        self.loppui = False                                   # lahde luettiin loppuun (tiedosto / VOD-virta: lukeminen paattyi videon loppuun, ei keskeytykseen)
        self.cap = None
        self.fps = 30.0                                       # analyysin ruutunopeus (lahteen oma / harvennus)
        self.fps_lahde = 30.0                                 # lahteen oma ruutunopeus
        self.harvennus = 1                                    # analyysiin joka n:s lahteen ruutu (yli ANALYYSI_FPS_MAX: 60 fps -> 30 fps)
        self.purku, self.purku_laite = purku or "cpu", purku_laite
        self.gpu = False                                      # viimeisin avaus: purku naytonohjaimella (GpuKahva)
        self._nopeus_mitattu = None                           # (ilmoitettu nopeus, ruutujen valista mitattu nimellisnopeus) epatavallisen nopeuden videolle
        self._purku_ilmoitus = None                           # viimeksi tulostettu purkurivi (tulostetaan vain muuttuessa)
        self._avaa()

    def _avaa_cap(self, osoite, api):
        """VideoCapture; dekoodaus_saikeet rajaa FFmpegin dekoodaussaikeet (CAP_PROP_N_THREADS; vanhemmassa OpenCV:ssa tai jos avaus ei onnistu sillä, avataan oletuksilla)."""
        if self.dekoodaus_saikeet and hasattr(cv2, "CAP_PROP_N_THREADS"):
            cap = cv2.VideoCapture(osoite, api, [cv2.CAP_PROP_N_THREADS, int(self.dekoodaus_saikeet)])
            if cap.isOpened():
                return cap
            cap.release()
        return cv2.VideoCapture(osoite, api) if api != cv2.CAP_ANY else cv2.VideoCapture(osoite)

    def _ilmoita_purku(self, kahva, syy):
        if kahva is not None:
            rivi = f"Videon purku: naytonohjain ({kahva.kuvaus()}); prosessori vain muuntaa analysoitavat ruudut BGR:ksi (tulos sama kuin prosessoripurussa)"
        elif self.purku == "gpu":
            rivi = f"Huom: videon purku naytonohjaimella ei onnistunut ({syy}); puretaan prosessorilla"
        else:
            rivi = f"Videon purku: prosessori ({syy})"
        if rivi != self._purku_ilmoitus:
            print(rivi, file=sys.stderr if kahva is None and self.purku == "gpu" else sys.stdout, flush=True)
            self._purku_ilmoitus = rivi

    def _gpu_kahva(self, lahde):
        """(GpuKahva tai None, yritetty): naytonohjainpurku lahteelle (polku tai PakattuVirta), jos se on valittu ja kaytettavissa. yritetty: Purkaja ehti lukea lahdetta (virta on kulutettu)."""
        self.gpu = False
        if self.purku == "cpu":
            return None, False
        laite, syy = purku_laite(self.purku_laite)
        if laite is None:
            self._ilmoita_purku(None, syy)
            return None, False
        try:
            kahva = GpuKahva(lahde, laite)
        except Exception as e:
            self._ilmoita_purku(None, f"{e}")
            return None, True
        self.gpu = True
        self._ilmoita_purku(kahva, None)
        return kahva, True

    def _avaa_virta(self, osoite):
        """Verkkovirta: pakattu esilatauspuskuri (PakattuVirta), jos pakattu_s > 0 ja ffmpeg loytyy ja OpenCV osaa lukea Python-virrasta (OpenCV >= 4.11); muuten OpenCV lukee osoitteen suoraan."""
        self._sulje_virta()
        if self.pakattu_s > 0:
            exe = _etsi_ffmpeg(self.ffmpeg)
            if exe is not None:
                kiinni = self.live and self.kiinniotto_s > 0

                def uusi_virta():
                    return PakattuVirta(exe, osoite, max(self.pakattu_s, self.kiinniotto_s + KIINNIOTTO_VARA_S) if kiinni else self.pakattu_s,
                                        levy_kansio=self.levy_kansio if kiinni else None, reaaliaika=self.testi_live)
                virta = uusi_virta()
                kahva, yritetty = self._gpu_kahva(virta)
                if kahva is not None:
                    self.virta = virta
                    return kahva
                if yritetty:                                         # naytonohjain luki virran alkua: OpenCV aloittaa uudesta virrasta
                    virta.sulje()
                    virta = uusi_virta()
                try:
                    cap = cv2.VideoCapture(virta, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, int(self.dekoodaus_saikeet)] if self.dekoodaus_saikeet else [])
                except (TypeError, cv2.error) as e:                  # vanha OpenCV: ei virtalahdetta
                    cap = None
                    virta.virheet.append(repr(e))
                if cap is not None and cap.isOpened():
                    self.virta = virta
                    return cap
                if cap is not None:
                    cap.release()
                virta.sulje()
                print("Huom: pakattu esilatauspuskuri ei avautunut (" + ("; ".join(virta.virheet) or "syy tuntematon") + "); luetaan osoitetta suoraan (puretut ruudut puskurissa).",
                      file=sys.stderr, flush=True)
        return self._avaa_cap(osoite, cv2.CAP_FFMPEG)

    def _sulje_virta(self):
        if self.virta is not None:
            self.virta.sulje()
            self.virta = None

    def sulje(self):
        if self.cap is not None:
            self.cap.release()
        self._sulje_virta()

    def puskuri_s(self):
        """Esilatauspuskurissa oleva video (s), kun lahde puskuroi itse: pakattu verkkovirta (PakattuVirta) tai tiedosto (koko loppuosa on levylla: enintaan pakattu_s). None: ei omaa puskuria."""
        if self.virta is not None:
            return self.virta.puskuri_s()
        if self.tiedosto and self.pakattu_s > 0:
            loppu = [int(self.loppu_s * self.fps)] if self.loppu_s else []
            if self.ruutuja:
                loppu.append(self.ruutuja // self.harvennus)
            return self.pakattu_s if not loppu else max(0.0, min(self.pakattu_s, (min(loppu) - self._f) / self.fps))
        return None

    def _avaa(self):
        if self.youtube:
            t = youtube_tiedot(self.youtube, self.yt_formaatti)
            osoite, self.live, self.otsikko = t["url"], t["live"], t["otsikko"]
            self.cap = self._avaa_virta(osoite)
        elif self.url:                                    # suora virran osoite (http / https / rtsp / m3u8): sama OpenCV-polku kuin YouTubessa
            self.live = self.testi_live
            self.cap = self._avaa_virta(self.url)
        else:
            self.cap = None
            if self.alku_s and self.purku != "cpu":
                self.gpu = False
                self._ilmoita_purku(None, "alkukohta --alku: kelaus vain prosessoripurussa")
            elif self.purku != "cpu":
                self.cap = self._gpu_kahva(self.tiedosto)[0]
            if self.cap is None:
                self.cap = self._avaa_cap(self.tiedosto, cv2.CAP_ANY)
        if not self.cap.isOpened():
            self._sulje_virta()
            raise SystemExit("Videolahdetta ei voitu avata")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps_lahde = float(fps) if fps and 1.0 < fps < 120.0 else 30.0
        ilmoitettu = self.fps_lahde
        self.fps_lahde = self._nimellisnopeus(ilmoitettu)
        self.harvennus = harvennus(self.fps_lahde)
        self.fps = self.fps_lahde / self.harvennus
        if self.tiedosto:
            n = self.cap.get(cv2.CAP_PROP_FRAME_COUNT)
            self.ruutuja = int(round(n * self.fps_lahde / ilmoitettu)) if n and n > 0 else None
        if self.tiedosto and self.alku_s:
            self.kelaa(self.cap)

    def _nimellisnopeus(self, fps):
        """Lahteen nimellinen ruutunopeus. Tiedostolle, jonka ilmoitettu (keski)nopeus ei ole mikaan tavallinen nopeus, se mitataan alun ruutujen aikaleimoista (aikaleimat.nimellisnopeus)."""
        if not self.tiedosto or aikaleimat.on_vakionopeus(fps):
            return fps
        if self._nopeus_mitattu is None or self._nopeus_mitattu[0] != fps:
            cap, ajat = self._avaa_cap(self.tiedosto, cv2.CAP_ANY), []
            while len(ajat) < 300 and cap.grab():
                ajat.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
            cap.release()
            self._nopeus_mitattu = (fps, aikaleimat.nimellisnopeus(ajat, fps))
            if self._nopeus_mitattu[1] != fps:
                print(f"Videossa on vaihteleva ruutunopeus (keskimaarin {fps:.2f} r/s): analysoidaan nopeudella {self._nopeus_mitattu[1]:.2f} r/s, ja ajat luetaan videon aikaleimoista", flush=True)
        return self._nopeus_mitattu[1]

    def kelaa(self, cap):
        """Tiedoston kahva kohtaan alku_s."""
        if self._nopeus_mitattu is not None and self._nopeus_mitattu[0] != self._nopeus_mitattu[1]:
            cap.set(cv2.CAP_PROP_POS_MSEC, 1000.0 * self.alku_s)               # vaihteleva nopeus: ruudun jarjestysnumero ei kerro aikaa
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(self.alku_s * self.fps) * self.harvennus)

    def lukija(self, cap, kopioi=False, ilmoita=None):
        """Ruutujen numerointi videon aikaleimoista (aikaleimat.Lukija)."""
        return aikaleimat.Lukija(cap, self.fps_lahde, self.harvennus, int(self.alku_s * self.fps) if self.tiedosto else 0, kopioi, ilmoita)          # virroissa ruutunumero alkaa nollasta

    def ruudut(self):
        lukija = self.lukija(self.cap, ilmoita=lambda teksti: print(teksti, flush=True))
        try:
            yield from self._ruudut(lukija)
        finally:
            if lukija.yhteenveto():
                print(lukija.yhteenveto(), flush=True)

    def _ruudut(self, lukija):
        f = int(self.alku_s * self.fps) if self.tiedosto else 0
        f_loppu = int(self.loppu_s * self.fps) if self.loppu_s else None
        f_virta = f                                                         # pakattu virta: purettu videoaika lasketaan tasta (uudelleenavaus aloittaa virran alusta)
        virheita = 0
        varoitettu = False
        t_luettu = time.monotonic()                                         # live: viimeisin onnistunut luku (katkon pituus)
        while f_loppu is None or f < f_loppu:
            self._f = f
            osa = lukija.seuraava()
            if not osa:
                if not self.live or self.testi_live:
                    self.loppui = True
                    return
                virheita += 1                             # live: katko -> uudelleenavaus, enintaan 5 yritysta
                if virheita > 5:
                    return
                time.sleep(min(2.0 * virheita, 10.0))
                try:
                    self.cap.release()
                    self._avaa()
                except (Exception, SystemExit):                             # SystemExit: lahdetta ei viela saa auki (_avaa); yritetaan uudelleen
                    continue
                osa = lukija.jatka(self.cap, time.monotonic() - t_luettu)
                f_virta = osa[-1][0] + 1 if osa else f                      # uusi virta alkaa taytteen jalkeen
            else:
                virheita = 0
            t_luettu = time.monotonic()
            kuva_ed = tulos_ed = None
            for f, fr in osa:
                if f_loppu is not None and f >= f_loppu:
                    return
                if self.virta is not None:
                    self.virta.purettu_s = max(0.0, (f + 1 - f_virta) / self.fps)
                if fr.shape[1] != RUUTU_W or fr.shape[0] != RUUTU_H:
                    if not varoitettu:
                        print(f"Huom: ruudun koko {fr.shape[1]} x {fr.shape[0]}, skaalataan {RUUTU_W} x {RUUTU_H} (kalibrointi on tehty talle koolle)", file=sys.stderr)
                        varoitettu = True
                    if fr is not kuva_ed:                                   # taytekuvat ovat sama kuva: skaalataan kerran
                        kuva_ed, tulos_ed = fr, cv2.resize(fr, (RUUTU_W, RUUTU_H), interpolation=cv2.INTER_AREA if fr.shape[1] > RUUTU_W else cv2.INTER_LINEAR)
                    fr = tulos_ed
                self._f = f
                yield f, fr
            f += 1


class Esilataus:
    """Ruutujen luku omassa saikeessa: dekoodaus ja verkko (cv2 vapauttaa GIL:n) kulkevat rinnakkain analyysin kanssa ja virran katkot tasoittuvat. Jarjestys ei muutu.

    n: ruutuja luetaan enintaan taman verran analyysin edella raakana (BGR, 6 Mt / ruutu; 0 = ei erillista saiettta).
    pitka_s > 0 (YouTube / virta): luku jatkuu jatkuvasti enintaan pitka_s sekuntia analyysin edelle; puskurin ruudut pakataan YUV 4:2:0 -muotoon (3,1 Mt / ruutu: 30 s = 2,8 Gt),
    joten raskaan hetken (heitto) aikana luettua videota on jo valmiina, ja kevyella hetkella analyysi kirii myohastymisen kiinni. Pakkauksen kautta kulkevat kaikki ruudut (analyysin
    syote ei riipu kuormasta). Purku takaisin BGR:ksi tehdaan omassa saikeessa PURKU_ENNAKKO ruutua etukateen, joten analyysisaie ei kuluta aikaansa siihen (~1,4 ms / ruutu).
    lahteen_puskuri: funktio, joka antaa lahteen oman (pakatun) esilatauspuskurin pituuden (s) (Lahde.puskuri_s: pakattu verkkovirta tai tiedosto): silloin purettuja ruutuja pidetaan vain
    n (BGR) eika pitka_s:n YUV-puskuria tarvita; pituus_s = lahteen puskuri + purettujen jono.
    kello: funktio, jonka arvo tallennetaan kunkin ruudun lukuhetkella (k_luettu): analyysisaikeen vastapaineessa odottama aika yhteensa (s), jolloin ruudun myohastymisesta voidaan erottaa
    aika, jonka se odotti kuvaa (kiinniotto: se ei ole analyysin myohastymista).
    Kaytto: for f, ruutu in Esilataus(...); t_luettu = viimeksi annetun ruudun lukuhetki (time.time()), pituus_s = puskurissa oleva video (s)."""
    PURKU_ENNAKKO = 4

    def __init__(self, iteraattori, n=24, pitka_s=0.0, fps=30.0, lahteen_puskuri=None, kello=None):
        self.it = iteraattori
        self.kello = kello or (lambda: 0.0)
        self.k_luettu = 0.0
        self.n = int(n)
        self.fps = float(fps)
        self.lahteen_puskuri = lahteen_puskuri
        self.pakattu = pitka_s > 0 and n > 0 and lahteen_puskuri is None
        self.t_luettu = time.time()
        self.t_lahde, self.f_lahde = time.time(), None         # lahteen (verkko / dekoodaus) viimeisin onnistunut luku ja sen ruutu (jumivahti: onko lahde jumissa vai kuluttaja)
        self._kapasiteetti = max(self.n, int(round(pitka_s * self.fps))) if self.pakattu else self.n
        self._loppu, self._virhe, self._seis = object(), [], threading.Event()
        self._jono = None
        self._purettu = None                                  # purettujen (BGR) ruutujen lyhyt jono (vain pakatussa tilassa)
        if self.n > 0:
            if self.pakattu:
                k = max(1, min(self.PURKU_ENNAKKO, self._kapasiteetti - 2))
                self._purettu = queue.Queue(maxsize=k)
                self._jono = queue.Queue(maxsize=max(1, self._kapasiteetti - k - 1))          # kokonaispuskuri (kapasiteetti) sisaltaa myos purkusaikeen kasissa olevan ruudun
                threading.Thread(target=self._pura, name="esilataus-purku", daemon=True).start()
            else:
                self._jono = queue.Queue(maxsize=self._kapasiteetti)
            threading.Thread(target=self._lue, name="esilataus", daemon=True).start()

    @property
    def pituus_s(self):
        lisa = 0.0
        if self.lahteen_puskuri is not None:
            lisa = self.lahteen_puskuri() or 0.0
        return lisa + (0.0 if self._jono is None else (self._jono.qsize() + (0 if self._purettu is None else self._purettu.qsize())) / self.fps)

    def _laita(self, x, jono=None):
        jono = self._jono if jono is None else jono
        while not self._seis.is_set():
            try:
                jono.put(x, timeout=0.2)
                return True
            except queue.Full:
                pass
        return False

    def _lue(self):
        try:
            for f, fr in self.it:
                self.t_lahde, self.f_lahde = time.time(), f
                x = (f, cv2.cvtColor(fr, cv2.COLOR_BGR2YUV_I420), True, time.time(), self.kello()) if self.pakattu else (f, fr, False, time.time(), self.kello())
                if not self._laita(x):
                    return
        except Exception as e:                                # luku katkesi: annetaan poikkeus kuluttajalle
            self._virhe.append(e)
        finally:
            self._laita(self._loppu)

    def _pura(self):
        """Pakatut ruudut (YUV) -> BGR lyhyeen jonoon analyysisaikeen edelle."""
        try:
            while not self._seis.is_set():
                try:
                    x = self._jono.get(timeout=0.2)
                except queue.Empty:
                    continue
                if x is not self._loppu:
                    f, fr, _, t, k = x
                    x = (f, cv2.cvtColor(fr, cv2.COLOR_YUV2BGR_I420), t, k)
                if not self._laita(x, self._purettu) or x is self._loppu:
                    return
        except Exception as e:
            self._virhe.append(e)
            self._laita(self._loppu, self._purettu)

    def __iter__(self):
        return self

    def __next__(self):
        if self._jono is None:                                # ei erillista saiettta
            f, fr = next(self.it)
            self.t_luettu, self.k_luettu = time.time(), self.kello()
            return f, fr
        x = (self._purettu if self._purettu is not None else self._jono).get()
        if x is self._loppu:
            self._seis.set()
            if self._virhe:
                raise self._virhe[0]
            raise StopIteration
        if self._purettu is not None:
            f, fr, self.t_luettu, self.k_luettu = x
            return f, fr
        f, fr, pakattu, self.t_luettu, self.k_luettu = x
        return f, fr

    def sulje(self):
        self._seis.set()


def esilataus(iteraattori, n=24, pitka_s=0.0, fps=30.0, lahteen_puskuri=None, kello=None):
    """Esilataus-iteraattori (ks. Esilataus)."""
    return Esilataus(iteraattori, n, pitka_s, fps, lahteen_puskuri, kello)


# ---------------------------------------------------------------------------------------------------------------------
# ULOSTULO: ikkuna (paasaie) ja tallennus (oma saie)
# ---------------------------------------------------------------------------------------------------------------------
def versio_teksti():
    """Ohjelman versio lokiin: git-commit ja -aika (jos kansio on git-repo ja git loytyy), Python ja kayttojarjestelma. Auttaa selvittamaan, mita versiota ajettiin."""
    kansio = os.path.dirname(os.path.abspath(__file__))
    git = ""
    try:
        r = subprocess.run(["git", "-C", kansio, "log", "-1", "--format=%h %cd", "--date=format:%Y-%m-%d %H:%M"], capture_output=True, text=True, timeout=5,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if r.returncode == 0 and r.stdout.strip():
            git = f"git {r.stdout.strip()}"
    except Exception:
        pass
    return f"{git or 'ei git-tietoa'}; Python {sys.version.split()[0]} ({sys.platform})"


def cv_saikeet_valinta(pyydetty, sim):
    """OpenCV:n saiemaara paaprosessissa: (maara tai None = OpenCV:n oma, selitys). Reaaliaikaajossa paaprosessissa kutsuu OpenCV:ta rinnakkain monta Python-saiettaa (analyysi, piirto, pakkaus, purku, esilataus,
    tallennus), joten OpenCV:n oma saiepooli ei lisaa tehoa vaan kuluttaa prosessoria (saikeiden herattely ja odotus): hiekkalaatikossa (4 ydinta) pooli vei 0,35-0,4 ydinta (40 % paaprosessin kuormasta
    1x-ajossa, 0,9 -> 0,7 ydinta) ja kirissa se oli 13 % hitaampi kuin yksi saie. Siksi oletus on 1. Simulaatiossa (--nopea) ajetaan yhdella saikeella ilman muita saikeita, joten OpenCV:n oma pooli saa jaada
    paalle. pyydetty: --cv-saikeet (None = oletus, negatiivinen = OpenCV:n oma, 0 / 1 = ei rinnakkaisuutta)."""
    if pyydetty is not None:
        return (None, "--cv-saikeet: OpenCV:n oma") if pyydetty < 0 else (pyydetty, "--cv-saikeet")
    if sim:
        return None, "simulaatio: OpenCV:n oma"
    return CV_SAIKEET_OLETUS, "oletus reaaliaikaajossa"


def opencv_rinnakkaisuus():
    """OpenCV-versio, rinnakkaisuuden toteutus (Concurrency / pthreads / TBB ...) ja saikeiden enimmaismaara paaprosessissa: auttaa selvittamaan, kuluttaako OpenCV:n oma saiepooli prosessoria (--cv-saikeet)."""
    try:
        toteutus = next((r.split(":", 1)[1].strip() for r in cv2.getBuildInformation().splitlines() if r.strip().startswith("Parallel framework:")), "?")
    except Exception:
        toteutus = "?"
    return f"OpenCV {cv2.__version__}: rinnakkaisuus {toteutus}, {cv2.getNumThreads()} saietta paaprosessissa"


def _nayton_koko():
    """Paanayton koko pikseleina (leveys, korkeus) tai None. Windowsissa fyysiset pikselit (DPI-tietoisena), muualla tkinterilla jos saatavilla."""
    try:
        import ctypes
        u = ctypes.windll.user32
        return int(u.GetSystemMetrics(0)), int(u.GetSystemMetrics(1))
    except Exception:
        pass
    try:
        import tkinter
        r = tkinter.Tk()
        r.withdraw()
        koko = (int(r.winfo_screenwidth()), int(r.winfo_screenheight()))
        r.destroy()
        return koko
    except Exception:
        return None


def _dpi_tietoinen():
    """Windows: ilman tata skaalattu nayttö (esim. 125 %) pienentaisi ikkunan kuvaa; DPI-tietoisena ikkunan koko on fyysisina pikseleina."""
    try:
        import ctypes
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


class Naytto:
    """Ikkuna. OpenCV:n GUI-kutsut (imshow, waitKey) vain siita saikeesta, joka luo ikkunan (paasaie): paasilmukka() nayttaa tuoreimman annetun kuvan (anna() mista tahansa
    saikeesta; hitaalla koneella ikkuna ohittaa ruutuja, tallenne ei). Nappaimet: 'q' / ESC lopettaa, 'f' vaihtaa kokoruudun; ikkunan sulkeminen lopettaa.
    tila: 'auto' (kokoruutu jos naytto ei ole ruutua suurempi: kuva 1:1), 'ikkuna' (leveys px; 0 = ruudun koko 1920 x 1080) tai 'kokoruutu'."""
    NIMI = "Kivenseuranta (kuva viiveella)"

    def __init__(self, tila="auto", leveys=0):
        _dpi_tietoinen()
        koko = _nayton_koko()
        kokoruutu = tila == "kokoruutu" or (tila == "auto" and not leveys and koko is not None and koko[0] <= RUUTU_W and koko[1] <= RUUTU_H)
        self.kokoruutu = False
        self.leveys = int(leveys) if leveys else RUUTU_W
        self.koko = koko
        self._lukko = threading.Lock()
        self._kuva = None
        self._uusi = threading.Event()
        self._nahty = 0                                  # ikkunaan piirrettyjen kuvien maara (sulkemisen tunnistus vasta kun ikkuna on ehtinyt aueta)
        self.n_nayt = 0                                  # nayttetyt ruudut (ruutuja voi jaada nayttamatta, jos kone ei ehdi)
        try:
            cv2.namedWindow(self.NIMI, cv2.WINDOW_NORMAL)
        except cv2.error as e:
            raise SystemExit(f"Ikkunaa ei voitu avata ({e}). Onko OpenCV ilman ikkunatukea (opencv-python-headless)? Asenna 'pip install opencv-python' tai kayta --ei-ikkunaa.")
        self._ikkuna_koko()
        if kokoruutu:
            self._aseta_kokoruutu(True)

    def _ikkuna_koko(self):
        w = self.leveys
        if self.koko is not None:                        # ei yli naytön: ikkuna skaalautuu
            w = min(w, max(320, self.koko[0] - 16))
        cv2.resizeWindow(self.NIMI, int(w), int(round(w * RUUTU_H / RUUTU_W)))

    def _aseta_kokoruutu(self, paalle):
        try:
            cv2.setWindowProperty(self.NIMI, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN if paalle else cv2.WINDOW_NORMAL)
            self.kokoruutu = paalle
            if not paalle:
                self._ikkuna_koko()
        except cv2.error:
            pass

    def anna(self, kuva, aika=None):
        """Seuraava naytettava kuva (mista tahansa saikeesta); edellinen nayttamaton kuva korvautuu. aika (kuvan aika videossa) on selainnakyman (netti_web.WebNaytto) syotteen aikaleima: ikkuna ei kayta sita."""
        with self._lukko:
            self._kuva = kuva
        self._uusi.set()

    def _ota(self):
        with self._lukko:
            k, self._kuva = self._kuva, None
        return k

    def _sulkeutunut(self):
        if self._nahty < 2:
            return False
        try:
            return cv2.getWindowProperty(self.NIMI, cv2.WND_PROP_VISIBLE) < 1       # suljettu ikkuna: 0 tai -1
        except cv2.error:
            return True                                                             # ikkunaa ei ole enaa

    def _nappain(self, odotus_ms=1):
        """Nappaimen kasittely; palauttaa True jos lopetus on pyydetty."""
        avain = cv2.waitKey(odotus_ms) & 0xFF
        if avain in (ord("q"), ord("Q"), 27):
            return True
        if avain in (ord("f"), ord("F")):
            self._aseta_kokoruutu(not self.kokoruutu)
        return self._sulkeutunut()

    def hls_kuva(self, aika):
        """Tallenteeseen (ja HLS:aan) kirjoitetun kuvan video-aika: vain selainnakyma kayttaa (WebNaytto)."""

    def nayta_heti(self, kuva, aika=None):
        """Synkroninen: kuva ikkunaan heti (simulaatio, yksi saie); palauttaa True jos lopetus on pyydetty."""
        cv2.imshow(self.NIMI, kuva)
        self._nahty += 1
        self.n_nayt += 1
        return self._nappain(1)

    def paasilmukka(self, lopeta, valmis, ilmoitus=None):
        """Paasaie: nayttaa annetut kuvat ja kuuntelee nappaimia, kunnes lopeta (Event) asetetaan, kayttaja lopettaa tai valmis() on tosi ja kuvat on nahty.
        ilmoitus(): kuva (tai None), jota nautetaan kunnes ensimmainen oikea kuva tulee (puskurointi-ilmoitus)."""
        viim_ilm = 0.0
        while not lopeta.is_set():
            self._uusi.wait(0.005)
            self._uusi.clear()
            kuva = self._ota()
            if kuva is not None:
                cv2.imshow(self.NIMI, kuva)
                self._nahty += 1
                self.n_nayt += 1
            elif self.n_nayt == 0 and ilmoitus is not None and time.time() - viim_ilm > 0.25:
                ilm = ilmoitus()
                if ilm is not None:
                    cv2.imshow(self.NIMI, ilm)
                    self._nahty += 1
                viim_ilm = time.time()
            if self._nappain(1):
                lopeta.set()
                break
            if valmis() and self._kuva is None:
                break

    def sulje(self):
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass


def _etsi_ffmpeg(polku=None):
    """ffmpeg-ohjelma: annettu polku, PATH tai imageio-ffmpeg-paketin mukana tuleva (pip install imageio-ffmpeg); None jos ei loydy."""
    return na.etsi_ffmpeg(polku)


def _ffmpeg_koodaimet(exe):
    try:
        r = subprocess.run([exe, "-hide_banner", "-encoders"], capture_output=True, timeout=20, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return r.stdout.decode("utf-8", "replace")
    except Exception:
        return ""


# laitteistokooderit (naytonohjain tekee pakkauksen: prosessori lahes vapaa); jokainen kokeillaan ennen kayttoa, koska laitteisto ja ffmpeg-versio vaihtelevat
VAAPI_LAITE = "/dev/dri/renderD128"  # VA-API (Intelin / AMD:n integroitu naytonohjain Linuxissa; kontille --device=/dev/dri)
LAITTEISTOKOODERIT = [
    ("h264_nvenc", ["-c:v", "h264_nvenc", "-preset", "p3", "-rc", "vbr", "-cq", "24", "-b:v", "0"]),
    ("h264_qsv", ["-c:v", "h264_qsv", "-global_quality", "24", "-preset", "veryfast"]),
    # VA-API: myos vanhat Intelit (Sandy / Ivy Bridge, i965-ajuri), joita QSV ei tue. Kuva siirretaan naytonohjaimelle (hwupload, NV12); laite annetaan ennen syotetta (_koodaus_osiin)
    ("h264_vaapi", ["-vaapi_device", VAAPI_LAITE, "-vf", "format=nv12,hwupload", "-c:v", "h264_vaapi", "-rc_mode", "CQP", "-qp", "22"]),
    ("h264_amf", ["-c:v", "h264_amf", "-quality", "speed", "-rc", "cqp", "-qp_i", "22", "-qp_p", "24"]),
    ("h264_videotoolbox", ["-c:v", "h264_videotoolbox", "-q:v", "60"]),
]


def _koodaus_osiin(koodaus):
    """(ennen syotetta, syotteen jalkeen, pix_fmt): VA-API:n laite (-vaapi_device) annetaan ennen syotetta; naytonohjaimen pinnoille (hwupload) ei saa pyytaa -pix_fmt yuv420p:ta."""
    koodaus = list(koodaus)
    alku = []
    if "-vaapi_device" in koodaus:
        i = koodaus.index("-vaapi_device")
        alku, koodaus = koodaus[i:i + 2], koodaus[:i] + koodaus[i + 2:]
    pix = [] if any("hwupload" in str(x) for x in koodaus) else ["-pix_fmt", "yuv420p"]
    return alku, koodaus, pix


def _kokeile_kooderi(exe, args):
    """Toimiiko kooderi taalla: lyhyt testikoodaus nollaan (ffmpeg paattyy virhekoodilla 0), avainkuvat pakotettuina kuten HLS-tallenteessa."""
    if "-vaapi_device" in args and not os.path.exists(args[args.index("-vaapi_device") + 1]):
        return False
    alku, args, pix = _koodaus_osiin(args)
    cmd = [exe, "-hide_banner", "-loglevel", "error", *alku, "-f", "lavfi", "-i", f"color=c=black:s={RUUTU_W}x{RUUTU_H}:r=30", "-frames:v", "6", *args, *pix,
           "-force_key_frames", f"expr:gte(t,n_forced*{HLS_PALA_S:g})", "-f", "null", "-"]
    try:
        return subprocess.run(cmd, capture_output=True, timeout=30, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).returncode == 0
    except Exception:
        return False


def valitse_kooderi(exe, pyynto="auto", preset="superfast"):
    """(nimi, ffmpeg-argumentit): pyynto 'auto' = laitteistokooderi jos toimii, muuten libx264 (preset), muuten mpeg4; 'cpu' / 'h264' = libx264; 'gpu' = vain laitteisto."""
    koodaimet = _ffmpeg_koodaimet(exe)
    if pyynto in ("auto", "gpu"):
        for nimi, args in LAITTEISTOKOODERIT:
            if nimi in koodaimet and _kokeile_kooderi(exe, args):
                return nimi, args
        if pyynto == "gpu":
            print("Huom: laitteistokooderia ei loytynyt tai se ei toimi; kaytetaan prosessorikoodausta.", file=sys.stderr)
    if "libx264" in koodaimet or not koodaimet:
        return f"libx264, {preset}", ["-c:v", "libx264", "-preset", preset, "-crf", "20", "-threads", "2"]
    return "mpeg4", ["-c:v", "mpeg4", "-q:v", "3"]


# Selaimen kelattava video (HLS): tallenteen koodaus kirjoittaa samalla HLS_PALA_S:n palat (ffmpegin tee: ei toista koodausta). Avainkuva joka palan alkuun (tallenne kasvaa vahan:
# avainkuvavali 2 s eika libx264:n oletus ~8 s). Soittolista on tyyppia EVENT: kaikki palat jaavat, joten selain voi kelata ajon alkuun; ajon lopussa kansio poistetaan (tallenne jaa).
HLS_PALA_S = 2.0                     # palan pituus (s). Jokainen pyynto maksaa Cloudflare-tunnelin lapi 0,2-0,7 s riippumatta koosta (mitattu): 1 s:n palojen lataus oli vain vahan toistoa
                                     # nopeampi, joten puskuri tyhjeni ajoittain (latauskuvake). 2 s: puolet pyynnoista; selain pysyy noin 2 palaa uusimman takana
HLS_SOITTOLISTA = "live.m3u8"
HLS_VANHA_S = 600.0                  # ajon alussa poistetaan HLS-juuren alikansiot, joihin ei ole kirjoitettu tahan aikaan (kaatuneen ajon jaanteet; kaynnissa oleva ajo kirjoittaa joka sekunti)


def tee_lainaus(teksti):
    """ffmpegin tee-mux -maarittelyn tiedostonimi lainattuna (av_get_token: ':' '|' '[' ']' ja kenoviiva tiedostonimessa; heittomerkki '\\'' )."""
    return "'" + teksti.replace("'", "'\\''") + "'"


def ffmpeg_komento(exe, polku, fps, koodaus, hls=False, hls_aani=None):
    """Tallenteen ffmpeg-komento: raaka I420 stdin -> H.264 mp4 (faststart). hls: lisaksi HLS-palat ja soittolista tyohakemistoon (ffmpeg ajetaan HLS-kansiossa: suhteelliset nimet,
    ei lainausongelmia kansion polussa); tallenne absoluuttisella polulla tee-mux:n ensimmaisena kohteena. HLS-kohteen virhe ei kaada tallennetta (onfail=ignore).
    hls_aani = (paikallinen tiedosto, alku_s): aani myos HLS:aan (tallenteen aikajanalla kuten netti_aani.liita: kuva f <-> aani alku_s + f / fps). Tallenne pysyy aanettomana
    (select=v; aani liitetaan siihen lopuksi kuten ennenkin). Aani tayteteen mykalla (apad) ja -shortest: kuva maaraa keston, lyhyt aani ei lyhenna tallennetta; ilman aaniraitaa (1:a:0?) pelkka kuva."""
    alku, koodaus, pix = _koodaus_osiin(koodaus)
    cmd = [exe, "-hide_banner", "-loglevel", "error", "-y", *alku, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{RUUTU_W}x{RUUTU_H}", "-r", f"{fps:.4f}", "-i", "-"]     # I420: puolet BGR:n datasta putkessa
    aani = hls and hls_aani is not None
    if aani:
        cmd += ["-vn", *(["-ss", f"{hls_aani[1]:.3f}"] if hls_aani[1] else []), "-i", os.path.abspath(str(hls_aani[0]))]
    cmd += ([] if aani else ["-an"]) + [*koodaus, *pix]
    if not hls:
        return cmd + ["-movflags", "+faststart", polku]
    hls_asetukset = (f"f=hls:onfail=ignore:hls_time={HLS_PALA_S:g}:hls_list_size=0:hls_playlist_type=event:hls_flags=independent_segments+temp_file"
                     ":hls_segment_filename=s%06d.ts")
    cmd += ["-force_key_frames", f"expr:gte(t,n_forced*{HLS_PALA_S:g})", "-map", "0:v"]
    if aani:
        cmd += ["-map", "1:a:0?", "-c:a", "aac", "-b:a", "128k", "-af", "apad", "-shortest"]
    return cmd + ["-f", "tee", f"[{'select=v:' if aani else ''}f=mp4:movflags=+faststart]{tee_lainaus(os.path.abspath(polku))}|[{hls_asetukset}]{HLS_SOITTOLISTA}"]


def hls_valmistele(juuri):
    """Tama ajon HLS-kansio juuri/<tunnus> (tunnus = selaimen osoitteen osa: eri ajojen palat eivat sekoitu valimuistissa). Vanhat alikansiot (HLS_VANHA_S) poistetaan; toisen
    samaan juureen kirjoittavan ajon (toinen kontti) kansio jaa. Palauttaa (tunnus, kansio)."""
    import secrets
    import shutil
    os.makedirs(juuri, exist_ok=True)
    nyt = time.time()
    for nimi in os.listdir(juuri):
        p = os.path.join(juuri, nimi)
        try:
            if os.path.isdir(p) and not os.path.islink(p):
                uusin = max([os.path.getmtime(p)] + [os.path.getmtime(os.path.join(p, x)) for x in os.listdir(p)])
                if nyt - uusin > HLS_VANHA_S:
                    shutil.rmtree(p, ignore_errors=True)
        except OSError:
            pass
    tunnus = secrets.token_hex(6)
    kansio = os.path.join(juuri, tunnus)
    os.makedirs(kansio)
    return tunnus, kansio


def hls_poista(kansio):
    import shutil
    shutil.rmtree(kansio, ignore_errors=True)


class _FfmpegTiedosto:
    """Tallennus ffmpeg-putkeen (raaka BGR stdin -> H.264 mp4): koodaus on erillisessa prosessissa, ei kuormita Pythonin saikeita, ja tiedosto valmistuu vaikka Python kaatuisi.
    hls_kansio: samasta koodauksesta myos selaimen HLS-palat (ffmpeg_komento)."""

    def __init__(self, exe, polku, fps, kooderi, hls_kansio=None, hls_aani=None):
        nimi, koodaus = kooderi
        self.loki = tempfile.TemporaryFile()
        cmd = ffmpeg_komento(exe, polku, fps, koodaus, hls=hls_kansio is not None, hls_aani=hls_aani)
        lisa = {"cwd": hls_kansio} if hls_kansio is not None else {}
        if os.name == "nt":                               # kuva odottaa kooderia (tallennusjono): matalaprioriteettinen kooderi nalkiintyisi ruuhkassa muiden saikeiden taakse ja viivastyttaisi kuvaa
            laitteisto = nimi.startswith("h264_")         # (prioriteettikaannos). Laitteistokooderi vie vain vahan prosessoria mutta tarvitsee nopean vuoronsa: yli normaalin; prosessorikooderi: normaali
            lisa["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0) | (0x00008000 if laitteisto else 0)      # ABOVE_NORMAL_PRIORITY_CLASS
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=self.loki, **lisa)
        self.nimi = f"ffmpeg ({nimi})"

    YUV = True                                            # Kirjoittaja muuntaa ruudun I420:ksi jo jonoon laittaessa (jono vie puolet BGR:n muistista)

    def kirjoita(self, kuva):
        self.p.stdin.write(kuva.data)                     # I420 (muunnos OpenCV:ssa, SIMD: 1,6 ms; ffmpegin oma muunnos BGR:sta vei 4,9 ms / ruutu ja oli epatarkempi): 3,1 Mt / ruutu putkeen

    def sulje(self):
        try:
            self.p.stdin.close()
        except Exception:
            pass
        rc = self.p.wait()
        if rc != 0:
            self.loki.seek(0)
            raise RuntimeError(f"ffmpeg paattyi virhekoodiin {rc}: {self.loki.read().decode('utf-8', 'replace')[-500:]}")
        self.loki.close()


class _CvTiedosto:
    def __init__(self, polku, fps, koodekki):
        self.vw = cv2.VideoWriter(polku, cv2.VideoWriter_fourcc(*koodekki), fps, (RUUTU_W, RUUTU_H))
        if not self.vw.isOpened():
            raise SystemExit(f"Tiedostoa {polku} ei voitu avata kirjoitettavaksi (koodekki {koodekki}); kokeile --koodekki mp4v tai toista tiedostonimi / kansio")
        self.nimi = f"OpenCV ({koodekki})"

    def kirjoita(self, kuva):
        self.vw.write(kuva)

    def sulje(self):
        self.vw.release()


class Kirjoittaja:
    """Tallennus tiedostoon omassa saikeessa (jono: tallenteesta ei puutu ruutuja, vaikka ikkuna tai analyysi hidastelisi; taynna oleva jono hidastaa piirtoa). koodekki:
    'auto' = ffmpeg (PATH tai imageio-ffmpeg): laitteistokooderi (NVENC / QSV / AMF, kokeillaan ensin) tai H.264 prosessorilla, muuten OpenCV mp4v; 'cpu' / 'h264' = vain
    libx264; 'gpu' = laitteistokooderi (muuten libx264); muu = OpenCV:n fourcc (mp4v, avc1, MJPG ...). hls_kansio: myos selaimen HLS-palat (vain ffmpegilla; self.hls = kansio tai None)."""

    def __init__(self, polku, fps=30.0, koodekki="auto", ffmpeg=None, preset="superfast", aani=None, jono_koko=30, hls_kansio=None):
        self.polku = polku
        self.n = 0
        self.kirjoitus_s = 0.0                            # tallennussaikeen ajankaytto (seinakello / CPU) kooderille syottoon: muunnos + putkeen kirjoitus
        self.kirjoitus_cpu_s = 0.0
        self.virhe = None
        kansio = os.path.dirname(os.path.abspath(polku))
        os.makedirs(kansio, exist_ok=True)
        k = (koodekki or "auto").lower()
        ffmpeg_tila = k in ("auto", "gpu", "cpu", "h264", "x264", "libx264")
        exe = _etsi_ffmpeg(ffmpeg) if ffmpeg_tila else None
        self.hls = hls_kansio if exe is not None else None
        # HLS:n aani vain paikallisesta tiedostosta (lahdevideon oma aani / --aani POLKU): ffmpeg lukee sen koodauksen tahdissa. Verkko-osoite voisi jumittaa koko tallenteen, ja
        # YouTube-aani valmistuu taustalatauksessa vasta myohemmin: niissa selaimen video on aaneton (tallenteeseen aani liitetaan lopuksi kuten ennenkin).
        self.hls_aani = (aani.osoite, aani.alku_s or 0.0) if (self.hls is not None and aani is not None and aani.laji == "tiedosto") else None
        if exe is not None:
            self.taustaosa = _FfmpegTiedosto(exe, polku, fps, valitse_kooderi(exe, "auto" if k in ("auto",) else ("gpu" if k == "gpu" else "cpu"), preset), hls_kansio, self.hls_aani)
        else:
            if hls_kansio is not None:
                print("Huom: selaimen kelattava video (HLS) vaatii ffmpegin; selaimessa nakyy tavallinen kuva.", file=sys.stderr)
            if ffmpeg_tila:
                print("Huom: ffmpegia ei loytynyt, tallennus OpenCV:n mp4v-koodekilla (iso tiedosto, hitaampi). Vinkki: pip install imageio-ffmpeg (tai asenna ffmpeg) -> H.264, "
                      "pieni tiedosto ja laitteistokoodaus.", file=sys.stderr)
            if aani is not None:
                print("Huom: aani vaatii ffmpegin; tallenne tehdaan ilman aanta.", file=sys.stderr)
            self.taustaosa = _CvTiedosto(polku, fps, "mp4v" if ffmpeg_tila else koodekki)
        self.nimi = self.taustaosa.nimi
        self.aani = aani if exe is not None else None
        self.exe = exe
        if self.aani is not None:
            self.aani.kaynnista(os.path.splitext(os.path.abspath(polku))[0] + ".aani", exe)       # YouTube: lataus taustalle heti (analyysin aikana)
        self.jono_koko = max(1, int(jono_koko))
        self.q = queue.Queue(maxsize=self.jono_koko)         # taynna oleva jono hidastaa piirtoa: iso jono tasoittaa kooderin hetkelliset hidastelut (ei kuvan viivetta)
        self.t = threading.Thread(target=self._silmukka, name="tallennus", daemon=True)
        self.t.start()

    def _silmukka(self):
        while True:
            kuva = self.q.get()
            if kuva is None:
                return
            if self.virhe is not None:
                continue                                  # virheen jalkeen jono vain tyhjennetaan (tuottaja ei jaa jumiin)
            try:
                t0, c0 = time.perf_counter(), time.thread_time()
                self.taustaosa.kirjoita(kuva)
                self.kirjoitus_s += time.perf_counter() - t0
                self.kirjoitus_cpu_s += time.thread_time() - c0
                self.n += 1
            except Exception as e:
                self.virhe = e
                print(f"Tallennusvirhe ({self.nimi}): {e!r}; tallennus keskeytyy, analyysi ja kuva jatkuvat (levy taynna tai kooderi kaatui?)", file=sys.stderr, flush=True)

    def kirjoita(self, kuva):
        self.q.put(cv2.cvtColor(kuva, cv2.COLOR_BGR2YUV_I420) if getattr(self.taustaosa, "YUV", False) else kuva)      # jonossa I420 (3,1 Mt / ruutu BGR:n 6,2 Mt:n sijaan)

    def jonossa(self):
        return self.q.qsize()

    def sulje(self):
        self.q.put(None)
        self.t.join()
        try:
            self.taustaosa.sulje()
        except Exception as e:
            if self.virhe is None:
                self.virhe = e
        if self.virhe is not None:
            print(f"Tallennusvirhe ({self.nimi}): {self.virhe}", file=sys.stderr)
        elif self.aani is not None:
            self._liita_aani()

    def _liita_aani(self):
        """Aani liitetaan valmiiseen kuvatiedostoon vasta lopuksi (netti_aani.liita_tallenteeseen): kuvatallenne pysyy ehjana, vaikka aanilahde ei toimisi, eika sita koskaan lyhenneta."""
        na.liita_tallenteeseen(self.exe, self.polku, self.aani, loki=lambda x: print(x, flush=True))


# ---------------------------------------------------------------------------------------------------------------------
# KIRJAUS
# ---------------------------------------------------------------------------------------------------------------------
def _pilkku(x, des=2, merkki=False):
    if x is None:
        return ""
    s = f"{x:+.{des}f}" if merkki else f"{x:.{des}f}"
    return s.replace(".", ",")


def _aika_teksti(s):
    """Aika muodossa m:ss,d."""
    s = max(float(s), 0.0)
    m = int(s // 60)
    return f"{m}:{s - 60 * m:04.1f}".replace(".", ",")


MITTAKAAVA_MIN_N = 4                                       # Kirjaaja._mittakaava_ilmoita: vahintaan nain monta mitattua matkaa


class Kirjaaja:
    """Tulosten kirjaus konsoliin ja CSV:hen: heiton vahvistus, viivaestimaatti (liuku, heitto, irroitus, nopeudet), kierre (kierrokset hog-hog-valilla)."""

    OTSIKKO = ["heitto", "vari", "kivi_nro", "puoli", "alku_s", "loppu_s", "irroitus_Y_cm", "irroituksen_suunta_deg", "irroituksen_suunta_virhe_deg", "liun_suunta_deg",
               "liuku_T_cm", "heitto_T_cm", "irroitus_delta_cm", "kierre", "kierre_mitattu", "omega_deg_s", "hog_hog_s", "irroitus_ennen_hogia_m",
               "nopeus_ennen_m_s", "nopeus_jalkeen_m_s", "hidastuvuus_m_s2", "liun_hidastuvuus_m_s2", "vakaa",
               # paa, hog-ylitykset ja kierre (heittopaan ja kaukopaan mittaus yhdistettyna)
               "paa", "heitto_paassa", "hog1_s", "hog2_s", "hog2_lahde", "kierre_sigma", "kierre_varma", "kierre_lahde", "kierre_vaimeneminen_1_s", "omega_kauko_deg_s", "kierre_koko_rata", "kierre_koko_sigma",
               # kaukopaan seuranta: pysahtyminen
               "kauko_tila", "pysahtyi_s", "ulos_pelista_s", "lepo_X_cm", "lepo_Y_cm", "lepo_napista_cm", "nopeus_hog2_cm_s", "tormays_s",
               # kiven vakiot (rata_malli.py): kitkataso A ja kaarto kappa kaukopaan radasta
               "vakio_A", "vakio_A_sd", "vakio_kappa", "vakio_kappa_sd", "vakio_kappa_ok", "vakio_rms_y_cm", "vakio_rms_x_cm", "vakio_omega_lahde",
               # joukkueen kello: kello pysahtyy, kun heitetyn kiven etureuna osuu heittopaan T-viivaan (tviiva_s); miettimisaika ennen tata heittoa ja joukkueen aika yhteensa taman heiton jalkeen
               "tviiva_s", "miettimisaika_s", "joukkue_yht_s",
               # irroituksen uskottavuus: nopeus ja suunta hog-viivalla suoraan radasta (vertailu irroituksen arvoihin), ja kaukopaan pysahtymisen perusteella (rata_malli, harjaus <= 2 m): havaittu - ennustettu
               # pysahtymismatka (irr_matka_ero_m), kitkataso jolla malli osuu havaittuun matkaan (irr_A_matka; lahes vakio, jos nopeus on oikea), sivuero omalla kappalla (irr_sivu_ero_cm) ja johtopaatos
               "nopeus_hog1_m_s", "suunta_hog1_deg", "irr_matka_ero_m", "irr_A_matka", "irr_sivu_ero_cm", "irr_tarkistus",
               # heittopaan kierron mittauksen epavarmuus (posteriori): omegan hajonta (deg/s) ja valitun kiertosuunnan todennakoisyys
               "omega_sd_deg_s", "suunta_p",
               # lepopaikan lahde: seuranta (kivi pysahtyi nakyviin) | kartta (kivi hukattiin, lepopaikka loydettiin pesan kartasta, lepo_haku.py: pysahtymishetki tuntematon) | epaselva | ei_loytynyt
               "lepo_lahde",
               # pesan kartasta (lepo_haku.py) loydetty lepopaikka kaikille heitoille, joiden kivi loytyi; ero seurannan pysahtymispaikkaan (cm), kuinka monta ehdokasta oli (1 = yksiselitteinen) ja matka seurannan viimeisesta paikasta (cm; iso matka = tunnistus epavarmempi)
               "lepo_kartta_X_cm", "lepo_kartta_Y_cm", "lepo_kartta_ero_cm", "lepo_kartta_ehdokkaita", "lepo_kartta_matka_cm",
               # maalimerkki (merkki.py): kaukopaan harjanpaan ALIN KOHTA (heittajaa lahin paa) heiton ympariston konsensuksena, heittajan koordinaatistossa (X + = heittajan oikealle, Y = T-viivasta heittajaa kohti, + = ennen T-viivaa), kilpailevien harjojen maara (1 = yksiselitteinen, 2 = kaksi yhta hyvaa harjaa; 0 = ei loytynyt), osuus tavoiteikkunan (-2...+5 s heiton lahdosta) ruuduista, joissa harja nakyy, maalimerkin paikka kaukopaan T-viivalla (cm keskiviivasta, + = heittajan oikealle) kun suora viiva piirretaan heiton lahtohackista maalimerkin kautta, ja 1, kun kuvan reuna katkaisee harjanpaan (paikka likimaarainen)
               "merkki_X_cm", "merkki_Y_cm", "merkki_ehdokkaita", "merkki_esiintyma", "merkki_T_cm", "merkki_reunalla",
               # paneelin liuku ja heitto merkista: (suoran osuma T-viivalla - merkki_T_cm) * kierron merkki, + = kierteesta ulospain (myotapaivaan pyorivalla kivella merkista vasemmalle); tyhja, ellei merkkia tai kierron suuntaa tunneta
               "liuku_merkista_cm", "heitto_merkista_cm",
               # kaukopaan hog-viiva: kiven paikka viivalla heittajan koordinaatistossa (cm keskiviivasta, + = heittajan oikealle; hog2_lahde kertoo, mitattiinko se radasta vai ekstrapoloitiinko)
               # ja nopeus viivalla m/s (sama mittaus kuin nopeus_hog2_cm_s, mutta vain radasta mitattuna, hog2_lahde = B-rata, ja kun kulku on normaali; muuten tyhja), vertailtavissa nopeus_hog1_m_s:aan
               "hog2_X_cm", "nopeus_hog2_m_s",
               # kierrosmaara lukittu kahvan kulmiin (kierre_lahde = kulmista): todennakoisyys, etta kokonaiset kierrokset ovat oikein; tyhja = ei lukittu
               "kierre_lukitus_p",
               # kiven matka hog-viivalta hog-viivalle (netti_seuranta.heiton_kulku): normaali | poikkeava (kivi pysahtyi matkalle tai poltettiin ja se siirrettiin perille, tai kivi on sellaisen heiton, jota ohjelma ei havainnut: hog2_s ja nopeus_hog2_cm_s ovat oikeita
               # havaintoja, mutta eivat kerro heitosta; hog-hog-aika, kierrokset ja vakiot tyhjia) | epavarma (nopeus kaukopaan viivalla mitattu liian pieneksi) | tyhja = ylitysta ei mitattu. matka_ero_pros: nopeuksista
               # ja ajasta laskettu viivojen vali verrattuna oikeaan (21,82 m)
               "kulku", "matka_ero_pros",
               # lepopaikan varmuus (netti_seuranta.lepo_varmuus): vahvistettu (seuranta ja pesan kartta samassa paikassa) | ristiriita (eri paikassa: toinen on vaara, irroituksen tarkistus pysahtymismatkasta tyhja) |
               # vahvistamaton (paikka vain toisesta) | tarkistamatta (karttaa ei tutkittu) | tyhja = lepopaikkaa ei ole
               "lepo_varmuus",
               # 1 = irroituksen kohtaa ei mitattu: tulos jai hakualueen ylareunalle, koska nopeuden tai suunnan muutosta ei loytynyt tai kivea tyonnettiin viela radan lopussa. Hog-viivan jalkeen irroitettu kivi
               # mitataan kuten muutkin: irroitus_ennen_hogia_m on silloin negatiivinen
               "irroitus_rajalla",
               # kameran kalibrointi (kalibrointi_valinta.laatu): kansio ja laatu hyva | heikko (hog-viiva tai keskiviiva ei nakynyt) | vara (kalibrointi epaonnistui, kaytossa vanha kansio, jonka ei tiedeta
               # sopivan videoon: paikat ja nopeudet epatarkkoja) | tuntematon
               "kalibrointi", "kalibrointi_laatu",
               # mitattu vai laskettu: hog_hog_s mitattu (kummankin viivan ylitys) | malli (laskettu heittopaan nopeudesta, koska kaukopaan ylitysta ei mitattu) | tyhja = ei aikaa; miettimisaika_s mitattu |
               # arvio (edellisen kiven pysahtyminen tai oman kiven T-viivan ylitys on arvio)
               "hog_hog_lahde", "miettimisaika_lahde",
               # jaan hidastuvuus: kummankin hog-viivan nopeudesta ja ajasta (netti_seuranta.hog_hog_hidastuvuus). hidastuvuus_m_s2 on luettu lyhyelta matkalta irroituksen jalkeen eika kerro jaasta
               "hidastuvuus_hog_hog_m_s2"]
    OTSIKKO_KIVET = ["vari", "kivi_nro", "heittoja", "A_mediaani", "A_hajonta", "kappa_heittoja", "kappa_mediaani", "kappa_hajonta", "heitot"]

    def __init__(self, csv_polku=None, hiljaa=False, fps=30.0, tapahtumat=False, radat_polku=None, kalibrointi=None):
        self.kalibrointi = kalibrointi or ("", "")      # (kansion nimi, laatu) CSV:n joka riville
        self.mittakaava_ilm = False
        self.csv_polku, self.hiljaa, self.fps = csv_polku, hiljaa, fps
        self.radat_polku = radat_polku                  # heittojen radat ja mittaukset (pickle) jalkianalyysia varten
        self.nayta_tapahtumat = tapahtumat              # tulosta seurannan kaikki tapahtumat (myos hylatyt heittoyritykset)
        self.tapahtumia = 0
        self.ilmoitettu = set()
        self.valmis = set()
        self.kierre_ilm = set()
        self.kierre_alust = set()                       # heitot, joille alustava kierrosmaara on jo tulostettu (lopullinen: kierre_ilm)
        self.muuttunut = False
        self.kauko_ilm = set()
        self.kello_ilm = set()
        self.lepo_ilm = set()
        self.csv_sig = None
        self.kivet_polku = (os.path.splitext(csv_polku)[0] + "_kivet.csv") if csv_polku else None
        if csv_polku:
            self._kirjoita_csv(None)

    @staticmethod
    def nimi(h):
        return f"{h.vari.capitalize()} {h.kivi_nro}" if h.kivi_nro is not None else h.vari

    def _tulosta(self, teksti):
        if not self.hiljaa:
            print(teksti, flush=True)

    def paivita(self, an, lopuksi=False):
        """Kutsutaan analyysisaikeesta: ilmoittaa uudet vahvistukset ja valmistuneet tulokset. lopuksi: ajon loppu, ilmoita myos keskenerat."""
        if self.nayta_tapahtumat:
            for e in list(an.tapahtumat)[self.tapahtumia:]:
                self._tulosta(f"  [{e[2] / self.fps:7.1f} s] tapahtuma {e[0]} (yritys {e[1]}) {' '.join(str(x) for x in e[3:])}".rstrip())
            self.tapahtumia = len(an.tapahtumat)
        for n, h in enumerate(list(an.heitot), 1):            # n = heiton numero (jarjestys an.heitot:ssa)
            if h.tunnus not in self.ilmoitettu:
                self.ilmoitettu.add(h.tunnus)
                self._tulosta(f"[{h.f_vahvistus / self.fps:7.1f} s] heitto {n}: {self.nimi(h)} ({h.puoli}) vahvistettu, lahto {h.f_alku / self.fps:.1f} s")
            if h.tila == "valmis" and h.tunnus not in self.valmis and (h.viivat_lopullinen or (lopuksi and h.lopullinen)):
                self.valmis.add(h.tunnus)
                self.muuttunut = True
                s = ns.heiton_suureet(h)
                if s is None:
                    self._tulosta(f"          heitto {n} valmis: ei viivaestimaattia (kelvollisia B-mittauksia {len(h.kelvolliset_b())}, rata ei yltanyt irroitukseen tai mittauksia liian vahan)")
                else:
                    v = h.viivat
                    self._tulosta(f"          heitto {n} valmis: irroitus Y={v['irr_Y']:.0f} cm, suunta {v['irr_suunta_deg']:+.2f} +-{v['irr_virhe_deg']:.2f} deg, liuku {v['liuku_suunta_deg']:+.2f} deg, "
                                  f"nopeus {s['v_ennen']:.2f} -> {s['v_jalkeen']:.2f} m/s, hidastuvuus {s['hidastuvuus']:+.3f} m/s2 (liuku {v['liuku_hidastuvuus']:+.3f}); "
                                  f"kaukopaan T-viiva: liuku {s['liuku_cm']:+.0f}, irroitus {s['heitto_cm']:+.0f} cm; "
                                  + (f"irroitus ennen hogia {s['irr_hog_m']:.2f} m" if s["irr_hog_m"] >= 0.0 else f"irroitus hogin jalkeen {-s['irr_hog_m']:.2f} m") + (" tai myohemmin" if s["irr_myohemmin"] else " (epavarma: nopeuden tai suunnan muutosta ei loytynyt)" if s["irr_rajalla"] else ""))
            if h.tunnus in self.valmis and h.tunnus not in self.kierre_ilm and self._kierre_valmis(an, h, n, lopuksi):
                self.kierre_ilm.add(h.tunnus)
                self.muuttunut = True
            if h.tunnus in self.kierre_ilm and h.tunnus not in self.kauko_ilm and self._kauko_valmis(an, h, n, lopuksi):
                self.kauko_ilm.add(h.tunnus)
                self.muuttunut = True
        for h in list(an.heitot):
            lk = None if h.kauko is None else h.kauko.get("lepo_kartta")
            if lk is not None and h.tunnus not in self.lepo_ilm:
                self.lepo_ilm.add(h.tunnus)
                self.muuttunut = True
                n = list(an.heitot).index(h) + 1
                if "X" in lk and h.kauko["tila"] == "pysahtyi":
                    ero = float(np.hypot(lk["X"] - h.kauko["X_pys"], lk["Y"] - h.kauko["Y_pys"]))
                    if ns.lepo_varmuus(h) == "ristiriita":
                        self._tulosta(f"          heitto {n} kaukopaa: seurannan lepopaikka (X' {h.kauko['X_pys']:.0f}, Y' {h.kauko['Y_pys']:.0f}) poikkeaa pesan kartasta loydetysta (X' {lk['X']:.0f}, Y' {lk['Y']:.0f}) {ero:.0f} cm")
                elif "X" in lk:
                    self._tulosta(f"          heitto {n} kaukopaa: kivi hukattiin, lepopaikka loytyi pesan kartasta: X' {lk['X']:.0f}, Y' {lk['Y']:.0f} cm ({lk['ero_cm']:.0f} cm viimeisesta tunnetusta paikasta; pysahtymishetkea ei tiedeta)")
                elif h.kauko["tila"] == "pysahtyi":
                    pass
                elif lk.get("epaselva"):
                    self._tulosta(f"          heitto {n} kaukopaa: kivi hukattiin, lepopaikka epaselva ({lk['ehdokkaita']} ehdokasta)")
                else:
                    self._tulosta(f"          heitto {n} kaukopaa: kivi hukattiin, lepopaikkaa ei loytynyt pesan kartasta")
        self._kello_ilmoita(an, lopuksi)
        self._mittakaava_ilmoita(an)
        if self.csv_polku:
            sig = self._allekirjoitus(an)
            if lopuksi or self.muuttunut or sig != self.csv_sig:
                self._kirjoita_csv(an)
                self.csv_sig, self.muuttunut = sig, False

    def _mittakaava_ilmoita(self, an):
        """Varoitus kerran, kun nopeuksista ja hog-hog-ajasta laskettu matka poikkeaa oikeasta useimmilla heitoilla samaan suuntaan: silloin vika ei ole yksittaisessa kivessa vaan kalibroinnissa tai videon kellossa."""
        if self.mittakaava_ilm:
            return
        erot = [h.kulku["matka_ero"] for h in list(an.heitot) if getattr(h, "kulku", None) is not None and h.kulku["matka_ero"] is not None]
        if len(erot) >= MITTAKAAVA_MIN_N and abs(float(np.median(erot))) > ns.HH_MATKA_RAJA:
            self.mittakaava_ilm = True
            self._tulosta(f"  VAROITUS: nopeuksista ja hog-hog-ajoista laskettu matka poikkeaa oikeasta (21,82 m) {len(erot)} heitolla mediaanina {100.0 * float(np.median(erot)):+.0f} %: "
                          "kameran kalibrointi tai videon kello on todennakoisesti vaarin, eivatka nopeudet ole luotettavia")

    def _kierre_valmis(self, an, h, n, lopuksi):
        """Kierteen tulostus, kun se on lopullinen (hog-hog-aika mitattu tai kaukopaan haku paattynyt); True kun asia on hoidettu."""
        if not an.laske_kierre or h.viivat is None:
            return True
        if h.kierto_tila == "virhe":
            self._tulosta(f"          heitto {n} kierre: ei saatu ({(h.kierto or {}).get('virhe', '?')})")
            return True
        if h.kierto_tila != "valmis":
            if lopuksi:
                self._tulosta(f"          heitto {n} kierre: ei mitattu")
                return True
            return False
        paattynyt = h.hog2_f is not None or h.saapuminen in ("ei_loytynyt", None) or h.hog1_f is None
        if not paattynyt and not lopuksi:
            self._kierre_alustava(h, n)                # alustava luku heti; lopullinen vasta kun kaukopaan hog-ylitys on nahty
            return False
        s = ns.heiton_suureet(h)
        k = h.kierto
        suunta = "vastapaivaan" if s["merkki"] > 0 else ("myotapaivaan" if s["merkki"] < 0 else "suunta ?")
        if s["kierre"] is None:
            self._tulosta(f"          heitto {n} kierre: omega {k['omega_deg_s']:+.0f} deg/s ({suunta}), " + ("kierroksia ei lasketa: kivi pysahtyi matkalle, poltettiin tai kuuluu havaitsematta jaaneelle heitolle" if s["poikkeava"] else "hog-hog-aikaa ei saatu"))
        else:
            lahde = "mitattu videosta" if s["kierre_mitattu"] else "arvioitu mallilla (kaukopaan hog-ylitysta ei loytynyt)"
            sd = f" +-{k['omega_sd_deg_s']:.0f}" if k.get("omega_sd_deg_s") is not None else ""
            pv = f", suunta {100.0 * k['p_suunta']:.0f} %" if k.get("p_suunta") is not None else ""
            self._tulosta(f"          heitto {n} kierre: omega {k['omega_deg_s']:+.0f}{sd} deg/s ({suunta}{pv}, ruutuja {k['ruutuja']}, {'varma' if k.get('varma') else 'epavarma'}), "
                          f"hog-hog {s['T_hh']:.1f} s ({lahde}) -> {_pilkku(s['kierre'], 1, True)} kierrosta (- = vastapaivaan); "
                          f"irroitus (heitto - liuku) {_pilkku(s['irroitus_cm'], 0, True)} cm")
        return True

    def _kierre_alustava(self, h, n):
        """Alustava kierrosmaara heti, kun heittopaan kierto on mitattu: omega ja nopeus tunnetaan, hog-hog-aika arvioidaan kiven mediaanihidastuvuudella (netti_seuranta.hog_hog_aika_malli) ja
        omegan vaimeneminen on K_KIERRE (netti_kierre.yhdista, vain heittopaan mittaus). Tulostetaan kerran; lopullinen luku (mitattu hog-hog-aika ja kaukopaan mittaus) tulee, kun kivi on
        ylittanyt kaukopaan hog-viivan."""
        if h.tunnus in self.kierre_alust or h.kierre is None:
            return
        s = ns.heiton_suureet(h)
        if s is None or s["kierre"] is None:
            return
        self.kierre_alust.add(h.tunnus)
        k = h.kierto
        suunta = "vastapaivaan" if s["merkki"] > 0 else "myotapaivaan"
        sd = f" +-{k['omega_sd_deg_s']:.0f}" if k.get("omega_sd_deg_s") is not None else ""
        sg = f" +-{_pilkku(s['kierre_sigma'], 1)}" if s.get("kierre_sigma") is not None else ""
        self._tulosta(f"          heitto {n} kierre (alustava): omega {k['omega_deg_s']:+.0f}{sd} deg/s ({suunta}, {'varma' if k.get('varma') else 'epavarma'}), hog-hog {s['T_hh']:.1f} s "
                      f"(arvio: hidastuvuus {_pilkku(ns.HIDASTUVUUS_TYYPILLINEN, 3)} m/s2, omegan vaimeneminen {_pilkku(100.0 * h.kierre['k'], 1)} %/s) -> {_pilkku(s['kierre'], 1, True)}{sg} kierrosta "
                      f"(- = vastapaivaan); tarkentuu, kun kivi ylittaa kaukopaan hog-viivan")

    @staticmethod
    def _allekirjoitus(an):
        """CSV:n sisaltoon vaikuttava tila: kirjoitetaan uusiksi vasta kun jokin heiton tulos (kierre, kaukopaa, vakiot, kello) on muuttunut."""
        out = []
        for h in list(an.heitot):
            tv = h.tviiva_f()
            out.append((h.tunnus, h.tila, h.viivat_lopullinen, h.kierto_tila, h.kauko_kierto_tila, h.vakiot_tila, h.kauko is not None, h.hog2_f is not None,
                        None if h.kierre is None else round(h.kierre["N"], 2), None if h.kulku is None else (h.kulku["tila"], None if h.kulku["matka_ero"] is None else round(h.kulku["matka_ero"], 3)), h.f_alku, None if tv is None else round(tv, 1),
                        None if h.kauko is None else "lepo_kartta" in h.kauko))
        return tuple(out)

    def _kauko_valmis(self, an, h, n, lopuksi):
        """Kaukopaan seurannan, kaukopaan kierteen ja kiven vakioiden tulostus, kun ne ovat valmiit; True kun asia on hoidettu."""
        if not an.laske_kierre or h.viivat is None or h.hog1_f is None:
            return True
        k = h.kauko
        kesken = (k is None and h.saapuminen not in ("ei_loytynyt",) and h.hog2_f is None) or h.kauko_kierto_tila == "kaynnissa" or h.vakiot_tila == "kaynnissa"
        if kesken and not lopuksi:
            return False
        if k is None or "virhe" in k:
            self._tulosta(f"          heitto {n} kaukopaa: " + (f"seuranta ei onnistunut ({k['virhe']})" if k is not None else "kivea ei seurattu"))
            return True
        fps = self.fps
        osat = [{"pysahtyi": "pysahtyi", "hukassa": "hukassa (piilossa / pois kuvasta)"}.get(k["tila"], k["tila"])]
        if k["tila"] == "pysahtyi":
            osat[0] += f" {k['f_pys'] / fps:.1f} s paikkaan X' {k['X_pys']:.0f}, Y' {k['Y_pys']:.0f} cm"
        if k["f_hog2"] is not None:
            osat.append(f"hog-viiva {k['f_hog2'] / fps:.2f} s ({k['hog2_lahde']}), nopeus {_pilkku(k['v_hog_cm_s'] / 100.0, 2) if k['v_hog_cm_s'] else '?'} m/s")
        if k.get("tormays"):
            osat.append(f"tormays {k['tormays']['f'] / fps:.1f} s")
        if h.kulku is not None and h.kulku["tila"] != "normaali":
            ero = "" if h.kulku["matka_ero"] is None else f" (matka {100.0 * h.kulku['matka_ero']:+.0f} %)"
            osat.append({"poikkeava": "POIKKEAVA: kivi pysahtyi matkalle, poltettiin tai kuuluu havaitsematta jaaneelle heitolle", "epavarma": "nopeus hog-viivalla epavarma"}[h.kulku["tila"]] + ero)
        self._tulosta(f"          heitto {n} kaukopaa: " + ", ".join(osat))
        kk = h.kauko_kierto
        if kk is not None and "virhe" not in kk:
            self._tulosta(f"          heitto {n} kaukopaan kierto: omega {kk['omega_deg_s']:+.0f} deg/s ({'varma' if kk.get('varma') else 'epavarma'}, ruutuja {kk['ruutuja']})")
        r = h.kierre
        if r is not None and kk is not None and "virhe" not in kk and h.kierto is not None and "virhe" not in h.kierto:
            self._tulosta(f"          heitto {n} kierrokset hog-hog: {_pilkku(abs(r['N']), 2)} +- {_pilkku(r['N_sigma'], 2)} (omega vaimenee {_pilkku(r['k'] * 100.0, 1)} % / s; "
                          f"{r['omega_lahde']}{', ristiriita' if r['ristiriita'] else ''}{', varma' if r['varma'] else ''})")
        v = h.vakiot
        if v is not None and v.get("ok"):
            kap = f"kappa {_pilkku(v['kappa'], 2)}" if v.get("kappa_ok") else "kappa ? (kierretta ei mitattu)"
            self._tulosta(f"          heitto {n} kiven vakiot: A {_pilkku(v['A'], 4)}, {kap} (jaannos Y {v['rms_y_cm']:.1f} cm, X {v['rms_x_cm']:.1f} cm)")
        elif v is not None:
            self._tulosta(f"          heitto {n} kiven vakioita ei saatu: {v.get('syy', '?')}")
        tk = (v or {}).get("irr_tarkistus") if v is not None else None
        if tk is not None and "virhe" not in tk:
            import netti_vakiot as nvk
            sivu = f", sivusuunnassa {_pilkku(tk['sivu_ero_cm'], 0, True)} cm" if tk.get("sivu_ero_cm") is not None else ""
            self._tulosta(f"          heitto {n} irroituksen uskottavuus: pysahtymismatka irroituksesta {tk['S_havaittu_m']:.1f} m, mallin mukaan {tk['S_malli_m']:.1f} m (ero {_pilkku(tk['matka_ero_m'], 1, True)} m{sivu}; "
                          f"kitkataso {_pilkku(tk['A_matka'], 4)})" + (f" -> EPAILYTTAVA: ero yli {nvk.MATKA_RAJA_M:.0f} m, irroituksen nopeus todennakoisesti vaarin" if tk["epailyttava"] else ""))
        return True

    def _kello_ilmoita(self, an, lopuksi):
        """Heittokohtainen miettimisaika ja joukkueen aika yhteensa konsoliin, kun edellisen heiton pysahtymishetki on selvilla."""
        hs = sorted((h for h in list(an.heitot) if an.mukana(h)), key=lambda x: x.f_alku)
        if not hs or all(h.tunnus in self.kello_ilm for h in hs):
            return
        kt = an.kello()
        for i, h in enumerate(hs):
            if h.tunnus in self.kello_ilm:
                continue
            k = kt[h.tunnus]
            edell = hs[i - 1] if i else None
            if not lopuksi and an.kello_ruutu(h) is None:
                break                                       # heitetty kivi ei ole viela osunut T-viivaan: kello kay viela
            if edell is not None and edell.puoli == h.puoli and not lopuksi and not an.kauko_selvilla(edell):
                break                                       # edellisen heiton pysahtymishetki ei ole viela lopullinen: odotetaan kaukopaan seurantaa
            self.kello_ilm.add(h.tunnus)
            self.muuttunut = True
            n = list(an.heitot).index(h) + 1
            if edell is None or edell.puoli != h.puoli:
                self._tulosta(f"          heitto {n}: {self.nimi(h)} - paan ensimmainen heitto (kello ei kay paiden valilla); {h.vari} yht {_aika_teksti(k['joukkue_yht_s'])}")
            elif k["aika_s"] is None:
                self._tulosta(f"          heitto {n}: {self.nimi(h)} - miettimisaikaa ei saatu (edellisen kiven pysahtymista ei havaittu)")
            else:
                self._tulosta(f"          heitto {n}: {self.nimi(h)} miettimisaika {_aika_teksti(k['aika_s'])}{'' if k['mitattu'] else ' (arvio)'} (kello pysahtyi, kun kivi osui T-viivaan {k['f_stop'] / self.fps:.1f} s; "
                              f"joukkueen {h.vari} aika yhteensa {_aika_teksti(k['joukkue_yht_s'])})")

    def tallenna_radat(self, an):
        """Heittojen radat ja mittaukset pickleen (--radat): heittopaan paikat, viivaestimaatti, kierteen mittaukset, kaukopaan rata ja kiven vakiot; kaukopaan radalle voi ajaa vakiosovituksen
        (netti_vakiot.sovita) uudelleen ilman koko videon analyysia."""
        import pickle
        out = []
        for h in an.heitot:
            ns_ = [n for n in h.naytteet if n.paikka() is not None and h.f_alku is not None and n.f >= h.f_alku]
            out.append(dict(tunnus=h.tunnus, vari=h.vari, puoli=h.puoli, kivi_nro=h.kivi_nro, f_alku=h.f_alku, f_loppu=h.f_loppu, hog1_f=h.hog1_f, hog2_f=h.hog2_f,
                            near=[(n.f, float(n.paikka()[0]), float(n.paikka()[1]), bool(n.kivi())) for n in ns_], viivat=h.viivat, kierto=h.kierto, kauko_kierto=h.kauko_kierto,
                            kierre=h.kierre, kauko=h.kauko, vakiot=h.vakiot, saapuminen=h.saapuminen, merkki=h.merkki,
                            viivat_syote=[(n.f, float(n.B[0]), float(n.B[1])) for n in h.kelvolliset_b()],            # laske_viivat:n tarkka syote: irroituksen tunnistuksen voi ajaa uudelleen (tools/sovita_irroitus.py)
                            kahva_ala=[(n.f, float(n.ala), float(n.A[0]), float(n.A[1])) for n in h.naytteet if n.A is not None and n.ala]))
        with open(self.radat_polku, "wb") as fh:
            pickle.dump(out, fh)
        self._tulosta(f"Radat ja mittaukset tallennettu: {self.radat_polku} ({len(out)} heittoa)")

    def loppuyhteenveto(self, an):
        """Ajon lopuksi: joukkueiden miettimisaika yhteensa (kello kay, kun edellisen heiton kivi on pysahtynyt, ja pysahtyy heiton lahtiessa; ei kay paiden valilla) ja kaukopaan seurannan tulos."""
        if self.radat_polku and an.heitot:
            self.tallenna_radat(an)
        if self.hiljaa or not an.heitot:
            return
        kt = an.kello()
        yht, n = {}, {}
        for h in an.heitot:
            k = kt.get(h.tunnus)
            if k is not None and k["aika_s"] is not None:
                yht[h.vari] = yht.get(h.vari, 0.0) + k["aika_s"]
                n[h.vari] = n.get(h.vari, 0) + 1
        if yht:
            print("Joukkueiden kello (miettimisaika yhteensa): " + "; ".join(f"{v.capitalize()} {_aika_teksti(a)} ({n[v]} heittoa, keskimaarin {_aika_teksti(a / n[v])})" for v, a in sorted(yht.items())), flush=True)
        kv = an.kivien_vakiot()
        if kv:
            print(f"Kivikohtaiset vakiot: {len(kv)} kivea (A = kitkataso, kappa = kaarto; tiedosto {self.kivet_polku or '-'})", flush=True)

    def historia(self, an):
        """Estimaattien kehitys heitoittain (analyysiaika lahdosta, irroitus, suunta, T-viivan osumat): nayttaa miten alustava arvio tarkentuu."""
        if self.hiljaa:
            return
        for i, h in enumerate(an.heitot):
            print(f"heiton {i + 1} estimaattien kehitys (aika lahdosta, irroitus Y, irroituksen suunta, T-viiva irroitus / liuku, vakaa):")
            for f, Y, th, XT_i, XT_l, vakaa in h.viivat_loki[:: max(1, len(h.viivat_loki) // 14)]:
                print(f"   +{(f - h.f_alku) / self.fps:5.1f} s: Y={Y:5.0f} cm  {th:+6.2f} deg  T-viiva {XT_i:+5.0f} / {XT_l:+5.0f} cm  {'vakaa' if vakaa else 'alustava'}")

    @staticmethod
    def _n(x, des=2):
        return "" if x is None else f"{x:.{des}f}"

    def _rivi(self, n, h, kt, paa):
        """CSV-rivi heitolle h (n = jarjestysnumero); viivaestimaatin sarakkeet tyhjia, ellei estimaattia ole."""
        N = self._n
        s = ns.heiton_suureet(h)
        v = h.viivat
        fps = self.fps
        rivi = [n, h.vari, h.kivi_nro, h.puoli, f"{h.f_alku / fps:.2f}", f"{h.f_loppu / fps:.2f}"]
        if s is not None and v is not None:
            rivi += [f"{v['irr_Y']:.1f}", f"{v['irr_suunta_deg']:.3f}", f"{v['irr_virhe_deg']:.3f}", f"{v['liuku_suunta_deg']:.3f}", f"{s['liuku_cm']:.1f}", f"{s['heitto_cm']:.1f}",
                     N(s["irroitus_cm"], 1), N(s["kierre"]), int(s["kierre_mitattu"]), N(s["omega_deg_s"], 1), N(s["T_hh"]), f"{s['irr_hog_m']:.2f}",
                     f"{s['v_ennen']:.3f}", f"{s['v_jalkeen']:.3f}", f"{s['hidastuvuus']:.3f}", f"{v['liuku_hidastuvuus']:.3f}", int(s["vakaa"])]
        else:
            rivi += [""] * 17
        r = h.kierre
        k = h.kauko if (h.kauko is not None and "virhe" not in h.kauko) else None
        rivi += [paa["paa"], paa["heitto_paassa"], N(None if h.hog1_f is None else h.hog1_f / fps), N(None if h.hog2_f is None else h.hog2_f / fps),
                 "" if k is None or k["hog2_lahde"] is None else k["hog2_lahde"],
                 N(None if r is None else r["N_sigma"]), "" if r is None else int(bool(r["varma"])), "" if r is None else ("kaarto" if s is not None and s.get("suunta_kaarrosta") else r["omega_lahde"]), N(None if r is None else r["k"], 4),
                 N(None if s is None else s["omega_kauko_deg_s"], 1), N(None if s is None else s["kierre_koko"]), N(None if s is None or s["kierre_koko"] is None else s["kierre_koko_sigma"])]
        if k is not None:
            lepo = k["tila"] == "pysahtyi"                  # lepopaikka heittajan koordinaatistossa: X + = heittajan oikealle (kaukopaan X' on peilikuva), Y = T-viivasta heittajaa kohti (+ = ennen T-viivaa)
            lk = k.get("lepo_kartta")
            kartasta = (not lepo) and lk is not None and "X" in lk                  # hukattu kivi, jonka lepopaikka loytyi pesan kartasta (aikaa ei tiedeta)
            X_l, Y_l = (k["X_pys"], k["Y_pys"]) if lepo else ((lk["X"], lk["Y"]) if kartasta else (None, None))
            rivi += [k["tila"], N(k["f_pys"] / fps) if lepo else "", N(None if k.get("f_ulos") is None else k["f_ulos"] / fps), N(-X_l, 1) if X_l is not None else "", N(Y_l, 1) if X_l is not None else "",
                     N(float(np.hypot(X_l, Y_l)), 1) if X_l is not None else "", N(k["v_hog_cm_s"], 1), N(k["tormays"]["f"] / fps) if k.get("tormays") else ""]
        else:
            rivi += [""] * 8
        vk = h.vakiot
        if vk is not None and vk.get("ok"):
            rivi += [N(vk["A"], 5), N(vk.get("A_sd"), 5), N(vk["kappa"]) if vk.get("kappa_ok") else "", N(vk.get("kappa_sd")) if vk.get("kappa_ok") else "", int(bool(vk.get("kappa_ok"))),
                     N(vk["rms_y_cm"], 1), N(vk["rms_x_cm"], 1), vk.get("omega_lahde") or ""]
        else:
            rivi += [""] * 8
        rivi += [N(None if kt["f_stop"] is None else kt["f_stop"] / fps), N(kt["aika_s"], 1), N(kt["joukkue_yht_s"], 1)]
        tk = (vk or {}).get("irr_tarkistus") if vk is not None else None
        varmuus = ns.lepo_varmuus(h)
        if tk is not None and "virhe" not in tk and varmuus != "ristiriita":          # pysahtymismatka lasketaan lepopaikasta
            teksti = "epailyttava" if tk["epailyttava"] else "ok"
            rivi += [N(None if v is None else v.get("nopeus_hog1"), 3), N(None if v is None else v.get("suunta_hog1_deg"), 3), N(tk["matka_ero_m"], 2), N(tk["A_matka"], 5), N(tk.get("sivu_ero_cm"), 0), teksti]
        else:
            rivi += [N(None if v is None else v.get("nopeus_hog1"), 3), N(None if v is None else v.get("suunta_hog1_deg"), 3), "", "", "", ""]
        rivi += [N(None if s is None else s["omega_sd_deg_s"], 1), N(None if s is None else s["suunta_p"], 4)]
        if k is None:
            rivi += [""] * 6
        else:
            lk = k.get("lepo_kartta")
            if k["tila"] == "pysahtyi":
                rivi.append("seuranta")
            else:
                rivi.append("" if lk is None else ("kartta" if "X" in lk else ("epaselva" if lk.get("epaselva") else "ei_loytynyt")))
            if lk is not None and "X" in lk:
                ero = float(np.hypot(lk["X"] - k["X_pys"], lk["Y"] - k["Y_pys"])) if k["tila"] == "pysahtyi" else None
                rivi += [N(-lk["X"], 1), N(lk["Y"], 1), N(ero, 1), lk["ehdokkaita"], N(lk["ero_cm"], 0)]
            else:
                rivi += [""] * 5
        mk = h.merkki
        if mk is None:
            rivi += [""] * 6
        elif "X" in mk:
            rivi += [N(-mk["X"], 1), N(mk["Y"], 1), mk["ehdokkaita"], N(mk["esiintyma"], 2), N(mk.get("T_cm"), 1), int(bool(mk.get("reunalla")))]
        else:
            rivi += ["", "", 0, "", "", ""]
        rivi += [N(None if s is None else s["liuku_merkista_cm"], 1), N(None if s is None else s["heitto_merkista_cm"], 1)]
        X_h = None if k is None else k.get("X_hog2")
        ku = getattr(h, "kulku", None)
        v_h = k["v_hog_cm_s"] if k is not None and k.get("hog2_lahde") == "B-rata" and k.get("v_hog_cm_s") and (ku is None or ku["tila"] == "normaali") else None
        rivi += [N(None if X_h is None else -X_h, 1), N(None if v_h is None else v_h / 100.0, 3)]
        rivi.append(N(None if r is None else r.get("p_lukitus"), 3))
        rivi += ["" if ku is None else ku["tila"], N(None if ku is None or ku["matka_ero"] is None else 100.0 * ku["matka_ero"], 1), varmuus or "", "" if s is None else int(s["irr_rajalla"])]
        rivi += list(self.kalibrointi)
        rivi += ["" if s is None or s["T_hh"] is None else ("mitattu" if s["kierre_mitattu"] else "malli"), "" if kt.get("mitattu") is None else ("mitattu" if kt["mitattu"] else "arvio"),
                 N(ns.hog_hog_hidastuvuus(h, fps), 4)]
        return rivi

    def _kirjoita_csv(self, an):
        """Koko CSV uusiksi: kaikki valmistuneet heitot (viivaestimaatin sarakkeet tyhjia, jos estimaattia ei saatu); kaukopaan tulokset, kierre, vakiot ja kello taydentyvat heiton
        valmistumisen jalkeen. Lisaksi kivikohtaiset vakiot (<csv>_kivet.csv)."""
        heitot = [h for h in (list(an.heitot) if an is not None else []) if h.tunnus in self.valmis and an.mukana(h) and h.f_loppu is not None]       # (Aloitus-nappia ennen lahteneet unohdetaan)
        kt = an.kello() if an is not None and heitot else {}
        with open(self.csv_polku, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(self.OTSIKKO)
            for h in heitot:
                w.writerow(self._rivi(list(an.heitot).index(h) + 1, h, kt[h.tunnus], kt[h.tunnus]))
        if self.kivet_polku and an is not None:
            with open(self.kivet_polku, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(self.OTSIKKO_KIVET)
                for (vari, nro), d in an.kivien_vakiot().items():
                    w.writerow([vari, nro, d["n"], self._n(d["A"], 5), self._n(d["A_sd"], 5), d["n_kappa"], self._n(d["kappa"]), self._n(d["kappa_sd"]), ";".join(str(t) for t in d["heitot"])])


# ---------------------------------------------------------------------------------------------------------------------
# SIMULAATIO: ajetaan niin nopeasti kuin ehtii, tulos riippumaton ajoituksesta (tyot odotetaan)
# ---------------------------------------------------------------------------------------------------------------------
def aloitus_tarkista(naytto, an, fps, kirjaaja=None):
    """Selaimen Aloitus-nappi (netti_web.WebNaytto.aloitus): kellot nollataan ja napin hetkella selaimessa nakyneesta kuvasta alkaen vain uudet heitot ovat mukana. Analyysisaikeesta."""
    t = naytto.ota_aloitus() if naytto is not None and hasattr(naytto, "ota_aloitus") else None
    if t is None:
        return
    n = an.aloita(int(round(t * fps)))
    print(f"Aloitus (selaimesta): kellot nollattu, heitot {t:.1f} s alkaen mukana; {n} aiempaa heittoa unohdettu", flush=True)
    if kirjaaja is not None:
        kirjaaja.muuttunut = True


def aja_sim(a, lahde, an, piirtaja, naytto, kirjoittaja, kirjaaja):
    D = int(round(a.viive * lahde.fps))
    cap2 = cv2.VideoCapture(lahde.tiedosto)          # toinen kahva: tulostettava kuva luetaan alkuperaisena (ei JPEG-pakkausta), D ruutua analyysin jalkeen
    if lahde.alku_s:
        lahde.kelaa(cap2)
    lukija2, kuvat2 = lahde.lukija(cap2, kopioi=True), collections.deque()       # sama numerointi kuin analyysilla (aikaleimat)
    t0 = time.time()
    n = 0
    kello_loki = open(a.kello_loki, "w", encoding="utf-8") if getattr(a, "kello_loki", None) else None       # (testaus) kuvassa nakyvan kellon tila kerran sekunnissa
    if kello_loki is not None:
        kello_loki.write("aika_s,kay,juokseva_s,viim_heitto\n")

    def tulosta(f_out):
        """Seuraava kuva ruutuun f_out asti (aukon yli hypatessa numeroita ei ole kaikille arvoille)."""
        while True:
            if not kuvat2:
                kuvat2.extend(lukija2.seuraava())
            if not kuvat2:
                return False
            if kuvat2[0][0] > f_out:
                return True
            f_kuva, kuva = kuvat2.popleft()
            if not piirra_kuva(f_kuva, kuva):
                return False

    def piirra_kuva(f_out, kuva):
        if kuva.shape[:2] != (RUUTU_H, RUUTU_W):                # (720p-lahde: piirrokset ovat 1920 x 1080 -ruudun pikseleissa)
            kuva = cv2.resize(kuva, (RUUTU_W, RUUTU_H), interpolation=cv2.INTER_AREA if kuva.shape[1] > RUUTU_W else cv2.INTER_LINEAR)
        piirtaja.piirra(kuva, f_out, an)
        if kirjoittaja is not None:
            kirjoittaja.kirjoita(kuva)
            if naytto is not None:
                naytto.hls_kuva(f_out / lahde.fps)
        return not (naytto is not None and naytto.nayta_heti(kuva, f_out / lahde.fps))

    keskeytetty, f_viim = False, None
    try:
        for f, fr in lahde.ruudut():
            aloitus_tarkista(naytto, an, lahde.fps, kirjaaja)
            an.syota(f, fr)
            n += 1
            f_viim = f
            kirjaaja.paivita(an)
            f_out = f - D
            if f_out >= int(lahde.alku_s * lahde.fps):
                if kello_loki is not None and an.heitot and f_out % int(round(lahde.fps)) == 0:
                    kn = an.kello_nyt(f_out)
                    kello_loki.write(f"{f_out / lahde.fps:.1f},{kn['kay'] or ''},{'' if kn['juokseva_s'] is None else round(kn['juokseva_s'], 1)},{'' if kn['viim'] is None else kn['viim'].tunnus}\n")
                if not tulosta(f_out):
                    break
            if n % 300 == 0 and not a.hiljaa:
                print(f"  ... {n / lahde.fps:6.1f} s videota, {n / (time.time() - t0):.0f} r/s", flush=True)
    except KeyboardInterrupt:                         # SIGINT / SIGTERM (docker stop): viimeistele kirjaus ja tallenne, ala kirjoita viimeisia D ruutua
        print("Keskeytetty, viimeistellaan ...", file=sys.stderr, flush=True)
        keskeytetty = True
    an.viimeistele()
    kirjaaja.paivita(an, lopuksi=True)
    kirjaaja.historia(an)
    kirjaaja.loppuyhteenveto(an)
    if keskeytetty:
        return
    if f_viim is not None:                                              # viimeiset D ruutua
        for f_out in range(max(f_viim + 1 - D, int(lahde.alku_s * lahde.fps)), f_viim + 1):
            if not tulosta(f_out):
                break


# ---------------------------------------------------------------------------------------------------------------------
# REAALIAIKA: lukija + analyysi (saie), piirto (saie), tallennus (saie), ikkuna (paasaie)
# ---------------------------------------------------------------------------------------------------------------------
def aja_reaaliaika(a, lahde, an, piirtaja, naytto, kirjoittaja, kirjaaja, vahti=None):
    fps = lahde.fps
    t_ajo = time.time()
    saikeet_kuorma = SaieKuorma()                    # saiekohtainen prosessorinkaytto (diagnostiikka): tilarivit ja loppuyhteenveto
    kuorma_ajo = KoneenKuorma(saikeet_kuorma)        # koko ajon kuorma loppuyhteenvetoon
    ffmpeg_prosessi = getattr(getattr(kirjoittaja, "taustaosa", None), "p", None)
    tyo_kuorma = TyoprosessiKuorma(an.tyoprosessit() + ([("ffmpeg", ffmpeg_prosessi.pid)] if ffmpeg_prosessi is not None else []))      # tyoprosessien ja ffmpegin kuorma loppuyhteenvetoon
    jono = collections.deque()                       # (f, saapumisaika, pakkauksen tulevaisuus (laji, data))
    lopetettu = threading.Event()                    # lahde loppui
    pysayta = threading.Event()                      # kayttaja lopettaa tai virhe
    piirto_valmis = threading.Event()                # piirtosaie on antanut kaikki kuvat
    tilasto = dict(analysoitu=0, ohitettu=0, virheita=0, piirretty=0, myohassa_max=0.0, luku_s=0.0, luku_max=0.0, pysahdyksia=0, syota_s=0.0, syota_ms=[], viive_max=0.0, puskuri_max=0.0, analyysia_odotettu_s=0.0,
                  piirto_s=0.0, purku_odotus_s=0.0, kirjoitus_odotus_s=0.0, tallennus=(kirjoittaja.nimi if kirjoittaja is not None else None),      # piirtosaikeen ajankaytto: piirto, pakkauksen odotus, tallennusjonon odotus
                  syota_cpu_s=0.0, piirto_cpu_s=0.0, kirj_s=0.0, kirj_cpu_s=0.0, kirj_n=0.0, kiri_ruutuja=0, kiri_odotus_s=0.0, video_s=0.0, ajo_s=0.0, kiinniotto_ruutuja=0, jaljessa_max=0.0)       # saikeiden prosessoriaika (verrattuna seinakelloon: odottaako saie vai laskeeko se) ja tallennussaikeen syotto kooderille
    jaettu = dict(puskuri_s=0.0, luettu_f=None, piirto_f=None, odottaa_n=0, esilataus=None)      # saikeiden valilla: esilatauspuskurin pituus (s, analyysi -> piirto); jumivahdin tilatiedot (viimeisin luettu / piirrettava ruutu jne.)

    def jumin_tila():
        """Jumivahdin raporttiin: mita jono, lukija, analyysi ja piirto tekevat (kuka odottaa ketakin)."""
        e = jaettu["esilataus"]
        return (f"analyysi: syotetty ruutu {getattr(an, 'syotetty_f', None)}, yksilollinen (viim_f) {getattr(an, 'viim_f', None)}, kopioruutuja {getattr(an, 'kopioita', None)}; "
                f"lukija: ruutu {jaettu['luettu_f']}" + (f", lahteesta luettu viimeksi {time.time() - e.t_lahde:.1f} s sitten (ruutu {e.f_lahde})" if e is not None else "") + "; "
                f"piirto: piirretty {tilasto['piirretty']} ruutua, seuraava ruutu {jaettu['piirto_f']}, jonossa {len(jono)} + odottaa {jaettu['odottaa_n']}; "
                f"esilatauspuskuri {jaettu['puskuri_s']:.1f} s; toistettava {getattr(an, 'toistettava', None)}, kiri {kiri_tila}, lahde loppui {lopetettu.is_set()}")
    if vahti is not None:
        vahti.lisalaskurit.append(lambda: tilasto["piirretty"])
        vahti.kuvaus = jumin_tila
    pitka_s = a.lataus if (a.youtube or a.url or getattr(a, "youtube_ladattu", None)) and a.esilataus > 0 else 0.0              # virta: video ladataan jatkuvasti enintaan taman verran analyysin edelle
    max_myohassa = a.max_myohassa if a.max_myohassa is not None else (0.8 if pitka_s <= 0 else min(6.0, max(0.8, a.viive - 3.0)))     # ruutu ohitetaan (ei analysoida), jos analyysi on taman verran myohassa
    piirtoa_tarvitaan = naytto is not None or kirjoittaja is not None
    pakkaus = concurrent.futures.ThreadPoolExecutor(2, thread_name_prefix="puskuri-pakkaus")     # cv2-kutsut vapauttavat GIL:n: rinnakkain analyysin kanssa
    purku = concurrent.futures.ThreadPoolExecutor(2, thread_name_prefix="puskuri-purku")
    muisti_gt = fyysinen_muisti_gt()
    puskuri_muoto = valitse_puskuri(a.puskuri, muisti_gt)                          # auto -> bgr (paljon muistia) tai yuv
    if not a.hiljaa and piirtoa_tarvitaan:
        print(f"Viivepuskuri: {puskuri_muoto}" + (f" (--puskuri auto, muistia {muisti_gt:.0f} Gt)" if a.puskuri == "auto" and muisti_gt is not None else ""), flush=True)
    D_ruutua = int(round(a.viive * fps))             # analyysi on taman verran kuvan edella
    bgr_raja, yuv_raja = puskuri_rajat(a.viive, fps, muisti_gt)
    vapaa_muisti = VapaaMuisti(hiljaa=a.hiljaa)                         # muistin loppuessa (muut ajot / ohjelmat) puskuri kevennetaan jonon pituudesta riippumatta       # muistin suoja: jonon kasvaessa (kone ei jaksa) uudet ruudut pakataan kevyemmin (bgr -> yuv -> jpeg)
    kiri_raja_s = a.kiri if pitka_s > 0 else 0.0                       # kiri vain VOD-virrassa, jossa on pitka esilatauspuskuri (YouTube / --url)
    kiri_tila = kiri_raja_s > 0 and not lahde.live and not a.ei_tahdistusta
    kiri_jono_max = max(D_ruutua + int(KIRI_JONO_MARGINAALI_S * fps), min(D_ruutua + int(a.etumatka * fps), (bgr_raja if puskuri_muoto == "bgr" else yuv_raja) - int(fps)))     # analyysin etumatka kuvaan (ruutua)
    kiinniotto_s = float(getattr(a, "kiinniotto", 0.0) or 0.0) if (piirtoa_tarvitaan and not kiri_tila) else 0.0
    kiinni_jono_max = D_ruutua + int(KIRI_JONO_MARGINAALI_S * fps) if kiinniotto_s > 0 else 0         # kiinniotto: viivepuskurissa enintaan viive + marginaali; sen yli analyysi (ja lahteen luku) odottaa kuvaa
    vastapaine = dict(s=0.0)                                            # analyysisaikeen kuvaa odottama aika yhteensa (s); Esilataus merkitsee arvon kuhunkin ruutuun (myohastymisesta vahennetaan)
    aikataulu = KuvanAikataulu(fps, kiri_raja_s) if kiri_tila else None
    if kiinniotto_s > 0 and not a.hiljaa:
        print(f"Kiinniotto: kun kone ei ehdi, kuva ja analyysi jaavat jalkeen (enintaan {kiinniotto_s:.0f} s; --kiinniotto) ja ottavat sen kiinni kevyempina hetkina; jalkeen jaanyt video odottaa "
              + ("pakattuna (muistissa enintaan %.0f Mt, loput levylla: %s)" % (PakattuVirta.MUISTIRAJA_LEVY / 2 ** 20, getattr(lahde, "levy_kansio", None) or tempfile.gettempdir())
                 if lahde.live else "lahteessa") + ", ei purettuina ruutuina muistissa", flush=True)
    if kiri_tila and not a.hiljaa:
        print(f"Kiri: analyysi etenee ilman reaaliaikaan sidontaa (etumatka kuvaan enintaan {(kiri_jono_max - D_ruutua) / fps:.0f} s); kuva etenee 1x, mutta saa kiria kun esilatauspuskurissa on vahintaan {kiri_raja_s:.0f} s "
              "videota tai lahde loppui (--kiri 0 = pois)", flush=True)

    def pakkaa(fr, muoto):
        return pakkaa_ruutu(fr, muoto, a.jpeg)

    def pura(tulevaisuus):
        return pura_ruutu(*tulevaisuus.result())

    def analyysi_saie():
        t_alku = time.time()
        f_ensin = None
        t_ensin_ajo, viim_f_luettu = time.time(), None
        t_edell = time.perf_counter()
        ohitus_kaynnissa = False
        it = None
        try:
            lahteen_puskuri = getattr(lahde, "puskuri_s", None)               # pakattu verkkovirta / tiedosto: esilatauspuskuri on lahteessa (ei purettuja ruutuja muistissa)
            it = esilataus(lahde.ruudut(), a.esilataus, pitka_s, fps, lahteen_puskuri if (pitka_s > 0 and lahteen_puskuri is not None and lahteen_puskuri() is not None) else None,
                           kello=lambda: vastapaine["s"])
            kiinni = dict(yli=False, t_ilm=0.0, ilmoitettu=False)       # kiinniotto: yli rajan (analyysi ohitetaan), viimeisin tilarivi, onko jalkeen jaamisesta ilmoitettu
            jaettu["esilataus"] = it
            while True:
                t_luku0 = time.perf_counter()
                try:
                    f, fr = next(it)
                except StopIteration:
                    break
                dt_luku = time.perf_counter() - t_luku0
                tilasto["luku_s"] += dt_luku
                tilasto["luku_max"] = max(tilasto["luku_max"], dt_luku)
                if dt_luku > 0.25:
                    tilasto["pysahdyksia"] += 1                      # lahde (verkko / dekoodaus) viipyi: kone ei ehka ole hidas vaan virta takkuaa
                if pysayta.is_set():
                    break
                if a.debug_viive and f_ensin is not None and time.perf_counter() - t_edell > 0.2:
                    print(f"  [debug] ruutujen valissa {1e3 * (time.perf_counter() - t_edell):.0f} ms ennen ruutua {f} ({f / fps:.1f} s)", flush=True)
                t_edell = time.perf_counter()
                if f_ensin is None:
                    f_ensin = f
                    t_alku = t_ensin_ajo = time.time()                # tahdistuksen alku: ensimmaisen ruudun saapuminen (kaynnistyksen viive ei ole myohastymista)
                viim_f_luettu = f
                jaettu["luettu_f"] = f
                jaettu["puskuri_s"] = it.pituus_s
                tilasto["puskuri_max"] = max(tilasto["puskuri_max"], it.pituus_s)
                if kiinni_jono_max:                                       # kiinniotto: kuva jaljessa -> analyysi ja lahteen luku odottavat sita; jalkeen jaanyt video odottaa lahteessa pakattuna
                    t_vp = time.time()
                    while len(jono) >= kiinni_jono_max and not (pysayta.is_set() or piirto_valmis.is_set()):
                        an.keraa_taustatulokset()
                        time.sleep(0.005)
                        t = time.time()
                        vastapaine["s"] += t - t_vp
                        t_vp = t
                        jaettu["puskuri_s"] = it.pituus_s
                if kiri_tila:                                             # VOD-virta (kiri): analyysi ei odota reaaliaikaa vaan etenee niin nopeasti kuin ehtii; kuvan aikataulu on piirtosaikeella.
                    while piirtoa_tarvitaan and len(jono) >= kiri_jono_max and not (pysayta.is_set() or piirto_valmis.is_set()):
                        an.keraa_taustatulokset()                         # kuva voi odottaa valmista estimaattia / kierron tulosta (kiri_odotus_raja): keratään ne tassa, ei vasta seuraavan ruudun syotossa
                        time.sleep(0.005)                                 # vastapaine: etumatka kuvaan on rajattu (viivepuskurin muisti), joten odotetaan kunnes kuva on kuluttanut jonoa
                        jaettu["puskuri_s"] = it.pituus_s                 # (lukija taydentaa esilatauspuskuria odotuksen aikana: kuvan aikataulu tarvitsee tuoreen arvon)
                    erapaiva = time.time()
                    myohassa = 0.0
                elif not lahde.live and not a.ei_tahdistusta:         # tiedosto / VOD-virta ilman kiria: tahdistus kuin live-virrassa
                    erapaiva = t_alku + (f - f_ensin) / fps               # ruudun oma aika (hetki, jolloin se olisi reaaliajassa)
                    odotus = erapaiva - time.time()
                    if odotus > 0:
                        time.sleep(odotus)
                    myohassa = -odotus
                elif lahde.live:                                       # live: ruutu on myohassa sen verran kuin se on odottanut puskurissa (ei kuvan odottamista: kiinniotto)
                    erapaiva = it.t_luettu
                    myohassa = max(0.0, time.time() - erapaiva - (vastapaine["s"] - it.k_luettu))
                else:
                    erapaiva = time.time()
                    myohassa = 0.0
                if kiinniotto_s > 0:
                    jaljessa = it.pituus_s if lahde.live else (max(0.0, time.time() - erapaiva) if not a.ei_tahdistusta else 0.0)
                    tilasto["jaljessa_max"] = max(tilasto["jaljessa_max"], jaljessa)
                    if lahde.live:                                     # live: jalkeen jaanyt osa yli rajan -> analyysi ohitetaan (kuva ja tallenne jatkuvat), kunnes jaljessa ollaan alle KIINNIOTTO_PALUU * raja
                        yli = jaljessa >= kiinniotto_s or (kiinni["yli"] and jaljessa >= KIINNIOTTO_PALUU * kiinniotto_s)
                        if yli != kiinni["yli"] and not a.hiljaa:
                            print(f"Kiinniotto: jaljessa {jaljessa:.0f} s, " + ("yli rajan (--kiinniotto): ruutuja ohitetaan analyysista, kunnes jaljessa alle %.0f s" % (KIINNIOTTO_PALUU * kiinniotto_s)
                                                                             if yli else "analyysi jatkuu kaikilla ruuduilla"), file=sys.stderr, flush=True)
                        kiinni["yli"] = yli
                    if not a.hiljaa:
                        nyt_k = time.time()
                        if jaljessa >= KIINNIOTTO_ILMOITUS_S and nyt_k - kiinni["t_ilm"] >= TILARIVI_VALI_S:
                            v = getattr(lahde, "virta", None)
                            print(f"[{nyt_k - t_ajo:6.0f} s] kiinniotto: jaljessa {jaljessa:.0f} s (enimmillaan {tilasto['jaljessa_max']:.0f} s); jalkeen jaanyt video odottaa "
                                  + (f"pakattuna: muistissa {v.muisti_mt():.0f} Mt, levylla {v.levy_mt():.0f} Mt" if v is not None else "lahteessa")
                                  + f"; analyysi odottanut kuvaa yhteensa {vastapaine['s']:.0f} s", file=sys.stderr, flush=True)
                            kiinni["t_ilm"], kiinni["ilmoitettu"] = nyt_k, True
                        elif kiinni["ilmoitettu"] and jaljessa < KIINNIOTTO_KIINNI_S:
                            print(f"[{nyt_k - t_ajo:6.0f} s] kiinniotto: saatiin kiinni (jaljessa enimmillaan {tilasto['jaljessa_max']:.0f} s)", file=sys.stderr, flush=True)
                            kiinni["ilmoitettu"], kiinni["t_ilm"] = False, 0.0
                if piirtoa_tarvitaan:
                    jono.append((f, time.time(), pakkaus.submit(pakkaa, fr, puskurin_muoto(puskuri_muoto, len(jono), bgr_raja, yuv_raja, vapaa_muisti.gt())), erapaiva))
                aloitus_tarkista(naytto, an, fps, kirjaaja)
                if (myohassa > max_myohassa or kiinni["yli"]) and not an.toistettava:     # analyysi myohassa: ruutu nakyy tulosteessa, mutta sita ei analysoida (toistettavassa ajossa analysoidaan kaikki ruudut ja kuva odottaa)
                    tilasto["ohitettu"] += 1
                    if a.debug_viive and not ohitus_kaynnissa:
                        print(f"  [debug] ohitus alkaa: ruutu {f} ({f / fps:.1f} s), myohassa {myohassa:.2f} s", flush=True)
                    ohitus_kaynnissa = True
                    an.ohita()
                    continue
                if ohitus_kaynnissa and a.debug_viive:
                    print(f"  [debug] ohitus loppuu: ruutu {f} ({f / fps:.1f} s), myohassa {myohassa:.2f} s", flush=True)
                ohitus_kaynnissa = False
                try:
                    t_syota, c_syota = time.perf_counter(), time.thread_time()
                    an.syota(f, fr)
                    dt_syota = time.perf_counter() - t_syota
                    tilasto["syota_cpu_s"] += time.thread_time() - c_syota
                    tilasto["syota_s"] += dt_syota
                    tilasto["syota_ms"].append(1e3 * dt_syota)
                    tilasto["analysoitu"] += 1
                    kirjaaja.paivita(an)
                    if a.debug_viive and time.perf_counter() - t_syota > 0.12:
                        print(f"  [debug] hidas analyysi: ruutu {f} ({f / fps:.1f} s) {1e3 * (time.perf_counter() - t_syota):.0f} ms, myohassa {myohassa:.2f} s", flush=True)
                except Exception:                                   # yksittainen virhe ei saa pysayttaa lahdetta ja tulostetta
                    tilasto["virheita"] += 1
                    if tilasto["virheita"] <= 3:
                        print("Analyysivirhe (ruutu %d), jatketaan:" % f, file=sys.stderr)
                        traceback.print_exc()
        except Exception:
            print("Lahteen luku keskeytyi:", file=sys.stderr)
            traceback.print_exc()
        finally:
            if it is not None:
                it.sulje()
            if f_ensin is not None and viim_f_luettu is not None:
                tilasto["video_s"] = (viim_f_luettu - f_ensin + 1) / fps          # analyysin eteneminen: videota / seinakelloa (kiri nostaa yli 1:n)
                tilasto["ajo_s"] = time.time() - t_ensin_ajo
            lopetettu.set()
        # lahde loppui: taustatyot (B, estimaatit, kierre, kaukopaa) etenevat kunnes tuloste on piirretty
        try:
            raja = time.time() + 120.0
            while not pysayta.is_set() and not piirto_valmis.is_set() and time.time() < raja:
                an.odota()
                kirjaaja.paivita(an)
                time.sleep(0.05)
        except Exception:
            traceback.print_exc()

    def piirto_saie():
        odottaa = collections.deque()                # (f, erapaiva, purkutehtava)
        reaaliaika_haluttu = getattr(naytto, "reaaliaika_haluttu", None)   # selainnakyma (WebNaytto): katsoja on valinnut lisaviiveen -> kuvan pitaa edeta oikealla nopeudella (kiri tauolle)
        reaaliaika_ed = False
        piirtovirhe = []
        varoitettu = False
        t_silmukka = time.time()
        t_tila, edellinen = time.time(), tilasto_otos(tilasto)           # viive-tilarivi: viimeisin tulostus ja silloinen tilasto
        kuorma = KoneenKuorma(saikeet_kuorma)                            # koko koneen ja tamän ohjelman prosessorinkaytto (saie saikeelta) tilariveille
        t_viivat = None                                                  # kiri: hetki, jolloin jonon ensimmainen kuva alkoi odottaa lopullista viivaestimaattia
        f_etenema, t_etenema, ohitus_ilmoitettu = None, time.time(), False       # analyysin eteneminen ja sen viimeisin muutos (turvaverkko: kuva ei odota analyysia ikuisesti)
        try:
            while not pysayta.is_set():
                nyt = time.time()
                dt_silmukka, t_silmukka = nyt - t_silmukka, nyt
                kiinni_kiri = (bool(kiinni_jono_max) and len(jono) + len(odottaa) >= kiinni_jono_max - 2                 # kiinniotto: viivepuskuri taynna (analyysi odottaa kuvaa) -> kuva etenee niin nopeasti kuin ehtii
                               and not (reaaliaika_haluttu is not None and reaaliaika_haluttu()))                           # (ei, kun selaimessa on lisaviive: kuva 1x kuten kirissa)
                while jono and len(odottaa) < 6 and (kiri_tila or kiinni_kiri or jono[0][1] + a.viive - nyt < 0.4):       # purku etukateen (rinnakkain)
                    f, t_s, tulevaisuus, erapaiva_ruutu = jono.popleft()
                    odottaa.append((f, t_s + a.viive, purku.submit(pura, tulevaisuus), erapaiva_ruutu))
                nayta, sprintti, aikataulu_ok, analyysi_ok = False, False, False, True
                jaettu["odottaa_n"] = len(odottaa)
                if odottaa:
                    f0 = odottaa[0][0]
                    jaettu["piirto_f"] = f0
                    viim_f = analyysin_etenema(an)                      # (ei Analyysi.viim_f: se ei etene kopioruutujen aikana, ks. analyysin_etenema)
                    if kiri_tila:                                      # kiri: kuvalla oma aikataulu (1x tasaisesti; kiri vain kun esilatauspuskurissa >= raja s tai lahde loppui, eika selaimessa ole lisaviivetta)
                        reaaliaika = bool(reaaliaika_haluttu()) if reaaliaika_haluttu is not None else False
                        if reaaliaika != reaaliaika_ed:
                            reaaliaika_ed = reaaliaika
                            if not a.hiljaa:
                                print("Selaimessa on lisaviive kaytossa: kiri tauolla, kuva etenee reaaliajassa (analyysi hidastuu samalla reaaliaikaiseksi)" if reaaliaika
                                      else "Selaimen lisaviive pois kaytosta: kiri sallittu", flush=True)
                        erapaiva_nyt, sprintti = aikataulu.aika(f0, nyt, jaettu["puskuri_s"], odottaa[0][1], lopetettu.is_set(), reaaliaika=reaaliaika)
                    else:
                        erapaiva_nyt = odottaa[0][1]
                        if kiinni_kiri and erapaiva_nyt > nyt:          # kiinniotto: analyysi on jo viiveen + marginaalin edella, joten kuvan ei tarvitse odottaa omaa aikaansa
                            erapaiva_nyt, sprintti = nyt, True
                    aikataulu_ok = erapaiva_nyt <= nyt
                    analyysi_ok = not an.toistettava or lopetettu.is_set() or viim_f >= f0 + D_ruutua - 3          # toistettavassa ajossa kuva odottaa analyysia (piirrokset tulevat analyysista)
                    if analyysi_ok or viim_f != f_etenema:             # analyysi etenee (tai sita ei odoteta): odotuksen kello alkaa alusta
                        f_etenema, t_etenema, ohitus_ilmoitettu = viim_f, nyt, False
                    elif nyt - t_etenema > ANALYYSI_ODOTUS_MAX_S:      # turvaverkko: analyysi ei ole edennyt ANALYYSI_ODOTUS_MAX_S sekuntiin (lukko tai jumittunut lahde): kuva jatkuu odottamatta
                        analyysi_ok = True
                        if not ohitus_ilmoitettu:
                            ohitus_ilmoitettu = True
                            print(f"Huom: analyysi ei ole edennyt {nyt - t_etenema:.0f} s (ruutu {viim_f}; kuva odottaisi ruutua {f0 + D_ruutua - 3}): kuva jatkuu odottamatta. Lahde jumissa vai lukko? Ks. Jumivahti-raportti.",
                                  file=sys.stderr, flush=True)
                    nayta = aikataulu_ok and analyysi_ok
                    odotus_raja = kiri_odotus_raja(an, f0) if (nayta and sprintti) else None      # kirissa analyysi ja kuva etenevat reaaliaikaa nopeammin: taustaprosessin laskema tulos voi olla vasta tulossa -- odotetaan se (rajatusti)
                    if odotus_raja is not None:
                        t_viivat = nyt if t_viivat is None else t_viivat
                        if nyt - t_viivat < odotus_raja:
                            nayta = False
                            tilasto["kiri_odotus_s"] += dt_silmukka
                    elif nayta:
                        t_viivat = None
                if nayta:
                    f, erapaiva, tehtava, erapaiva_ruutu = odottaa.popleft()
                    if sprintti:
                        tilasto["kiri_ruutuja" if kiri_tila else "kiinniotto_ruutuja"] += 1
                    t_a = time.perf_counter()
                    kuva = tehtava.result()
                    tilasto["purku_odotus_s"] += time.perf_counter() - t_a
                    if kiri_tila:                                  # kiri: kuvan oma aika tulee aikataulusta (kirissa nyt: ei myohassa)
                        myohassa = max(0.0, nyt - erapaiva_nyt)
                        piirtaja.viive_nyt = myohassa
                    else:
                        myohassa = nyt - erapaiva
                        piirtaja.viive_nyt = max(0.0, time.time() - (erapaiva_ruutu + a.viive))      # kuinka paljon myohemmin kuva nakyy kuin sen oma aika + viive (analyysin ja piirron myohastyminen)
                    piirtaja.puskuri_s = jaettu["puskuri_s"] if pitka_s > 0 else None
                    tilasto["viive_max"] = max(tilasto["viive_max"], piirtaja.viive_nyt)
                    tilasto["myohassa_max"] = max(tilasto["myohassa_max"], myohassa)
                    if myohassa > 3.0 and not varoitettu:
                        varoitettu = True
                        print(viive_varoitus(myohassa, tilasto, an, fps), file=sys.stderr)
                    t_a, c_a = time.perf_counter(), time.thread_time()
                    try:
                        npi_kuva = piirtaja.piirra(kuva, f, an)
                    except Exception:                               # piirtovirhe: nayta ruutu ilman (loppuun asti piirrettyja) piirroksia
                        npi_kuva = kuva
                        if not piirtovirhe:
                            print("Piirtovirhe, jatketaan ilman piirroksia:", file=sys.stderr)
                            traceback.print_exc()
                            piirtovirhe.append(1)
                    tilasto["piirto_s"] += time.perf_counter() - t_a
                    tilasto["piirto_cpu_s"] += time.thread_time() - c_a
                    if naytto is not None:
                        naytto.anna(npi_kuva, f / fps)                 # ikkuna ensin: tallennusjonon odotus ei viivasta jo valmista kuvaa; f / fps = kuvan aika videossa (selaimen syotteen aikaleima)
                    if kirjoittaja is not None:
                        t_a = time.perf_counter()
                        kirjoittaja.kirjoita(npi_kuva)                 # (blokkaa, kun tallennusjono on taynna: kooderi ei ehdi)
                        if naytto is not None:
                            naytto.hls_kuva(f / fps)                   # HLS-kuvan n video-aika (selaimen Aloitus kelatusta kohdasta)
                        tilasto["kirjoitus_odotus_s"] += time.perf_counter() - t_a
                        tilasto["kirj_s"], tilasto["kirj_cpu_s"], tilasto["kirj_n"] = kirjoittaja.kirjoitus_s, kirjoittaja.kirjoitus_cpu_s, float(kirjoittaja.n)
                    tilasto["piirretty"] += 1
                    if not a.hiljaa and piirtaja.viive_nyt > 1.0 and time.time() - t_tila >= TILARIVI_VALI_S:
                        print(viive_tilarivi(time.time() - t_ajo, piirtaja.viive_nyt, tilasto, edellinen, (kirjoittaja.jonossa(), kirjoittaja.jono_koko) if kirjoittaja is not None else None, jaettu["puskuri_s"] if pitka_s > 0 else None,
                                             kuorma.erittely()), file=sys.stderr, flush=True)
                        t_tila, edellinen = time.time(), tilasto_otos(tilasto)
                    continue
                if odottaa and aikataulu_ok and not analyysi_ok:
                    tilasto["analyysia_odotettu_s"] += dt_silmukka                # kuva olisi esitettavissa, mutta analyysi ei ole viela ehtinyt mukaan
                if lopetettu.is_set() and not jono and not odottaa:
                    break
                time.sleep(0.002)
        except Exception:
            print("Piirtosaie keskeytyi:", file=sys.stderr)
            traceback.print_exc()
        finally:
            piirto_valmis.set()

    def ilmoitus():
        """Puskurointi-ilmoitus ennen ensimmaista kuvaa."""
        try:
            jaljella = max(0.0, jono[0][1] + a.viive - time.time())
        except IndexError:
            return None
        kuva = np.zeros((RUUTU_H, RUUTU_W, 3), np.uint8)
        cv2.putText(kuva, f"Puskuroidaan {jaljella:.1f} s (kuva tulee {a.viive:.0f} s viiveella)", (120, RUUTU_H // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 2, cv2.LINE_AA)
        return kuva

    s1 = threading.Thread(target=analyysi_saie, name="analyysi", daemon=True)
    s2 = threading.Thread(target=piirto_saie, name="piirto", daemon=True)
    if not piirtoa_tarvitaan:
        piirto_valmis.set()
    try:
        s1.start()
        if piirtoa_tarvitaan:
            s2.start()
        if naytto is not None:
            naytto.paasilmukka(pysayta, lambda: piirto_valmis.is_set() and not s2.is_alive(), ilmoitus)
        else:
            while (s2.is_alive() if piirtoa_tarvitaan else s1.is_alive()):
                time.sleep(0.1)
    except KeyboardInterrupt:
        print("Keskeytetty (Ctrl-C), viimeistellaan ...", file=sys.stderr)
    finally:
        pysayta.set()
        s1.join(timeout=10.0)
        if piirtoa_tarvitaan:
            s2.join(timeout=10.0)
        pakkaus.shutdown(wait=False, cancel_futures=True)
        purku.shutdown(wait=False, cancel_futures=True)
        if vahti is not None:
            vahti.vaihe("analyysin viimeistely (taustatyot)")
        an.viimeistele()
        kirjaaja.paivita(an, lopuksi=True)
        kirjaaja.loppuyhteenveto(an)
        if not a.hiljaa and tilasto["syota_ms"]:
            ms = np.array(tilasto["syota_ms"])
            kesto = max(len(ms) / max(fps, 1.0), 1e-9)
            print(f"ajankaytto: analyysi {tilasto['syota_s']:.0f} s (ruudulta keskim. {ms.mean():.1f} ms, p95 {np.percentile(ms, 95):.1f}, max {ms.max():.0f}; reaaliaikaan riittaa alle {1e3 / max(fps, 1.0):.0f} ms), "
                  f"lahteen luku {tilasto['luku_s']:.0f} s (pisin {tilasto['luku_max']:.2f} s, yli 0,25 s: {tilasto['pysahdyksia']} kertaa); analyysin osuus videon kestosta {100.0 * tilasto['syota_s'] / kesto:.0f} %", flush=True)
            osat = sorted(an.aika.items(), key=lambda kv_: -kv_[1])
            print("  analyysin vaiheet: " + ", ".join(f"{k} {1e3 * v / len(ms):.1f} ms/ruutu" for k, v in osat), flush=True)
        if not a.hiljaa and kiri_tila and tilasto["analysoitu"] > 0 and tilasto["ajo_s"] > 0:
            print(f"kiri (esilatauspuskuri >= {kiri_raja_s:.0f} s): kuva eteni etuajassa {tilasto['kiri_ruutuja']} / {tilasto['piirretty']} ruudulla ({100.0 * tilasto['kiri_ruutuja'] / max(tilasto['piirretty'], 1):.0f} %), muuten 1x; "
                  f"analyysi eteni {tilasto['video_s'] / tilasto['ajo_s']:.2f}x reaaliajasta (videota {tilasto['video_s']:.0f} s, ajoa {tilasto['ajo_s']:.0f} s)"
                  + (f"; kuva odotti lopullisia viivoja ja kierteen laskentaa {tilasto['kiri_odotus_s']:.1f} s" if tilasto["kiri_odotus_s"] > 0.05 else ""), flush=True)
        if not a.hiljaa and kiinniotto_s > 0 and (tilasto["jaljessa_max"] >= 1.0 or vastapaine["s"] > 0.5):
            v = getattr(lahde, "virta", None)
            print(f"kiinniotto: jaljessa enimmillaan {tilasto['jaljessa_max']:.0f} s; analyysi odotti kuvaa {vastapaine['s']:.0f} s; kuva eteni etuajassa (kiinni) {tilasto['kiinniotto_ruutuja']} ruudulla"
                  + (f"; pakattua videota levylla enimmillaan {v._palat.levy_max / 2 ** 20:.0f} Mt" if v is not None and v._palat.levy_max > 0 else "")
                  + (f"; levypuskuri ei kaytossa ({v._palat.levyvirhe})" if v is not None and v._palat.levyvirhe else ""), flush=True)
        if not a.hiljaa:
            print("prosessorinkaytto koko ajon ajan: " + "; ".join(x for x in (kuorma_ajo.erittely(tuore=True), tyo_kuorma.teksti()) if x), flush=True)
            if kuorma_ajo.natiivit >= NATIIVIT_VIHJE_YDINTA:
                print(f"  Natiivit saikeet (FFmpegin dekoodaus, OpenCV:n pooli, kirjastot) vievat {kuorma_ajo.natiivit:.1f} ydinta: kokeile --dekoodaus-saikeet 2 (videon dekoodaus)"
                      + ("" if cv2.getNumThreads() <= 1 else " ja --cv-saikeet 1 (OpenCV:n oma rinnakkaisuus)") + " ja vertaa 'analyysi eteni' -lukuun.", flush=True)
        saikeet_kuorma.sulje()
        if not a.hiljaa and (pitka_s > 0 or tilasto["viive_max"] > 0.5):
            print(f"viive: suurin myohastyminen {tilasto['viive_max']:.1f} s" + (f"; esilatauspuskuri enintaan {tilasto['puskuri_max']:.0f} s (tavoite {pitka_s:.0f} s)" if pitka_s > 0 else ""), flush=True)
            if tilasto["viive_max"] > 1.0:
                print("  koko ajalta: " + viive_erittely(tilasto, tilasto_otos(dict()), (kirjoittaja.jonossa(), kirjoittaja.jono_koko) if kirjoittaja is not None else None, None), flush=True)
        if not a.hiljaa:
            print(f"analysoitu {tilasto['analysoitu']} ruutua, ohitettu (myohassa) {tilasto['ohitettu']}, virheita {tilasto['virheita']}; piirretty {tilasto['piirretty']} ruutua"
                  + (f", ikkunassa {naytto.n_nayt}" if naytto is not None else "") + f", suurin viive piirrossa {tilasto['myohassa_max']:.1f} s", flush=True)


BGR_PUSKURI_MIN_GT = 14                              # --puskuri auto: raaka BGR-puskuri (ei muunnoksia) kun fyysista muistia on vahintaan tama (Gt); nimellisesti 16 Gt:n kone ilmoittaa 14,9-15,9 Gt (laitteisto varaa osan)


def fyysinen_muisti_gt():
    """Koneen fyysinen muisti (Gt) tai None, jos sita ei saada selville (Windows: GlobalMemoryStatusEx; Linux: sysconf, kontissa korkeintaan kontin muistiraja)."""
    try:
        if os.name == "nt":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong), ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MEMORYSTATUSEX()
            m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return m.ullTotalPhys / 2 ** 30
            return None
        return ny.muisti_gt()                                # Linux: koneen muisti, korkeintaan kontin muistiraja (cgroup; netti_ymparisto.py)
    except Exception:
        return None


def valitse_puskuri(pyydetty, muisti_gt):
    """Viivepuskurin muoto: pyydetty (yuv / jpeg / bgr) sellaisenaan; auto = yuv (3,1 Mt / ruutu: puolet bgr:n muistista; pakkaus + purku ~3 ms / ruutu omissa saikeissaan). Netti_01_02:ssa
    auto oli bgr, kun muistia oli vahintaan BGR_PUSKURI_MIN_GT Gt; yuv:n ansiosta samaan muistiin mahtuu useampi rinnakkainen ajo (muisti_gt ei enaa vaikuta valintaan)."""
    if pyydetty != "auto":
        return pyydetty
    return "yuv"


def pakkaa_ruutu(fr, muoto, jpeg_laatu=92):
    """Viivepuskurin ruutu: (muoto, data). bgr = ruutu sellaisenaan (ei muunnoksia; kopio tehdaan vasta puretaessa), jpeg, yuv = YUV 4:2:0."""
    if muoto == "bgr":
        return "bgr", fr
    if muoto == "jpeg":
        return "jpeg", cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_laatu)])[1]
    return "yuv", cv2.cvtColor(fr, cv2.COLOR_BGR2YUV_I420)


def pura_ruutu(laji, data):
    """pakkaa_ruutu:n vastakohta: BGR-ruutu. bgr: kopio (~1 ms purkusaikeessa), koska piirto muokkaa ruutua paikallaan, eika se saa koskaan muuttaa ruutua, jonka analyysi voi viela lukea
    (hyvin pieni --viive tai myohassa oleva analyysi live-virrassa)."""
    if laji == "bgr":
        return data.copy()
    if laji == "jpeg":
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    return cv2.cvtColor(data, cv2.COLOR_YUV2BGR_I420)


KIINNIOTTO_OLETUS_S = 300.0                          # --kiinniotto: kuva ja analyysi saavat jaada jalkeen enintaan taman verran (s); live-virrassa sen yli analyysi ohittaa ruutuja
KIINNIOTTO_VARA_S = 60.0                              # live-virran pakattu puskuri saa kasvaa kiinniottorajan yli taman verran (ohitus ehtii alkaa ennen kuin virran luku pysahtyy)
KIINNIOTTO_PALUU = 0.9                                # ohitus loppuu, kun jaljessa ollaan alle taman osuuden rajasta
KIINNIOTTO_ILMOITUS_S = 5.0                           # kiinniotto-tilarivi lokiin (TILARIVI_VALI_S valein), kun jaljessa ollaan vahintaan taman verran (s)
KIINNIOTTO_KIINNI_S = 2.0                             # ... ja "saatiin kiinni", kun jaljessa ollaan taas alle taman verran
KIRI_JONO_MARGINAALI_S = 2.0                          # kiri: analyysi saa olla kuvaa edella vahintaan viive + tama (s) ennen kuin se jaa odottamaan kuvaa
KIRI_VIIVAT_ODOTUS_S = 3.0                           # kiri: kuva odottaa lopullista viivaestimaattia enintaan taman ajan (s)
KIRI_KIERRE_ODOTUS_S = 8.0                           # kiri: kuva odottaa heittopaan kierron laskentaa (tavallisesti 2-5 s) enintaan taman ajan (s), jotta Kierre-rivilla on alustava luku heti paneelin ilmestyessa


def kiri_odotus_raja(an, f0):
    """Kirissa kuvan ruutu f0 odottaa taustaprosessien tulosta rajatusti: enintaan KIRI_KIERRE_ODOTUS_S, jos viimeisimman heiton kierron tulos on tulossa (Analyysi.kierre_kesken: lopullinen estimaatti
    ja kierron laskenta kesken; kattaa myos viivaestimaatin odotuksen), muuten enintaan KIRI_VIIVAT_ODOTUS_S, jos jonkin heiton lopullinen viivaestimaatti on vasta tulossa
    (Analyysi.viivat_kesken). None, jos ei odoteta. Kirin nopeudella (jopa useita x reaaliaika) laskennan seinakelloviive venyy videosekunneiksi: ilman odotusta paneelin Kierre-rivi on
    `? mitataan` lahes koko heiton ajan ja luku tulee vasta kaukopaassa."""
    if an.kierre_kesken(f0):
        return KIRI_KIERRE_ODOTUS_S
    if an.viivat_kesken(f0):
        return KIRI_VIIVAT_ODOTUS_S
    return None


ANALYYSI_ODOTUS_MAX_S = 20.0                          # toistettava ajo: kuva odottaa analyysia enintaan taman ajan (s) ilman analyysin etenemista; sen jalkeen kuva jatkuu (turvaverkko: ei lukkiutumista)
JUMIVAHTI_OLETUS_S = 60.0                             # --jumivahti: ajo ei ole edennyt taman ajan (s) -> tila ja saikeiden pinot lokiin (uudelleen 5x, 15x ja 60x ajan jalkeen)
JUMIVAHTI_JOUTILAAT = {("thread.py", "_worker"), ("queues.py", "_feed"), ("process.py", "wait_result_broken_or_wakeup")}       # laskentapoolien joutilaat saikeet: ei kiinnosta jumiraportissa


def analyysin_etenema(an):
    """Analyysin eteneminen kuvalle: viimeisin analyysille syotetty ruutu, myos kopioruutu (Analyysi.syotetty_f). Analyysi.viim_f ei kelpaa: se paivittyy vain yksilollisista ruuduista, joten
    pitkan kopioruutujonon (hiljainen tauko, pysaytetty kuva: ruudut ovat toistensa kopioita) ajaksi se jaa jalkeen. Toistettavassa ajossa kuva odottaa analyysia (viim_f >= f0 + viive - 3), ja
    kirissa analyysi taas odottaa vastapaineessa kuvaa (etumatka kuvaan on rajattu): jos analyysin etenemisena kaytetaan viim_f:aa, kopioruutujono pidempi kuin etumatkan ja viiveen
    ero lukitsee molemmat (YouTube-ajo jumittui nain taukoon heittojen 64 ja 65 valilla: 520 kopioruudun jono, 'Ajo kaynnissa', ei virheilmoitusta)."""
    f = getattr(an, "syotetty_f", None)
    if f is None:
        f = getattr(an, "viim_f", None)
    return f or 0


def saikeiden_pinot(syvyys=4, ohita=()):
    """Kaikkien saikeiden pinot riveina (jumivahti): '[saie] tiedosto:rivi funktio < kutsuja ...', sisin kehys ensin. Laskentapoolien joutilaat saikeet jatetaan pois."""
    nimet = {t.ident: t.name for t in threading.enumerate()}
    rivit = []
    for tid, kehys in sys._current_frames().items():
        if tid in ohita:
            continue
        pino = traceback.extract_stack(kehys)
        if not pino or any((os.path.basename(k.filename), k.name) in JUMIVAHTI_JOUTILAAT for k in pino[-3:]):
            continue
        rivit.append(f"  [{nimet.get(tid, tid)}] " + " < ".join(f"{os.path.basename(k.filename)}:{k.lineno} {k.name}" for k in reversed(pino[-syvyys:])))
    return rivit


class Jumivahti:
    """Jumivahti: oma saie, joka kirjoittaa lokiin (stderr: konsoli, docker logs ja selaimen loki) ajon tilan ja kaikkien saikeiden pinot, kun ajo ei ole edennyt raja_s sekuntiin
    (uudelleen 5x, 15x ja 60x ajan jalkeen). Hiljainen jumi (palvelimella 'Ajo kaynnissa', ei virheilmoitusta, ei prosessorinkayttoa) saadaan nain diagnosoitavaksi: pinot kertovat, mita
    kukin saie odottaa. Ajon eteneminen = laskuri() (analysoidut ruudut) + lisalaskurit (esim. piirretyt ruudut) + vaiheen vaihtuminen (vaihe(): lopetuksen vaiheet ovat pitkia).
    kuvaus(): ajon tila tekstina (jonojen pituudet jne.). Vahti vain lukee tilaa: se ei puutu ajoon."""
    KERTOIMET = (1.0, 5.0, 15.0, 60.0)

    def __init__(self, laskuri, raja_s=JUMIVAHTI_OLETUS_S, tulosta=None, vali_s=1.0, kello=time.time):
        self.laskuri, self.raja_s, self.vali_s, self.kello = laskuri, float(raja_s), float(vali_s), kello
        self.tulosta = tulosta if tulosta is not None else (lambda teksti: print(teksti, file=sys.stderr, flush=True))
        self.kuvaus = None
        self.lisalaskurit = []
        self.raportteja = 0
        self._vaihe, self._vaihe_n = "ajo", 0
        self._edell, self._t_edennyt, self._seuraava = None, self.kello(), 0
        self._seis = threading.Event()
        self._saie = None

    def vaihe(self, nimi):
        """Ajon vaihe raporttiin; vaiheen vaihtuminen on etenemista."""
        self._vaihe, self._vaihe_n = nimi, self._vaihe_n + 1

    def _merkki(self):
        try:
            return (self.laskuri(), tuple(laskuri() for laskuri in self.lisalaskurit), self._vaihe_n)
        except Exception:
            return object()                                   # tilaa ei voi lukea (alustus / lopetus): ei raportoida

    def tarkista(self, nyt=None):
        """Yksi vartiointikierros: tulostaa raportin, kun ajo ei ole edennyt seuraavaan rajaan mennessa. Palauttaa tulostetun tekstin tai None."""
        nyt = self.kello() if nyt is None else nyt
        merkki = self._merkki()
        if self._edell is None or merkki != self._edell:
            self._edell, self._t_edennyt, self._seuraava = merkki, nyt, 0
            return None
        ika = nyt - self._t_edennyt
        if self._seuraava < len(self.KERTOIMET) and ika >= self.raja_s * self.KERTOIMET[self._seuraava]:
            self._seuraava += 1
            self.raportteja += 1
            teksti = self.raportti(ika)
            self.tulosta(teksti)
            return teksti
        return None

    def raportti(self, ika):
        rivit = [f"Jumivahti: ajo ei ole edennyt {ika:.0f} s (vaihe: {self._vaihe})."]
        if self._vaihe != "ajo":
            rivit.append("Lopetuksen vaihe voi olla hidas (iso tallenne, aanen lataus): jos ajo paattyy itsestaan, tama on normaalia.")
        if self.kuvaus is not None:
            try:
                rivit.append("Tila: " + self.kuvaus())
            except Exception as e:
                rivit.append(f"Tilan luku epaonnistui: {e!r}")
        rivit.append("Saikeiden pinot (sisin kehys ensin):")
        rivit += saikeiden_pinot(ohita=(self._saie.ident,) if self._saie is not None else ())
        return "\n".join(rivit)

    def _silmukka(self):
        while not self._seis.wait(self.vali_s):
            try:
                self.tarkista()
            except Exception:
                traceback.print_exc()

    def kaynnista(self):
        if self.raja_s > 0 and self._saie is None:
            self._saie = threading.Thread(target=self._silmukka, name="jumivahti", daemon=True)
            self._saie.start()
        return self

    def sulje(self):
        self._seis.set()


class KuvanAikataulu:
    """VOD-virran (YouTube-nauhoitus; kiri) kuvan aikataulu. Analyysi etenee ilman tahdistusta niin nopeasti kuin ehtii (ja dataa on), mutta kuva etenee reaaliajassa (1x, tasaisesti ilman hyppyja)
    paitsi kun esilatauspuskurissa on vahintaan raja_s sekuntia videota (olemme jaljessa tai kyse on nauhoituksesta, joka halutaan ajaa nopeasti lapi) tai lahde on loppunut: silloin kuva saa kiria
    (ei aikataulua; tahdin maaraa analyysi, piirto ja tallennus). Kirin paattyessa 1x-aika jatkuu siita (ankkuri siirtyy), ja myohassa oleva kuva naytetaan heti kuten ennenkin.
    Kiri voidaan myos estaa (aika: reaaliaika = True): selaimen katsoja on valinnut lisaviiveen (netti_web.WebNaytto.reaaliaika_haluttu), joten kuvan pitaa edeta oikealla nopeudella, ettei
    lisaviiveen toisto kulje kirin vauhtia; este koskee myos lahteen loppumista (loppu kuva toistetaan 1x). Analyysi hidastuu silloin kuvan vastapaineesta reaaliaikaiseksi.
    Ankkuri: ensimmaisen kuvan oma aika (jonoon tulo + viive)."""

    def __init__(self, fps, raja_s, hystereesi_s=1.0):
        self.fps, self.raja_s, self.hystereesi_s = float(fps), float(raja_s), float(hystereesi_s)
        self.f_eka = self.ankkuri = None
        self.kiri = False

    def kiri_sallittu(self, puskuri_s, loppu=False):
        """Saako kuva kiria: puskuri >= raja (kirin ollessa jo kaynnissa hystereesin verran alle, ettei tila vaihtele rajalla) tai lahde on loppunut."""
        return self.raja_s > 0 and (bool(loppu) or puskuri_s >= self.raja_s - (self.hystereesi_s if self.kiri else 0.0))

    def aika(self, f, nyt, puskuri_s, ensimmainen_aika, loppu=False, reaaliaika=False):
        """(erapaiva, kiri): ruudun f oma aika. Kirissa nyt (heti); muuten ankkurista (1x). ensimmainen_aika: ensimmaisen kuvan oma aika (asettaa ankkurin). reaaliaika: kiri estetty (1x)."""
        if self.ankkuri is None:
            self.f_eka, self.ankkuri = f, ensimmainen_aika
        if not reaaliaika and self.kiri_sallittu(puskuri_s, loppu):
            self.kiri = True
            return nyt, True
        if self.kiri:                                      # kiri paattyi: 1x jatkuu tasta
            self.ankkuri, self.kiri = nyt - (f - self.f_eka) / self.fps, False
        return self.ankkuri + (f - self.f_eka) / self.fps, False


def kirjoitusjonon_koko(muisti_gt):
    """Tallennusjonon pituus (ruutua): 30 (1 s); kun muistia on vahintaan BGR_PUSKURI_MIN_GT Gt, 90 (3 s, I420: ~0,28 Gt): kooderin hetkellinen hidastelu (ruuhka heiton aikana) ei silloin pysayta piirtoa
    eika viivasta kuvaa. Pysyva ylivoima ei tasoitu jonolla -- silloin viive_varoitus kertoo, ettei kooderi ehdi."""
    return 90 if muisti_gt is not None and muisti_gt >= BGR_PUSKURI_MIN_GT else 30


def puskuri_rajat(viive, fps, muisti_gt):
    """(bgr_raja, yuv_raja): viivepuskurin jonon pituudet (ruutua), joiden jalkeen uudet ruudut pakataan kevyemmin muistille (bgr -> yuv, yuv -> jpeg). Pakkaus maksaa prosessoria (yuv ~6 ms,
    jpeg ~21 ms / ruutu) juuri silloin, kun kone on jo ruuhkassa ja kuva myohassa, ja kuormittaisi sita lisaa (myohastyminen -> jpeg -> lisakuorma -> myohastyminen), joten muistia kaytetaan
    ensin: rajat ovat vahintaan viive + 2 s / viive + 4 s ja kasvavat koneen muistin mukaan (bgr-jonolle 20 %, yuv-jonolle lisaksi 10 % muistista; ruutu 6,2 / 3,1 Mt)."""
    bgr, yuv = int((viive + 2.0) * fps), int((viive + 4.0) * fps)
    if muisti_gt is not None and muisti_gt > 0:
        bgr = max(bgr, int(0.20 * muisti_gt * 1024 / 6.2))
        yuv = max(yuv, bgr + int(0.10 * muisti_gt * 1024 / 3.1))
    return bgr, yuv


VAPAA_MUISTI_YUV_GT = 2.5             # koneen vapaa muisti (Gt) alle taman: viivepuskurin uudet ruudut bgr:n sijaan yuv:na (puolet muistista)
VAPAA_MUISTI_JPEG_GT = 1.2            # ... ja alle taman jpeg:na (~0,3 Mt / ruutu; maksaa prosessoria, mutta kone ei jumiudu muistin loppuessa)
VAPAA_MUISTI_LUKUVALI_S = 1.0


def puskurin_muoto(valittu, jonon_pituus, bgr_raja, yuv_raja, vapaa_gt=None):
    """Seuraavan ruudun puskurimuoto: valittu (--puskuri), mutta jonon kasvaessa (kone ei jaksa) raskaampi muisti vaihtuu kevyempaan: bgr -> yuv (jono > bgr_raja), yuv -> jpeg (jono > yuv_raja).
    vapaa_gt: koneen (tai kontin) vapaa muisti nyt: vahissa muistissa kevyempi muoto jonon pituudesta riippumatta (muut ajot ja ohjelmat kayttavat samaa muistia)."""
    if vapaa_gt is not None and vapaa_gt < VAPAA_MUISTI_JPEG_GT:
        return "jpeg"
    if valittu == "bgr" and jonon_pituus <= bgr_raja and (vapaa_gt is None or vapaa_gt >= VAPAA_MUISTI_YUV_GT):
        return "bgr"
    if valittu == "jpeg" or jonon_pituus > yuv_raja:
        return "jpeg"
    return "yuv"


class VapaaMuisti:
    """Koneen vapaa muisti (netti_ymparisto.vapaa_muisti_gt) enintaan kerran VAPAA_MUISTI_LUKUVALI_S:ssa (kutsutaan joka ruudulla); ilmoittaa lokiin, kun viivepuskuri kevennetaan."""

    def __init__(self, lukija=None, kello=time.monotonic, hiljaa=False):
        self.lukija = lukija or ny.vapaa_muisti_gt
        self.kello, self.hiljaa = kello, hiljaa
        self._t, self._arvo, self._ilmoitettu = None, None, None

    def gt(self):
        t = self.kello()
        if self._t is None or t - self._t >= VAPAA_MUISTI_LUKUVALI_S:
            self._t = t
            try:
                self._arvo = self.lukija()
            except Exception:
                self._arvo = None
            taso = None if self._arvo is None or self._arvo >= VAPAA_MUISTI_YUV_GT else ("jpeg" if self._arvo < VAPAA_MUISTI_JPEG_GT else "yuv")
            if taso != self._ilmoitettu and not self.hiljaa:
                if taso is not None:
                    print(f"Huom: koneen vapaa muisti vain {self._arvo:.1f} Gt: kuvan viivepuskuri pakataan kevyemmin ({taso}), jottei muisti lopu", file=sys.stderr, flush=True)
                elif self._ilmoitettu is not None:
                    print(f"Vapaata muistia taas {self._arvo:.1f} Gt: viivepuskuri normaali", file=sys.stderr, flush=True)
                self._ilmoitettu = taso
        return self._arvo


NATIIVIT_VIHJE_YDINTA = 1.0                          # loppuyhteenvedon vihje --cv-saikeet / --dekoodaus-saikeet, kun natiivit saikeet vievat vahintaan nain monta ydinta
CV_SAIKEET_OLETUS = 1                                # OpenCV:n saiemaara paaprosessissa reaaliaikaajossa (--cv-saikeet): katso cv_saikeet_valinta
TILARIVI_VALI_S = 20.0                               # viive-tilarivi (stderr): enintaan taman valein, kun kuva on yli 1 s myohassa


class SaieKuorma:
    """Paaprosessin saikeiden prosessoriaika: kertoo mihin paaprosessin ytimet menevat. Omat saikeet (analyysi, piirto, tallennus, pakkaus, ikkuna ...) nimillaan ja kaikki muut saikeet (OpenCV:n
    rinnakkaisuus, FFmpegin dekoodaus, kirjastojen saikeet) yhteensa nimella 'natiivit'. Taustasaie lukee ajat VALI_S valein (lopetetun saikeen viimeisin arvo sailyy); muut saikeet kayttavat vain
    taustasaikeen viimeisinta lukua (otos), joten mittaus ei viivasta niita. Lukija: Linux /proc/self/task; Windows NtQuerySystemInformation (kaikkien prosessien saietiedot yhdella kutsulla;
    ToolHelp-saielista + GetThreadTimes olisi tuhansia ctypes-kutsuja, joista jokainen vapauttaa ja hakee GIL:n uudelleen), varana ToolHelp. Lukija otetaan kayttoon vain, jos se nakee
    kutsujan oman saikeen (itsetarkistus); muuten mittaus on pois (kaytossa = False)."""
    NATIIVIT = "natiivit"
    VALI_S = 3.0

    def __init__(self, vali_s=VALI_S):
        self._lukko = threading.Lock()
        self._aika = {}                                    # saie-id -> (viimeisin prosessoriaika (s), ryhma)
        self._elossa = set()                               # saie-idt viimeisimmalla lukukerralla
        self._viim = (time.time(), {})                     # viimeisin otos: (hetki, {ryhma: (cpu_s, elossa olevia saikeita)})
        self._seis = threading.Event()
        self._saie = None
        self._puskuri = None
        self.lukija = None
        self.kaytossa = False
        try:
            for nimi, lukija in self._lukijat():
                try:
                    if threading.get_native_id() in lukija():
                        self.lukija, self.kaytossa = nimi, True
                        self._lue = lukija
                        break
                except Exception:
                    continue
            if self.kaytossa:
                self.paivita()
        except Exception:
            self.kaytossa = False
        if self.kaytossa:
            self._saie = threading.Thread(target=self._silmukka, args=(vali_s if self.lukija != "toolhelp" else max(vali_s, 10.0),), name="saikeiden-mittaus", daemon=True)
            self._saie.start()

    def _lukijat(self):
        """Kayttojarjestelman lukijat tarkeysjarjestyksessa: [(nimi, funktio -> {saie-id: prosessoriaika s})]."""
        if os.name != "nt":
            return [("proc", self._lue_proc)] if os.path.isdir("/proc/self/task") else []
        import struct
        return ([("nt", self._lue_nt)] if struct.calcsize("P") == 8 else []) + [("toolhelp", self._lue_toolhelp)]

    @staticmethod
    def _lue_proc():
        """Linux: /proc/self/task/<tid>/stat (utime + stime kellonlyonteina)."""
        tck = os.sysconf("SC_CLK_TCK")
        tulos = {}
        for x in os.listdir("/proc/self/task"):
            try:
                with open(f"/proc/self/task/{x}/stat") as fh:
                    r = fh.read().rsplit(")", 1)[1].split()
                tulos[int(x)] = (int(r[11]) + int(r[12])) / tck
            except (OSError, IndexError, ValueError):
                continue                                   # saie ehti loppua
        return tulos

    def _lue_nt(self):
        """Windows (64-bittinen): NtQuerySystemInformation(SystemProcessInformation) palauttaa kaikkien prosessien kaikkien saikeiden ajat yhdella kutsulla; puretaan oman prosessin osuus.
        SYSTEM_PROCESS_INFORMATION (x64): NextEntryOffset @0, NumberOfThreads @4, UniqueProcessId @0x50, saietaulukko @0x100; SYSTEM_THREAD_INFORMATION (0x50 tavua): KernelTime @0, UserTime @8
        (100 ns), ClientId.UniqueThread @0x30."""
        import ctypes
        if self._puskuri is None:
            ntdll = ctypes.WinDLL("ntdll")
            ntdll.NtQuerySystemInformation.argtypes = [ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong)]
            ntdll.NtQuerySystemInformation.restype = ctypes.c_long
            self._puskuri = [ntdll.NtQuerySystemInformation, ctypes.create_string_buffer(1 << 20)]
        kutsu, puskuri = self._puskuri
        for _ in range(6):
            tarve = ctypes.c_ulong(0)
            tila = kutsu(5, puskuri, len(puskuri), ctypes.byref(tarve))                 # SystemProcessInformation
            if tila == 0:
                break
            if (tila & 0xFFFFFFFF) != 0xC0000004:                                         # STATUS_INFO_LENGTH_MISMATCH: puskuri liian pieni -> isompi
                raise OSError(f"NtQuerySystemInformation {tila & 0xFFFFFFFF:#x}")
            self._puskuri[1] = puskuri = ctypes.create_string_buffer(max(tarve.value, len(puskuri)) + (1 << 16))
        else:
            raise OSError("NtQuerySystemInformation: puskuri ei riita")
        return self._pura_nt(puskuri, os.getpid())

    @staticmethod
    def _pura_nt(puskuri, oma):
        """Oman prosessin saikeiden ajat (s) SystemProcessInformation-puskurista (rakenteet: _lue_nt); virheellinen rakenne -> OSError, jolloin lukijaa ei oteta kayttoon."""
        import struct
        kohta, tulos = 0, {}
        try:
            while True:
                seuraava, saikeita = struct.unpack_from("<II", puskuri, kohta)
                if struct.unpack_from("<Q", puskuri, kohta + 0x50)[0] == oma:
                    if not 0 < saikeita < 10000:
                        raise OSError("odottamaton saiemaara")
                    for i in range(saikeita):
                        t = kohta + 0x100 + 0x50 * i
                        ydin, kayttaja = struct.unpack_from("<qq", puskuri, t)
                        prosessi, saie = struct.unpack_from("<QQ", puskuri, t + 0x28)
                        if prosessi != oma or ydin < 0 or kayttaja < 0:
                            raise OSError("odottamaton saietieto")
                        tulos[saie] = (ydin + kayttaja) * 1e-7
                    return tulos
                if seuraava == 0:
                    raise OSError("oma prosessi puuttuu")
                kohta += seuraava
        except struct.error as e:                          # puskuri loppui kesken (rakenne ei ole odotettu)
            raise OSError(f"odottamaton puskuri: {e}") from e

    @staticmethod
    def _lue_toolhelp():
        """Windows, vara: ToolHelp-saielista (koko jarjestelman saikeet; kymmenia tuhansia ctypes-kutsuja, siksi harvoin) + OpenThread / GetThreadTimes jokaiselle oman prosessin saikeelle. Kernel32-funktiot
        omalla WinDLL-oliolla (argtypes / restype eivat vaikuta muuhun koodiin); 64-bittisessa Windowsissa kahvat vaativat restype HANDLE (oletus c_int katkaisisi ne)."""
        import ctypes
        from ctypes import wintypes
        rakenne = SaieKuorma._saie_rakenne()
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
        k.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        k.Thread32First.argtypes = [wintypes.HANDLE, ctypes.POINTER(rakenne)]
        k.Thread32First.restype = wintypes.BOOL
        k.Thread32Next.argtypes = [wintypes.HANDLE, ctypes.POINTER(rakenne)]
        k.Thread32Next.restype = wintypes.BOOL
        k.OpenThread.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k.OpenThread.restype = wintypes.HANDLE
        k.GetThreadTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
        k.GetThreadTimes.restype = wintypes.BOOL
        k.CloseHandle.argtypes = [wintypes.HANDLE]
        k.CloseHandle.restype = wintypes.BOOL
        kuva = k.CreateToolhelp32Snapshot(0x00000004, 0)                                  # TH32CS_SNAPTHREAD
        if kuva is None or kuva == ctypes.c_void_p(-1).value:
            raise OSError("CreateToolhelp32Snapshot")
        tunnukset, oma = [], os.getpid()
        try:
            e = rakenne()
            e.dwSize = ctypes.sizeof(rakenne)
            ok = k.Thread32First(kuva, ctypes.byref(e))
            while ok:
                if e.th32OwnerProcessID == oma:
                    tunnukset.append(int(e.th32ThreadID))
                ok = k.Thread32Next(kuva, ctypes.byref(e))
        finally:
            k.CloseHandle(kuva)
        tulos = {}
        for tid in tunnukset:
            kahva = k.OpenThread(0x0800, False, tid)                                      # THREAD_QUERY_LIMITED_INFORMATION
            if not kahva:
                continue
            try:
                luotu, lopetettu, ydin, kayttaja = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
                if k.GetThreadTimes(kahva, ctypes.byref(luotu), ctypes.byref(lopetettu), ctypes.byref(ydin), ctypes.byref(kayttaja)):
                    sekunteina = lambda x: ((x.dwHighDateTime << 32) | x.dwLowDateTime) * 1e-7          # noqa: E731  (100 ns)
                    tulos[tid] = sekunteina(ydin) + sekunteina(kayttaja)
            finally:
                k.CloseHandle(kahva)
        return tulos

    @staticmethod
    def _saie_rakenne():
        """Windowsin THREADENTRY32 (28 tavua)."""
        import ctypes
        from ctypes import wintypes

        class THREADENTRY32(ctypes.Structure):
            _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ThreadID", wintypes.DWORD), ("th32OwnerProcessID", wintypes.DWORD),
                        ("tpBasePri", wintypes.LONG), ("tpDeltaPri", wintypes.LONG), ("dwFlags", wintypes.DWORD)]
        return THREADENTRY32

    @staticmethod
    def ryhma(nimi):
        """Saikeen nimi ryhman nimeksi: pooli-saikeet (puskuri-pakkaus_0 ...) yhteen, Pythonin oletusnimi 'Thread-3 (kohde)' -> kohde, paasaie -> paasaie."""
        if nimi == "MainThread":
            return "paasaie"
        if nimi.startswith("Thread-") and nimi.endswith(")") and " (" in nimi:
            nimi = nimi.split(" (", 1)[1][:-1]
        alku, _, loppu = nimi.rpartition("_")
        return alku if alku and loppu.isdigit() else nimi

    def paivita(self):
        """Lukee kaikkien saikeiden prosessoriajan nyt (lopetettujen saikeiden viimeisin arvo sailyy) ja paivittaa otoksen. Kutsu taustasaikeesta tai kerran lopuksi, ei kuumilta saikeilta."""
        if not self.kaytossa:
            return
        nimet = {t.native_id: self.ryhma(t.name) for t in threading.enumerate() if t.native_id is not None}
        ajat = self._lue()
        with self._lukko:
            for tid, cpu in ajat.items():
                vanha = self._aika.get(tid)
                self._aika[tid] = (max(cpu, vanha[0]) if vanha else cpu, nimet.get(tid) or (vanha[1] if vanha else self.NATIIVIT))
            self._elossa = set(ajat)
            tulos = {}
            for tid, (cpu, ryhma) in self._aika.items():
                c, n = tulos.get(ryhma, (0.0, 0))
                tulos[ryhma] = (c + cpu, n + (1 if tid in self._elossa else 0))
            self._viim = (time.time(), tulos)

    def _silmukka(self, vali_s):
        while not self._seis.wait(vali_s):
            try:
                self.paivita()
            except Exception:
                return

    def otos(self, tuore=False):
        """Kertynyt prosessoriaika ryhmittain: (hetki, {ryhma: (cpu_s, saikeita nyt elossa)}); tyhja, jos mittaus ei ole kaytossa. Oletuksena taustasaikeen viimeisin luku (enintaan VALI_S vanha:
        kutsuja ei odota lukua eika GIL:aa); tuore = lue nyt (kerran lopuksi, kun kuumia saikeita ei enaa ole)."""
        if not self.kaytossa:
            return time.time(), {}
        if tuore:
            self.paivita()
        with self._lukko:
            return self._viim

    @staticmethod
    def teksti(nyt, vanha, kesto_s, raja=0.05):
        """Ryhmien ytimet (prosessoriaika / seinakello) kahden otoksen valilta suuruusjarjestyksessa, esim. 'natiivit 1.4 (23 saietta), analyysi 1.0, piirto 0.6'; alle rajan olevat jatetaan pois."""
        if kesto_s <= 0:
            return ""
        osat = sorted(((cpu - vanha.get(r, (0.0, 0))[0]) / kesto_s, r, n) for r, (cpu, n) in nyt.items())
        return ", ".join(f"{r} {y:.1f}" + (f" ({n} saietta)" if r == SaieKuorma.NATIIVIT else "") for y, r, n in reversed(osat) if y >= raja)

    @staticmethod
    def natiivit_ydinta(nyt, vanha, kesto_s):
        """Natiivien saikeiden (OpenCV / FFmpeg / kirjastot) ytimet kahden otoksen valilla."""
        if kesto_s <= 0 or SaieKuorma.NATIIVIT not in nyt:
            return 0.0
        return (nyt[SaieKuorma.NATIIVIT][0] - vanha.get(SaieKuorma.NATIIVIT, (0.0, 0))[0]) / kesto_s

    def sulje(self):
        self._seis.set()
        if self._saie is not None:
            self._saie.join(timeout=2.0)


class KoneenKuorma:
    """Koko koneen ja tamän ohjelman pääprosessin prosessorinkaytto tilariveille: koneen kuorma (Windows: GetSystemTimes, Linux: /proc/stat) ja paaprosessin ytimet (process_time; ei sisalla
    ffmpegia eika tyoprosesseja), saie saikeelta jos SaieKuorma on annettu. Jos kone on lahes taynna (>= 90 %), kaikki saikeet ja prosessit hidastuvat (analyysi, piirto, tallennus); jos ei,
    odotus on muualla (esim. GIL, kooderi, verkko). Saiejaottelu kertoo, onko paaprosessin kuorma omaa koodia (analyysi, piirto, ikkuna) vai OpenCV:n / FFmpegin omia saikeita (natiivit)."""

    def __init__(self, saikeet=None):
        self._kone = self._lue_kone()
        self._t, self._p = time.time(), time.process_time()
        self._saikeet = saikeet if saikeet is not None and saikeet.kaytossa else None
        self._s = self._saikeet.otos() if self._saikeet is not None else (self._t, {})
        self.natiivit = 0.0                                # viimeisimman erittelyn natiivien saikeiden ytimet

    @staticmethod
    def _lue_kone():
        """(kuormitettu, yhteensa) kertyvat ajat tai None, jos niita ei saada."""
        try:
            if os.name == "nt":
                import ctypes
                from ctypes import wintypes
                tyhja, ydin, kayttaja = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
                if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(tyhja), ctypes.byref(ydin), ctypes.byref(kayttaja)):
                    return None
                aika = lambda x: (x.dwHighDateTime << 32) | x.dwLowDateTime          # noqa: E731
                yht = aika(ydin) + aika(kayttaja)                                     # (ydinaika sisaltaa tyhjakaynnin)
                return yht - aika(tyhja), yht
            with open("/proc/stat") as fh:
                v = [int(x) for x in fh.readline().split()[1:9]]
            tyhja = v[3] + v[4]                                                       # idle + iowait
            return sum(v) - tyhja, sum(v)
        except Exception:
            return None

    def erittely(self, tuore=False):
        """Teksti edellisen kutsun (tai luonnin) jalkeen: koneen kuorma ja pääprosessin ytimet (saiejaottelu, jos mitataan); nollaa vertailukohdan. tuore: lue saiejaottelun luvut nyt (muuten SaieKuorman
        viimeisin otos, jolloin kutsuja ei odota GIL:aa); jaottelun ytimet lasketaan otosten omien hetkien valilta."""
        kone, t, p = self._lue_kone(), time.time(), time.process_time()
        osat = []
        if kone is not None and self._kone is not None and kone[1] > self._kone[1]:
            osat.append(f"kone {100.0 * (kone[0] - self._kone[0]) / (kone[1] - self._kone[1]):.0f} % kaytossa ({os.cpu_count()} loogista ydinta)")
        if t > self._t:
            teksti = f"paaprosessi {(p - self._p) / (t - self._t):.1f} ydinta"
            if self._saikeet is not None:
                s_t, s = self._saikeet.otos(tuore)
                kesto = s_t - self._s[0]
                jaottelu = SaieKuorma.teksti(s, self._s[1], kesto)
                self.natiivit = SaieKuorma.natiivit_ydinta(s, self._s[1], kesto)
                if kesto > 0:
                    self._s = (s_t, s)
                if jaottelu:
                    teksti += f" ({jaottelu})"
            osat.append(teksti)
        self._kone, self._t, self._p = kone, t, p
        return ", ".join(osat)


def _kernel32_prosessi():
    """kernel32-funktiot prosessin ajan lukuun omalla WinDLL-oliolla (argtypes / restype eivat vaikuta muuhun koodiin; 64-bittisessa Windowsissa kahvat vaativat restype HANDLE)."""
    import ctypes
    from ctypes import wintypes
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k.OpenProcess.restype = wintypes.HANDLE
    k.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    k.GetProcessTimes.restype = wintypes.BOOL
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    k.CloseHandle.restype = wintypes.BOOL
    return k


def prosessin_cpu_s(pid):
    """Toisen (oman lapsi-) prosessin kertynyt prosessoriaika (s, kayttaja + ydin) tai None. Windows: GetProcessTimes, Linux: /proc/<pid>/stat."""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes
            k = prosessin_cpu_s.k = getattr(prosessin_cpu_s, "k", None) or _kernel32_prosessi()
            kahva = k.OpenProcess(0x1000, False, int(pid))                                # PROCESS_QUERY_LIMITED_INFORMATION
            if not kahva:
                return None
            try:
                luotu, lopetettu, ydin, kayttaja = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
                if not k.GetProcessTimes(kahva, ctypes.byref(luotu), ctypes.byref(lopetettu), ctypes.byref(ydin), ctypes.byref(kayttaja)):
                    return None
                return sum(((x.dwHighDateTime << 32) | x.dwLowDateTime) * 1e-7 for x in (ydin, kayttaja))          # (100 ns)
            finally:
                k.CloseHandle(kahva)
        with open(f"/proc/{int(pid)}/stat") as fh:
            r = fh.read().rsplit(")", 1)[1].split()
        return (int(r[11]) + int(r[12])) / os.sysconf("SC_CLK_TCK")
    except Exception:
        return None


class TyoprosessiKuorma:
    """Muiden prosessien (B-sovituksen, viivaestimaatin, kierteen ja merkin tyoprosessit, ffmpeg) prosessorinkaytto rooleittain luontihetkesta: yhdessa paaprosessin (KoneenKuorma, SaieKuorma) kanssa nakyy,
    mihin koneen ytimet menevat. prosessit = [(rooli, pid)]."""

    def __init__(self, prosessit):
        self.prosessit = list(prosessit)
        self._alku = {pid: prosessin_cpu_s(pid) for _, pid in self.prosessit}
        self._t = time.time()

    def ydinta(self):
        """({rooli: (ytimet keskimaarin luonnista, prosesseja)}, yhteensa)"""
        kesto = max(time.time() - self._t, 1e-9)
        tulos = {}
        for rooli, pid in self.prosessit:
            a, b = self._alku.get(pid), prosessin_cpu_s(pid)
            if a is None or b is None:
                continue
            c, n = tulos.get(rooli, (0.0, 0))
            tulos[rooli] = (c + (b - a) / kesto, n + 1)
        return tulos, sum(c for c, _ in tulos.values())

    def teksti(self, raja=0.05):
        tulos, yht = self.ydinta()
        if not tulos:
            return ""
        osat = sorted(((c, r, n) for r, (c, n) in tulos.items()), reverse=True)
        return f"muut prosessit {yht:.1f} ydinta (" + ", ".join(f"{r} {c:.1f}" + (f" ({n} kpl)" if n > 1 else "") for c, r, n in osat if c >= raja) + ")"


def tilasto_otos(tilasto):
    """Tilaston kertyvat luvut (s / kpl) erotuksen laskemista varten."""
    return {k: float(tilasto.get(k, 0.0)) for k in ("analyysia_odotettu_s", "kirjoitus_odotus_s", "purku_odotus_s", "piirto_s", "piirto_cpu_s", "luku_s", "syota_s", "syota_cpu_s", "analysoitu", "piirretty",
                                                    "kirj_s", "kirj_cpu_s", "kirj_n")}


def viive_erittely(tilasto, edellinen, kirjoitusjono=None, puskuri_s=None):
    """Mihin aika on mennyt edellisen otoksen jalkeen (tilasto_otos; kirjoitusjono = (pituus, enimmaiskoko) tai None): analyysin odotus, tallennusjonon odotus, pakkauksen purun odotus, lahteen luvun odotus ja piirron / analyysin ruutuaika
    (seinakello ja saikeen oma prosessoriaika: jos seinakello on paljon suurempi kuin CPU, saie on odottanut prosessoria tai lukkoa), tallennussaikeen syotto kooderille (muunnos + putki).
    Piirtosaie odottaa analyysia (toistettava ajo) tai tallennusjonoa (kooderi ei ehdi); analyysisaie odottaa lukua (verkko / dekoodaus)."""
    nyt = tilasto_otos(tilasto)
    d = {k: nyt[k] - edellinen.get(k, 0.0) for k in nyt}
    piirretty, analysoitu = max(d["piirretty"], 1.0), max(d["analysoitu"], 1.0)
    teksti = (f"analyysia odotettu {d['analyysia_odotettu_s']:.1f} s, tallennusjonoa odotettu {d['kirjoitus_odotus_s']:.1f} s" + (f" (jono {kirjoitusjono[0]}/{kirjoitusjono[1]})" if kirjoitusjono is not None else "")
              + f", pakkauksen purkua odotettu {d['purku_odotus_s']:.1f} s, lahteen lukua odotettu {d['luku_s']:.1f} s" + (f" (esilatauspuskuri {puskuri_s:.0f} s)" if puskuri_s is not None else "")
              + f"; ruudun aika: piirto {1e3 * d['piirto_s'] / piirretty:.1f} ms (CPU {1e3 * d['piirto_cpu_s'] / piirretty:.1f}), analyysi {1e3 * d['syota_s'] / analysoitu:.1f} ms (CPU {1e3 * d['syota_cpu_s'] / analysoitu:.1f})")
    if d["kirj_n"] > 0:
        teksti += f"; tallennussaie: syotto kooderille {1e3 * d['kirj_s'] / d['kirj_n']:.1f} ms/ruutu (CPU {1e3 * d['kirj_cpu_s'] / d['kirj_n']:.1f})"
    return teksti


def viive_tilarivi(t_s, viive, tilasto, edellinen, kirjoitusjono=None, puskuri_s=None, kuorma=""):
    """Yksi tilarivi (stderr), kun kuva on yli 1 s myohassa: ajon aika, myohastyminen ja viime tilarivin jalkeinen erittely (viive_erittely) sekä koneen kuorma (KoneenKuorma.erittely)."""
    return f"[{t_s:6.0f} s] kuva {viive:.1f} s myohassa; viime ajalta: " + viive_erittely(tilasto, edellinen, kirjoitusjono, puskuri_s) + (f"; {kuorma}" if kuorma else "")


def viive_varoitus(myohassa, tilasto, an, fps):
    """Varoitusteksti, kun kuva on yli 3 s myohassa: syy ja keinot. Toistettavassa ajossa kuva odottaa analyysia (ks. Analyysi.aseta_toistettava): jos suurin osa myohastymisesta on odotusta,
    analyysi ei ehdi mukaan -- ruudun analyysin aika (tilasto syota_ms) ja tarkan sovituksen toteutus (C++ vai Python) kertovat miksi. Muuten syy on piirtosaikeen odotuksissa: tallennusjono
    (ffmpeg ei ehdi), lahteen luku (verkko / dekoodaus) tai piirto itse."""
    ms = tilasto["syota_ms"][-300:]
    keski = sum(ms) / len(ms) if ms else 0.0
    if tilasto["analyysia_odotettu_s"] > 0.5 * myohassa:
        sovitin = next(iter(an.M.values())).sovitin
        vihje = ""
        if "C++" not in sovitin:
            vihje = f" Tarkka sovitus ajetaan Pythonilla, joka on noin 6 kertaa hitaampi kuin C++ (netti_fit): {ns.netti_fit_selitys() or 'C++-moduuli ei ole kaytossa'}."
        return (f"Huom: analyysi ei ehdi mukaan reaaliajassa: kuva on {myohassa:.1f} s myohassa, koska se odottaa analyysia (ruudulta keskim. {keski:.0f} ms, reaaliaikaan riittaa alle "
                f"{1e3 / max(fps, 1.0):.0f} ms; tarkka sovitus: {sovitin}, B-tyoprosesseja --saikeet {an.saikeet}).{vihje} Tulos ei muutu, mutta kuvan viive kasvaa. "
                "Kokeile suurempaa --saikeet-arvoa (enintaan ytimet - 1), sulje muita raskaita ohjelmia tai aja --ulos ilman ikkunaa (--ei-ikkunaa).")
    if tilasto.get("kirjoitus_odotus_s", 0.0) > 0.5 * myohassa:
        nimi = tilasto.get("tallennus") or "tallennus"
        n = tilasto.get("kirj_n", 0.0)
        syotto = f" Tallennussaie syottaa kooderille keskimaarin {1e3 * tilasto.get('kirj_s', 0.0) / n:.0f} ms/ruutu (prosessoria {1e3 * tilasto.get('kirj_cpu_s', 0.0) / n:.0f} ms)." if n > 0 else ""
        if "h264_" in nimi:                                  # laitteistokooderi (NVENC / QSV / AMF): koodaus on jo naytonohjaimella, jaljella on kuvien valmistelu ja siirto ffmpegille
            keinot = ("Laitteistokooderi on jo kaytossa, joten hidastaa kuvien syotto kooderille (varimuunnos ja siirto ffmpegille) tai koneen ruuhka: sulje muita raskaita ohjelmia, "
                      "kokeile pienempaa --saikeet-arvoa tai aja ilman ikkunaa (--ei-ikkunaa).")
        else:
            keinot = "Kokeile --x264-preset ultrafast, --koodekki gpu (laitteistokoodaus: NVENC / QSV / AMF), sulje muita raskaita ohjelmia tai aja ilman --ulos."
        return (f"Huom: tallennus ei ehdi mukaan reaaliajassa: kuva on {myohassa:.1f} s myohassa, koska piirtosaie on odottanut tallennusjonoa yhteensa {tilasto['kirjoitus_odotus_s']:.1f} s "
                f"({nimi} ei saa 30 ruutua sekunnissa; analyysi ehtii: ruudulta keskim. {keski:.0f} ms).{syotto} Tallenteesta ei puutu ruutuja, mutta kuvan viive kasvaa. {keinot}")
    if tilasto.get("pysahdyksia", 0) > 0 and tilasto.get("luku_s", 0.0) > 0.5 * myohassa:
        return (f"Huom: videon luku takkuaa: kuva on {myohassa:.1f} s myohassa, koska lahde viipyi yhteensa {tilasto['luku_s']:.1f} s (pisin {tilasto.get('luku_max', 0.0):.1f} s, "
                f"{tilasto['pysahdyksia']} kertaa yli 0,25 s). Verkko tai dekoodaus ei pysy mukana; analyysi ehtii (ruudulta keskim. {keski:.0f} ms). "
                "Kokeile matalampaa resoluutiota (--yt-formaatti 'bestvideo[height<=1080][vcodec^=avc1]'), tarkista verkko tai lataa video tiedostoksi (yt-dlp) ja aja --lahde.")
    return (f"Huom: piirto / ikkuna on {myohassa:.1f} s jaljessa reaaliajasta (piirto {1e3 * tilasto.get('piirto_s', 0.0) / max(tilasto.get('piirretty', 0), 1):.0f} ms/ruutu, pakkauksen purkua odotettu "
            f"{tilasto.get('purku_odotus_s', 0.0):.1f} s; analyysi ehtii: ruudulta keskim. {keski:.0f} ms); ikkuna ohittaa ruutuja, tallenteesta ei puutu ruutuja, mutta kuvan viive kasvaa. "
            "Kokeile --saikeet pienemmaksi tai --ulos ilman ikkunaa (--ei-ikkunaa).")


def kalibrointitarkistus(video, kansio):
    """Varoitus, jos kansion kalibrointi ja moodikuva eivat sovi videon kamera-asentoon (toinen peli / kentta / pystytys): seuranta toimisi huonosti ja paikat olisivat vinossa (tools/tarkista_kalibrointi.py).
    Palauttaa True, jos kansio ei sovi; None, jos tarkistus ei onnistunut."""
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
        import tarkista_kalibrointi as tk
        tulos = tk.siirtymat(video, kansio)
        sopimattomat = [(p, tk.arvioi(tulos[p])[1]) for p in ("vasen", "oikea") if tk.arvioi(tulos[p])[0] is False]
    except Exception as e:                                     # tarkistus ei saa kaataa ajoa
        print(f"(kalibrointitarkistus ei onnistunut: {e!r})", flush=True)
        return
    if sopimattomat:
        print(f"VAROITUS: kalibrointi (kansio {kansio}) ei sovi tahan videoon, tulokset ovat epatarkkoja: " + "; ".join(f"{p}: {t}" for p, t in sopimattomat)
              + f"\n  Kalibroi video: python tools/uusi_kalibrointi.py {video} --ulos <uusi kansio>  ja aja --kansio <uusi kansio>  (--ei-kalibrointitarkistusta ohittaa tarkistuksen)", flush=True)
    return bool(sopimattomat)


def asenna_sulkusignaali():
    """SIGTERM (docker stop, Unraidin Stop-painike, systemd) kasitellaan kuten Ctrl-C: KeyboardInterrupt paasaikeessa -> ajo viimeistellaan (tallenne suljetaan, CSV kirjoitetaan valmiiksi). Ilman tata
    Python kuolisi SIGTERMiin heti eika `finally`-lohkoja ajettaisi."""
    def kasittele(signum, frame):
        print(f"Saatiin signaali {signal.Signals(signum).name}: lopetetaan ja viimeistellaan tallenne ...", file=sys.stderr, flush=True)
        raise KeyboardInterrupt
    try:
        signal.signal(signal.SIGTERM, kasittele)
    except (ValueError, OSError, AttributeError):          # ei paasaikeessa tai alusta ei tue
        pass


def kirjoita_tila(polku, **tiedot):
    """Ajon perustiedot JSON-tiedostoon (atomisesti): netti_palvelin.py lukee ne, kun ajo on paattynyt (oliko lahde live, jatketaanko)."""
    if not polku:
        return
    try:
        tmp = polku + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(tiedot, f, ensure_ascii=False)
        os.replace(tmp, polku)
    except OSError as e:
        print(f"Huom: tilatiedostoa {polku} ei voitu kirjoittaa ({e})", file=sys.stderr)


def kalibrointikansio_lisa():
    """Kayttajan omat kalibrointikansiot (kontissa /data/kalibroinnit, ymparistomuuttuja NETTI_KALIBROINNIT) tai None; kalibrointi_valinta etsii ja luo kansioita myos taalta."""
    k = os.environ.get("NETTI_KALIBROINNIT")
    return k if k else None


def kalibrointivaroitus(selitys, virta=False):
    """VAROITUS-rivi, kun kalibrointi ei sovi videoon tai automaattinen kalibrointi epaonnistui eika sopivaa vanhaa kansiota loytynyt (kalibrointi_valinta.valitse:n selitys); muuten None."""
    if not ("ei sovi" in selitys or ("epaonnistui" in selitys and "sopii videoon" not in selitys)):
        return None
    return ("  VAROITUS: kalibrointi ei sovi tahan videoon, joten heittoja ei todennakoisesti tunnisteta. Anna oikea kansio: --kansio tulokset_nettivideo3 (jne.)"
            + (" tai lataa video ja aja --lahde (silloin video kalibroidaan tarvittaessa)" if virta else " tai kalibroi kasin: python tools/uusi_kalibrointi.py VIDEO --ulos <uusi kansio>"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--youtube", nargs="?", const=YOUTUBE_OLETUS, help=f"YouTube-tunnus tai -osoite (oletus {YOUTUBE_OLETUS})")
    ap.add_argument("--yt-formaatti", default=YT_FORMAATTI, help="yt_dlp-formaattivalitsin (oletus: oma testikoodi)")
    ap.add_argument("--lahde", help="videotiedosto")
    ap.add_argument("--url", help="suora virran osoite (http / https / rtsp / m3u8), luetaan kuten YouTube-virta")
    ap.add_argument("--yt-lataus-kansio", default=None, help="YouTube-video, jota OpenCV ei voi lukea suoraan (esim. juuri paattynyt lahetys, jonka YouTube antaa vain DASH-paloina), ladataan ensin "
                    f"tiedostoksi tahan kansioon ja ajetaan kuten tiedosto (kalibrointi ja aani tiedostosta, esilatauspuskuri ja kiri kuten YouTube-videolla). Oletus: tulostiedostojen kansion alikansio {YT_LATAUS_KANSIO}")
    ap.add_argument("--yt-pida-lataus", action="store_true", help="ala poista ladattua YouTube-videota (--yt-lataus-kansio) ajon jalkeen; oletus: poistetaan, kun video on analysoitu loppuun "
                    "(keskeytetyn ajon lataus jaa, ja seuraava ajo kayttaa sita uudelleen)")
    ap.add_argument("--kansio", default=None, help="kalibroinnit ja taustakuvat (kalibrointi_*.json, moodikuva_*[_puhdas].png, kivimalli_*.json, kierto_muoto_*.json). Oletus: tiedostolahde ja YouTube-video (ei live) kalibroidaan aina uudelleen kansioon tulokset_auto_<nimi> (--kalibrointi uusi; "
                    "kalibrointi_valinta.py), tai --kalibrointi valitse: sopiva vanha kansio valitaan automaattisesti (tulokset, tulokset_nettivideo2, ...); muulle lahteelle tulokset")
    ap.add_argument("--kalibrointi", choices=("uusi", "valitse"), default="uusi", help="ilman --kansio:ta: uusi (oletus) = video kalibroidaan aina uudelleen omista ruuduistaan (tiedosto noin 1 min, YouTube-video noin 0,5-2 min, YouTube-live 2-10 min ennen analyysia; vanhoja "
                    "kalibrointeja ei kayteta, koska kamera voi olla siirtynyt viikkojen valilla); valitse = kaytetaan ensimmaista videoon sopivaa vanhaa kalibrointia ja uusi tehdaan vain, jos mikaan ei sovi (nopeampi)")
    ap.add_argument("--viive", type=float, default=10.0, help="tulosteen viive analyysiin nahden (s); oletus 10: 97 %%:lla heitoista viiva- ja irroitusestimaatti on jo lopullinen (muutos alle 10 cm) kun viiva ilmestyy (5 s: 12 %%)")
    ap.add_argument("--jalki", type=float, default=10.0, help="pistejoukko nakyvissa taman ajan heiton jalkeen (s)")
    ap.add_argument("--viivat", type=float, default=60.0, help="linjat nakyvissa taman ajan heiton alusta, tai seuraavaan heittoon (s)")
    ap.add_argument("--ulos", nargs="?", const="auto", help="tallenna tuloste tiedostoon (mp4); ilman nimea: kivenseuranta_<paivays>_<aika>.mp4 nykyiseen kansioon (YouTube: videon nimi mukaan, "
                    "kivenseuranta_<videon nimi>_<paivays>_<aika>.mp4; omassa nimessa {otsikko} korvautuu videon nimella)")
    ap.add_argument("--koodekki", default="auto", help="tallenteen koodekki: auto (ffmpeg: laitteistokooderi jos toimii, muuten H.264 prosessorilla; ilman ffmpegia OpenCV mp4v), cpu (libx264), gpu "
                                                       "(laitteistokooderi) tai OpenCV:n fourcc (mp4v, avc1, MJPG)")
    ap.add_argument("--ffmpeg", default=None, help="ffmpeg-ohjelman polku (oletus: PATH tai imageio-ffmpeg)")
    ap.add_argument("--x264-preset", default="superfast", help="H.264-koodauksen nopeus (ultrafast = kevein prosessorille, isoin tiedosto; superfast; veryfast)")
    ap.add_argument("--nayttotila", choices=("auto", "ikkuna", "kokoruutu"), default="auto",
                    help="ikkuna: kuva taydella 1920 x 1080 resoluutiolla; auto = kokoruutu jos naytto ei ole sita suurempi (1:1); 'f' vaihtaa kokoruudun")
    ap.add_argument("--ikkuna-leveys", type=int, default=0, help="ikkunan leveys pikseleina (0 = taysi resoluutio 1920; pienempi skaalaa kuvaa)")
    ap.add_argument("--csv", nargs="?", const="auto", default="auto",
                    help="heittojen tiedot CSV:hen (oletus: heitot_<paivays>_<aika>.csv nykyiseen kansioon, YouTube: heitot_<videon nimi>_<paivays>_<aika>.csv; kivikohtaiset vakiot viereen <nimi>_kivet.csv): "
                         "heiton viivaestimaatti, kierre, kaukopaan pysahtyminen, kiven vakiot (A, kappa), miettimisaika ja joukkueen aika")
    ap.add_argument("--ei-csv", action="store_true", help="ei CSV-tallennusta")
    ap.add_argument("--radat", help="tallenna heittojen radat ja mittaukset (pickle) jalkianalyysia varten, esim. kiven vakioiden uudelleensovitus ilman koko videon analyysia (kehitys)")
    ap.add_argument("--ei-kelloa", action="store_true", help="ei joukkueiden kelloa (miettimisaika) kuvassa")
    ap.add_argument("--kello-paikka", help="kellon laatikon vasen ylakulma kuvassa X,Y (pikselia); oletus: kuvan keskella mainosgrafiikan (Hyvinkaan Liikenne) alla")
    ap.add_argument("--ei-ikkunaa", action="store_true", help="ei ikkunaa (palvelin / testaus)")
    ap.add_argument("--web", type=int, default=0, metavar="PORTTI", help="palvelin: kuva, loki ja tulostiedostot selaimeen (http://palvelin:PORTTI) ikkunan sijaan; 0 = pois. Salasana: ymparistomuuttujat NETTI_WEB_KAYTTAJA ja NETTI_WEB_SALASANA")
    ap.add_argument("--web-osoite", default="0.0.0.0", help="--web: osoite, jossa selainportti kuuntelee (rinnakkaisajossa netti_palvelin kayttaa 127.0.0.1:ta: selain nakee ajon palvelimen kautta)")
    ap.add_argument("--web-leveys", type=int, default=1920, help="--web: selaimeen menevan kuvan leveys (px); oletus 1920 = analysoitu kuva sellaisenaan (sama resoluutio kuin lahdevideosta luettu, ei pienennysta); "
                    "pienempi = kevyempi verkolle ja prosessorille (kuva pakataan vain, kun joku katsoo)")
    ap.add_argument("--web-fps", type=float, default=8.0, help="--web: selaimeen menevan kuvan enimmaistaajuus katsojaa kohden (kuvaa/s)")
    ap.add_argument("--web-laatu", type=int, default=75, help="--web: JPEG-laatu 10-100")
    ap.add_argument("--hls", default=None, metavar="KANSIO", help="--web ja --ulos: selaimen kelattava video (HLS, 2 s:n palat tallenteen koodauksesta, ei lisakuormaa) taman kansion alle; "
                    "ajon kansio poistetaan lopussa (tallenne jaa). Vaatii ffmpegin")
    ap.add_argument("--tila-tiedosto", help="kirjoita ajon perustiedot (lahde, live, fps, alkuaika) JSON-tiedostoon heti, kun lahde on avattu (netti_palvelin.py kayttaa tata)")
    ap.add_argument("--ei-kierretta", action="store_true", help="ei kierteen eika hog-hog-ajan mittausta")
    ap.add_argument("--nopea", action="store_true", help="simulaatio: tiedosto ajetaan niin nopeasti kuin ehtii (tulos ei riipu ajoituksesta)")
    ap.add_argument("--alku", type=float, default=0.0, help="aloitus tiedostossa (s)")
    ap.add_argument("--loppu", type=float, default=None, help="lopetus tiedostossa (s)")
    ap.add_argument("--saikeet", type=int, default=max(1, min(3, ny.ytimet() - 1)), help="tarkan sovituksen tyoprosessit (0 = vain kahvan vari: epatarkempi); oletus kayttokelpoisista ytimista (kontin raja huomioiden) - 1, enintaan 3")
    ap.add_argument("--fps-lahde", type=float, default=None, help="erillisten ruutujen nimellistaajuus (25 tassa videossa; oletus: paatellaan kopioruutujen osuudesta)")
    ap.add_argument("--puskuri", choices=("auto", "yuv", "jpeg", "bgr"), default="auto",
                    help="viivepuskurin muoto: auto (oletus) = yuv; yuv = raaka YUV 4:2:0 (3,1 MB / ruutu, ~940 MB 10 s:n viiveella, pakkaus + purku ~3 ms / ruutu); "
                         "jpeg (0,3 MB / ruutu, ~21 ms / ruutu prosessoria); bgr = ruutu sellaisenaan (6,2 MB / ruutu, ~1,9 GB 10 s:n viiveella; ei muunnoksia)")
    ap.add_argument("--jpeg", type=int, default=92, help="JPEG-laatu (--puskuri jpeg ja yuv-puskurin ylivuoto)")
    ap.add_argument("--tapahtumat", action="store_true", help="tulosta seurannan kaikki tapahtumat (viritys, lahto, vahvistus, hylkays, ei kivea, valmis): nayttaa myos heittoyritykset, jotka jaavat tunnistamatta")
    ap.add_argument("--hiljaa", action="store_true")
    ap.add_argument("--ei-kalibrointitarkistusta", action="store_true", help="ei tarkisteta (tiedostolahde), sopiiko --kansio:n kalibrointi ja moodikuva videon kamera-asentoon (tools/tarkista_kalibrointi.py)")
    ap.add_argument("--debug-viive", action="store_true", help="tulosta hitaat analyysiruudut (selvittaa miksi ruutuja ohitetaan)")
    ap.add_argument("--jumivahti", type=float, default=JUMIVAHTI_OLETUS_S, help="jumivahti: jos ajo ei ole edennyt taman ajan (s), lokiin tulostuu ajon tila ja kaikkien saikeiden pinot (uudelleen 5x, 15x ja 60x ajan jalkeen); "
                    "0 = pois. Oletus 60 s")
    ap.add_argument("--ohita-myohassa", action="store_true", help="reaaliaika: ohita analyysista ruutuja, kun kone ei jaksa (vanha tapa; tulokset riippuvat koneen nopeudesta). Oletus tiedostolla ja YouTube-toistolla: "
                    "kaikki ruudut analysoidaan ja tulos on toistettava (sama kuin --nopea), kuva odottaa analyysia")
    ap.add_argument("--aani", default="auto", help="aani tallenteeseen (--ulos): auto = YouTube: oma aanivirta (yt_dlp bestaudio), ladataan taustalla ajon aikana ja liitetaan lopuksi, tiedosto: tiedoston oma aani jos on, --url: sama osoite; ei = ei aanta; POLKU / URL = oma aanilahde "
                    "(sama aikajana kuin video). Aani on lahdevideon aikajanalla, joten se pysyy samassa kohdassa kuin viivastetty kuva; ikkuna on aaneton; live-virralla ei aanta")
    ap.add_argument("--lataus", type=float, default=30.0, help="YouTube / --url: video ladataan jatkuvasti puskuriin enintaan taman verran (s) analyysin edelle, jolloin raskaiden hetkien (heitto) myohastyminen kirii kiinni kevyina hetkina; "
                    "puskurissa on pakattu video sellaisenaan (30 s = ~20-40 Mt muistia; --purettu-esilataus: puretut ruudut, 3,1 Mt / ruutu), 0 = pois. Ei vaikuta tiedostolahteeseen")
    ap.add_argument("--purettu-esilataus", action="store_true", help="YouTube / --url: esilatauspuskurissa puretut ruudut (YUV, 30 s = 2,8 Gt; Netti_01_02:n tapa) pakatun videon sijaan")
    ap.add_argument("--kiri", type=float, default=10.0, help="YouTube / --url (VOD): analyysi etenee ilman reaaliaikaan sidontaa niin nopeasti kuin ehtii (etuajassa), mutta kuva etenee reaaliajassa (1x, tasaisesti) "
                    "paitsi kun esilatauspuskurissa on vahintaan taman verran (s) videota (olemme jaljessa tai kyse on nauhoituksesta): silloin kuva (ikkuna ja tallenne) saa myos kiria niin nopeasti kuin ehtii; "
                    "tallenteen aikajana ja aani pysyvat oikeina. Oletus 10 s, 0 = ei kiria (aina 1x). Live-virrassa ei vaikutusta. Selainnakyman (--web) lisaviive pysayttaa kirin niin kauan kuin joku nakyva valilehti kayttaa sita (kuva 1x)")
    ap.add_argument("--cv-saikeet", type=int, default=None, help="OpenCV:n rinnakkaisuus paaprosessissa: saikeiden enimmaismaara (cv2.setNumThreads; 0 tai 1 = ei rinnakkaisuutta, negatiivinen = OpenCV:n oma). "
                    "Oletus reaaliaikaajossa %d (paaprosessin monta saiettta kutsuu OpenCV:ta jo rinnakkain, joten OpenCV:n oma saiepooli vain kuluttaa prosessoria), simulaatiossa (--nopea) OpenCV:n oma. "
                    "Kaynnistysrivi kertoo toteutuksen ja saiemaaran" % CV_SAIKEET_OLETUS)
    ap.add_argument("--dekoodaus-saikeet", type=int, default=None, help="videon dekoodauksen (FFmpeg) saikeiden enimmaismaara (CAP_PROP_N_THREADS); 0 = FFmpegin oma (loogiset ytimet). "
                    "Oletus: reaaliaikaajossa %d (dekoodaus kulkee omassa saikeessaan analyysin rinnalla; yksi saie vie vahiten prosessoria ja ehtii 1080p60:ssa ~5x reaaliaikaan), "
                    "--nopea-ajossa FFmpegin oma" % DEKOODAUS_SAIKEET_REAALIAIKA)
    ap.add_argument("--purku", choices=PURKU_VALINNAT, default="auto",
                    help="analysoitavan videon purku: auto = naytonohjaimella (VA-API: C++-moduuli netti_purku ja /dev/dri/renderD*; tiedosto ja YouTube / --url), jos se purkaa videon "
                    "(H.264; Ivy Bridgen HD 4000 ei pura VP9:aa eika AV1:ta), muuten prosessorilla; gpu = sama, mutta varoitus, jos ei onnistu; cpu = aina prosessorilla (OpenCV). "
                    "Naytonohjain purkaa videon ja prosessori muuntaa vain analysoitavat ruudut BGR:ksi: tulos on tavu tavulta sama kuin prosessoripurussa (tools/testaa_gpu_purku.py)")
    ap.add_argument("--purku-laite", default=None, metavar="LAITE",
                    help="--purku: VA-API-laite (oletus ensimmainen /dev/dri/renderD*); (testaus) %s = netti_purku purkaa prosessorilla" % PURKU_OHJELMISTO)
    ap.add_argument("--etumatka", type=float, default=6.0, help="kiri: analyysi saa olla kuvaa edella viiveen lisaksi enintaan taman verran (s); sen jalkeen se odottaa kuvaa (viivepuskurin muisti: "
                    "yuv-puskurissa 0,1 Gt / s). Oletus 6 s")
    ap.add_argument("--kiinniotto", type=float, default=KIINNIOTTO_OLETUS_S, metavar="S",
                    help="reaaliaika (live-virta, tiedosto, VOD ilman kiria): kun kone ei ehdi (kuva tai analyysi), kuva ja analyysi saavat jaada jalkeen enintaan taman verran (s) ja ottavat sen kiinni "
                    "kevyempina hetkina; kaikki ruudut analysoidaan. Jalkeen jaanyt video odottaa pakattuna (live-virta: muistissa enintaan 64 Mt, loput levylla, ks. --kiinniotto-kansio; tiedosto ja VOD: "
                    "lahteessa), joten muisti ei kasva. Live-virrassa rajan yli analyysi ohittaa ruutuja, kunnes jaljessa ollaan alle 90 %% rajasta. Oletus %.0f s, 0 = pois (viivepuskuri kasvaa muistissa)"
                    % KIINNIOTTO_OLETUS_S)
    ap.add_argument("--kiinniotto-kansio", default=None, metavar="KANSIO", help="kiinniotto: live-virran jalkeen jaanyt pakattu video tahan kansioon (nimeton valiaikaistiedosto, poistuu itsestaan). "
                    "Oletus: tallenteen (--ulos) kansio, muuten jarjestelman valiaikaiskansio")
    ap.add_argument("--testi-live", action="store_true", help="(testaus) --url-lahde kuten live-virta: ffmpeg lukee sen 1x nopeudella (-re), ei kiria eika toistettavaa ajoa")
    ap.add_argument("--max-myohassa", type=float, default=None, help="reaaliaika: ruutu ohitetaan (nakyy tulosteessa, mutta sita ei analysoida), jos analyysi on taman verran (s) myohassa. Oletus 0,8 s; kun --lataus on paalla "
                    "min(6, viive - 3) s: myohastyminen saa kasvaa ja kirii kiinni puskurin avulla (kuvan 'Viive'-rivi nayttaa sen)")
    ap.add_argument("--esilataus", type=int, default=24, help="reaaliaika: ruutuja luetaan erillisessa saikeessa enintaan taman verran analyysin edella (0 = pois; yksi ruutu on 6 Mt)")
    ap.add_argument("--ei-tahdistusta", action="store_true", help="(testaus) reaaliaikarakenne mutta tiedostoa luetaan niin nopeasti kuin analyysi ehtii (ei reaaliaikatahdistusta)")
    ap.add_argument("--kello-loki", help="(testaus, vain --nopea) kirjoita kuvassa nakyvan kellon tila kerran sekunnissa CSV:hen: aika, kayva joukkue, kuluva aika, viimeisin heitto")
    a = ap.parse_args()
    asenna_sulkusignaali()
    naytto = None
    if a.web:
        # selainportti auki heti (ennen kalibrointia, YouTube-latausta ja laskentaprosesseja; ne kestavat ~1-2 min): edellisen ajon katsoja jatkaa valmiin tallenteen toistoa
        # (tiedostot/) ilman katkoa, ja loki nayttaa valmistelun etenemisen. Ajo alkaa nakya, kun analyysi on kaynnissa (tila ja Aloitus vaihdetaan alempana).
        import netti_web as nw
        loki_rivit = nw.asenna_lokipuskuri()               # konsolitulosteen kopio selaimen lokinakymaan (docker logs saa tulosteet kuten ennenkin)
        ulos_polku = a.ulos or (None if a.ei_csv else a.csv)     # ("auto" = tyohakemistoon, kuten alempana)
        naytto = nw.WebNaytto(a.web, os.path.dirname(os.path.abspath(ulos_polku)) if ulos_polku else None, a.web_leveys, a.web_fps, a.web_laatu, osoite=a.web_osoite, loki_rivit=loki_rivit,
                              tila=lambda: dict(joutilas=True, valmistelu=True, otsikko="kalibrointi ja laskentaprosessit (noin 1-2 min)"))
        naytto.kaynnissa = False
        naytto._julkaise(nw.odotuskuva("Analyysi kaynnistyy"), laske=False)
    a.youtube_ladattu = None
    yt, ladattu = youtube_tiedostoksi_tarvittaessa(a, tulosta=None if not a.hiljaa else (lambda teksti: None))     # YouTube-video, jota OpenCV ei lue suoraan -> tiedosto (a.lahde)
    cv_saikeet, cv_selitys = cv_saikeet_valinta(a.cv_saikeet, bool(a.nopea and a.lahde))
    if cv_saikeet is not None:
        cv2.setNumThreads(cv_saikeet)
        if cv_saikeet <= 1:
            ns.cpp_yksi_saie()                                 # C++-sovittimen oma OpenCV samoin (paaprosessin B-sovitus synkronisessa ajossa)
    selitys = ""
    if a.kansio is None:
        a.kansio = "tulokset"
        if a.lahde and not a.ei_kalibrointitarkistusta:
            import kalibrointi_valinta as kval
            a.kansio, selitys = kval.valitse(a.lahde, uusi=a.kalibrointi == "uusi")
            if not a.hiljaa:
                print(f"Kalibrointi: {selitys}", flush=True)
                if kalibrointivaroitus(selitys):
                    print(kalibrointivaroitus(selitys), flush=True)
            a.ei_kalibrointitarkistusta = True         # valinta on jo tarkistus
        elif (a.youtube or a.url) and not a.ei_kalibrointitarkistusta:
            # virta (ei live): mediaanikuva haetaan virrasta hakemalla ruutuja videon yli (YT_VALINTA_RUUTUJA kpl), ja sopiva kansio valitaan kuten tiedostolle. YouTube-videolle, jolle mikaan kansio ei sovi
            # (toinen kamera-asento tai kentta), tehdaan uusi kalibrointi suoraan virrasta kuten tiedostolle (kansio tulokset_auto_yt_<tunnus>); muu virta (--url): vain valinta
            import kalibrointi_valinta as kval
            try:
                osoite, live = ((yt["url"], yt["live"]) if yt else youtube_virta(a.youtube, a.yt_formaatti)) if a.youtube else (a.url, False)
                if live and a.kalibrointi == "uusi" and a.youtube:
                    # live: virtaa luetaan eteenpain ennen analyysia (kalibrointi 2 min, moodikuva ruuduista, joissa hackit ovat tyhjia, enintaan 10 min; kalibrointi_netti.py --live)
                    a.kansio, selitys = kval.valitse(osoite, luo=True, nimi=kval.virran_nimi(a.youtube), aikaraja_s=YT_KALIBROINTI_AIKARAJA_S, uusi=True, live=True)
                    print(f"Kalibrointi: {selitys}", flush=True)
                    if kalibrointivaroitus(selitys, virta=True):
                        print(kalibrointivaroitus(selitys, virta=True), flush=True)
                elif live:
                    print("Huom: live-virralle kalibrointikansiota ei voi valita automaattisesti (vain --kalibrointi uusi kalibroi virrasta): kaytetaan kansiota tulokset (anna --kansio)", flush=True)
                    selitys = kval.VARA_TUNNISTE
                else:
                    uusi = a.kalibrointi == "uusi" and bool(a.youtube)
                    if not uusi:
                        print(f"Valitaan kalibrointikansio virrasta ({YT_VALINTA_RUUTUJA} ruutua, voi kestaa minuutin) ...", flush=True)
                    a.kansio, selitys = kval.valitse(osoite, luo=bool(a.youtube), n=YT_VALINTA_RUUTUJA, nimi=kval.virran_nimi(a.youtube or a.url), aikaraja_s=YT_KALIBROINTI_AIKARAJA_S, uusi=uusi)
                    print(f"Kalibrointi: {selitys}", flush=True)
                    if kalibrointivaroitus(selitys, virta=True):
                        print(kalibrointivaroitus(selitys, virta=True), flush=True)
            except SystemExit:
                raise
            except Exception as e:                      # noqa: BLE001
                print(f"Huom: kalibrointikansion automaattinen valinta virrasta epaonnistui ({e!r}): kaytetaan kansiota tulokset (anna --kansio)", flush=True)
                selitys = kval.VARA_TUNNISTE
            a.ei_kalibrointitarkistusta = True
    if not os.path.isdir(a.kansio):                    # ajettu muualta kuin projektin kansiosta, tai nimi on kayttajan kalibrointikansio (NETTI_KALIBROINNIT)
        lisa = kalibrointikansio_lisa()
        for oma in ((os.path.join(lisa, a.kansio),) if lisa else ()) + (os.path.join(os.path.dirname(os.path.abspath(__file__)), a.kansio),):
            if os.path.isdir(oma):
                a.kansio = oma
                break
    leima = time.strftime("%Y%m%d_%H%M%S")
    if a.ulos == "auto":
        a.ulos = f"kivenseuranta_{OTSIKKO_PAIKKA}_{leima}.mp4"          # {otsikko}: YouTube-videon nimi (nimet_otsikolla, kun lahde on avattu), muuten paikka poistuu
    if a.ei_csv:
        a.csv = None
    elif a.csv == "auto":
        a.csv = f"heitot_{OTSIKKO_PAIKKA}_{leima}.csv"
    if not (a.youtube or a.lahde or a.url):
        ap.error("anna --youtube [TUNNUS], --lahde TIEDOSTO tai --url OSOITE")
    sim = bool(a.nopea and a.lahde)
    if a.dekoodaus_saikeet is None:                    # reaaliaika: dekoodaus omassa saikeessaan (Esilataus) rinnakkain analyysin kanssa -> yksi FFmpeg-saie on prosessorille tehokkain
        a.dekoodaus_saikeet = None if sim else DEKOODAUS_SAIKEET_REAALIAIKA
    elif a.dekoodaus_saikeet <= 0:
        a.dekoodaus_saikeet = None                     # FFmpegin oma (loogiset ytimet)
    if a.lahde and not a.ei_kalibrointitarkistusta and not a.hiljaa:
        if kalibrointitarkistus(a.lahde, a.kansio):
            selitys = "kansio ei sovi videoon"
    # laskentaprosessit kayntiin ENNEN lahteen avaamista: spawn-prosessien kaynnistys kestaa 5-15 s eika virta saa odottaa
    an = ns.Analyysi(a.kansio, fps=30.0, saikeet=a.saikeet, tarkka=a.saikeet > 0, synkroninen=sim, fps_lahde=a.fps_lahde, kierre=not a.ei_kierretta)
    if not a.hiljaa:
        print(f"netti_live: {versio_teksti()}", flush=True)
        print(f"  {opencv_rinnakkaisuus()} ({cv_selitys})" + (f"; videon dekoodaus {a.dekoodaus_saikeet} saietta (--dekoodaus-saikeet)" if a.dekoodaus_saikeet else ""), flush=True)
        print("Kaynnistetaan laskentaprosessit ...", flush=True)
    t_lampea = time.time()
    n_prosessia = an.lampea()
    if not a.hiljaa:
        sovitin = next(iter(an.M.values())).sovitin
        print(f"  {n_prosessia} tyoprosessia valmiina ({time.time() - t_lampea:.0f} s); tarkka sovitus: {sovitin}"
              + ("" if "C++" in sovitin else f" ({ns.netti_fit_selitys()})"), flush=True)
    pakattu_s = a.lataus if (not sim and not a.purettu_esilataus and a.esilataus > 0 and (a.youtube or a.url or getattr(a, "youtube_ladattu", None))) else 0.0
    lahde = Lahde(tiedosto=a.lahde, youtube=a.youtube, alku_s=a.alku, loppu_s=a.loppu, yt_formaatti=a.yt_formaatti, url=a.url, dekoodaus_saikeet=a.dekoodaus_saikeet,
                  pakattu_s=pakattu_s, ffmpeg=a.ffmpeg, kiinniotto_s=0.0 if sim else a.kiinniotto, levy_kansio=kiinniotto_kansio(a), testi_live=a.testi_live,
                  purku=a.purku, purku_laite=a.purku_laite)
    an.fps = lahde.fps
    if ladattu and yt:
        lahde.otsikko = yt["otsikko"]                        # ladattu YouTube-video: nimi yt_dlp:lta kuten virrassa
    nimet_otsikolla(a, lahde.otsikko)                      # tulostiedostojen nimiin YouTube-videon nimi (--ulos, --csv; {otsikko}-paikka)
    if lahde.otsikko and not a.hiljaa:
        print(f"Video: {lahde.otsikko}", flush=True)
    kirjoita_tila(a.tila_tiedosto, lahde=a.lahde or a.youtube or a.url, otsikko=lahde.otsikko, live=bool(lahde.live), fps=lahde.fps, alkoi=time.time(), pid=os.getpid())
    if not sim and not lahde.live and not a.ohita_myohassa:
        an.aseta_toistettava(True)
    elif not sim:
        an.matalaksi_taustaprosessit()                   # tulos saa riippua ajoituksesta: B-tyo ja viivaestimaatti vaistavat analyysi-, piirto- ja ikkunasaikeita
    geom = ng.Geometria(a.kansio)
    kello_paikka = tuple(int(x) for x in a.kello_paikka.split(",")) if a.kello_paikka else None
    piirtaja = npi.Piirtaja(geom, fps=lahde.fps, jalki_s=a.jalki, viivat_s=a.viivat, viive_s=a.viive, kello=not a.ei_kelloa, kello_paikka=kello_paikka)
    hls_tunnus, hls_kansio = hls_valmistele(a.hls) if (a.hls and a.ulos and a.web) else (None, None)
    kirjoittaja = Kirjoittaja(a.ulos, lahde.fps, a.koodekki, a.ffmpeg, a.x264_preset, valitse_aani(a, lahde) if a.ulos else None, jono_koko=kirjoitusjonon_koko(fyysinen_muisti_gt()),
                              hls_kansio=hls_kansio) if a.ulos else None
    if hls_kansio is not None and (kirjoittaja is None or kirjoittaja.hls is None):
        hls_poista(hls_kansio)
        hls_tunnus, hls_kansio = None, None
    if naytto is not None:
        if hls_kansio is not None:
            naytto.hls_aseta(hls_tunnus, hls_kansio, lahde.fps, tallenne=a.ulos, pala_s=HLS_PALA_S)      # selaimen kelattava video tallenteen koodauksesta; ajon jalkeen valmis tallenne
        naytto.tila_fn = lambda: dict(lahde=a.lahde or a.youtube or a.url, otsikko=lahde.otsikko, live=bool(lahde.live), fps=lahde.fps, tallenne=a.ulos, viive_s=None if sim else a.viive)       # simulaatiossa kuva ei viivastu (perusviivetta ei ole)
        naytto.aloitus_kaytossa = True                     # Aloitus-nappi (kellojen nollaus): analyysisilmukka lukee pyynnon (aloitus_tarkista)
        naytto.kaynnissa = True
    else:
        naytto = None if a.ei_ikkunaa else Naytto(a.nayttotila, a.ikkuna_leveys)
    if not a.hiljaa:
        print(f"Kuva tulee {a.viive:.0f} s viiveella. " + ((f"Selainnakyma: http://<palvelin>:{naytto.portti}/ " if a.web_osoite != "127.0.0.1" else f"Selainnakyma: sisaportti {naytto.portti} (rinnakkaisajo: selaimessa palvelimen sivun valilehti) ") if a.web else "Ikkuna: 'q' tai ESC (tai ikkunan sulkeminen) lopettaa, 'f' vaihtaa kokoruudun. " if naytto else "")
              + (f"Tallennus: {a.ulos} ({kirjoittaja.nimi})" if kirjoittaja else "Ei tallennusta (lisaa --ulos)."), flush=True)
        print(f"Heittojen tiedot: {a.csv} (kivikohtaiset vakiot: {os.path.splitext(a.csv)[0]}_kivet.csv)" if a.csv else "Ei CSV-tallennusta (--ei-csv).", flush=True)
    import kalibrointi_valinta as kval
    k_laatu, k_huom = kval.laatu(a.kansio, selitys)
    if not a.hiljaa:
        print(f"Kalibroinnin laatu: {k_laatu}" + (f" ({k_huom})" if k_huom else "") + f", kansio {os.path.basename(os.path.normpath(a.kansio))}", flush=True)
    kirjaaja = Kirjaaja(a.csv, a.hiljaa, lahde.fps, a.tapahtumat, a.radat, kalibrointi=(os.path.basename(os.path.normpath(a.kansio)), k_laatu))
    vahti = Jumivahti(lambda: an.yksilollisia + an.kopioita, a.jumivahti).kaynnista()      # hiljainen jumi (ei virhetta, ei etenemista) -> tila ja saikeiden pinot lokiin
    try:
        if sim:
            aja_sim(a, lahde, an, piirtaja, naytto, kirjoittaja, kirjaaja)
        else:
            aja_reaaliaika(a, lahde, an, piirtaja, naytto, kirjoittaja, kirjaaja, vahti=vahti)
    finally:
        vahti.vaihe("analyysin sulku")
        lahde.sulje()
        an.sulje()
        if kirjoittaja is not None:
            vahti.vaihe("tallenteen viimeistely (faststart, aani)")
            kirjoittaja.sulje()
        if naytto is not None:
            vahti.vaihe("selainnakyman / ikkunan sulku")
            naytto.sulje()
        if hls_kansio is not None:
            hls_poista(hls_kansio)                         # tallenne on valmis: HLS-palat pois
        vahti.sulje()
        if a.ulos and not a.hiljaa:
            print(f"kirjoitettu {a.ulos} ({kirjoittaja.n} ruutua)")
    if ladattu:
        poista_lataus(ladattu, lahde.loppui and not a.yt_pida_lataus, a.hiljaa)


def kiinniotto_kansio(a):
    """Kiinnioton levypuskurin kansio: --kiinniotto-kansio, muuten tallenteen (--ulos) kansio, jos se on olemassa; None = jarjestelman valiaikaiskansio."""
    if a.kiinniotto_kansio:
        return a.kiinniotto_kansio
    if a.ulos and a.ulos != "auto":
        k = os.path.dirname(os.path.abspath(a.ulos))
        if os.path.isdir(k):
            return k
    return None


def poista_lataus(polku, poista, hiljaa=False):
    """Ladattu YouTube-video (--yt-lataus-kansio) pois, kun se on analysoitu loppuun (poista); muuten se jaa (--yt-pida-lataus tai keskeytetty ajo: seuraava ajo kayttaa sita)."""
    if not poista:
        if not hiljaa:
            print(f"Ladattu video jai talteen: {polku}", flush=True)
        return
    try:
        os.remove(polku)
        if not hiljaa:
            print(f"Ladattu video poistettu (analysoitu loppuun): {polku}", flush=True)
    except OSError as e:
        print(f"Huom: ladattua videota {polku} ei voitu poistaa ({e})", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
