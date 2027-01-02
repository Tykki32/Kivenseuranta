"""Yhden pesan kalibrointi nettivideolle (kamera katossa, kuvassa yksi pesa + sen hogline).

Nettivideon ruutu on jaettu kahtia: vasen ja oikea puolisko ovat radan eri paiden kamerat, ja kummassakin nakyy yksi
pesa (heittopaan pesa: hack pesan takana, kivi liukuu pesan lapi ja irtoaa ennen hoglinea). Seurannan kalibrointi
(kalibrointi.py) vaatii lahi- ja kaukopesan seka molemmat hoglinjat, joten tama on oma, yksinkertaisempi kalibrointi:
kun pesa loytyy, kaikki muut viivat ovat tunnetussa paikassa pesaan nahden.

Fyysinen koordinaatisto (cm), per puolisko: origo = pesan keskipiste (T), Y kasvaa kohti hoglinea (hogline Y = 640),
X lateraalisesti. Kuva kaannetaan 90 astetta vastapaivaan, jotta pesa on vasemmalla ja hogline oikealla (kuten
alkuperaisessa kuvassa rata kulkee vaakasuunnassa): kuvassa +Y = oikealle, +X = alas (ei peilausta).

Menetelma:
 1) moodikuva (mediaani 5 s valein otetuista ruuduista, 2 min) -> ihmiset ja kivet haviavat. Kalibroinnin jalkeen (hackien paikka tunnetaan) moodikuva tehdaan uudelleen
    ruuduista, joissa kaikki hackit ovat tyhjia (puhdista_tausta: tyhjyys tarkistetaan 1 s valein, ruudut tyhjien jaksojen keskelta 5 s valein, 8 ruutua tai 4 min jalkeen 4;
    seuranta vertaa hackissa lepaavaa kivea taustaan: taustaan jaanyt kivi estaa heiton tunnistuksen)
    Painotettu moodikuva (moodi_painotettu.py, NETTI_PAINOTETTU=0 poistaa kaytosta): tavallisen mediaanin kalibroinnin jalkeen yleinen vertailukuva (tyhja jaa) sovitetaan videoon,
    ja moodikuva tehdaan alun 1 s:n ruuduista painotettuna mediaanina (ihmiset, kivet ja niiden ymparisto pois pikseleittain); kalibrointi uudelleen siita. Silloin
    hackien ei tarvitse olla yhta aikaa tyhjia: puhdista_tausta tarkistaa vain, etta hackin alue nahtiin tyhjana (muuten hackin alue oman hackin tyhjista ruuduista).
 2) sinisen/punaisen renkaan ellipsit (kalibrointi_perus), T-viiva ja keskiviiva -> alkuhomografia 4 pisteesta
    (keskiviivan ja T-viivan leikkaukset ulkorenkaan kanssa)
 3) epalineaarinen sovitus (homografia + objektiivin k1): renkaiden reunat ovat ympyroita, T-viiva Y = 0, keskiviiva X = 0,
    hogline Y = 640. Viivapisteet haetaan joka kierroksella nykyisen mallin ennustamasta paikasta (tumma harju).
 4) top-down-kuva ja tarkistuskuva (ympyrat ja viivat paalle).
"""
import contextlib
import io
import json
import math
import types
import os
import time

import cv2
import numpy as np
from scipy.optimize import least_squares

import kalibrointi_perus as kp
import kivimalli
import moodi_painotettu
import rata
import videon_luku as vl

# puoliskon rajaus alkuperaisesta 1920x1080-ruudusta: (x, y, leveys, korkeus). Ylareunan TV-grafiikka (minikartta,
# sponsoribanneri) jaa rajauksen ylapuolelle. Tama on oletusasettelu (Hyvinkaan hallin lahetys); muut asettelut (tunnista_asettelu)
# vaihtavat rajaukset paikallaan (aseta_asettelu), ja kalibrointi tallentaa omansa kalibrointi_<puoli>.json:iin (rajaus_xywh ...),
# josta kamera lukee sen (asettelu_jsonista): seuranta ja sen tyoprosessit kayttavat aina kalibroinnin rajausta.
PUOLET = {"vasen": (0, 190, 960, 890), "oikea": (960, 190, 960, 890)}
OLETUS_PUOLET = dict(PUOLET)

# Kummankin puoliskon kuva on kameran 16:9-kuvan keskileikkaus (960x1080), joten optinen keskipiste (ja vaaristyman keskipiste)
# on puoliskon keskella (480, 540). Kuvassa jonka moodikuva() antaa (rajaus + 90 asteen kierto vastapaivaan) se on:
# x = 540 - rajaus_y, y = (rajaus_leveys - 1) - 480.
PERIAPISTE_PUOLISKOSSA = (480.0, 540.0)
PERIAPISTEET = {p: PERIAPISTE_PUOLISKOSSA for p in PUOLET}      # puoliskon (x, y) puoliskon vasemmasta reunasta ja ruudun ylareunasta (asettelu voi muuttaa)
PEITTEET = {p: [] for p in PUOLET}         # TV-grafiikka radan paalla (x0, y0, x1, y1 alkuperaisessa ruudussa): ei rataa (kalibrointi ei etsi siita, seuranta ei kaista sita)
ASETTELU = {"nimi": "oletus", "profiili": None}     # profiili: hallin kiviprofiili (ASETTELU_KIVI); None = asettelun oletus (ASETTELUN_PROFIILI)


def periapiste(puoli):
    x0, y0, w, h = PUOLET[puoli]
    px, py = PERIAPISTEET[puoli]
    return np.array([py - y0, (w - 1) - px])


# ---------------------------------------------------------------------------------------------------------------------
# ASETTELU: puoliskojen rajaus ja TV-grafiikka hallin / lahetyksen mukaan
# ---------------------------------------------------------------------------------------------------------------------
# Turku Curling Arena (12/2026): pesakartat ruudun ALAkulmissa (Hyvinkaalla ylakulmissa, rajauksen ylapuolella), pesa ja hack ylempana kuin Hyvinkaalla (oletusrajaus y >= 190
# leikkasi sinisen renkaan ylaosan: "sinista rengasta ei loytynyt"), keskella valkoinen logokiila (radan ulkopuolella) ja puoliskojen sauma ei ole aina keskella (995 / 955 px).
ALAKARTTA_SININEN_MIN = 0.12          # alakulman (ALAKARTTA_ALUE) sinisen osuus vahintaan tama molemmissa alakulmissa -> pesakartat alhaalla (Turku: 0,22-0,33; Hyvinkaa 0,00-0,01)
ALAKARTTA_ALUE = (0.11, 0.72)         # alakulman tutkittava alue: leveys ja ylareuna ruudun osuutena
ALAKARTTA_PEITE = (0.13, 0.70)        # pesakartan peite: leveys ja ylareuna ruudun osuutena (Turku: kartta 0,107-0,121 leveys, ylareuna 0,715-0,725)
SAUMA_HAKU = (760, 1160)              # puoliskojen sauma haetaan talta valilta (px): jaan uurteiden kallistus vaihtuu saumassa (kumpikin kamera nakee radan eri kulmasta)
SAUMA_IKKUNA = 40
SAUMA_MIN_ERO = 60.0                  # kallistuksen ero vahintaan (Turku 137-684); muuten sauma keskella (960)
# Hyvinkaan lahetyksessa pesakartat ovat YLAkulmissa (oletusrajauksen ylapuolella): sinisen osuus kummassakin ylakulmassa 0,24-0,28 (21 videota), Turussa 0,00-0,09.
YLAKARTTA_ALUE = (0.11, 0.15)         # ylakulman tutkittava alue: leveys ja alareuna ruudun osuutena
YLAKARTTA_SININEN_MIN = 0.15
# Ilman pesakarttoja (Turku Ahrenberg-lahetys 10/2026: ei karttoja, kauempaa kuvattu, sauma 939 px) puoliskot haetaan pesista (_pesista): kummankin puoliskon koko korkeudelta
# loytyy pesa (sininen ja sen sisalla punainen rengas), joka on riittavan iso (TV-grafiikan pesakartta ~0,14 puoliskon leveydesta), kokonaan puoliskossa ja ruudun ylaosassa
# (puoliskon kierto vastapaivaan olettaa pesan ylhaalla ja radan alaspain). Muuten oletusasettelu kuten ennen.
PESA_LEVEYS_MIN = 0.2                 # sinisen ulkorenkaan leveys vahintaan tama osuus puoliskon leveydesta (Turku 0,43-0,54, Hyvinkaa 0,58-0,78)
PESA_KESKUS_Y_MAX = 0.6               # pesan keskipiste ruudun ylimmassa 60 %:ssa (Turku y 228-339, Hyvinkaa 492 / 1080)
PESA_REUNAVARA_PX = 4                 # pesa kokonaan puoliskon sisalla (sauma ei leikkaa sita)
# Hallin kiviprofiili pesan varista: Turun pesan sininen on laventelia (sinisen renkaan HSV-savyn mediaani 115-121: N6, bLgm, Ahrenberg), Hyvinkaan sininen 107-109 (6 videota);
# kylläisyys ei erota (Turku 61-106, Hyvinkaa 93-139). Laventelipesan hallin kivet ja kahvat ovat Turun kivia (ASETTELU_KIVI["turku"]).
LAVENTELI_PESA_H_MIN = 113


def aseta_asettelu(nimi, puolet, periapisteet=None, peitteet=None, profiili=None):
    """Puoliskojen rajaus (ja periapiste puoliskossa, TV-grafiikan peitteet, hallin kiviprofiili) tasta eteenpain: muuttaa PUOLET-sanakirjaa paikallaan (muut moduulit lukevat kn.PUOLET)."""
    for p, r in puolet.items():
        PUOLET[p] = tuple(int(v) for v in r)
        PERIAPISTEET[p] = tuple(float(v) for v in (periapisteet or {}).get(p, PERIAPISTE_PUOLISKOSSA))
        PEITTEET[p] = [tuple(int(v) for v in q) for q in (peitteet or {}).get(p, [])]
    ASETTELU["nimi"] = nimi
    ASETTELU["profiili"] = profiili


def asettelu_jsonista(d):
    """Kalibroinnin (kalibrointi_<puoli>.json) rajaus kayttoon tama puoliskon osalta; vanhoissa tiedostoissa rajaus on oletus (periapiste ja peitteet puuttuvat)."""
    p = d.get("puoli")
    if p is None or "rajaus_xywh" not in d:
        return
    aseta_asettelu(d.get("asettelu", "oletus"), {p: d["rajaus_xywh"]}, {p: d.get("periapiste_puoliskossa", PERIAPISTE_PUOLISKOSSA)}, {p: d.get("peitteet", [])}, d.get("profiili"))


# Hallin kiven variasetukset seurannalle (kivi_netti.kivi_asetus): Turun kivien graniitti nakyy matalalta kameralta lahes mustana
# (graniitti / jaa ~0,3 eika ~0,54 kuten Hyvinkaalla), joten graniitiksi kelpaavat tummemmat pikselit; kahvan sentroidi on ~13 cm korkeudella (B-sovitukseen verrattuna), ei 15 cm.
# Maalimerkki (merkki.py): Turun harjanpaat ovat kirkkaan keltaisia (H 23-27, S ~210; Turun keltainen kahva H ~31, S ~125) ja niita pidetaan usein pesan punaisen renkaan paalla,
# joten harjanpaata haetaan vain etualasta (taustakuvasta eroavat pikselit). N6: merkki 24 / 24 heitosta (ennen 2 / 24).
ASETTELU_KIVI = {
    "turku": {"graniitti_suhde": [0.30, 0.30, 0.30], "g_vmin": 25, "alfa_vmin": 20, "l_tumma": 10.0, "kahva_z": 13.0,
                  "punainen_kirkas_smin": 140, "g_kroma_max": 45, "lahto_tarkennus": True, "kierre_radasta": True, "kahva_tumma": True, "kahva_palkki": [6.0, 24.0, 3.0], "kauko_kiihtyy_k": 20,
                  "merkki_vari": [20, 29, 160, 120], "merkki_etuala": True, "lepo_px": 4.0},
}


ASETTELUN_PROFIILI = {"alakartat": "turku"}          # asettelun oletusprofiili, ellei tunnistus anna omaa (pesat: pesan varista)


def kiviprofiilin_nimi():
    return ASETTELU.get("profiili") or ASETTELUN_PROFIILI.get(ASETTELU["nimi"])


def kiviprofiili():
    """Nykyisen asettelun hallin kiven variasetukset (tyhja = Hyvinkaan oletukset)."""
    return ASETTELU_KIVI.get(kiviprofiilin_nimi(), {})


def asettelu_jsoniin(puoli):
    """kalibrointi_<puoli>.json:iin tallennettavat asettelun kentat (ja hallin kiviasetukset, jos niita on)."""
    d = {"rajaus_xywh": list(PUOLET[puoli]), "asettelu": ASETTELU["nimi"], "periapiste_puoliskossa": list(PERIAPISTEET[puoli]),
         "peitteet": [list(q) for q in PEITTEET[puoli]]}
    if kiviprofiili():
        d["kivi"] = dict(kiviprofiili())
        d["profiili"] = kiviprofiilin_nimi()
    return d


normalisoi = vl.normalisoi          # ruutu 1920 x 1080:ksi (720p-lahetys)


def _sauma(ruudut):
    """Puoliskojen sauma (x, px) jaan uurteiden kallistuksen vaihdoksesta ruudun alaosassa (kiilan alapuolella), tai None, ellei selvaa saumaa ole."""
    arvot = []
    for r in ruudut:
        g = cv2.cvtColor(r, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        o = (gx * gy)[int(0.74 * 1080):int(0.99 * 1080), SAUMA_HAKU[0]:SAUMA_HAKU[1]]
        s = np.sign(o) * np.minimum(np.abs(o), 2000.0)
        c = np.concatenate([[0.0], np.cumsum(s.mean(axis=0))])
        k = SAUMA_IKKUNA
        x = np.arange(k, s.shape[1] - k)
        L, R = (c[x] - c[x - k]) / k, (c[x + k] - c[x]) / k
        i = int(np.argmax(np.abs(L - R)))
        if abs(L[i] - R[i]) >= SAUMA_MIN_ERO:
            arvot.append(SAUMA_HAKU[0] + int(x[i]))
    return int(np.median(arvot)) if arvot else None


def _uskottava_pesa(k, w, h):
    """Pesan renkaat (etsi_renkaat) puoliskon kierretysta kuvasta k (puolisko w x h ruudussa), jos pesa on uskottava (PESA_*), muuten None."""
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            e = etsi_renkaat(k)
    except RuntimeError:
        return None
    pts = _ellipse_points(e["sin_ulko"])          # kierretty kuva: x = ruudun y, y = (w - 1) - puoliskon x
    ys, xs = pts[:, 0], (w - 1) - pts[:, 1]
    if (xs.max() - xs.min() < PESA_LEVEYS_MIN * w or ys.mean() > PESA_KESKUS_Y_MAX * h or xs.min() < PESA_REUNAVARA_PX or xs.max() > w - 1 - PESA_REUNAVARA_PX
            or ys.min() < 0):
        return None
    return e


def _pesista(ruudut):
    """Asettelu "pesat" pesien paikasta (ei TV-grafiikkaa, jonka mukaan rajata): puoliskot koko korkeudelta saumasta (_sauma, muuten keskelta), kun kummastakin puoliskosta loytyy
    pesa (etsi_renkaat puoliskojen mediaanikuvasta) ja se on uskottava (PESA_*). Hallin kiviprofiili pesan sinisen savysta (LAVENTELI_PESA_H_MIN). Muuten None."""
    med = np.median(np.stack(ruudut, axis=0), axis=0).astype(np.uint8)
    x = _sauma(ruudut) or 960
    puolet = {"vasen": (0, 0, x, 1080), "oikea": (x, 0, 1920 - x, 1080)}
    laventeli = []
    alk = ASETTELU["nimi"]
    ASETTELU["nimi"] = "pesat"                        # renkaan haun varahaut (kuten muissa kuin oletusasettelussa)
    try:
        for p, (x0, y0, w, h) in puolet.items():
            # Mediaanikuva ensin; ellei pesaa loydy (pelaajia pesalla koko alun ajan), yksittaiset ruudut (pelaajat liikkuvat: jossakin ruudussa rengas on ehjempi).
            for kuva in [med] + list(ruudut):
                k = cv2.rotate(np.ascontiguousarray(kuva[y0:y0 + h, x0:x0 + w]), cv2.ROTATE_90_COUNTERCLOCKWISE)
                e = _uskottava_pesa(k, w, h)
                if e is not None:
                    break
            if e is None:
                return None
            rengas = np.zeros(k.shape[:2], np.uint8)
            cv2.ellipse(rengas, e["sin_ulko"], 255, -1)
            cv2.ellipse(rengas, e["sin_sisa"], 0, -1)
            savy = cv2.cvtColor(k, cv2.COLOR_BGR2HSV)[..., 0][cv2.erode(rengas, np.ones((5, 5), np.uint8)) > 0]
            laventeli.append(len(savy) > 0 and float(np.median(savy)) >= LAVENTELI_PESA_H_MIN)
    finally:
        ASETTELU["nimi"] = alk
    return dict(nimi="pesat", puolet=puolet, periapisteet={"vasen": (x / 2.0, 540.0), "oikea": ((1920 - x) / 2.0, 540.0)}, peitteet={},
                profiili="turku" if all(laventeli) else None)


def tunnista_asettelu(ruudut, lisaruudut=None):
    """Asettelu ruuduista (1920 x 1080, muutama ruutu videon alusta): dict(nimi, puolet, periapisteet, peitteet[, profiili]). Pesakartat alakulmissa -> "alakartat" (Turku): puoliskot
    koko korkeudelta (pesa ja hack ylhaalla), sauma kuvasta, pesakartat peitteiksi. Pesakartat ylakulmissa -> oletus (Hyvinkaa). Ei karttoja -> puoliskot pesista ("pesat",
    _pesista; ellei pesia loydy alun ruuduista, lisaruudut() antaa lisaa ruutuja pidemmalta), ellei pesia loydy -> oletus."""
    ruudut = [normalisoi(r) for r in ruudut if r is not None]
    if not ruudut:
        return dict(nimi="oletus", puolet=dict(OLETUS_PUOLET), periapisteet={}, peitteet={})
    kulmat, ylakulmat = [], []
    for r in ruudut:
        b = kp.create_blue_mask(r) > 0
        lv, yl = int(ALAKARTTA_ALUE[0] * 1920), int(ALAKARTTA_ALUE[1] * 1080)
        kulmat.append(min(b[yl:, :lv].mean(), b[yl:, 1920 - lv:].mean()))
        lv, yl = int(YLAKARTTA_ALUE[0] * 1920), int(YLAKARTTA_ALUE[1] * 1080)
        ylakulmat.append(min(b[:yl, :lv].mean(), b[:yl, 1920 - lv:].mean()))
    if np.median(kulmat) < ALAKARTTA_SININEN_MIN:
        if np.median(ylakulmat) < YLAKARTTA_SININEN_MIN:
            pesat = _pesista(ruudut)
            if pesat is None and lisaruudut is not None:           # pelaajia pesalla koko alun ajan: ruutuja pidemmalta
                pesat = _pesista(ruudut + [normalisoi(r) for r in lisaruudut() if r is not None])
            if pesat is not None:
                return pesat
        return dict(nimi="oletus", puolet=dict(OLETUS_PUOLET), periapisteet={}, peitteet={})
    x = _sauma(ruudut) or 960
    lv, yl = int(ALAKARTTA_PEITE[0] * 1920), int(ALAKARTTA_PEITE[1] * 1080)
    return dict(nimi="alakartat", puolet={"vasen": (0, 0, x, 1080), "oikea": (x, 0, 1920 - x, 1080)},
                periapisteet={"vasen": (x / 2.0, 540.0), "oikea": ((1920 - x) / 2.0, 540.0)},
                peitteet={"vasen": [(0, yl, lv, 1080)], "oikea": [(1920 - lv, yl, 1920, 1080)]})


def peite_maski(puoli, kierretty=True):
    """Puoliskon peitteiden maski (uint8, 255 = rataa, 0 = TV-grafiikkaa) puoliskon kuvassa (kierretty: kuten moodikuva) tai None, ellei peitteita ole."""
    if not PEITTEET.get(puoli):
        return None
    x0, y0, w, h = PUOLET[puoli]
    m = np.full((h, w), 255, np.uint8)
    for a, b, c, d in PEITTEET[puoli]:
        m[max(b - y0, 0):max(d - y0, 0), max(a - x0, 0):max(c - x0, 0)] = 0
    return cv2.rotate(m, cv2.ROTATE_90_COUNTERCLOCKWISE) if kierretty else m


def ilman_peitteita(kuva, puoli):
    """Kierretty puoliskon kuva, jonka TV-grafiikka on taytetty jaan varilla (kalibroinnin haut: pesakartan sininen rengas ei saa sekoittua pesaan)."""
    m = peite_maski(puoli)
    if m is None or m.shape != kuva.shape[:2]:
        return kuva
    k = kuva.copy()
    jaa = np.median(kuva[m > 0].reshape(-1, 3)[::7], axis=0) if (m > 0).any() else np.array([235, 235, 235])
    k[m == 0] = jaa.astype(np.uint8)
    return k


HOG_Y_CM = 640.0                 # hoglinen etaisyys T-viivasta
RINGS_CM = {"sin_ulko": rata.BLUE_OUTER_RADIUS_CM, "sin_sisa": rata.BLUE_INNER_RADIUS_CM,
            "pun_ulko": rata.RED_OUTER_RADIUS_CM, "pun_sisa": rata.RED_INNER_RADIUS_CM}

TOPDOWN_X_CM = (-260.0, 260.0)
TOPDOWN_Y_CM = (-450.0, 900.0)   # alhaalla hack-puoli, ylhaalla hogline ja sen ylapuoli
TOPDOWN_PPC = 2.0                # px / cm
K1_SCALE_PX = 1000.0


# =====================================================================================================================
# MOODIKUVA
# =====================================================================================================================
def moodikuvat(video, puolet=("vasen", "oikea"), vali_s=5.0, max_s=120.0, koko_video=0):
    """{puoli: (moodikuva, ruutuja)}: puoliskojen moodikuvat (mediaani), kaannettyna 90 astetta vastapaivaan, YHDELLA videon luvulla: samoista ruuduista leikataan kaikki puoliskot (ennen kutakin
    puoliskoa varten luettiin koko ruutujoukko erikseen, virrasta haku on hidasta; ks. videon_luku.py). Oletus: videon ensimmaiset max_s sekuntia vali_s valein. koko_video = n > 0: n ruutua
    tasaisesti koko videon yli (ihmiset, harjat ja kivet haviavat mediaanista; alun 2 minuutissa voi olla ihmisia viivoilla, jolloin hairiintyneet viivat eivat loydy: Ahrenberg-video)."""
    puolet = tuple(puolet)
    fps, n = vl.tiedot(video)
    if koko_video:
        paikat = np.linspace(int(20 * fps), max(int(20 * fps) + 1, n - int(20 * fps)), int(koko_video)).astype(int)
    else:
        paikat = [int(t * fps) for t in np.arange(0.0, max_s, vali_s) if int(t * fps) < n]
    rajaukset = [PUOLET[p] for p in puolet]
    ruudut = vl.lue_ruudut(video, paikat, lambda fr: [fr[y:y + h, x:x + w] for x, y, w, h in rajaukset])
    ruudut = [r for r in ruudut if r is not None]                      # ruutu, jota ei saatu luetuksi (verkkovirhe), jaa pois: muut ruudut kelpaavat
    if not ruudut:
        raise RuntimeError(f"videosta ei saatu luettua yhtaan ruutua: {video}")
    return {p: (cv2.rotate(np.median(np.stack([r[i] for r in ruudut], axis=0), axis=0).astype(np.uint8), cv2.ROTATE_90_COUNTERCLOCKWISE), len(ruudut)) for i, p in enumerate(puolet)}


def moodikuva(video, puoli, vali_s=5.0, max_s=120.0, koko_video=0):
    """Yhden puoliskon moodikuva ja ruutujen maara (kuten moodikuvat); useampaa puoliskoa varten kayta moodikuvat (yksi videon luku kaikille)."""
    return moodikuvat(video, (puoli,), vali_s, max_s, koko_video)[puoli]


# =====================================================================================================================
# TAUSTA: moodikuvaan ei saa jaada hackissa lepaavaa kivea, heittajaa eika pesassa seisovia
# =====================================================================================================================
# Seuranta toteaa hackissa lepaavan kiven vertaamalla kuvaa moodikuvaan (B-sovitus, graniittihaku). Jos kivi on lepaanyt hackissa yli puolet moodikuvan ruuduista (esim. videon
# alussa ennen pelia), se jaa taustaan, eika samaan kohtaan laskettua kivea enaa todeta: heitto jaa tunnistamatta (Julkunen - Nilhamn-Kuosmanen: keltainen kivi taustassa oikean
# paan hackissa, 14 heittoa oikean paan paista puuttui). Siksi kalibrointi tehdaan ensimmaisten TAUSTA_MIN_S sekuntien mediaanista, ja kalibroinnin jalkeen (hackien paikka tunnetaan)
# moodikuva tehdaan uudelleen ruuduista, joissa KAIKKI hackit ovat tyhjia yhta aikaa (puhdista_tausta): silloin heittoa ei ole kaynnissa eika pesassa tai hackilla seiso ketaan
# (kalibrointi tehdaan pelin alussa tai harjoituksen aikana, ei kesken pelin). Hackien tyhjyys tarkistetaan HACK_TARKISTUS_S valein: hack on tyhja, kun ruudun ei-jaata-ala hackin
# ymparistossa (pikselit, jotka poikkeavat ruudun jaan variista) on enintaan vertailuala (HACK_VERTAILU_N:s pienin) + HACK_TYHJA_VARA_CM2 (tyhjassa hackissa vain kumit ja viivat, ~1500 cm2; kivi ja
# heittaja lisaavat tuhansia). Jokaisesta jaksosta, jonka ajan kaikki hackit ovat tyhjia, otetaan mediaaniin niin monta ruutua kuin TAUSTA_VALI_S valein mahtuu, jakson keskelta
# (jakson reunoilla heittaja on juuri lahtenyt tai tulossa). Ruutuja luetaan lisaa, kunnes niita on HACK_TYHJA_N (HACK_MYOH_S:n jalkeen HACK_MYOH_N) eika mediaanin hackeissa ole kiven
# kahvaa (kivi, joka ei liikkunut koko aikana: silloin jokainen ruutu on "tyhja").
PAINOTETTU_MOODIKUVA = os.environ.get("NETTI_PAINOTETTU", "1").strip() not in ("0", "ei")   # kalibroinnin moodikuva painotettuna mediaanina (moodi_painotettu.py)
TAUSTA_VALI_S = 5.0                 # kalibroinnin moodikuvan ruutujen vali; tyhjien hackien ruudut mediaaniin vahintaan nain harvaan (s)
TAUSTA_MIN_S = 120.0                # kalibroinnin moodikuva videon (live: luvun) ensimmaisista TAUSTA_MIN_S sekunnista; tyhjia hackeja etsitaan alusta alkaen ...
TAUSTA_JATKO_S = 30.0               # ... ja ellei ruutuja ole tarpeeksi, luetaan lisaa taman kokoisin paloin ...
TAUSTA_MAX_S = 600.0                # ... enintaan tahan asti (s alusta)
ASETTELU_RUUDUT_S = 10.0            # asettelu (tunnista_asettelu) tunnistetaan videon alun ruuduista: 0 ... ASETTELU_RUUDUT_S s ...
ASETTELU_VALI_S = 2.0               # ... nain valein
ASETTELU_LISA_S = 60.0              # ilman pesakarttoja, ellei pesia loydy alusta: ruutuja lisaa ASETTELU_RUUDUT_S ... ASETTELU_LISA_S s ...
ASETTELU_LISA_VALI_S = 5.0          # ... nain valein
HACK_TARKISTUS_S = 1.0              # hackien tyhjyys tarkistetaan nain usein (s): 5 s:n valein Julkusen 10 minuutista loytyi 4 ruutua, joissa molemmat hackit tyhjia, 1 s:n valein 21 s
HACK_TAUSTA_X_CM = (-55.0, 55.0)    # hackin ymparisto: lepaava kivi on jalkatukien (keskikohdat +-15 cm) edessa, keskikohta |X| <~ 40 cm + sade 14,5 cm (seurannan hakualue
                                    # netti_seuranta.HACK_X +-75 on vain hakualue; leveampi laatikko ottaisi mukaan sivulla seisovat ja sailytetyt kivet) ...
HACK_TAUSTA_Y_CM = (-390.0, -205.0)  # ... Y: seurannan HACK_Y -370...-225 + vara; Y = -205 jattaa pesan takaosan pois (takaviiva -183: pesan kivi ei ole hackin taustaa)
HACK_TAUSTA_Z_CM = (0.0, 15.0)      # kiven korkeus kahvan levyyn asti: matala kamera (~5 m, 21 m paassa) vie 15 cm:n korkeuden kuvassa ~60 cm taaemmas; 30 cm ulottui jo laidan
                                    # taakse sailytettyihin kiviin
HACK_MARGINAALI_PX = 6
HACK_JAA_ERO = 30                   # pikseli on jaata, kun sen ero ruudun jaan variin (hack-alueen mediaani, suurin kanava) on alle taman
HACK_JAA_POIKKEAMA = 40             # ruudun jaan vari saa poiketa moodikuvan jaan variista enintaan taman (suurin kanava): muuten ruutu ei kelpaa (musta ruutu, grafiikka, kamera vaihtui)
HACK_TYHJA_VARA_CM2 = 300.0         # hack on tyhja, kun ruudun ei-jaata-ala on enintaan vertailuala + tama (Julkunen: tyhjat 1380-1560 cm2, kivi tai heittaja 3000-34000 cm2)
HACK_TYHJA_VARA_TURKU_CM2 = 1300.0  # Turun kuva (kiviprofiili turku): tyhjan hackin ala on 720p-virrassa valilla 2300-3700 cm2 (naarmut, kohina, sumeat ruudut); hackissa lepaava kivi lisaa noin 2000 cm2
HACK_VERTAILU_N = 5                 # vertailuala = nain mones pienin ala: yksittainen sumea ruutu (videon ensimmaiset ruudut) ei saa maarata rajaa
HACK_TYHJA_N = 8                    # moodikuvaan tarvitaan nain monta ruutua, joissa kaikki hackit ovat tyhjia ...
HACK_MYOH_S = 240.0                 # ... tai kun ruutuja on luettu tahan asti (s alusta), riittaa ...
HACK_MYOH_N = 4                     # ... nain monta (Julkunen: 270 s, 6 ruutua; 600 s:iin asti ei tullut lisaa) ...
HACK_TYHJA_MIN_N = 3                # ... ellei niitakaan kerry, moodikuva tehdaan silti, jos ruutuja on vahintaan tama (varoitus); muuten vain hackin alue puolen omista tyhjan hackin ruuduista
HACK_KAHVA_MIN_CM2 = 45.0           # mediaanin kahvan varinen alue vahintaan tama: kivi taustassa (netti_seuranta: kahvan ala >= 89 cm2, osittain peitetty runkoviritys 0,5 x)
HACK_SAUMA_SIGMA_PX = 4.0           # hackin alueen ja muun moodikuvan sauma pehmennetaan (kuten netti_tausta.py)
HACK_JPEG_LAATU = 95                # tyhjien hackien ruudut sailytetaan JPEG-pakattuina, kunnes valinta on valmis (2 min sekunnin valein: ~240 puoliskoa)

# Sinisen renkaan maskissa voi olla rako (rengasta halkova viiva, tai moodikuvassa renkaan paalla seisova pelaaja / kivi: yli puolet 2 minuutin ruuduista), jolloin sisaellipsia ei synny.
# Rako suljetaan kasvavin morfologisin sulkemisin. Seniorien SM 12/2026: 3 / 7 pelin alun moodikuvassa rako vaati 35 px (25 px ei riittanyt); varakalibrointi koko videon yli antoi
# silloin jarjettoman mallin (k1 -1,1), ja peli jai ilman heittoja.
RENGAS_SULKEMISET_PX = (9, 15, 25, 35, 51)
# Jos sulkeminenkaan ei riita (kulunut / huurtunut kohta, jossa sininen nakyy harmaana: Sauna Open 2026 ja Kalpamaa-Kauste
# vasen puolisko, rako yli 51 px), sininen rengas haetaan saateittain (sininen_sateittain): RENGAS_SADE_N sadetta, joista
# sinista pitaa olla vahintaan RENGAS_SADE_MIN_KATTAVUUS:lla.
RENGAS_SADE_N = 720
RENGAS_SADE_MIN_KATTAVUUS = 0.6
RENGAS_PUOLIKAS_MIN = 0.4
PUN_SIN_MIN_SUHDE = 0.2             # punaisen renkaan ulkoellipsin iso akseli vahintaan tama osuus sinisen ulkoellipsin isosta akselista (renkaissa 61 / 183 = 0,33)
RENGAS_MUU_SININEN_N = 2            # sininen "rengas", jonka sisalla ei ole punaista, poistetaan maskista ja haetaan uudelleen enintaan nain monta kertaa

# Kalibroinnin uskottavuus: tata huonompi malli hylataan (poikkeus -> varakalibrointi tai videoon sopiva vanha kalibrointi), koska se pilaa koko pelin seurannan. Hyvat kalibroinnit
# (12 kansiota + Seniorien SM:n onnistuneet): k1 -0,015...+0,04, sinisen ulkoreunan reunasovituksen RMS 0,37-0,52 cm. Hylatyt (Seniorien SM 12/2026, varakalibrointi koko videon
# yli, renkaan paalla kivia): k1 -0,94...-1,18, sinisen ulkoreunan RMS 3,8-4,0 cm, hoglinea ei loytynyt.
K1_MAX = 0.3
SIN_ULKO_RMS_MAX_CM = 1.5
HOG_MIN_N, KESKI_MIN_N = 10, 20                           # puuttuvat_viivat: viiva on varmistettu, kun reunapisteita on vahintaan nain monta (hyvissa kalibroinneissa 45-75 ja 35-58; peitetysta keskiviivasta
                                                          # loytyi kokeessa 11-13 vaaraa pistetta ja suunta jai 2 astetta vaaraksi)
HOG_KAPEA_CM = 8.0                                        # hogreunat: alle taman levyinen viiva (jossain halleissa noin 5 cm, saannoissa 10,16 cm) mitataan vain sisareunasta
HOG_KAPEA_MIN_N = 20                                      # ... ja vain, jos nain moni piste on samalla suoralla (naarmu tai varjo ei kelpaa)
SIN_ULKO_RMS_OSITTAIN_CM, SIN_ULKO_OSUUS = 2.5, 0.75      # ... paitsi jos vain pieni osa kehasta on pielessa (epauskottava_kalibrointi)

# T-viivan ja keskiviivan ehdokassegmenttien suoran suurin etaisyys napin (punaisen sisaellipsin) keskipisteesta. Oikeat viivat: 0-6 px; vaarat valinnat
# Seniorien SM 12/2026 moodikuvissa: 25-49 px napin ohi.
VIIVA_NAPPI_TOL_PX = 12.0
# Viivahaku napin kautta (viiva_napin_kautta): kulmat perussuunnasta (vaaka = keskiviiva, pysty = T-viiva) +- VIIVA_KULMA_MAX_DEG
# VIIVA_KULMA_ASKEL_DEG:n valein; viivalla pitaa olla vahintaan VIIVA_MIN_NAYTTEET jaapikselia talon ulkopuolella.
VIIVA_KULMA_MAX_DEG = 30.0
VIIVA_KULMA_ASKEL_DEG = 0.1
VIIVA_MIN_NAYTTEET = 80
# Napin kautta loytyneen T-viivan suurin kulmaero sinisen renkaan akselista (t_akselilta), muussa kuin oletusasettelussa. Turussa pesa on maalattu yhtenaiseksi eika T-viivaa nay:
# haku loysi oikealla puoliskolla jaan uurteen tai laidan 27-32 astetta vinossa, ja kalibrointi meni pieleen (N6_-KcwwhIg: k1 -8,8). Oikea T-viiva poikkeaa akselista 0-4 astetta
# (perspektiivi), Hyvinkaalla 0-0,2 astetta.
T_AKSELI_MAX_DEG = 10.0


def _aikasarja(t0, t1, vali_s):
    """Ajat t0, t0 + vali_s, ... < t1 (pyoristettyina: samat ajat ovat samoja avaimia)."""
    return [round(t0 + i * vali_s, 6) for i in range(max(0, int(math.ceil((t1 - t0) / vali_s - 1e-9))))]


def _ruutu_ajassa(t, fps):
    return int(t * fps + 1e-6)


class HakuLukija:
    """Tiedosto tai virta, josta voi hakea (VOD): ruudut paikoista usealla lukijalla rinnakkain (videon_luku)."""
    haettava = True

    def __init__(self, video):
        self.video = video
        self.fps, self.n = vl.tiedot(video)

    def lue_ajoin(self, t0, t1, kasittele, vali_s=TAUSTA_VALI_S):
        """[(t, kasittele(t, ruutu))] ruuduista t0, t0 + vali_s, ... < t1 (s videon alusta); lukematta jaaneet (videon loppu, verkkovirhe) pois."""
        ajat = [t for t in _aikasarja(t0, t1, vali_s) if self.n <= 0 or _ruutu_ajassa(t, self.fps) < self.n]
        tulos = vl.lue_ruudut(self.video, [_ruutu_ajassa(t, self.fps) for t in ajat], lambda i, ruutu: kasittele(ajat[i], ruutu), indeksi=True)
        return [(t, r) for t, r in zip(ajat, tulos) if r is not None]

    def lue(self, t0, t1, kasittele, vali_s=TAUSTA_VALI_S):
        """[kasittele(ruutu)] ruuduista t0, t0 + vali_s, ... < t1."""
        return [r for _, r in self.lue_ajoin(t0, t1, lambda t, ruutu: kasittele(ruutu), vali_s)]

    def lue_koko(self, n, kasittele):
        """n ruutua tasaisesti koko videon yli (alusta ja lopusta 20 s pois, kuten moodikuvat(koko_video=n))."""
        paikat = np.linspace(int(20 * self.fps), max(int(20 * self.fps) + 1, self.n - int(20 * self.fps)), int(n)).astype(int)
        return [r for r in vl.lue_ruudut(self.video, paikat, kasittele) if r is not None]


class VirtaLukija:
    """Live-virta: taaksepain ei voi hakea, joten ruudut luetaan eteenpain. Aika = luettujen ruutujen maara / fps luvun alusta; ruutu vali_s:n valein kasitellaan, valiruudut vain ohitetaan (grab).
    Verkkovirran katkon jalkeen virta avataan uudelleen (enintaan uudelleen kertaa; aika jatkuu luettujen ruutujen maarasta, katkon aikana ohi menneet ruudut puuttuvat)."""
    haettava = False

    def __init__(self, osoite, kaappaus=None, uudelleen=3):
        self.osoite = osoite
        self.cap = kaappaus if kaappaus is not None else self._avaa()
        self.uudelleen = uudelleen if kaappaus is None and "://" in str(osoite) else 0            # tiedosto: loppu on loppu (uudelleenavaus aloittaisi alusta)
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 0.0
        self.fps = fps if 5.0 <= fps <= 120.0 else 30.0
        self.i = 0                          # luettujen ruutujen maara (seuraavan ruudun numero)
        self.loppu = False

    def _avaa(self):
        cap = cv2.VideoCapture(self.osoite, cv2.CAP_FFMPEG) if "://" in str(self.osoite) else cv2.VideoCapture(self.osoite)
        if not cap.isOpened():
            raise RuntimeError(f"virtaa ei voi avata: {self.osoite}")
        return cap

    def _katko(self):
        if self.uudelleen <= 0:
            self.loppu = True
            return False
        self.uudelleen -= 1
        self.cap.release()
        try:
            self.cap = self._avaa()
            return True
        except RuntimeError:
            self.loppu = True
            return False

    def _seuraava(self, lue):
        """(ok, ruutu): seuraava ruutu (lue = False: vain ohitetaan)."""
        while True:
            if self.cap.grab():
                self.i += 1
                if not lue:
                    return True, None
                ok, kuva = self.cap.retrieve()
                if ok:
                    return True, normalisoi(kuva)
            if not self._katko():
                return False, None

    def lue_ajoin(self, t0, t1, kasittele, vali_s=TAUSTA_VALI_S):
        out = []
        for t in _aikasarja(t0, t1, vali_s):
            if self.loppu:
                break
            k = _ruutu_ajassa(t, self.fps)
            while self.i < k:
                if not self._seuraava(False)[0]:
                    return out
            ok, kuva = self._seuraava(True)
            if not ok:
                break
            out.append((t, kasittele(t, kuva)))
        return out

    def lue(self, t0, t1, kasittele, vali_s=TAUSTA_VALI_S):
        return [r for _, r in self.lue_ajoin(t0, t1, lambda t, ruutu: kasittele(ruutu), vali_s)]

    def sulje(self):
        self.cap.release()


def hack_laatikko(kal, marg_px=HACK_MARGINAALI_PX):
    """Hackin ympariston (HACK_TAUSTA_*) suorakulmio moodikuvassa (kierretty puolisko ilman linssikorjausta, kuten moodikuva_<puoli>.png): (x0, y0, x1, y1).
    kal: kalibrointi_<puoli>.json:n sisalto (K, R, t antavat linssikorjatun kuvan pisteen; _distort_px vie sen moodikuvaan)."""
    K, R, t = (np.array(kal[k], np.float64) for k in ("K", "R", "t"))
    P = np.array([(x, y, z) for x in HACK_TAUSTA_X_CM for y in HACK_TAUSTA_Y_CM for z in HACK_TAUSTA_Z_CM])
    u, v = kivimalli.project_3d(K, R, t, P)
    p = _distort_px(np.column_stack([u, v]), float(kal["k1"]), np.array(kal["kuvan_keskipiste"], np.float64))
    _, _, w, h = PUOLET[kal["puoli"]]                      # kierretty kuva: leveys = puoliskon korkeus, korkeus = puoliskon leveys
    x0, y0 = max(int(np.floor(p[:, 0].min())) - marg_px, 0), max(int(np.floor(p[:, 1].min())) - marg_px, 0)
    x1, y1 = min(int(np.ceil(p[:, 0].max())) + marg_px + 1, h), min(int(np.ceil(p[:, 1].max())) + marg_px + 1, w)
    return x0, y0, x1, y1


def hack_skaala(kal):
    """Kuvamittakaava (px / cm) hackin kohdalla maan tasossa."""
    K, R, t = (np.array(kal[k], np.float64) for k in ("K", "R", "t"))
    Y = 0.5 * (HACK_TAUSTA_Y_CM[0] + HACK_TAUSTA_Y_CM[1])
    u, v = kivimalli.project_3d(K, R, t, np.array([(0.0, Y, 0.0), (5.0, Y, 0.0), (0.0, Y + 5.0, 0.0)]))
    return float(np.sqrt(np.hypot(u[1] - u[0], v[1] - v[0]) * np.hypot(u[2] - u[0], v[2] - v[0])) / 5.0)


def hack_leike(puolisko, laatikko):
    """Moodikuvan suorakulmio laatikko = (x0, y0, x1, y1) rajatusta, kiertamattomasta puoliskosta (leveys W): kierretyn kuvan rivit y ovat puoliskon sarakkeita W - 1 - y ja sarakkeet x
    puoliskon riveja, joten vain tarvittava pala kierretaan (= cv2.rotate(puolisko, 90 vastapaivaan)[y0:y1, x0:x1])."""
    x0, y0, x1, y1 = laatikko
    w = puolisko.shape[1]
    return cv2.rotate(np.ascontiguousarray(puolisko[x0:x1, w - y1:w - y0]), cv2.ROTATE_90_COUNTERCLOCKWISE)


def hack_leike_ruudusta(ruutu, puoli, laatikko):
    """hack_leike suoraan alkuperaisesta ruudusta (1920 x 1080)."""
    x, y, w, h = PUOLET[puoli]
    return hack_leike(ruutu[y:y + h, x:x + w], laatikko)


def _kahvat(kuva, min_px):
    """Kiven kahvan variset alueet kuvassa (kivi_netti.kahva_maski, kuten seurannan kahvahaku): [(vari, ala_px)], ala >= min_px."""
    import kivi_netti as kv                                # kivi_netti tuo taman moduulin: tuonti vasta tarvittaessa
    out = []
    for vari in ("keltainen", "punainen"):
        m = cv2.morphologyEx(kv.kahva_maski(kuva, vari, types.SimpleNamespace(kivi=kiviprofiili())), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        n, _, st, _ = cv2.connectedComponentsWithStats(m)
        out += [(vari, int(st[k, cv2.CC_STAT_AREA])) for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= min_px]
    return out


def hack_jaan_vari(kuva):
    """Kuvan (hackin leike) jaan vari: mediaani (jaa on enemmistona)."""
    return np.median(kuva.reshape(-1, 3), axis=0)


def hack_ei_jaata(leike, jaa_ref):
    """Leikkeen ei-jaata-ala pikseleina: pikselit, jotka poikkeavat jaan variista samalla etaisyydella kamerasta vahintaan HACK_JAA_ERO (suurin kanava). Jaan savy muuttuu
    etaisyyden mukaan (Turku: takaa kellertava, edesta sinertava), joten vari on kunkin sarakkeen (= etaisyys) mediaani tasoitettuna; jos se on kaukana koko leikkeen mediaanista (ihminen
    peittaa yli puolet), kaytetaan koko leikkeen mediaania. None, jos ruudun jaan vari poikkeaa moodikuvan jaan
    variista jaa_ref yli HACK_JAA_POIKKEAMA (musta tai vaalennettu ruutu, grafiikka, toinen kamera: ruutu ei kelpaa, vaikka sen 'ei-jaata' olisi pieni)."""
    jaa = hack_jaan_vari(leike)
    if np.max(np.abs(jaa - jaa_ref)) > HACK_JAA_POIKKEAMA:
        return None
    r = 9
    e = np.pad(np.median(leike, axis=0).astype(np.float32), ((r, r), (0, 0)), mode="edge")
    paik = np.column_stack([np.convolve(e[:, c], np.full(2 * r + 1, 1.0 / (2 * r + 1)), "valid") for c in range(3)])
    paik = np.where((np.max(np.abs(paik - jaa), axis=1) > HACK_JAA_POIKKEAMA)[:, None], jaa, paik)
    return int(np.count_nonzero(np.max(np.abs(leike.astype(np.float32) - paik[None]), axis=2) >= HACK_JAA_ERO))


def tyhjat_jaksot(ajat, tarkistus_s=HACK_TARKISTUS_S):
    """Tyhjien hetkien ajat (nousevassa jarjestyksessa) yhtenaisiksi jaksoiksi [(alku, loppu)]: perakkaiset tarkistukset (vali enintaan tarkistus_s) samaan jaksoon.
    Puuttuva tarkistus (ruutua ei saatu luetuksi) katkaisee jakson."""
    out = []
    for t in ajat:
        if out and t - out[-1][1] <= tarkistus_s + 1e-6:
            out[-1][1] = t
        else:
            out.append([t, t])
    return [tuple(j) for j in out]


def valitse_keskelta(jaksot, vali_s=TAUSTA_VALI_S, tarkistus_s=HACK_TARKISTUS_S):
    """Mediaanin ruutujen ajat tyhjista jaksoista: jokaisesta jaksosta niin monta kuin vali_s:n valein mahtuu, jakson keskelta (tarkistusten ruudukossa); edellisen jakson
    viimeisesta ruudusta vahintaan vali_s."""
    out = []
    for a, b in jaksot:
        if out:
            a = max(a, round(out[-1] + vali_s, 6))
        if a > b + 1e-6:
            continue
        k = int(math.floor((b - a) / vali_s + 1e-6)) + 1
        vara = math.floor(((b - a) - (k - 1) * vali_s) / 2.0 / tarkistus_s + 1e-6) * tarkistus_s     # jakson keskelle, tarkistusten ruudukossa
        out += [round(a + vara + i * vali_s, 6) for i in range(k)]
    return out


def _jpeg(kuva):
    return cv2.imencode(".jpg", kuva, [cv2.IMWRITE_JPEG_QUALITY, HACK_JPEG_LAATU])[1]


def _jpegista(data):
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _ajat_tekstina(ajat):
    return ", ".join(f"{t:g}" for t in ajat) + " s"


class TaustanKeruu:
    """Tyhjien hackien haku ruuduista (ks. TAUSTA): tarkistetut ajat ja niiden ei-jaata-alat, ruudut joissa kaikki hackit ovat tyhjia (JPEG, kiertamattomat puoliskot) ja kunkin puolen
    tyhjan hackin leikkeet. Kun vertailuala (HACK_VERTAILU_N:s pienin) pienenee, raja tiukkenee: aiemmin tyhja voi muuttua ei-tyhjaksi, mutta ei painvastoin, joten ruudut, jotka eivat ole tyhjia
    nykyisella rajalla, voidaan unohtaa.
    puolet: puoliskojen nimet, alueet = {puoli: (hack_laatikko, hack_skaala)}, jaa = {puoli: moodikuvan jaan vari hackin laatikossa}."""

    def __init__(self, puolet, alueet, jaa):
        self.puolet, self.alueet, self.jaa = tuple(puolet), alueet, jaa
        self.ala = {}                                      # t -> {puoli: ei-jaata-ala px | None}
        self.pienimmat = {p: [] for p in self.puolet}      # HACK_VERTAILU_N pieninta alaa nousevassa jarjestyksessa
        self.vara = HACK_TYHJA_VARA_TURKU_CM2 if kiviprofiilin_nimi() == "turku" else HACK_TYHJA_VARA_CM2
        self.kuvat = {}                                    # t -> [JPEG per puoli]: kaikki hackit tyhjia
        self.leikkeet = {p: {} for p in self.puolet}       # t -> hackin leike: puolen hack tyhja

    def raja(self, p):
        if len(self.pienimmat[p]) < HACK_VERTAILU_N:
            return math.inf
        return self.pienimmat[p][-1] + self.vara * self.alueet[p][1] ** 2

    def rajat(self):
        return {p: self.raja(p) for p in self.puolet}

    def tyhja(self, p, t):
        a = self.ala[t][p]
        return a is not None and a <= self.raja(p)

    def mittaa(self, rajat, puoliskot, jpeg=None):
        """Yhden ruudun mittaus (lukusaikeessa): puoliskot = kiertamattomat puoliskot puolet-jarjestyksessa, rajat = self.rajat() ennen lukua (vanhempi raja on vahintaan yhta
        suuri kuin lopullinen: ruutu, joka ei ole sen alla tyhja, ei ole tyhja myohemminkaan). -> (alat, leikkeet, jpeg): leikkeet vain tyhjista hackeista, jpeg vain, jos kaikki ovat
        tyhjia (jpeg-argumentti: valmiiksi pakattu)."""
        alat, leikkeet = {}, {}
        for p, ps in zip(self.puolet, puoliskot):
            leike = hack_leike(ps, self.alueet[p][0])
            alat[p] = hack_ei_jaata(leike, self.jaa[p])
            if alat[p] is not None and alat[p] <= rajat[p]:
                leikkeet[p] = leike
        kaikki = len(leikkeet) == len(self.puolet)
        return alat, leikkeet, ((jpeg if jpeg is not None else [_jpeg(ps) for ps in puoliskot]) if kaikki else None)

    def mittaa_ruutu(self, rajat, ruutu):
        return self.mittaa(rajat, [ruutu[y:y + h, x:x + w] for x, y, w, h in (PUOLET[p] for p in self.puolet)])

    def lisaa(self, tulokset):
        """tulokset: [(t, (alat, leikkeet, jpeg))] mittaa-funktiosta. Paivittaa pienimmat alat ja unohtaa ruudut, jotka eivat ole tyhjia uudella rajalla."""
        for t, (alat, leikkeet, jpeg) in tulokset:
            self.ala[t] = alat
            for p in self.puolet:
                if alat[p] is not None:
                    self.pienimmat[p] = sorted(self.pienimmat[p] + [alat[p]])[:HACK_VERTAILU_N]
                if p in leikkeet:
                    self.leikkeet[p][t] = leikkeet[p]
            if jpeg is not None:
                self.kuvat[t] = jpeg
        for p in self.puolet:
            for t in [t for t in self.leikkeet[p] if not self.tyhja(p, t)]:
                del self.leikkeet[p][t]
        for t in [t for t in self.kuvat if not all(self.tyhja(p, t) for p in self.puolet)]:
            del self.kuvat[t]

    def valinta(self, puolet=None):
        """Mediaanin ruutujen ajat: jaksot, joina puolet-puoliskojen (oletus: kaikki) hackit ovat tyhjia, ja niiden keskelta TAUSTA_VALI_S valein. -> (ajat, jaksot, tyhjia_s)."""
        puolet = self.puolet if puolet is None else tuple(puolet)
        tyhjat = [t for t in sorted(self.ala) if all(self.tyhja(p, t) for p in puolet)]
        jaksot = tyhjat_jaksot(tyhjat)
        return valitse_keskelta(jaksot), jaksot, len(tyhjat)

    def tila(self, t_luettu):
        """dict(ok, riittaa, ajat, jaksot, tyhjia_s, kahvat = {puoli: [(vari, ala_cm2)]}): kahvat = valittujen ruutujen hackin mediaanin kiven kahvan variset alueet (kivi, joka ei
        liikkunut koko aikana). riittaa = ruutuja vahintaan HACK_TYHJA_N, tai HACK_MYOH_N, kun ruutuja on luettu t_luettu >= HACK_MYOH_S sekuntiin asti; ok = riittaa eika kahvoja."""
        ajat, jaksot, tyhjia = self.valinta()
        kahvat = {p: self.kahvat(p, ajat) for p in self.puolet}
        riittaa = len(ajat) >= HACK_TYHJA_N or (t_luettu >= HACK_MYOH_S - 1e-6 and len(ajat) >= HACK_MYOH_N)
        return dict(ok=riittaa and not any(kahvat.values()), riittaa=riittaa, ajat=ajat, jaksot=jaksot, tyhjia_s=tyhjia, kahvat=kahvat)

    def hack_mediaani(self, p, ajat):
        return np.median(np.stack([self.leikkeet[p][t] for t in ajat], axis=0), axis=0).astype(np.uint8) if ajat else None

    def kahvat(self, p, ajat):
        s2 = self.alueet[p][1] ** 2
        m = self.hack_mediaani(p, ajat)
        return [(v, a / s2) for v, a in _kahvat(m, HACK_KAHVA_MIN_CM2 * s2)] if m is not None else []

    def moodikuva(self, i, ajat):
        """Puolen puolet[i] moodikuva (kierretty kuten moodikuva_<puoli>.png) ruutujen ajat mediaanista."""
        return cv2.rotate(np.median(np.stack([_jpegista(self.kuvat[t][i]) for t in ajat], axis=0), axis=0).astype(np.uint8), cv2.ROTATE_90_COUNTERCLOCKWISE)

    def selitys(self, t):
        osat = [f"kaikki hackit tyhjia {t['tyhjia_s']} s ({len(t['jaksot'])} jaksoa), mediaaniin {len(t['ajat'])} ruutua"
                + ("" if t["riittaa"] else f" (tarvitaan {HACK_TYHJA_N}, {HACK_MYOH_S:.0f} s:n jalkeen {HACK_MYOH_N})")]
        for p in self.puolet:
            if t["kahvat"][p]:
                osat.append(f"{p}: mediaanin hackissa kiven kahva (" + ", ".join(f"{v} {a:.0f} cm2" for v, a in t["kahvat"][p]) + ")")
        return ("valmis: " if t["ok"] else "") + "; ".join(osat)


def kirjoita_hack(polku, laatikko, mediaani):
    """Hackin alue (laatikko) moodikuvaan polku mediaanista; sauma pehmennetaan (HACK_SAUMA_SIGMA_PX), laatikon sisaosa korvataan kokonaan."""
    pohja = cv2.imread(polku)
    x0, y0, x1, y1 = laatikko
    uusi = pohja.copy()
    uusi[y0:y1, x0:x1] = mediaani
    m = np.zeros(pohja.shape[:2], np.float32)
    m[y0:y1, x0:x1] = 1.0
    m = cv2.GaussianBlur(m, (0, 0), HACK_SAUMA_SIGMA_PX)
    r = int(3 * HACK_SAUMA_SIGMA_PX)
    m[y0 + r:y1 - r, x0 + r:x1 - r] = 1.0
    m[:y0], m[y1:], m[:, :x0], m[:, x1:] = 0.0, 0.0, 0.0, 0.0     # laatikon ulkopuolella vanha moodikuva sellaisenaan
    cv2.imwrite(polku, (pohja.astype(np.float32) * (1.0 - m[..., None]) + uusi.astype(np.float32) * m[..., None]).round().astype(np.uint8))


HACK_PEITTO_PUUTE_MAX = 0.005      # painotettu moodikuva: hackin alueesta enintaan nain suuri osa saa jaada nakematta tyhjana (kivi: ~4 %)


def hack_nahty_tyhjana(peitto, laatikko):
    """Osuus hackin laatikosta, jota ei nahty tyhjana (painotetun moodikuvan 1. kierroksen peitto < PEITTO_MIN)."""
    x0, y0, x1, y1 = laatikko
    return float((peitto[y0:y1, x0:x1] < moodi_painotettu.PEITTO_MIN).mean())


def puhdista_tausta(lukija, puolet, ulos, alku, t_luettu, tulosta=print, takaraja=None, painotetut=None):
    """Moodikuvat ruuduista, joissa kaikki hackit ovat tyhjia (ks. TAUSTA). kalibrointi_<puoli>.json ja moodikuva_<puoli>.png on jo kirjoitettu (hackien paikka, jaan vari).
    alku = [(t, [JPEG-pakattu kiertamaton puolisko per puoli])]: kalibroinnin aikana HACK_TARKISTUS_S valein luetut ruudut t_luettu sekuntiin asti. Ellei ruutuja ole HACK_TYHJA_N
    (HACK_MYOH_S:n jalkeen HACK_MYOH_N) tai mediaanin hackissa on kiven kahva, luetaan TAUSTA_JATKO_S kerrallaan lisaa enintaan TAUSTA_MAX_S:iin. Moodikuva kirjoitetaan valittujen ruutujen mediaanista (vahintaan
    HACK_TYHJA_MIN_N eika puolen hackissa kahvaa); muuten puolen hackin alue (kirjoita_hack) sen omista tyhjan hackin ruuduista, tai moodikuva jaa ennalleen (varoitus).
    takaraja: time.monotonic()-hetki, jonka jalkeen lisaruutuja ei enaa lueta (virran luku voi olla hidasta: kalibroinnin aikaraja ei saa ylittya), None = ei rajaa.
    painotetut = {puoli: 1. kierroksen peitto | None}: puolet, joiden moodikuva on jo painotettu mediaani (moodi_painotettu: ihmiset ja kivet pois pikseleittain, eika hackien tarvitse
    olla yhta aikaa tyhjia). Jos hackin alue nahtiin painotetussa tyhjana (hack_nahty_tyhjana), moodikuva jaa sellaisenaan ("painotettu"); muuten (hackissa lepasi kivi koko alun
    ajan, tai peitto puuttuu) vain hackin alue kirjoitetaan ruuduista, joissa taman puolen hack on tyhja ("painotettu_hack"), ja niita luetaan tarvittaessa lisaa.
    Palauttaa dict(tila, kirjoitettu = {puoli: "moodikuva" | "painotettu" | "painotettu_hack" | "hack" | None}, keruu); tila ja keruu ovat None, ellei ruutuja tarvittu."""
    puolet = tuple(puolet)
    painotetut = dict(painotetut or {}) if not isinstance(painotetut, (set, frozenset, tuple, list)) else {p: None for p in painotetut}
    alueet, jaa = {}, {}
    for p in puolet:
        with open(os.path.join(ulos, f"kalibrointi_{p}.json")) as f:
            kal = json.load(f)
        alueet[p] = (hack_laatikko(kal), hack_skaala(kal))
        x0, y0, x1, y1 = alueet[p][0]
        jaa[p] = hack_jaan_vari(cv2.imread(os.path.join(ulos, f"moodikuva_{p}.png"))[y0:y1, x0:x1])
    kirjoitettu = {}
    for p in puolet:
        if p in painotetut and painotetut[p] is not None:
            puute = hack_nahty_tyhjana(painotetut[p], alueet[p][0])
            if puute <= HACK_PEITTO_PUUTE_MAX:
                kirjoitettu[p] = "painotettu"
                tulosta(f"tausta ({p}): hackin alue nahty tyhjana painotetussa moodikuvassa (nakematta {puute * 100:.1f} %): moodikuva valmis, lisaruutuja ei tarvita")
            else:
                tulosta(f"tausta ({p}): hackin alueesta {puute * 100:.1f} % ei nahty tyhjana painotetussa moodikuvassa (kivi hackissa koko alun ajan?): hackin alue ruuduista, "
                        "joissa taman puolen hack on tyhja")
    tarvitaan = [p for p in puolet if p not in kirjoitettu]
    if not tarvitaan:
        return dict(tila=None, kirjoitettu=kirjoitettu, keruu=None)
    omat_puolet = [p for p in tarvitaan if p in painotetut]          # painotettu: vain oman puolen hackin tyhjat ruudut

    def omat(p, t):
        o, _, _ = keruu.valinta((p,))
        riittaa = len(o) >= HACK_TYHJA_N or (t >= HACK_MYOH_S - 1e-6 and len(o) >= HACK_MYOH_N)
        return o, riittaa, keruu.kahvat(p, o)

    def valmis(tila, t):
        return all((lambda o: o[1] and not o[2])(omat(p, t)) if p in omat_puolet else tila["ok"] for p in tarvitaan)

    def selitys(tila, t):
        osat = [keruu.selitys(tila)] if len(omat_puolet) < len(tarvitaan) else []
        for p in omat_puolet:
            o, riittaa, kahvat = omat(p, t)
            osat.append(f"{p}: oma hack tyhja {len(o)} ruudussa" + ("" if riittaa else f" (tarvitaan {HACK_TYHJA_N}, {HACK_MYOH_S:.0f} s:n jalkeen {HACK_MYOH_N})")
                        + ("" if not kahvat else ", mediaanissa kiven kahva"))
        return "; ".join(osat)
    keruu = TaustanKeruu(puolet, alueet, jaa)
    if alku:
        rajat = keruu.rajat()
        keruu.lisaa([(t, keruu.mittaa(rajat, [_jpegista(j) for j in jpeg], jpeg)) for t, jpeg in alku])
    tila = keruu.tila(t_luettu)
    if alku:
        tulosta(f"tausta: hackien tyhjyys tarkistettu {HACK_TARKISTUS_S:g} s valein 0-{t_luettu:.0f} s: {selitys(tila, t_luettu)}" + ("" if valmis(tila, t_luettu) else ": luetaan lisaa"))
    else:
        tulosta(f"tausta: hackien tyhjyys tarkistetaan {HACK_TARKISTUS_S:g} s valein videon alusta")
    t = t_luettu
    while not valmis(tila, t) and t < TAUSTA_MAX_S - 1e-9:
        if takaraja is not None and time.monotonic() > takaraja:
            tulosta(f"tausta: aikaraja tuli vastaan ({t:.0f} s luettu): lisaruutuja ei lueta")
            break
        t1 = min(t + TAUSTA_JATKO_S, TAUSTA_MAX_S)
        rajat = keruu.rajat()
        uudet = lukija.lue_ajoin(t, t1, lambda _t, ruutu: keruu.mittaa_ruutu(rajat, ruutu), vali_s=HACK_TARKISTUS_S)
        t = t1
        if not uudet:
            tulosta(f"tausta: video loppui ({t:.0f} s)")
            break
        keruu.lisaa(uudet)
        tila = keruu.tila(t)
        tulosta(f"tausta: 0-{t:.0f} s: {selitys(tila, t)}")
    ajat = tila["ajat"]
    if ajat and len(omat_puolet) < len(tarvitaan):
        tulosta(f"tausta: tyhjat jaksot {', '.join(f'{a:g}' if a == b else f'{a:g}-{b:g}' for a, b in tila['jaksot'])} s; mediaanin ruudut {_ajat_tekstina(ajat)}")
    for i, p in enumerate(puolet):
        if p not in tarvitaan:
            continue
        polku = os.path.join(ulos, f"moodikuva_{p}.png")
        kirjoitettu[p] = None
        if p in omat_puolet:
            o, riittaa, kahvat_p = omat(p, t)
            if len(o) >= HACK_TYHJA_MIN_N and not kahvat_p:
                kirjoita_hack(polku, alueet[p][0], keruu.hack_mediaani(p, o))
                kirjoitettu[p] = "painotettu_hack"
                tulosta(f"tausta ({p}): painotettuun moodikuvaan kirjoitettu hackin alue {len(o)} ruudun mediaanista, joissa taman puolen hack tyhja ({_ajat_tekstina(o)})")
                if riittaa:
                    continue
                syy = f"vain {len(o)} ruutua, joissa taman puolen hack tyhja (tarvitaan {HACK_TYHJA_N}, {HACK_MYOH_S:.0f} s:n jalkeen {HACK_MYOH_N})"
            else:
                syy = (f"hackin aluetta ei nahty tyhjana; taman puolen tyhjia ruutuja {len(o)}" + ("" if not kahvat_p else ", niidenkin mediaanissa kiven kahva")
                       + "; hackin alue jai painotetuksi")
        elif len(ajat) >= HACK_TYHJA_MIN_N and not tila["kahvat"][p]:
            cv2.imwrite(polku, keruu.moodikuva(i, ajat))
            kirjoitettu[p] = "moodikuva"
            tulosta(f"tausta ({p}): moodikuva kirjoitettu {len(ajat)} ruudun mediaanista (kaikki hackit tyhjia)")
            if tila["riittaa"]:
                continue
            syy = (f"vain {len(ajat)} ruutua, joissa kaikki hackit tyhjia (tarvitaan {HACK_TYHJA_N}, {HACK_MYOH_S:.0f} s:n jalkeen {HACK_MYOH_N}); moodikuvassa voi olla ihmisia "
                   "tai kivia")
        else:
            o, jaksot_p, _ = keruu.valinta((p,))
            kahvat_p = keruu.kahvat(p, o)
            syy = (f"{len(ajat)} ruutua, joissa kaikki hackit tyhjia" if not tila["kahvat"][p] else
                   "mediaanin hackissa kiven kahva (" + ", ".join(f"{v} {a:.0f} cm2" for v, a in tila["kahvat"][p]) + ")")
            if len(o) >= HACK_TYHJA_MIN_N and not kahvat_p:
                kirjoita_hack(polku, alueet[p][0], keruu.hack_mediaani(p, o))
                kirjoitettu[p] = "hack"
                tulosta(f"tausta ({p}): vain hackin alue kirjoitettu moodikuvaan {len(o)} ruudun mediaanista, joissa taman puolen hack tyhja ({_ajat_tekstina(o)})")
                syy += "; vain hackin alue taman puolen tyhjista ruuduista, muu moodikuva 2 ensimmaisen minuutin mediaanista"
            else:
                syy += (f"; taman puolen tyhjia ruutuja {len(o)}" + ("" if not kahvat_p else ", niidenkin mediaanissa kiven kahva") + "; moodikuva jai ennalleen")
        tulosta(f"VAROITUS: tausta ({p}) ei ole varmasti puhdas ({syy}): hackissa lepaavia kivia voi jaada tunnistamatta. Kalibroi kohta, jossa hackit ovat valilla tyhjia "
                "(alku tai harjoitus, ei kesken pelin), tai korjaa tausta: python netti_tausta.py VIDEO --tyhja-" + p + " T0-T1 --ulos KANSIO")
    return dict(tila=tila, kirjoitettu=kirjoitettu, keruu=keruu)


def _ruudukossa(t, vali_s=TAUSTA_VALI_S):
    return abs(t / vali_s - round(t / vali_s)) < 1e-6


def kalibroi(lukija, ulos, puolet=("vasen", "oikea"), k1_vapaa=True, koko_video=0, tulosta=print, takaraja=None):
    """Puoliskojen kalibrointi lukijasta (HakuLukija: tiedosto / VOD, VirtaLukija: live): moodikuva TAUSTA_MIN_S sekunnin ruuduista TAUSTA_VALI_S valein (koko_video = n: n ruutua koko
    videon yli), kalibrointi (kalibroi_puoli) ja moodikuva uudelleen ruuduista, joissa kaikki hackit ovat tyhjia (puhdista_tausta; alun ruudut luetaan HACK_TARKISTUS_S valein ja
    sailytetaan JPEG-pakattuina, koska hackien paikka selviaa vasta kalibroinnista). Kalibroinnin virhe (renkaita tai viivoja ei loydy) nousee poikkeuksena.
    takaraja: ks. puhdista_tausta."""
    puolet = tuple(puolet)
    t0 = time.time()
    # Lisaruudut vain haettavasta lahteesta: live-virrassa luku eteenpain siirtaisi seuraavan luvun (alusta) ruudut minuutin verran ja moodikuvan ruudut kasautuisivat.
    lisa = (lambda: lukija.lue(ASETTELU_RUUDUT_S, ASETTELU_LISA_S, lambda ruutu: ruutu, vali_s=ASETTELU_LISA_VALI_S)) if getattr(lukija, "haettava", False) else None
    asettelu = tunnista_asettelu(lukija.lue(0.0, ASETTELU_RUUDUT_S, lambda ruutu: ruutu, vali_s=ASETTELU_VALI_S), lisaruudut=lisa)
    aseta_asettelu(asettelu["nimi"], asettelu["puolet"], asettelu["periapisteet"], asettelu["peitteet"], asettelu.get("profiili"))
    if asettelu["nimi"] != "oletus":
        tulosta(f"asettelu: {asettelu['nimi']} (puoliskot " + ", ".join(f"{p} x {PUOLET[p][0]}...{PUOLET[p][0] + PUOLET[p][2]}, y {PUOLET[p][1]}...{PUOLET[p][1] + PUOLET[p][3]}" for p in puolet)
                + f"; TV-grafiikkaa peitetty {sum(len(PEITTEET[p]) for p in puolet)} aluetta" + (f"; kiviprofiili {kiviprofiilin_nimi()}" if kiviprofiilin_nimi() else "") + ")")
    rajaukset = [PUOLET[p] for p in puolet]
    if koko_video:
        ruudut = lukija.lue_koko(koko_video, lambda fr: [fr[y:y + h, x:x + w] for x, y, w, h in rajaukset])
        alku, t_luettu = [], 0.0
    else:
        def alkuruutu(t, fr):
            osat = [np.ascontiguousarray(fr[y:y + h, x:x + w]) for x, y, w, h in rajaukset]
            return (osat if _ruudukossa(t) else None), [_jpeg(o) for o in osat]
        luettu = lukija.lue_ajoin(0.0, TAUSTA_MIN_S, alkuruutu, vali_s=HACK_TARKISTUS_S)
        ruudut = [r for _, (r, _) in luettu if r is not None]
        alku, t_luettu = [(t, j) for t, (_, j) in luettu], TAUSTA_MIN_S
        del luettu
    if not ruudut:
        raise RuntimeError("videosta ei saatu luettua yhtaan ruutua")
    tulosta(f"luettu {len(ruudut)} ruutua {time.time() - t0:.1f} s (kummankin puoliskon moodikuva samoista ruuduista)"
            + (f"; hackien tyhjyyden tarkistukseen {len(alku)} ruutua" if alku else ""))
    painotetut = {}
    for i, p in enumerate(puolet):
        kierretyt = np.stack([cv2.rotate(r[i], cv2.ROTATE_90_COUNTERCLOCKWISE) for r in ruudut], axis=0)
        tavallinen = (np.median(kierretyt, axis=0).astype(np.uint8), len(ruudut))
        del kierretyt
        tulos = kalibroi_puoli(None, p, ulos, k1_vapaa=k1_vapaa, moodi=tavallinen)
        if PAINOTETTU_MOODIKUVA and ASETTELU["nimi"] == "oletus":          # yleinen vertailukuva on Hyvinkaan hallista: muussa asettelussa tavallinen mediaani
            tiedot = painotettu_puoli(i, p, ruudut, alku, tulos[0] if tulos else None, ulos, k1_vapaa, tavallinen, tulosta)
            if tiedot is not None:
                painotetut[p] = tiedot.get("peitto1")
    del ruudut
    return puhdista_tausta(lukija, puolet, ulos, alku, t_luettu, tulosta=tulosta, takaraja=takaraja, painotetut=painotetut)


def painotettu_puoli(i, p, ruudut, alku, malli, ulos, k1_vapaa, tavallinen, tulosta=print):
    """Puolen p (puolet[i]) painotettu moodikuva (moodi_painotettu) alun ruuduista (alku: HACK_TARKISTUS_S valein, JPEG; koko videon luvussa ruudut) ja kalibrointi uudelleen siita
    (puhtaampi kuva). malli = tavallisen mediaanin kalibrointi (karkea kohdistus). Jos painotettu ei onnistu tai sen kalibrointi kaatuu, tavallisen mediaanin kalibrointi jaa
    voimaan (kirjoitetaan uudelleen). -> painotetun tiedot (moodi_painotettu.painotettu_moodikuva) tai None."""
    try:
        kuvat = np.stack([_jpegista(j[i]) for _, j in alku] if alku else [r[i] for r in ruudut], axis=0)
        tulos = moodi_painotettu.painotettu_moodikuva(kuvat, p, malli, PUOLET[p], tulosta=tulosta)
        del kuvat
    except Exception as e:                                   # painotettu on parannus: sen virhe ei saa kaataa kalibrointia
        tulosta(f"painotettu moodikuva ({p}): virhe ({type(e).__name__}: {e}): kaytetaan tavallista mediaania")
        tulos = None
    if tulos is None:
        return None
    try:
        kalibroi_puoli(None, p, ulos, k1_vapaa=k1_vapaa, moodi=(tulos[0], tulos[1]["ruutuja"]))
    except Exception as e:
        tulosta(f"painotettu moodikuva ({p}): kalibrointi siita epaonnistui ({e}): kaytetaan tavallisen mediaanin kalibrointia ja moodikuvaa")
        kalibroi_puoli(None, p, ulos, k1_vapaa=k1_vapaa, moodi=tavallinen)
        return None
    tulosta(f"painotettu moodikuva ({p}): kalibroitu uudelleen painotetusta moodikuvasta")
    return tulos[1]


# =====================================================================================================================
# MALLI: kuvapiste -> (objektiivin k1) -> homografia -> fyysinen (X, Y) cm
# =====================================================================================================================
def _undistort_px(pts, k1, centre):
    d = pts - centre
    r2 = np.sum((d / K1_SCALE_PX) ** 2, axis=1, keepdims=True)
    return centre + d * (1.0 + k1 * r2)


def _distort_px(pts_u, k1, centre):
    """_undistort_px:n kaanteinen (kiintopisteiteraatio)."""
    p = pts_u.copy()
    for _ in range(8):
        d = p - centre
        r2 = np.sum((d / K1_SCALE_PX) ** 2, axis=1, keepdims=True)
        p = centre + (pts_u - centre) / (1.0 + k1 * r2)
    return p


def _apply_h(H, pts):
    hom = np.hstack([pts, np.ones((len(pts), 1))]) @ H.T
    return hom[:, :2] / hom[:, 2:3]


def _h_from_params(p):
    return np.append(p[:8], 1.0).reshape(3, 3)


class Malli:
    def __init__(self, H, k1, centre):
        self.H, self.k1, self.centre = np.asarray(H, dtype=np.float64), float(k1), np.asarray(centre, dtype=np.float64)

    def kuva_fyysiseksi(self, pts):
        return _apply_h(self.H, _undistort_px(np.asarray(pts, dtype=np.float64).reshape(-1, 2), self.k1, self.centre))

    def fyysinen_kuvaksi(self, xy):
        u = _apply_h(np.linalg.inv(self.H), np.asarray(xy, dtype=np.float64).reshape(-1, 2))
        return _distort_px(u, self.k1, self.centre)


# =====================================================================================================================
# TUNNISTUS
# =====================================================================================================================
def _ellipse_points(ellipse, n=90):
    (cx, cy), (w, h), ang = ellipse
    th = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    a = math.radians(ang)
    x, y = 0.5 * w * np.cos(th), 0.5 * h * np.sin(th)
    return np.column_stack([cx + x * math.cos(a) - y * math.sin(a), cy + x * math.sin(a) + y * math.cos(a)])


def _ellipsin_sade(pts, e):
    """Pisteiden normalisoitu sade ellipsin koordinaatistossa (1 = ellipsilla)."""
    (cx, cy), (w, h), a = e
    t = math.radians(a)
    d = np.asarray(pts, np.float64) - np.array([cx, cy])
    u = d[:, 0] * math.cos(t) + d[:, 1] * math.sin(t)
    v = -d[:, 0] * math.sin(t) + d[:, 1] * math.cos(t)
    return np.hypot(u / (w / 2.0), v / (h / 2.0))


def _ellipsi_robusti(pts, kierrokset=4, raja=0.02):
    """fitEllipse, josta pudotetaan kierroksittain poikkeavat pisteet (normalisoitu sade yli raja ja 2,5 x mediaani)."""
    pts = np.asarray(pts, np.float32)
    if len(pts) < 20:
        return None
    e = cv2.fitEllipse(pts)
    for _ in range(kierrokset):
        r = np.abs(_ellipsin_sade(pts, e) - 1.0)
        hyva = r < max(raja, 2.5 * float(np.median(r)))
        if hyva.sum() < 20:
            return None
        e = cv2.fitEllipse(pts[hyva])
    return e


def _hallin_varahaut():
    """Renkaiden haun lisavarat (kaksi puolikasta, muu sininen kohde, peitetty nappi) vain muissa kuin oletusasettelussa (Turku): Hyvinkaan kalibroinnit pysyvat ennallaan."""
    return ASETTELU.get("nimi", "oletus") != "oletus"


def sininen_sateittain(blue_mask):
    """Sinisen renkaan ulko- ja sisaellipsi, kun rengas on maskissa katki (kulunut kohta, jossa sininen nakyy harmaana).
    Suurimman sinisen komponentin (tai kahden suurimman: rengas kahtena puolikkaana) pikseleihin sovitettu ellipsi antaa keskipisteen ja muodon; siita lahtee RENGAS_SADE_N
    sadetta ellipsin parametrikulmin, ja jokaiselta sateelta otetaan ensimmainen (sisareuna) ja viimeinen (ulkoreuna)
    sininen pikseli. Katkon kohdalla sateella ei ole sinista, joten se jaa pois. Palauttaa (ulko, sisa, syy)."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats((blue_mask > 0).astype(np.uint8), 8)
    if n < 2:
        return None, None, "ei sinista"
    jarj = 1 + np.argsort(-stats[1:, cv2.CC_STAT_AREA])
    paras = _sateittain(lab == jarj[0])
    # Rengas voi katketa kahdesta kohdasta kahdeksi puolikkaaksi (Turku 720p: kivia renkaan reunalla ja varjo toisella puolella): suurin komponentti on silloin vain
    # puolikas, ja sen ellipsi on vaara. Kokeillaan myos kahden suurimman yhdistelmaa (jos toinen on vahintaan RENGAS_PUOLIKAS_MIN suurimmasta) ja valitaan kattavampi.
    if _hallin_varahaut() and n > 2 and stats[jarj[1], cv2.CC_STAT_AREA] >= RENGAS_PUOLIKAS_MIN * stats[jarj[0], cv2.CC_STAT_AREA]:
        kaksi = _sateittain((lab == jarj[0]) | (lab == jarj[1]))
        if kaksi[3] > paras[3]:
            paras = kaksi
    return paras[:3]


def _sateittain(komp):
    """sininen_sateittain yhdelle komponenttijoukolle: (ulko, sisa, syy, kattavuus)."""
    ys, xs = np.nonzero(komp)
    if len(xs) < 5:
        return None, None, "ei sinista", 0.0
    (cx, cy), (w, h), a = cv2.fitEllipse(np.column_stack([xs, ys]).astype(np.float32))
    if min(w, h) / max(w, h) < kp.NEAR_BLUE_MIN_RATIO:
        return None, None, "suurin sininen alue ei ole rengas", 0.0
    t = math.radians(a)
    R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    H, W = komp.shape
    s = np.linspace(0.3, 1.6, 400)
    sisa, ulko = [], []
    for phi in np.linspace(0.0, 2.0 * math.pi, RENGAS_SADE_N, endpoint=False):
        p = np.array([cx, cy])[None, :] + s[:, None] * (R @ np.array([math.cos(phi) * w / 2.0, math.sin(phi) * h / 2.0]))[None, :]
        if (p[:, 0] < 0).any() or (p[:, 0] >= W - 1).any() or (p[:, 1] < 0).any() or (p[:, 1] >= H - 1).any():
            continue
        pi = np.round(p).astype(int)
        b = komp[pi[:, 1], pi[:, 0]]
        if not b.any():
            continue
        i0, i1 = int(np.argmax(b)), len(b) - 1 - int(np.argmax(b[::-1]))
        if b[i0:i1 + 1].mean() < 0.7:                   # sininen ajo ei yhtenainen (esim. toinen sininen kohde samalla sateella)
            continue
        sisa.append(p[i0])
        ulko.append(p[i1])
    kattavuus = len(ulko) / RENGAS_SADE_N
    if kattavuus < RENGAS_SADE_MIN_KATTAVUUS:
        return None, None, f"sinista vain {kattavuus * 100:.0f} %:lla sateista", kattavuus
    b_out, b_in = _ellipsi_robusti(ulko), _ellipsi_robusti(sisa)
    if b_out is None or b_in is None:
        return None, None, "ellipsin sovitus epaonnistui", 0.0
    return b_out, b_in, f"sinista {kattavuus * 100:.0f} %:lla sateista", kattavuus


# Turku Curling Arena: renkaan sininen on haalea (laventeli, HSV S ~45, V ~165): tavallinen sininen maski (S >= 60) loysi vain renkaan paat. Jos rengasta ei loydy tavallisella
# maskilla, haetaan matalan kylläisyyden maskilla (jaa: S 5-11, savy 35-80).
SININEN_MATALA_HSV = ((100, 22, 60), (140, 255, 245))


def sininen_matala_maski(frame):
    """Haalean sinisen maski (SININEN_MATALA_HSV, kuten kp.create_blue_mask mutta matalampi kylläisyys)."""
    m = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), np.array(SININEN_MATALA_HSV[0], np.uint8), np.array(SININEN_MATALA_HSV[1], np.uint8))
    k = np.ones((5, 5), np.uint8)
    return cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)


def _sininen_rengas(blue_mask):
    """(ulko, sisa, maski, huomautus | None) tai (None, None, None, syy): sininen rengas maskista (sulkemiset, lopuksi saateittain)."""
    alkup_mask = blue_mask
    b_out, b_in = kp.find_house_pair(blue_mask, kp.NEAR_BLUE_MIN_AREA, kp.NEAR_BLUE_MIN_RATIO, kp.NEAR_BLUE_MIN_SIZE_RATIO)
    for k in RENGAS_SULKEMISET_PX:                # rako maskissa (viiva tai renkaan paalla seisova pelaaja / kivi) estaa sisaellipsin: sulje rako ja hae uudelleen
        if b_out is not None and b_in is not None:
            break
        suljettu = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        b_out, b_in = kp.find_house_pair(suljettu, kp.NEAR_BLUE_MIN_AREA, kp.NEAR_BLUE_MIN_RATIO, kp.NEAR_BLUE_MIN_SIZE_RATIO)
        if b_out is not None and b_in is not None:
            blue_mask = suljettu
    if b_out is not None and b_in is not None:
        return b_out, b_in, blue_mask, None
    b_out, b_in, syy = sininen_sateittain(alkup_mask)
    if b_out is None:
        return None, None, None, syy
    return b_out, b_in, alkup_mask, f"sininen rengas katki maskissa (yli {RENGAS_SULKEMISET_PX[-1]} px rako): haettiin saateittain, {syy}"


def _sininen_rengas_reiasta(frame, blue_mask):
    """Sininen rengas reikansa perusteella, kun muu sininen (pressu, tuoli, pelaaja) on renkaassa kiinni tai sita suurempi: ei-sininen alue, joka on ellipsi ja jonka sisalla
    on punainen rengas. Ulkoreuna haetaan reiasta ulospain; kohdat, joissa muu sininen jatkaa rengasta, hylataan. Palauttaa (sin_ulko, sin_sisa, pun_ulko, pun_sisa) tai None."""
    b = blue_mask > 0
    H, W = b.shape
    n, L, st, _ = cv2.connectedComponentsWithStats((~b).astype(np.uint8), connectivity=4)
    suhde = RINGS_CM["sin_ulko"] / RINGS_CM["sin_sisa"]
    for k in np.argsort(-st[:, 4]):
        x, y, w, h, ala = st[k]
        if k == 0 or ala < 3000 or x <= 2 or y <= 2 or x + w >= W - 2 or y + h >= H - 2:
            continue
        ks, _h = cv2.findContours((L == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        sisa = cv2.fitEllipse(max(ks, key=len))
        if not 0.85 < ala / (np.pi / 4 * sisa[1][0] * sisa[1][1]) < 1.1:
            continue
        r_out, r_in = _punainen_rengas(frame, sisa)
        if r_out is None:
            continue
        # Ulkoreuna sateittain: sateen t = 1 on sisaellipsilla, odotettu ulkoreuna kohdassa t = suhde
        (cx, cy), (a, c), kulma = sisa
        q, fi = np.radians(kulma), np.linspace(0, 2 * np.pi, 360, endpoint=False)
        dx = a / 2 * np.cos(fi) * np.cos(q) - c / 2 * np.sin(fi) * np.sin(q)
        dy = a / 2 * np.cos(fi) * np.sin(q) + c / 2 * np.sin(fi) * np.cos(q)
        t = np.arange(1.0, 1.6 * suhde, 0.01)
        X, Y = np.rint(cx + np.outer(dx, t)).astype(int), np.rint(cy + np.outer(dy, t)).astype(int)
        M = b[np.clip(Y, 0, H - 1), np.clip(X, 0, W - 1)] & (X >= 0) & (Y >= 0) & (X < W) & (Y < H)
        P = []
        for i in range(len(fi)):
            s = np.where(M[i])[0]
            if len(s) == 0 or t[s[0]] > 1.0 + 0.5 * (suhde - 1.0):
                continue
            loppu = s[0] + int(np.argmax(~M[i, s[0]:])) if (~M[i, s[0]:]).any() else None
            if loppu is not None and abs(t[loppu] - suhde) < 0.35 * (suhde - 1.0) + 0.1:
                P.append((cx + dx[i] * t[loppu], cy + dy[i] * t[loppu]))
        if len(P) < 180:
            continue
        return cv2.fitEllipse(np.array(P, np.float32)), sisa, r_out, r_in
    return None


def _punainen_rengas(frame, b_out):
    inside = np.zeros(frame.shape[:2], np.uint8)
    cv2.ellipse(inside, b_out, 255, -1)
    red_mask = cv2.bitwise_and(kp.create_red_mask(frame), inside)
    r_out, r_in = kp.find_house_pair(red_mask, kp.NEAR_RED_MIN_AREA, kp.NEAR_RED_MIN_RATIO, kp.NEAR_RED_MIN_SIZE_RATIO)
    if _hallin_varahaut() and r_out is not None and max(r_out[1]) < PUN_SIN_MIN_SUHDE * max(b_out[1]):
        return None, None                         # liian pieni (oikea ~0,33): ei punainen rengas vaan jokin muu punainen (tulostaulun ruutu)
    return r_out, r_in


def etsi_renkaat(frame):
    """Sinisen ja punaisen renkaan ulko- ja sisaellipsit. Punainen haetaan vain sinisen ulkorenkaan sisalta. Ensin tavallisella sinisen maskilla; jos sininen tai sen sisalta
    punainen ei loydy, haalean sinisen maskilla (SININEN_MATALA_HSV)."""
    syyt, ehdokkaat = [], []
    maskit = (("tavallinen", kp.create_blue_mask), ("haalea", sininen_matala_maski))
    for i_maski, (nimi, maski) in enumerate(maskit):
        bm = maski(frame)
        r_out = None
        for _yritys in range(RENGAS_MUU_SININEN_N + 1 if _hallin_varahaut() else 1):
            b_out, b_in, _m, huom = _sininen_rengas(bm)
            if b_out is None:
                break
            r_out, r_in = _punainen_rengas(frame, b_out)
            if r_out is not None:
                break
            # Sinisen "renkaan" sisalla ei punaista: se oli jokin muu sininen kohde (Turku 720p oikea: sininen pressu ja sen edessa tulostaulu = rengasmainen ja renkaan suurempi).
            # Poistetaan se maskista ja haetaan uudelleen.
            pois = np.zeros(bm.shape, np.uint8)
            cv2.ellipse(pois, b_out, 255, -1)
            bm = cv2.bitwise_and(bm, cv2.bitwise_not(pois))
        if _hallin_varahaut() and (b_out is None or r_out is None):
            # Suurin sininen oli pressu tai se on kiinni renkaassa (Turku, 11-12/2026): haetaan rengas sen reiasta, jonka sisalla on punainen rengas.
            reika = _sininen_rengas_reiasta(frame, maski(frame))
            if reika is not None:
                (b_out, b_in, r_out, r_in), huom = reika, None
        if b_out is None:
            syyt.append(f"{nimi} maski: sinista ei loytynyt saateittainkaan ({huom})")
            continue
        varahakuja = int(huom is not None)              # sininen haettiin saateittain (rengas katki maskissa)
        if _hallin_varahaut() and r_out is not None and r_in is None:
            # Nappi kiven alla (Turku 720p: moodikuvassa kivi napin paalla koko 2 min): punaisessa ei ole reikaa. Napin ellipsi punaisen ulkoellipsista mittasuhteella
            # (alkuarvo; tarkennus hakee napin reunan kuvasta ja ohittaa peitetyt kohdat).
            (cx, cy), (w, h), a = r_out
            q = RINGS_CM["pun_sisa"] / RINGS_CM["pun_ulko"]
            r_in = ((cx, cy), (w * q, h * q), a)
            huom = "nappi peitossa: napin ellipsi punaisen renkaan ulkoreunasta" + (f"; {huom}" if huom else "")
            varahakuja += 1
        if r_out is None or r_in is None:
            syyt.append(f"{nimi} maski: punaista ei loytynyt sinisen sisalta" + (f" ({huom})" if huom else ""))
            continue
        if nimi != "tavallinen":
            huom = "haalea sininen rengas (matalan kylläisyyden maski)" + (f"; {huom}" if huom else "")
        ehdokkaat.append((varahakuja, i_maski, huom, {"sin_ulko": b_out, "sin_sisa": b_in, "pun_ulko": r_out, "pun_sisa": r_in}))
        # Turku pelin aikana: kivia pesassa, tavallinen maski loysi renkaasta vain palan ja saateittain haettu ellipsi oli vaara (t2: rengas 161 px, oikea 411 px), vaikka
        # haalean maskin rengas oli ehja. Varahakuja tarvinnut ehdokas ei siksi ratkaise: kokeillaan seuraavaa maskia ja valitaan ehdokas, jossa varahakuja tarvittiin vahiten.
        if not (_hallin_varahaut() and varahakuja):
            break
    if ehdokkaat:
        _v, _i, huom, tulos = min(ehdokkaat, key=lambda e: (e[0], e[1]))
        if huom:
            print(f"  {huom}", flush=True)
        return tulos
    print("  renkaat: " + "; ".join(syyt), flush=True)
    raise RuntimeError("Punaista rengasta ei loytynyt." if all("punaista" in t for t in syyt) else "Sinista rengasta ei loytynyt.")


def _harju(gray, ksize=31):
    """Ymparistoaan tummemmat kapeat alueet (viivat): mediaaniulos - harmaasavy."""
    return (cv2.medianBlur(gray, ksize).astype(np.float32) - gray.astype(np.float32))


def viiva_napin_kautta(frame, ellipses, suunta):
    """Keskiviiva (suunta "vaaka": kierretyssa kuvassa vaakasuora) tai T-viiva ("pysty") suorana napin keskipisteen kautta.
    Houghin segmentit katkeavat mainosten ja logojen kohdalla (Nilhamn-Kuosmanen - Isoniemi 12/2026: keskiviivaa vain
    85 px "Hyvinkaan Liikenne" -mainoksen ja hakualueen reunan valissa, keskiviivaa ei loytynyt), joten kulma valitaan sen
    mukaan, kuinka tumma suora on koko pituudeltaan jaalla talon ulkopuolella. Ei-jaa (varikas tai tumma: mainokset,
    logot, renkaat) jatetaan naytteista pois, joten mainos ei katkaise viivaa. Lopuksi suora sovitetaan harjan huippuihin.
    Palauttaa suoran (a, b, c) tai None."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    harju = _harju(gray, kp.FAINT_LINE_MEDIAN)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    pois = ((hsv[..., 1] >= kp.LINE_ICE_S_MAX) | (hsv[..., 2] <= kp.LINE_ICE_V_MIN)).astype(np.uint8)
    pois = cv2.dilate(pois, np.ones((7, 7), np.uint8))
    (cx, cy), (ew, eh), kulma = ellipses["sin_ulko"]
    cv2.ellipse(pois, ((cx, cy), (ew * 1.08, eh * 1.08), kulma), 1, -1)
    pois = pois > 0
    h, w = gray.shape
    nappi = np.asarray(ellipses["pun_sisa"][0], dtype=np.float64)
    t = np.arange(-max(h, w), max(h, w), 1.0)

    def naytteet(th, reuna):
        d = np.array([math.cos(math.radians(th)), math.sin(math.radians(th))])
        p = nappi[None, :] + t[:, None] * d[None, :]
        p = p[(p[:, 0] >= reuna) & (p[:, 0] < w - reuna) & (p[:, 1] >= reuna) & (p[:, 1] < h - reuna)]
        pi = np.round(p).astype(int)
        return p[~pois[pi[:, 1], pi[:, 0]]], np.array([-d[1], d[0]])

    def arvot(p, n, siirrot):
        q = p[:, None, :] + np.asarray(siirrot, np.float64)[None, :, None] * n[None, None, :]
        return cv2.remap(harju, q[..., 0].astype(np.float32), q[..., 1].astype(np.float32), cv2.INTER_LINEAR), q

    perus = 0.0 if suunta == "vaaka" else 90.0
    paras = None
    for th in np.arange(perus - VIIVA_KULMA_MAX_DEG, perus + VIIVA_KULMA_MAX_DEG + 1e-9, VIIVA_KULMA_ASKEL_DEG):
        p, n = naytteet(th, 2)
        if len(p) < VIIVA_MIN_NAYTTEET:
            continue
        v, _q = arvot(p, n, (-1.0, 0.0, 1.0))            # +-1 px: kulma-askel ja napin paikan epatarkkuus
        s = float(np.mean(np.clip(v.max(axis=1), 0.0, 25.0)))
        if paras is None or s > paras[0]:
            paras = (s, th)
    if paras is None:
        return None
    p, n = naytteet(paras[1], 6)
    siirrot = np.arange(-4.0, 5.0, 1.0)
    v, _q = arvot(p, n, siirrot)
    i = v.argmax(axis=1)
    vmax = v.max(axis=1)
    hyva = (vmax >= kp.FAINT_LINE_MIN_DARKER) & (i > 0) & (i < len(siirrot) - 1)
    paino = np.clip(v - 0.5 * vmax[:, None], 0.0, None)            # harjan painopiste (leveassa viivassa argmax osuisi reunaan)
    siirto = (paino * siirrot[None, :]).sum(axis=1) / np.maximum(paino.sum(axis=1), 1e-9)
    pts = (p + siirto[:, None] * n[None, :])[hyva]
    if len(pts) < VIIVA_MIN_NAYTTEET // 2:
        return None
    vx, vy, x0, y0 = cv2.fitLine(pts.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    return np.asarray(kp.line_from_points((float(x0), float(y0)), (float(x0 + 100.0 * vx), float(y0 + 100.0 * vy))), dtype=np.float64)


def t_akselilta(ellipses):
    """T-viivan alkuarvo, kun viivaa ei nay: suora napin keskipisteen kautta sinisen ulkorenkaan sen akselin suuntaan, joka on lahempana pystya (kierretyssa kuvassa T-viiva on
    pysty). Kamera katsoo rataa pitkin lahes ilman kallistusta, joten renkaan kuvan iso akseli on lahes radan poikittaissuunta (X)."""
    (cx, cy), (ew, eh), kulma = ellipses["sin_ulko"]
    nappi = np.asarray(ellipses["pun_sisa"][0], dtype=np.float64)
    t = math.radians(kulma)
    akselit = [np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])]
    d = max(akselit, key=lambda v: abs(v[1]))
    return np.asarray(kp.line_from_points((float(nappi[0]), float(nappi[1])), (float(nappi[0] + 100.0 * d[0]), float(nappi[1] + 100.0 * d[1]))), dtype=np.float64)


def _suorien_kulma(l1, l2):
    """Suorien (a, b, c) valinen kulma asteina (0-90)."""
    n1, n2 = np.asarray(l1[:2], np.float64), np.asarray(l2[:2], np.float64)
    c = abs(float(n1 @ n2)) / max(float(np.linalg.norm(n1) * np.linalg.norm(n2)), 1e-12)
    return math.degrees(math.acos(min(1.0, c)))


def valitse_t_ja_keskiviiva(segments, ellipses, frame=None):
    """T-viiva ja keskiviiva kulkevat napin keskipisteen kautta. Ensin viiva_napin_kautta (jos frame annettu), joka loytaa
    viivan myos mainosten yli. Jos se ei loyda viivaa, kaytetaan segmentteja: pelkka kp.select_t_and_centerline (ehto: 80 px
    sinisen ulkoellipsin keskipisteesta) valitsi kuluneesta tai haaleasta moodikuvasta usein vaaran pystyviivan 30-50 px
    napin ohi, ja kalibrointi epaonnistui tai meni vinoon (myos peilikuvaksi). Siksi ehdokkaiksi kelpaavat vain segmentit,
    joiden suora kulkee VIIVA_NAPPI_TOL_PX:n paassa napista. Jos niista ei loydy molempia viivoja, kaytetaan vanhaa valintaa."""
    if frame is not None:
        t_line, centerline = viiva_napin_kautta(frame, ellipses, "pysty"), viiva_napin_kautta(frame, ellipses, "vaaka")
        if t_line is not None and _hallin_varahaut():
            ero = _suorien_kulma(t_line, t_akselilta(ellipses))
            if ero > T_AKSELI_MAX_DEG:
                print(f"  varoitus: napin kautta loytynyt T-viiva {ero:.0f} astetta vinossa sinisen renkaan akseliin nahden (ei T-viiva): alkuarvo renkaan akselista", flush=True)
                return t_akselilta(ellipses), (centerline if centerline is not None else valitse_t_ja_keskiviiva(segments, ellipses)[1])
        if t_line is not None and centerline is not None:
            return t_line, centerline
        t_seg, c_seg = valitse_t_ja_keskiviiva(segments, ellipses)
        nappi = np.asarray(ellipses["pun_sisa"][0], dtype=np.float64)
        if t_line is None and centerline is not None and kp.point_line_distance(nappi, t_seg) > VIIVA_NAPPI_TOL_PX:
            t_line = t_akselilta(ellipses)                  # T-viivaa ei nay (Turku: pesa maalattu yhtenaiseksi): sinisen renkaan iso akseli napin kautta (alkuarvo; sovitus tarkentaa)
            print("  varoitus: T-viivaa ei loytynyt: alkuarvo sinisen renkaan isosta akselista napin kautta", flush=True)
            return t_line, centerline
        puuttuu = " ja ".join(n for n, l in (("T-viivaa", t_line), ("keskiviivaa", centerline)) if l is None)
        print(f"  varoitus: {puuttuu} ei loytynyt napin kautta, kaytetaan segmentteja", flush=True)
        return (t_seg if t_line is None else t_line), (c_seg if centerline is None else centerline)
    nappi = np.asarray(ellipses["pun_sisa"][0], dtype=np.float64)
    lahella = [s for s in segments if kp.point_line_distance(nappi, kp.line_from_points(s["p1"], s["p2"])) <= VIIVA_NAPPI_TOL_PX]
    try:
        _tp, _cp, t_line, centerline, _c = kp.select_t_and_centerline(lahella, ellipses["sin_ulko"])
        return t_line, centerline
    except RuntimeError:
        pass
    _tp, _cp, t_line, centerline, _c = kp.select_t_and_centerline(segments, ellipses["sin_ulko"])
    print(f"  varoitus: T-viiva {kp.point_line_distance(nappi, t_line):.0f} px ja keskiviiva {kp.point_line_distance(nappi, centerline):.0f} px "
          f"napin keskipisteesta (napin kautta kulkevia viivoja ei loytynyt)", flush=True)
    return t_line, centerline


def alkuhomografia(frame, ellipses):
    """4 pisteen homografia: keskiviivan ja T-viivan leikkaukset ulkorenkaan kanssa. Kuva: +Y oikealle, +X alas."""
    segments = kp.detect_line_segments(frame, ellipses["sin_ulko"], faint=True)
    t_line, centerline = valitse_t_ja_keskiviiva(segments, ellipses, frame)
    r = rata.BLUE_OUTER_RADIUS_CM
    cl_pts = kp.line_ellipse_intersections(centerline, ellipses["sin_ulko"])     # keskiviiva: Y = -r (vasen), +r (oikea)
    t_pts = kp.line_ellipse_intersections(t_line, ellipses["sin_ulko"])          # T-viiva: X = -r (ylos), +r (alas)
    cl_pts = sorted(cl_pts, key=lambda p: p[0])
    t_pts = sorted(t_pts, key=lambda p: p[1])
    src = np.array([cl_pts[0], cl_pts[1], t_pts[0], t_pts[1]], dtype=np.float32)
    dst = np.array([[0, -r], [0, r], [-r, 0], [r, 0]], dtype=np.float32)
    return cv2.getPerspectiveTransform(src, dst).astype(np.float64)


def viivapisteet(harju, malli, viiva, rajat_cm, puoli_leveys_px, min_harju, ohita_pesa_cm=None, askel_cm=15.0):
    """Viivan pisteet kuvasta nykyisen mallin ennustamasta paikasta. viiva: ("X", x0) = viiva X = x0 (suunta Y) tai
    ("Y", y0) = viiva Y = y0 (suunta X). Palauttaa kuvapisteet (N x 2), joissa harju on selva."""
    akseli, arvo = viiva
    s = np.arange(rajat_cm[0], rajat_cm[1] + 1e-6, askel_cm)
    xy = np.column_stack([np.full_like(s, arvo), s]) if akseli == "X" else np.column_stack([s, np.full_like(s, arvo)])
    if ohita_pesa_cm is not None:
        keep = np.hypot(xy[:, 0], xy[:, 1]) > ohita_pesa_cm
        xy, s = xy[keep], s[keep]
    p = malli.fyysinen_kuvaksi(xy)
    # viivan suunta kuvassa -> normaali
    d = np.gradient(p, axis=0)
    n = np.column_stack([-d[:, 1], d[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    h, w = harju.shape
    offs = np.arange(-puoli_leveys_px, puoli_leveys_px + 1, 1.0)
    out = []
    for pi, ni in zip(p, n):
        q = pi[None, :] + offs[:, None] * ni[None, :]
        if (q[:, 0] < 2).any() or (q[:, 0] > w - 3).any() or (q[:, 1] < 2).any() or (q[:, 1] > h - 3).any():
            continue
        vals = cv2.remap(harju, q[:, 0:1].astype(np.float32), q[:, 1:2].astype(np.float32), cv2.INTER_LINEAR).ravel()
        vals = np.convolve(vals, np.ones(3) / 3.0, mode="same")
        i = int(np.argmax(vals[1:-1])) + 1
        if vals[i] < min_harju or i <= 2 or i >= len(vals) - 3:       # harju haun reunalla = ei oikea viiva
            continue
        # alipikselitarkennus paraabelilla
        a, b, c = vals[i - 1], vals[i], vals[i + 1]
        den = a - 2 * b + c
        di = 0.5 * (a - c) / den if abs(den) > 1e-9 else 0.0
        out.append(pi + (offs[i] + di) * ni)
    return np.array(out, dtype=np.float64).reshape(-1, 2)


# =====================================================================================================================
# SOVITUS
# =====================================================================================================================
def sovita(frame, ellipses, H0, centre, k1_vapaa=True, kierrokset=3, verbose=True):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    harju = _harju(gray)
    ring_pts = {k: _ellipse_points(e) for k, e in ellipses.items()}
    S = np.diag([1.0 / K1_SCALE_PX, 1.0 / K1_SCALE_PX, 1.0])      # parametrit: kuvakoordinaatit / 1000
    Hn = H0 @ np.linalg.inv(S)
    p0 = np.concatenate([(Hn / Hn[2, 2]).ravel()[:8], [0.0]])
    malli = Malli(H0, 0.0, centre)
    viivat = []

    def to_model(p):
        Hh = _h_from_params(p) @ S
        return Malli(Hh, p[8] if k1_vapaa else 0.0, centre)

    for kierros in range(kierrokset):
        # viivapisteet nykyisen mallin mukaan
        viivat = [
            ("keskiviiva", ("X", 0.0), (-450.0, 1000.0), 10, 5.0, 190.0),
            ("T-viiva", ("Y", 0.0), (-300.0, 300.0), 10, 5.0, 190.0),
            ("hogline", ("Y", HOG_Y_CM), (-260.0, 260.0), 22, 8.0, None),
        ]
        viivapts = {}
        for nimi, viiva, rajat, pw, thr, ohita in viivat:
            viivapts[nimi] = viivapisteet(harju, malli, viiva, rajat, pw, thr, ohita)

        def resid(p):
            m = to_model(p)
            parts = []
            for k, pts in ring_pts.items():
                xy = m.kuva_fyysiseksi(pts)
                parts.append(np.hypot(xy[:, 0], xy[:, 1]) - RINGS_CM[k])
            for nimi, pts in viivapts.items():
                if len(pts) < 3:
                    continue
                xy = m.kuva_fyysiseksi(pts)
                akseli, arvo = dict((n, v) for n, v, *_ in viivat)[nimi]
                parts.append((xy[:, 0] - arvo) if akseli == "X" else (xy[:, 1] - arvo))
            if k1_vapaa:
                parts.append(np.array([p[8] * 30.0]))      # kevyt regularisointi
            return np.concatenate(parts)

        sol = least_squares(resid, p0, loss="soft_l1", f_scale=2.0, max_nfev=400)
        p0 = sol.x
        malli = to_model(sol.x)
        if verbose:
            r = resid(sol.x)
            print(f"  kierros {kierros + 1}: RMS {math.sqrt(np.mean(r ** 2)):.2f} cm, k1 {malli.k1:+.4f}, viivapisteita "
                  + ", ".join(f"{n} {len(v)}" for n, v in viivapts.items()))
    return malli, viivapts, ring_pts


# ---------------------------------------------------------------------------------------------------------------------
# TARKENNUS: renkaiden ja hoglinen reunat alipikselitarkkuudella (puolitasokohta)
# ---------------------------------------------------------------------------------------------------------------------
HOG_LEVEYS_CM = 10.0                     # hoglinen leveys; virallinen mitta T-viivaan on SISAREUNALLE (pesan puoleinen reuna)
REUNA_IKKUNA_CM = 14.0                   # tasanteet r0 -+ (9..14) cm, reuna haetaan r0 +- 8 cm
REUNA_MIN_KONTRASTI = 50.0
RENGAS_REUNAT = {                        # nimi: (r0, kanava (BGR-indeksi), "sisa korkea" = sisapuolella kirkkaampi)
    "sin_ulko": (rata.BLUE_OUTER_RADIUS_CM, 2, False),
    "sin_sisa": (rata.BLUE_INNER_RADIUS_CM, 2, True),
    "pun_ulko": (rata.RED_OUTER_RADIUS_CM, 1, False),
    "pun_sisa": (rata.RED_INNER_RADIUS_CM, 1, True),
}


def _nayte(kanava_img, malli, xy):
    p = malli.fyysinen_kuvaksi(xy).astype(np.float32)
    return cv2.remap(kanava_img, p[:, 0:1], p[:, 1:2], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).ravel()


def rengasreunat(frame, malli, askel_aste=2.0):
    """Renkaiden reunapisteet kuvapisteina: sateittaiset profiilit nykyisen mallin top-down-avaruudessa, reuna = kohta
    jossa kanava ylittaa sisa- ja ulkotasanteen puolivalin (sumeassa kuvassa symmetrinen -> ei harhaa)."""
    kanavat = [frame[..., i].astype(np.float32) for i in range(3)]
    thetas = np.deg2rad(np.arange(0.0, 360.0, askel_aste))
    out = {}
    for nimi, (r0, ch, sisa_korkea) in RENGAS_REUNAT.items():
        radii = r0 + np.arange(-REUNA_IKKUNA_CM, REUNA_IKKUNA_CM + 1e-6, 0.25)
        pts = []
        for th in thetas:
            xy = np.column_stack([radii * math.cos(th), radii * math.sin(th)])
            prof = _nayte(kanavat[ch], malli, xy)
            rel = radii - r0
            a = float(np.mean(prof[(rel >= -REUNA_IKKUNA_CM) & (rel <= -9.0)]))     # sisatasanne
            b = float(np.mean(prof[(rel >= 9.0) & (rel <= REUNA_IKKUNA_CM)]))       # ulkotasanne
            if abs(a - b) < REUNA_MIN_KONTRASTI or (a > b) != sisa_korkea:
                continue
            half = 0.5 * (a + b)
            seg = np.where(np.abs(rel) <= 8.0)[0]
            f = prof[seg] - half
            cross = np.where(np.sign(f[:-1]) != np.sign(f[1:]))[0]
            if len(cross) == 0:
                continue
            k = cross[np.argmin(np.abs(rel[seg][cross]))]
            t = f[k] / (f[k] - f[k + 1])
            r_edge = rel[seg][k] + t * (rel[seg][k + 1] - rel[seg][k]) + r0
            pts.append([r_edge * math.cos(th), r_edge * math.sin(th)])
        if pts:
            P = np.array(pts)
            rr = np.hypot(P[:, 0], P[:, 1])[:, None]
            u = P / rr
            sc = 1.0 / np.maximum(np.linalg.norm(malli.fyysinen_kuvaksi(P + 0.5 * u) - malli.fyysinen_kuvaksi(P - 0.5 * u), axis=1), 1e-6)
            out[nimi] = (malli.fyysinen_kuvaksi(P), sc)         # kuvapisteet, cm / px reunan suunnassa
        else:
            out[nimi] = (np.zeros((0, 2)), np.zeros(0))
    return out


def hogreunat(frame, malli, x_vali=(-225.0, 225.0), askel_cm=6.0):
    """Hoglinen sisa- (pesan puoleinen, pienempi Y) ja ulkoreuna kuvapisteina. Profiili Y-suunnassa jokaisella X:lla:
    tummin kohta -> reunat puolitasokohdista valkoisen jaan ja viivan valilla. Logojen valkoiset kohdat ohitetaan.
    Kapea viiva (mediaani alle HOG_KAPEA_CM): vain sisareuna (saannoissa 6,40 m T-viivasta viivan leveydesta riippumatta), ulkoreunan pisteet tyhjia; ennen kapea viiva hylattiin kokonaan
    ja mittakaava jai renkaiden varaan (Kalmari, 5 cm)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    y_c = HOG_Y_CM + 0.5 * HOG_LEVEYS_CM
    ys = np.arange(y_c - 30.0, y_c + 30.0 + 1e-6, 0.25)
    inner, outer = [], []
    for x in np.arange(x_vali[0], x_vali[1] + 1e-6, askel_cm):
        prof = _nayte(gray, malli, np.column_stack([np.full_like(ys, x), ys]))
        prof = np.convolve(prof, np.ones(5) / 5.0, mode="same")
        i = int(np.argmin(prof[20:-20])) + 20
        lo = float(np.mean(prof[:8 * 4]))
        hi = float(np.mean(prof[-8 * 4:]))
        dark = float(np.mean(prof[max(0, i - 2):i + 3]))
        if min(lo, hi) - dark < 40.0 or abs(lo - hi) > 25.0:
            continue
        half = 0.5 * (0.5 * (lo + hi) + dark)

        def crossing(step):
            j = i
            while 0 < j < len(prof) - 1 and prof[j] < half:
                j += step
            if not 0 < j < len(prof) - 1:
                return None
            jj = j - step
            t = (half - prof[jj]) / (prof[j] - prof[jj])
            return ys[jj] + t * (ys[j] - ys[jj])

        y_in, y_out = crossing(-1), crossing(+1)
        if y_in is None or y_out is None or not 3.5 <= (y_out - y_in) <= 14.0:
            continue
        inner.append([x, y_in])
        outer.append([x, y_out])
    if inner:
        A, B = np.array(inner), np.array(outer)
        lev = B[:, 1] - A[:, 1]
        if np.median(lev) < HOG_KAPEA_CM:
            ok = (lev <= HOG_KAPEA_CM) & (np.abs(A[:, 1] - np.median(A[:, 1])) <= 4.0)          # samalla suoralla: yksittaiset naarmut ja varjot pois
            inner, outer = (A[ok].tolist() if int(ok.sum()) >= HOG_KAPEA_MIN_N else []), []
        else:
            ok = lev >= 6.0
            inner, outer = A[ok].tolist(), B[ok].tolist()
    def f(a):
        if not a:
            return np.zeros((0, 2)), np.zeros(0)
        P = np.array(a)
        dy = np.column_stack([np.zeros(len(P)), np.full(len(P), 0.5)])
        sc = 1.0 / np.maximum(np.linalg.norm(malli.fyysinen_kuvaksi(P + dy) - malli.fyysinen_kuvaksi(P - dy), axis=1), 1e-6)
        return malli.fyysinen_kuvaksi(P), sc
    return f(inner), f(outer)


def sovita_reunoilla(frame, malli, k1_vapaa=True, kierrokset=4, verbose=True, hog_paino=1.0):
    """Parametrit: 8 homografian, k1 ja g = tumman alueen kutistuma kuvapikseleina (sumea ja teroitettu kuva: puolitasokohta
    on hieman tumman alueen sisapuolella; cm-virhe = g * cm/px reunan suunnassa -> suurempi radan suunnassa)."""
    centre = malli.centre
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    harju = _harju(gray)
    S = np.diag([1.0 / K1_SCALE_PX, 1.0 / K1_SCALE_PX, 1.0])
    Hn = malli.H @ np.linalg.inv(S)
    p0 = np.concatenate([(Hn / Hn[2, 2]).ravel()[:8], [malli.k1, 0.0, 0.0]])

    def to_model(p):
        return Malli(_h_from_params(p) @ S, p[8] if k1_vapaa else 0.0, centre)

    for kierros in range(kierrokset):
        rengas = rengasreunat(frame, malli)
        (hog_in, sc_in), (hog_out, sc_out) = hogreunat(frame, malli)
        lp = {
            "keskiviiva": viivapisteet(harju, malli, ("X", 0.0), (-450.0, 1000.0), 10, 5.0, 190.0),
            "T-viiva": viivapisteet(harju, malli, ("Y", 0.0), (-300.0, 300.0), 10, 5.0, 190.0),
        }

        def resid(p):
            m = to_model(p)
            g, gh = p[9], p[10]
            parts = []
            for nimi, (pts, sc) in rengas.items():
                if len(pts):
                    xy = m.kuva_fyysiseksi(pts)
                    sign = 1.0 if RENGAS_REUNAT[nimi][2] else -1.0
                    parts.append(np.hypot(xy[:, 0], xy[:, 1]) - RINGS_CM[nimi] - sign * g * sc)
            if len(hog_in):
                parts.append(hog_paino * (m.kuva_fyysiseksi(hog_in)[:, 1] - HOG_Y_CM - (gh * sc_in if len(hog_out) else 0.0)))         # kutistuma vain, kun molemmat reunat mitattiin
            if len(hog_out):
                parts.append(hog_paino * (m.kuva_fyysiseksi(hog_out)[:, 1] - (HOG_Y_CM + HOG_LEVEYS_CM) + gh * sc_out))
            for nimi, col in (("keskiviiva", 0), ("T-viiva", 1)):
                if len(lp[nimi]) >= 3:
                    parts.append(m.kuva_fyysiseksi(lp[nimi])[:, col])
            if k1_vapaa:
                parts.append(np.array([p[8] * 30.0]))
            return np.concatenate(parts)

        sol = least_squares(resid, p0, loss="soft_l1", f_scale=1.0, max_nfev=400)
        p0 = sol.x
        malli = to_model(sol.x)
        malli.g_px, malli.g_hog_px = float(sol.x[9]), float(sol.x[10])
        if verbose:
            r = resid(sol.x)
            print(f"  tarkennus {kierros + 1}: RMS {math.sqrt(np.mean(r ** 2)):.2f} cm, MAD {1.4826 * np.median(np.abs(r)):.2f} cm, "
                  f"k1 {malli.k1:+.4f}, g {malli.g_px:+.3f} px, g_hog {malli.g_hog_px:+.3f} px; reunapisteita " + ", ".join(f"{n} {len(v[0])}" for n, v in rengas.items())
                  + f", hogline {len(hog_in)}, keski {len(lp['keskiviiva'])}, T {len(lp['T-viiva'])}")
    return malli, dict(rengas=rengas, hog_in=(hog_in, sc_in), hog_out=(hog_out, sc_out), viivat=lp, g=malli.g_px, g_hog=malli.g_hog_px)


def residuaalit_reunat(malli, d):
    """Residuaalit (cm) kutistuma g huomioiden: RMS, mediaani (etumerkillinen) ja n."""
    g, gh = d["g"], d["g_hog"]
    out = {}

    def stat(e):
        return (float(np.sqrt(np.mean(e ** 2))), float(np.median(e)), len(e))

    for nimi, (pts, sc) in d["rengas"].items():
        if len(pts):
            xy = malli.kuva_fyysiseksi(pts)
            sign = 1.0 if RENGAS_REUNAT[nimi][2] else -1.0
            out[nimi] = stat(np.hypot(xy[:, 0], xy[:, 1]) - RINGS_CM[nimi] - sign * g * sc)
    for nimi, (pts, sc), tgt, sg in (("hog_sisareuna", d["hog_in"], HOG_Y_CM, 1.0), ("hog_ulkoreuna", d["hog_out"], HOG_Y_CM + HOG_LEVEYS_CM, -1.0)):
        if len(pts):
            out[nimi] = stat(malli.kuva_fyysiseksi(pts)[:, 1] - tgt - sg * gh * sc)
    for nimi, col in (("keskiviiva", 0), ("T-viiva", 1)):
        pts = d["viivat"][nimi]
        if len(pts) >= 3:
            out[nimi] = stat(malli.kuva_fyysiseksi(pts)[:, col])
    return out


def kamera_asento(malli):
    """Kameran sisaiset ja ulkoiset parametrit tasohomografiasta (Zhang): K = [[f,0,cx],[0,f,cy],[0,0,1]], p = K (R X + t),
    X fyysinen (X, Y, Z) cm, Z ylos jaasta. Kuvapisteet ovat vaaristymakorjattuja (k1 pois): kayta malli.kuva_oikaistuksi().
    Homografiasta saadaan KAKSI ehtoa (r1.r2 = 0 ja |r1| = |r2|). Aiempi versio kaytti vain ensimmaista (f = 2293 px), jolloin toinen ehto
    jai rikki (sarakkeiden pituudet erosivat 27 %), asento ei toistanut maatason homografiaa (ero 20-110 px, Y = 200-600 cm) ja korkeudet,
    paikat ja mittakaavat vinoutuivat. Nyt f ja optisen keskipisteen poikittaiskoordinaatti cy ratkaistaan molemmista ehdoista (cx kiinteasti
    kuvan keskipisteesta radan suunnassa): asento toistaa homografian tarkasti ja kamera osuu radan keskelle (Y ~ 17,2 m)."""
    from scipy.optimize import least_squares
    Hp = np.linalg.inv(malli.H)          # fyysinen (X, Y, 1) -> oikaistu kuvapiste
    cx, cy0 = malli.centre

    def ehdot(p):
        f, cy = p
        M = np.linalg.inv(np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]])) @ Hp
        n1, n2 = np.linalg.norm(M[:, 0]), np.linalg.norm(M[:, 1])
        return [float(M[:, 0] @ M[:, 1]) / (n1 * n2), (n1 - n2) / (n1 + n2)]

    f0 = math.sqrt(abs(-((Hp[0, 0] - cx * Hp[2, 0]) * (Hp[0, 1] - cx * Hp[2, 1]) + (Hp[1, 0] - cy0 * Hp[2, 0]) * (Hp[1, 1] - cy0 * Hp[2, 1])) / (Hp[2, 0] * Hp[2, 1])))
    sol = least_squares(ehdot, [f0, cy0], x_scale=[1000.0, 100.0], xtol=1e-14, ftol=1e-14)
    f, cy = float(sol.x[0]), float(sol.x[1])
    K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]])
    M = np.linalg.inv(K) @ Hp
    sc = 2.0 / (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
    r1, r2, t = M[:, 0] * sc, M[:, 1] * sc, M[:, 2] * sc
    R = np.column_stack([r1, r2, np.cross(r1, r2)])
    C = -R.T @ t
    if C[2] < 0:                          # kamera on jaan ylapuolella
        R = R.copy()
        R[:, :2] *= -1.0
        t = -t
        C = -R.T @ t
    return K, R, t, C


def residuaalit(malli, ring_pts, viivapts):
    """Selkokieliset residuaalit (cm)."""
    out = {}
    for k, pts in ring_pts.items():
        xy = malli.kuva_fyysiseksi(pts)
        out[k] = float(np.sqrt(np.mean((np.hypot(xy[:, 0], xy[:, 1]) - RINGS_CM[k]) ** 2)))
    for nimi, pts in viivapts.items():
        if len(pts) < 3:
            out[nimi] = None
            continue
        xy = malli.kuva_fyysiseksi(pts)
        col = 0 if nimi == "keskiviiva" else 1
        tgt = {"keskiviiva": 0.0, "T-viiva": 0.0, "hogline": HOG_Y_CM}[nimi]
        out[nimi] = float(np.sqrt(np.mean((xy[:, col] - tgt) ** 2)))
    return out


# =====================================================================================================================
# TOP-DOWN JA TARKISTUSKUVA
# =====================================================================================================================
def _topdown_ruudukko():
    xs = np.arange(TOPDOWN_X_CM[0], TOPDOWN_X_CM[1], 1.0 / TOPDOWN_PPC)
    ys = np.arange(TOPDOWN_Y_CM[1], TOPDOWN_Y_CM[0], -1.0 / TOPDOWN_PPC)       # ylhaalla suuri Y
    gx, gy = np.meshgrid(xs, ys)
    return gx, gy


def topdown(frame, malli):
    gx, gy = _topdown_ruudukko()
    xy = np.column_stack([gx.ravel(), gy.ravel()])
    p = malli.fyysinen_kuvaksi(xy).reshape(gx.shape + (2,)).astype(np.float32)
    return cv2.remap(frame, p[..., 0], p[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(40, 40, 40))


def _px(x_cm, y_cm):
    return int(round((x_cm - TOPDOWN_X_CM[0]) * TOPDOWN_PPC)), int(round((TOPDOWN_Y_CM[1] - y_cm) * TOPDOWN_PPC))


def piirra_overlay(td):
    out = td.copy()
    for r in RINGS_CM.values():
        cv2.circle(out, _px(0, 0), int(round(r * TOPDOWN_PPC)), (0, 220, 0), 1, cv2.LINE_AA)
    col = (0, 0, 255)
    cv2.line(out, _px(0, TOPDOWN_Y_CM[0]), _px(0, TOPDOWN_Y_CM[1]), col, 1, cv2.LINE_AA)                       # keskiviiva
    cv2.line(out, _px(TOPDOWN_X_CM[0], 0), _px(TOPDOWN_X_CM[1], 0), col, 1, cv2.LINE_AA)                       # T-viiva
    cv2.line(out, _px(TOPDOWN_X_CM[0], HOG_Y_CM), _px(TOPDOWN_X_CM[1], HOG_Y_CM), col, 1, cv2.LINE_AA)          # hogline (sisareuna)
    cv2.line(out, _px(TOPDOWN_X_CM[0], HOG_Y_CM + HOG_LEVEYS_CM), _px(TOPDOWN_X_CM[1], HOG_Y_CM + HOG_LEVEYS_CM), (0, 160, 255), 1, cv2.LINE_AA)  # ulkoreuna
    cv2.line(out, _px(TOPDOWN_X_CM[0], -rata.HOUSE_RADIUS_CM), _px(TOPDOWN_X_CM[1], -rata.HOUSE_RADIUS_CM), col, 1, cv2.LINE_AA)  # takaraja
    for x in (-237.5, 237.5):                                                                                   # radan reunat (4,75 m)
        cv2.line(out, _px(x, TOPDOWN_Y_CM[0]), _px(x, TOPDOWN_Y_CM[1]), (255, 160, 0), 1, cv2.LINE_AA)
    return out


# =====================================================================================================================
def renkaan_osumat(malli, d, nimi="sin_ulko"):
    """Osuus renkaan reunapisteista, jotka ovat enintaan 1 cm paassa oikeasta sateesta (0...1); jos pienella osalla kehaa on jotain edessa, loput osuvat silti kohdalleen."""
    pts, sc = d["rengas"].get(nimi, ((), None))
    if not len(pts):
        return 0.0
    xy = malli.kuva_fyysiseksi(pts); sign = 1.0 if RENGAS_REUNAT[nimi][2] else -1.0
    return float(np.mean(np.abs(np.hypot(xy[:, 0], xy[:, 1]) - RINGS_CM[nimi] - sign * d["g"] * sc) <= 1.0))


def puuttuvat_viivat(res):
    """Viivat (hog-viiva, keskiviiva), joita kalibrointi ei varmistanut: alle HOG_MIN_N tai KESKI_MIN_N reunapistetta. res: residuaalit_reunat tai kalibrointitiedoston residuaalit_cm_rms. Renkaat yksin kiinnittavat
    mittakaavan vain pesan kohdalla: ilman hog-viivaa nopeus on enintaan noin 2 % pielessa, mutta ilman kumpaakaan viivaa suunta oli kokeissa 0,2-17 astetta vaarin."""
    def n(avain):
        x = res.get(avain)
        return 0 if x is None else int(x["n"] if isinstance(x, dict) else x[2])
    return [nimi for nimi, avain, raja in (("hog-viiva", "hog_sisareuna", HOG_MIN_N), ("keskiviiva", "keskiviiva", KESKI_MIN_N)) if n(avain) < raja]


def epauskottava_kalibrointi(k1, resr, osumat=None):
    """Syy (teksti), jos kalibrointi on epauskottava (K1_MAX, SIN_ULKO_RMS_MAX_CM), muuten None. resr: residuaalit_reunat (avain -> (rms_cm, mediaani_cm, n)).
    osumat (renkaan_osumat): sinisen ulkoreunan RMS saa ylittaa rajan (enintaan SIN_ULKO_RMS_OSITTAIN_CM), jos vahintaan SIN_ULKO_OSUUS pisteista on kohdallaan ja kaikki kolme muuta rengasta ovat tarkkoja:
    silloin virhe tulee pienesta osasta kehaa (pelaaja, pressu tai varjo reunan paalla), ei kalibroinnista (Turku 28.-29.11.2026)."""
    syyt = []
    if abs(k1) > K1_MAX:
        syyt.append(f"objektiivin vaaristyma k1 {k1:+.2f} (sallittu +-{K1_MAX:.1f}; hyvissa kalibroinneissa noin 0)")
    sin = resr.get("sin_ulko")
    ositt = (osumat is not None and sin is not None and sin[0] <= SIN_ULKO_RMS_OSITTAIN_CM and sin[2] >= 120 and osumat >= SIN_ULKO_OSUUS
             and all(resr.get(k) is not None and resr[k][0] <= 0.6 and resr[k][2] >= 150 for k in ("sin_sisa", "pun_ulko", "pun_sisa")))
    if sin is not None and sin[0] > SIN_ULKO_RMS_MAX_CM and not ositt:
        syyt.append(f"sinisen ulkoreunan sovitusvirhe {sin[0]:.1f} cm (sallittu {SIN_ULKO_RMS_MAX_CM:.1f} cm; hyvissa alle 0,6 cm)")
    return "; ".join(syyt) or None


def kalibroi_puoli(video, puoli, ulos, k1_vapaa=True, koko_video=0, moodi=None):
    """moodi: valmiiksi laskettu (moodikuva, ruutuja) (moodikuvat: kaikki puoliskot yhdella videon luvulla); ilman sita moodikuva luetaan videosta tassa."""
    print(f"=== {puoli} ===")
    frame, n = moodi if moodi is not None else moodikuva(video, puoli, koko_video=koko_video)
    print(f"  moodikuva {frame.shape[1]}x{frame.shape[0]} ({n} naytetta)")
    os.makedirs(ulos, exist_ok=True)
    cv2.imwrite(os.path.join(ulos, f"moodikuva_{puoli}.png"), frame)
    puhdas = os.path.join(ulos, f"moodikuva_{puoli}_puhdas.png")
    if os.path.exists(puhdas):                       # netti_tausta.py:n korjaus kuului vanhaan moodikuvaan (seuranta kayttaisi sita uuden sijaan)
        os.remove(puhdas)
        print(f"  vanha {os.path.basename(puhdas)} poistettu (se korjasi edellista moodikuvaa)")
    haku = ilman_peitteita(frame, puoli)           # TV-grafiikka (pesakartta) jaan variseksi: haut eivat loyda siita renkaita tai viivoja
    ellipses = etsi_renkaat(haku)
    H0 = alkuhomografia(haku, ellipses)
    malli, viivapts, ring_pts = sovita(haku, ellipses, H0, periapiste(puoli), k1_vapaa=k1_vapaa)
    res_a = residuaalit(malli, ring_pts, viivapts)
    print("  ellipsisovitus, residuaalit (cm RMS): " + ", ".join(f"{k} {v:.2f}" if v is not None else f"{k} -" for k, v in res_a.items()))
    malli, d = sovita_reunoilla(haku, malli, k1_vapaa=k1_vapaa)
    resr = residuaalit_reunat(malli, d)
    print("  reunasovitus, residuaalit (cm RMS / mediaani / n): "
          + ", ".join(f"{k} {v[0]:.2f}/{v[1]:+.2f}/{v[2]}" for k, v in resr.items()))
    res = {k: {"rms_cm": v[0], "mediaani_cm": v[1], "n": v[2]} for k, v in resr.items()}
    osumat = renkaan_osumat(malli, d) if d else None
    if osumat is not None:
        print(f"  sinisen ulkoreunan pisteista {osumat:.0%} enintaan 1 cm paassa")
    syy = epauskottava_kalibrointi(malli.k1, resr, osumat)
    puuttuu = puuttuvat_viivat(resr)
    if len(puuttuu) == 2:
        syy = "; ".join(x for x in (syy, "hog-viivaa eika keskiviivaa nay moodikuvassa: radan suunta ei ole varma") if x)
    elif puuttuu:
        print(f"  HUOM: {puuttuu[0]} ei nay moodikuvassa ({puoli}): kalibrointi on tavallista epavarmempi", flush=True)
    if syy:
        print(f"  HYLATTY: kalibrointi ({puoli}) ei ole uskottava: {syy}", flush=True)
        raise RuntimeError(f"kalibrointi ({puoli}) ei ole uskottava: {syy}")
    td = topdown(frame, malli)
    cv2.imwrite(os.path.join(ulos, f"topdown_{puoli}.png"), td)
    cv2.imwrite(os.path.join(ulos, f"topdown_{puoli}_tarkistus.jpg"), piirra_overlay(td), [cv2.IMWRITE_JPEG_QUALITY, 90])
    K, R, t, C = kamera_asento(malli)
    print(f"  kamera: f {K[0, 0]:.0f} px, paikka (X, Y, Z) = ({C[0]:.0f}, {C[1]:.0f}, {C[2]:.0f}) cm, optisen akselin kulma pystysta "
          f"{math.degrees(math.acos(min(1.0, abs((R.T @ np.array([0, 0, 1.0]))[2])))):.1f} astetta")
    with open(os.path.join(ulos, f"kalibrointi_{puoli}.json"), "w") as f:
        json.dump({"puoli": puoli, **asettelu_jsoniin(puoli), "kierto": "90 astetta vastapaivaan",
                   "H_kuva_fyysinen": malli.H.tolist(), "k1": malli.k1, "kutistuma_g_px": getattr(malli, "g_px", 0.0), "kutistuma_hog_px": getattr(malli, "g_hog_px", 0.0), "k1_skaala_px": K1_SCALE_PX,
                   "kuvan_keskipiste": malli.centre.tolist(), "K": K.tolist(), "R": R.tolist(), "t": t.tolist(), "kameran_paikka_cm": C.tolist(), "hogline_y_cm": HOG_Y_CM, "residuaalit_cm_rms": res}, f, indent=1)
    return malli, frame, td


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Nettivideon yhden pesan kalibrointi ja top-down-kuva")
    ap.add_argument("video")
    ap.add_argument("--ulos", default="tulokset")
    ap.add_argument("--puolet", default="vasen,oikea")
    ap.add_argument("--ei-k1", action="store_true", help="ei objektiivin vaaristymaa")
    ap.add_argument("--koko-video", type=int, default=0, metavar="N", help="kalibroinnin moodikuva N ruudusta tasaisesti koko videon yli (oletus: videon 2 ensimmaista minuuttia); kayta, "
                    "jos viivoja ei loydy. Lopullinen moodikuva on joka tapauksessa ruuduista, joissa kaikki hackit ovat tyhjia (videon alusta, enintaan 10 min)")
    ap.add_argument("--live", action="store_true", help="live-virta: ruudut luetaan eteenpain (hakea ei voi): kalibrointi luvun ensimmaisista 2 minuutista, moodikuva ruuduista, joissa kaikki "
                    "hackit ovat tyhjia (luetaan, kunnes niita on tarpeeksi, enintaan 10 min)")
    ap.add_argument("--aikaraja", type=float, default=None, metavar="S", help="moodikuvan lisaruutuja ei lueta, kun ohjelman alusta on kulunut S sekuntia (tools/uusi_kalibrointi.py: "
                    "osa vaiheen aikarajasta, jotta kalibrointi valmistuu)")
    a = ap.parse_args()
    t_alku = time.monotonic()
    if a.live and a.koko_video:
        ap.error("--live ja --koko-video eivat sovi yhteen (live-virrasta ei voi hakea)")
    lukija = VirtaLukija(a.video) if a.live else HakuLukija(a.video)
    try:
        kalibroi(lukija, a.ulos, a.puolet.split(","), k1_vapaa=not a.ei_k1, koko_video=a.koko_video, tulosta=lambda teksti: print(teksti, flush=True),
                takaraja=None if a.aikaraja is None else t_alku + a.aikaraja)
    finally:
        if a.live:
            lukija.sulje()
