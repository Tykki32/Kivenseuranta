"""Yhden pesan kalibrointi nettivideolle (kamera katossa, kuvassa yksi pesa + sen hogline).

Nettivideon ruutu on jaettu kahtia: vasen ja oikea puolisko ovat radan eri paiden kamerat, ja kummassakin nakyy yksi
pesa (heittopaan pesa: hack pesan takana, kivi liukuu pesan lapi ja irtoaa ennen hoglinea). Seurannan kalibrointi
(kalibrointi.py) vaatii lahi- ja kaukopesan seka molemmat hoglinjat, joten tama on oma, yksinkertaisempi kalibrointi:
kun pesa loytyy, kaikki muut viivat ovat tunnetussa paikassa pesaan nahden.

Fyysinen koordinaatisto (cm), per puolisko: origo = pesan keskipiste (T), Y kasvaa kohti hoglinea (hogline Y = 640),
X lateraalisesti. Kuva kaannetaan 90 astetta vastapaivaan, jotta pesa on vasemmalla ja hogline oikealla (kuten
alkuperaisessa kuvassa rata kulkee vaakasuunnassa): kuvassa +Y = oikealle, +X = alas (ei peilausta).

Menetelma:
 1) moodikuva (mediaani 5 s valein otetuista ruuduista, vahintaan 2 min) -> ihmiset ja kivet haviavat. Hackin alue otetaan kalibroinnin jalkeen vain ruuduista,
    joissa hack on tyhja (puhdista_hack: ruutuja luetaan lisaa, kunnes tyhjia on 60 s:n edesta; seuranta vertaa hackissa lepaavaa kivea taustaan: taustaan jaanyt
    kivi estaa heiton tunnistuksen)
 2) sinisen/punaisen renkaan ellipsit (kalibrointi_perus), T-viiva ja keskiviiva -> alkuhomografia 4 pisteesta
    (keskiviivan ja T-viivan leikkaukset ulkorenkaan kanssa)
 3) epalineaarinen sovitus (homografia + objektiivin k1): renkaiden reunat ovat ympyroita, T-viiva Y = 0, keskiviiva X = 0,
    hogline Y = 640. Viivapisteet haetaan joka kierroksella nykyisen mallin ennustamasta paikasta (tumma harju).
 4) top-down-kuva ja tarkistuskuva (ympyrat ja viivat paalle).
"""
import json
import math
import os
import time

import cv2
import numpy as np
from scipy.optimize import least_squares

import kalibrointi_perus as kp
import kivimalli
import rata
import videon_luku as vl

# puoliskon rajaus alkuperaisesta 1920x1080-ruudusta: (x, y, leveys, korkeus). Ylareunan TV-grafiikka (minikartta,
# sponsoribanneri) jaa rajauksen ylapuolelle.
PUOLET = {"vasen": (0, 190, 960, 890), "oikea": (960, 190, 960, 890)}

# Kummankin puoliskon kuva on kameran 16:9-kuvan keskileikkaus (960x1080), joten optinen keskipiste (ja vaaristyman keskipiste)
# on puoliskon keskella (480, 540). Kuvassa jonka moodikuva() antaa (rajaus + 90 asteen kierto vastapaivaan) se on:
# x = 540 - rajaus_y, y = (rajaus_leveys - 1) - 480.
PERIAPISTE_PUOLISKOSSA = (480.0, 540.0)


def periapiste(puoli):
    x0, y0, w, h = PUOLET[puoli]
    px, py = PERIAPISTE_PUOLISKOSSA
    return np.array([py - y0, (w - 1) - px])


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
# HACKIN TAUSTA: moodikuvaan ei saa jaada hackissa lepaavaa kivea eika heittajaa
# =====================================================================================================================
# Seuranta toteaa hackissa lepaavan kiven vertaamalla kuvaa moodikuvaan (B-sovitus, graniittihaku). Jos kivi on lepaanyt hackissa yli puolet moodikuvan ruuduista (esim. videon
# alussa ennen pelia), se jaa taustaan, eika samaan kohtaan laskettua kivea enaa todeta: heitto jaa tunnistamatta (Julkunen - Nilhamn-Kuosmanen: keltainen kivi taustassa oikean
# paan hackissa, 14 heittoa oikean paan paista puuttui). Siksi moodikuvan ruutuja luetaan vahintaan TAUSTA_MIN_S, ja kalibroinnin jalkeen (hackin paikka tunnetaan) hackin alue
# (hack_tila) otetaan vain ruuduista, joissa hack on tyhja: ruudun ei-jaata-ala (pikselit, jotka poikkeavat ruudun jaan variista) on enintaan pienin ei-jaata-ala + HACK_TYHJA_VARA_CM2
# (tyhjassa hackissa vain kumit ja viivat, ~1500 cm2; kivi ja heittaja lisaavat tuhansia). Ruutuja luetaan lisaa, kunnes tyhjia on HACK_TYHJA_N (60 s) eika niiden mediaanissa ole kiven
# kahvaa (kivi, joka ei liikkunut koko aikana: silloin jokainen ruutu on "tyhja"). Hackin alue kirjoitetaan moodikuvaan tyhjien ruutujen mediaanista; muu moodikuva (ja kalibrointi)
# on ensimmaisten TAUSTA_MIN_S sekuntien mediaanista.
TAUSTA_VALI_S = 5.0                 # moodikuvan ruutujen vali (s)
TAUSTA_MIN_S = 120.0                # moodikuva vahintaan videon (live: luvun) ensimmaisista TAUSTA_MIN_S sekunnista ...
TAUSTA_JATKO_S = 60.0               # ... ja jos tyhjan hackin ruutuja ei ole tarpeeksi, luetaan lisaa taman kokoisin askelin ...
TAUSTA_MAX_S = 600.0                # ... enintaan tahan asti (s alusta). Tiedosto ja VOD: sen jalkeen viela TAUSTA_KOKO_N ruutua tasaisesti koko videon yli
TAUSTA_KOKO_N = 48
HACK_TAUSTA_X_CM = (-55.0, 55.0)    # hackin ymparisto: lepaava kivi on jalkatukien (keskikohdat +-15 cm) edessa, keskikohta |X| <~ 40 cm + sade 14,5 cm (seurannan hakualue
                                    # netti_seuranta.HACK_X +-75 on vain hakualue; leveampi laatikko ottaisi mukaan sivulla seisovat ja sailytetyt kivet) ...
HACK_TAUSTA_Y_CM = (-390.0, -205.0)  # ... Y: seurannan HACK_Y -370...-225 + vara; Y = -205 jattaa pesan takaosan pois (takaviiva -183: pesan kivi ei ole hackin taustaa)
HACK_TAUSTA_Z_CM = (0.0, 15.0)      # kiven korkeus kahvan levyyn asti: matala kamera (~5 m, 21 m paassa) vie 15 cm:n korkeuden kuvassa ~60 cm taaemmas; 30 cm ulottui jo laidan
                                    # taakse sailytettyihin kiviin
HACK_MARGINAALI_PX = 6
HACK_JAA_ERO = 30                   # pikseli on jaata, kun sen ero ruudun jaan variin (hack-alueen mediaani, suurin kanava) on alle taman
HACK_JAA_POIKKEAMA = 40             # ruudun jaan vari saa poiketa moodikuvan jaan variista enintaan taman (suurin kanava): muuten ruutu ei kelpaa (musta ruutu, grafiikka, kamera vaihtui)
HACK_TYHJA_VARA_CM2 = 300.0         # ruutu on tyhja, kun sen ei-jaata-ala on enintaan pienin + tama (Julkunen: tyhjat 1380-1560 cm2, kivi tai heittaja 3000-34000 cm2)
HACK_TYHJA_N = 12                   # tyhjia ruutuja tarvitaan nain monta (TAUSTA_VALI_S valein 60 s) ...
HACK_TYHJA_MIN_N = 3                # ... ellei niita kerry, hackin alue kirjoitetaan silti, jos tyhjia on vahintaan tama (varoitus); muuten hackin alue jaa ennalleen
HACK_KAHVA_MIN_CM2 = 45.0           # mediaanin kahvan varinen alue vahintaan tama: kivi taustassa (netti_seuranta: kahvan ala >= 89 cm2, osittain peitetty runkoviritys 0,5 x)
HACK_SAUMA_SIGMA_PX = 4.0           # hackin alueen ja muun moodikuvan sauma pehmennetaan (kuten netti_tausta.py)


class HakuLukija:
    """Tiedosto tai virta, josta voi hakea (VOD): ruudut paikoista usealla lukijalla rinnakkain (videon_luku)."""
    haettava = True

    def __init__(self, video):
        self.video = video
        self.fps, self.n = vl.tiedot(video)

    def _paikat(self, ajat):
        return [int(t * self.fps) for t in ajat if self.n <= 0 or int(t * self.fps) < self.n]

    def lue(self, t0, t1, kasittele, vali_s=TAUSTA_VALI_S):
        """[kasittele(ruutu)] ruuduista t0, t0 + vali_s, ... < t1 (s videon alusta); lukematta jaaneet (videon loppu, verkkovirhe) pois."""
        return [r for r in vl.lue_ruudut(self.video, self._paikat(np.arange(t0, t1 - 1e-9, vali_s)), kasittele) if r is not None]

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
                    return True, kuva
            if not self._katko():
                return False, None

    def lue(self, t0, t1, kasittele, vali_s=TAUSTA_VALI_S):
        out = []
        t = t0
        while t < t1 - 1e-9 and not self.loppu:
            k = int(t * self.fps)
            while self.i < k:
                if not self._seuraava(False)[0]:
                    return out
            ok, kuva = self._seuraava(True)
            if not ok:
                break
            out.append(kasittele(kuva))
            t += vali_s
        return out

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
        m = cv2.morphologyEx(kv.kahva_maski(kuva, vari), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        n, _, st, _ = cv2.connectedComponentsWithStats(m)
        out += [(vari, int(st[k, cv2.CC_STAT_AREA])) for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= min_px]
    return out


def hack_jaan_vari(kuva):
    """Kuvan (hackin leike) jaan vari: mediaani (jaa on enemmistona)."""
    return np.median(kuva.reshape(-1, 3), axis=0)


def hack_ei_jaata(leike, jaa_ref):
    """Leikkeen ei-jaata-ala pikseleina: pikselit, jotka poikkeavat ruudun jaan variista vahintaan HACK_JAA_ERO (suurin kanava). None, jos ruudun jaan vari poikkeaa moodikuvan jaan
    variista jaa_ref yli HACK_JAA_POIKKEAMA (musta tai vaalennettu ruutu, grafiikka, toinen kamera: ruutu ei kelpaa, vaikka sen 'ei-jaata' olisi pieni)."""
    jaa = hack_jaan_vari(leike)
    if np.max(np.abs(jaa - jaa_ref)) > HACK_JAA_POIKKEAMA:
        return None
    return int(np.count_nonzero(np.max(np.abs(leike.astype(np.int16) - jaa.astype(np.int16)), axis=2) >= HACK_JAA_ERO))


def hack_tila(leikkeet, skaala, jaa_ref=None):
    """Hackin ympariston tila ruuduista (hack_leike, samankokoiset): dict(ok, tyhjat, n, kahvat, mediaani, ei_jaata_cm2).
    Ruutu on tyhja, kun sen ei-jaata-ala (hack_ei_jaata) on enintaan pienin ei-jaata-ala + HACK_TYHJA_VARA_CM2; mediaani = tyhjien ruutujen mediaani (None, ellei tyhjia ole),
    kahvat = mediaanin kiven kahvan variset alueet [(vari, ala_cm2)] (kivi, joka ei liikkunut koko aikana). ok = tyhjia vahintaan HACK_TYHJA_N eika kahvoja.
    jaa_ref: moodikuvan jaan vari (oletus: ruutujen mediaanin jaan vari)."""
    s2 = float(skaala) ** 2
    if jaa_ref is None:
        jaa_ref = hack_jaan_vari(np.median(np.stack(leikkeet, axis=0), axis=0))
    ala = [hack_ei_jaata(k, jaa_ref) for k in leikkeet]
    kelpaa = [a for a in ala if a is not None]
    raja = (min(kelpaa) + HACK_TYHJA_VARA_CM2 * s2) if kelpaa else -1.0
    tyhjat = [k for k, a in zip(leikkeet, ala) if a is not None and a <= raja]
    mediaani = np.median(np.stack(tyhjat, axis=0), axis=0).astype(np.uint8) if tyhjat else None
    kahvat = [(v, a / s2) for v, a in _kahvat(mediaani, HACK_KAHVA_MIN_CM2 * s2)] if mediaani is not None else []
    return dict(ok=len(tyhjat) >= HACK_TYHJA_N and not kahvat, tyhjat=len(tyhjat), n=len(leikkeet), kahvat=kahvat, mediaani=mediaani,
                ei_jaata_cm2=(min(kelpaa) / s2) if kelpaa else None)


def _hack_selitys(t):
    osat = [f"hack tyhja {t['tyhjat']} / {t['n']} ruudussa" + ("" if t["tyhjat"] >= HACK_TYHJA_N else f" (tarvitaan {HACK_TYHJA_N})")]
    if t["kahvat"]:
        osat.append("tyhjien ruutujen mediaanissa kiven kahva (" + ", ".join(f"{v} {a:.0f} cm2" for v, a in t["kahvat"]) + ")")
    return ("puhdas: " if t["ok"] else "") + "; ".join(osat)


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


def puhdista_hack(lukija, puolet, ulos, leikkeet_alku, t_luettu, tulosta=print, takaraja=None):
    """Hackin alue moodikuvaan tyhjan hackin ruuduista (ks. HACKIN TAUSTA): kalibrointi_<puoli>.json ja moodikuva_<puoli>.png on jo kirjoitettu (hackin paikka), leikkeet_alku = {puoli:
    [kierretyt puoliskot]} moodikuvan ruuduista, joita on luettu t_luettu sekuntiin asti (None: ruudut ovat koko videon yli, eteenpain ei lueta). Ellei tyhjia ruutuja ole HACK_TYHJA_N, luetaan TAUSTA_JATKO_S kerrallaan lisaa (vain kesken olevien
    puolten hack-alue) enintaan TAUSTA_MAX_S:iin, ja haettavalla lahteella viela TAUSTA_KOKO_N ruutua koko videon yli. Hackin alue kirjoitetaan moodikuvaan tyhjien ruutujen mediaanista
    (vahintaan HACK_TYHJA_MIN_N tyhjaa ruutua eika kahvaa; muuten alue jaa ennalleen ja tulee varoitus). Palauttaa {puoli: hack_tila}.
    takaraja: time.monotonic()-hetki, jonka jalkeen lisaruutuja ei enaa lueta (virran luku voi olla hidasta: kalibroinnin aikaraja ei saa ylittya), None = ei rajaa."""
    alueet, leikkeet, tila, jaa = {}, {}, {}, {}
    for p in puolet:
        with open(os.path.join(ulos, f"kalibrointi_{p}.json")) as f:
            kal = json.load(f)
        alueet[p] = (hack_laatikko(kal), hack_skaala(kal))
        x0, y0, x1, y1 = alueet[p][0]
        leikkeet[p] = [np.ascontiguousarray(k[y0:y1, x0:x1]) for k in leikkeet_alku[p]]
        jaa[p] = hack_jaan_vari(cv2.imread(os.path.join(ulos, f"moodikuva_{p}.png"))[y0:y1, x0:x1])
        tila[p] = hack_tila(leikkeet[p], alueet[p][1], jaa[p])
    for p in puolet:
        tulosta(f"hackin tausta ({p}): {len(leikkeet[p])} ruutua ({'koko videon yli' if t_luettu is None else f'0-{t_luettu:.0f} s'}): {_hack_selitys(tila[p])}"
                + ("" if tila[p]["ok"] else ": luetaan lisaa ruutuja"))
    t = TAUSTA_MAX_S if t_luettu is None else t_luettu
    myohassa = False
    while t < TAUSTA_MAX_S - 1e-9:
        kesken = [p for p in puolet if not tila[p]["ok"]]
        if not kesken:
            break
        if takaraja is not None and time.monotonic() > takaraja:
            myohassa = True
            tulosta(f"hackin tausta: aikaraja tuli vastaan ({t:.0f} s luettu): lisaruutuja ei lueta")
            break
        t1 = min(t + TAUSTA_JATKO_S, TAUSTA_MAX_S)
        uudet = lukija.lue(t, t1, lambda ruutu: {p: hack_leike_ruudusta(ruutu, p, alueet[p][0]) for p in kesken})
        t = t1
        if not uudet:
            tulosta(f"hackin tausta: video loppui ({t:.0f} s)")
            break
        for p in kesken:
            leikkeet[p] += [u[p] for u in uudet]
            tila[p] = hack_tila(leikkeet[p], alueet[p][1], jaa[p])
            tulosta(f"hackin tausta ({p}): {len(leikkeet[p])} ruutua (0-{t:.0f} s): {_hack_selitys(tila[p])}")
    kesken = [p for p in puolet if not tila[p]["ok"]]
    if kesken and lukija.haettava and getattr(lukija, "n", 0) > 0 and not myohassa and (takaraja is None or time.monotonic() < takaraja):
        tulosta(f"hackin tausta ({', '.join(kesken)}): tyhjia ruutuja ei tarpeeksi: lisaksi {TAUSTA_KOKO_N} ruutua koko videon yli")
        uudet = lukija.lue_koko(TAUSTA_KOKO_N, lambda ruutu: {p: hack_leike_ruudusta(ruutu, p, alueet[p][0]) for p in kesken})
        for p in kesken:
            leikkeet[p] += [u[p] for u in uudet]
            tila[p] = hack_tila(leikkeet[p], alueet[p][1], jaa[p])
            tulosta(f"hackin tausta ({p}): {len(leikkeet[p])} ruutua (alku + koko video): {_hack_selitys(tila[p])}")
    for p in puolet:
        tp = tila[p]
        if tp["tyhjat"] >= HACK_TYHJA_MIN_N and not tp["kahvat"]:
            kirjoita_hack(os.path.join(ulos, f"moodikuva_{p}.png"), alueet[p][0], tp["mediaani"])
            tulosta(f"hackin tausta ({p}): hackin alue kirjoitettu moodikuvaan {tp['tyhjat']} tyhjan hackin ruudun mediaanista")
        if not tp["ok"]:
            tulosta(f"VAROITUS: hackin tausta ({p}) ei ole varmasti puhdas ({_hack_selitys(tp)}"
                    + ("; hackin alue jai ennalleen" if tp["tyhjat"] < HACK_TYHJA_MIN_N or tp["kahvat"] else "; kaytettiin vahia tyhjia ruutuja") + "): hackissa lepaavia kivia voi jaada "
                    "tunnistamatta. Kalibroi video, jossa hack on valilla tyhja (tiedosto: koko video), tai korjaa tausta: python netti_tausta.py VIDEO --tyhja-" + p + " T0-T1 --ulos KANSIO")
    return tila


def kalibroi(lukija, ulos, puolet=("vasen", "oikea"), k1_vapaa=True, koko_video=0, tulosta=print, takaraja=None):
    """Puoliskojen kalibrointi lukijasta (HakuLukija: tiedosto / VOD, VirtaLukija: live): moodikuva TAUSTA_MIN_S sekunnin ruuduista (koko_video = n: n ruutua koko videon yli), kalibrointi
    (kalibroi_puoli) ja hackin alue tyhjan hackin ruuduista (puhdista_hack). Kalibroinnin virhe (renkaita tai viivoja ei loydy) nousee poikkeuksena.
    takaraja: ks. puhdista_hack."""
    puolet = tuple(puolet)
    rajaukset = [PUOLET[p] for p in puolet]
    t0 = time.time()
    leikkaa = (lambda fr: [np.ascontiguousarray(fr[y:y + h, x:x + w]) for x, y, w, h in rajaukset]) if not lukija.haettava else (lambda fr: [fr[y:y + h, x:x + w] for x, y, w, h in rajaukset])
    ruudut = lukija.lue_koko(koko_video, leikkaa) if koko_video else lukija.lue(0.0, TAUSTA_MIN_S, leikkaa)
    if not ruudut:
        raise RuntimeError("videosta ei saatu luettua yhtaan ruutua")
    tulosta(f"luettu {len(ruudut)} ruutua {time.time() - t0:.1f} s (kummankin puoliskon moodikuva samoista ruuduista)")
    kierretyt = {p: [cv2.rotate(r[i], cv2.ROTATE_90_COUNTERCLOCKWISE) for r in ruudut] for i, p in enumerate(puolet)}
    del ruudut
    for p in puolet:
        kalibroi_puoli(None, p, ulos, k1_vapaa=k1_vapaa, moodi=(np.median(np.stack(kierretyt[p], axis=0), axis=0).astype(np.uint8), len(kierretyt[p])))
    puhdista_hack(lukija, puolet, ulos, kierretyt, None if koko_video else TAUSTA_MIN_S, tulosta=tulosta, takaraja=takaraja)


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


def etsi_renkaat(frame):
    """Sinisen ja punaisen renkaan ulko- ja sisaellipsit. Punainen haetaan vain sinisen ulkorenkaan sisalta."""
    blue_mask = kp.create_blue_mask(frame)
    b_out, b_in = kp.find_house_pair(blue_mask, kp.NEAR_BLUE_MIN_AREA, kp.NEAR_BLUE_MIN_RATIO, kp.NEAR_BLUE_MIN_SIZE_RATIO)
    for k in (9, 15, 25):                         # rengasta halkova valkoinen viiva (T-/keskiviiva) katkaisee maskin, jolloin sisaellipsia ei synny: sulje rako ja hae uudelleen
        if b_out is not None and b_in is not None:
            break
        suljettu = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        b_out, b_in = kp.find_house_pair(suljettu, kp.NEAR_BLUE_MIN_AREA, kp.NEAR_BLUE_MIN_RATIO, kp.NEAR_BLUE_MIN_SIZE_RATIO)
        if b_out is not None and b_in is not None:
            blue_mask = suljettu
    if b_out is None or b_in is None:
        raise RuntimeError("Sinista rengasta ei loytynyt.")
    inside = np.zeros(blue_mask.shape[:2], np.uint8)
    cv2.ellipse(inside, b_out, 255, -1)
    red_mask = cv2.bitwise_and(kp.create_red_mask(frame), inside)
    r_out, r_in = kp.find_house_pair(red_mask, kp.NEAR_RED_MIN_AREA, kp.NEAR_RED_MIN_RATIO, kp.NEAR_RED_MIN_SIZE_RATIO)
    if r_out is None or r_in is None:
        raise RuntimeError("Punaista rengasta ei loytynyt.")
    return {"sin_ulko": b_out, "sin_sisa": b_in, "pun_ulko": r_out, "pun_sisa": r_in}


def _harju(gray, ksize=31):
    """Ymparistoaan tummemmat kapeat alueet (viivat): mediaaniulos - harmaasavy."""
    return (cv2.medianBlur(gray, ksize).astype(np.float32) - gray.astype(np.float32))


def alkuhomografia(frame, ellipses):
    """4 pisteen homografia: keskiviivan ja T-viivan leikkaukset ulkorenkaan kanssa. Kuva: +Y oikealle, +X alas."""
    segments = kp.detect_line_segments(frame, ellipses["sin_ulko"], faint=True)
    _t_pair, _cl_pair, t_line, centerline, centre = kp.select_t_and_centerline(segments, ellipses["sin_ulko"])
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
    tummin kohta -> reunat puolitasokohdista valkoisen jaan ja viivan valilla. Logojen valkoiset kohdat ohitetaan."""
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
        if y_in is None or y_out is None or not 6.0 <= (y_out - y_in) <= 14.0:
            continue
        inner.append([x, y_in])
        outer.append([x, y_out])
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
                parts.append(hog_paino * (m.kuva_fyysiseksi(hog_in)[:, 1] - HOG_Y_CM - gh * sc_in))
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
    ellipses = etsi_renkaat(frame)
    H0 = alkuhomografia(frame, ellipses)
    malli, viivapts, ring_pts = sovita(frame, ellipses, H0, periapiste(puoli), k1_vapaa=k1_vapaa)
    res_a = residuaalit(malli, ring_pts, viivapts)
    print("  ellipsisovitus, residuaalit (cm RMS): " + ", ".join(f"{k} {v:.2f}" if v is not None else f"{k} -" for k, v in res_a.items()))
    malli, d = sovita_reunoilla(frame, malli, k1_vapaa=k1_vapaa)
    resr = residuaalit_reunat(malli, d)
    print("  reunasovitus, residuaalit (cm RMS / mediaani / n): "
          + ", ".join(f"{k} {v[0]:.2f}/{v[1]:+.2f}/{v[2]}" for k, v in resr.items()))
    res = {k: {"rms_cm": v[0], "mediaani_cm": v[1], "n": v[2]} for k, v in resr.items()}
    td = topdown(frame, malli)
    cv2.imwrite(os.path.join(ulos, f"topdown_{puoli}.png"), td)
    cv2.imwrite(os.path.join(ulos, f"topdown_{puoli}_tarkistus.jpg"), piirra_overlay(td), [cv2.IMWRITE_JPEG_QUALITY, 90])
    K, R, t, C = kamera_asento(malli)
    print(f"  kamera: f {K[0, 0]:.0f} px, paikka (X, Y, Z) = ({C[0]:.0f}, {C[1]:.0f}, {C[2]:.0f}) cm, optisen akselin kulma pystysta "
          f"{math.degrees(math.acos(min(1.0, abs((R.T @ np.array([0, 0, 1.0]))[2])))):.1f} astetta")
    with open(os.path.join(ulos, f"kalibrointi_{puoli}.json"), "w") as f:
        json.dump({"puoli": puoli, "rajaus_xywh": PUOLET[puoli], "kierto": "90 astetta vastapaivaan",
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
    ap.add_argument("--koko-video", type=int, default=0, metavar="N", help="moodikuva N ruudusta tasaisesti koko videon yli (oletus: videon 2 ensimmaista minuuttia, ja lisaa, kunnes hackin "
                    "tausta on puhdas); kayta, jos viivoja ei loydy")
    ap.add_argument("--live", action="store_true", help="live-virta: ruudut luetaan eteenpain (hakea ei voi), moodikuva luvun ensimmaisista 2 minuutista ja lisaa, kunnes hackin tausta on puhdas")
    ap.add_argument("--aikaraja", type=float, default=None, metavar="S", help="hackin taustan lisaruutuja ei lueta, kun ohjelman alusta on kulunut S sekuntia (tools/uusi_kalibrointi.py: "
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
