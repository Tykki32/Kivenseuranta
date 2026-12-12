"""Painotettu moodikuva: kalibroinnin moodikuva alun ruuduista niin, etta ihmiset, harjat ja kivet ymparistoineen jatetaan pois pikselikohtaisesti.

Yleinen vertailukuva (vertailukuva_yleinen.png: tyhja jaa, yhden pelin koko videon mediaani, kalibrointi vertailukuva_yleinen.json) sovitetaan videoon:
 1) karkea kohdistus kalibroinnista: videon puoliskon pikseli -> fyysinen piste jaalla (videon tavallisen mediaanin kalibrointi) -> vertailukuvan pikseli (sen kalibrointi).
    Sama halli, eri rata tai kamerakulma: pesat ja viivat osuvat kohdalleen, vaikka kuvan rajaus ja mainokset eroavat.
 2) hienosovitus: ECC-homografia tavalliseen mediaaniin (selvasti eroavat alueet, kuten mainokset ja paikallaan seisovat kivet, pois sovituksesta) ja varisavy
    (kanavittain kerroin + vakio ja hidas paikallinen vakio).
 3) painot: jokaiselle ruudulle ero sovitettuun vertailukuvaan (suurin kanava; ruudulle kanavittainen vakiokorjaus). Ero alle T_SAMA = tyhja (+), yli T_ERI = kohde (-).
    Molemmat levitetaan ymparistoon (Gaussin sumennus, perspektiivin mukaan rivikohtainen leveys); negatiivinen laajemmalle ja vahvemmin (K_NEG): ohuet erot (viiva 1-3 px eri
    kohdassa, pieni mainosero) hukkuvat tyhjaan jaahan, mutta kivi, ihminen ja niiden reunat, varjot ja liike-epaterayys suodattuvat pois. Paino = summa rajattuna 0...1.
 4) painotettu mediaani pikseleittain ja kanavittain. Tulokseen tulee vain videon omia pikseleita; vertailukuvaa kaytetaan vain painoihin.
 5) toinen kierros: vertailukuvana ensimmaisen kierroksen tulos, jonka aukot (pikselit, joita ei nahty tyhjana vahintaan PEITTO_MIN ruudussa: radan omat mainokset, yleisesta
    kuvasta puuttuva kuva-ala) taytetaan tavallisella mediaanilla. Lopulliset aukot taytetaan tavallisella mediaanilla.
Testattu 12 videolla (A-, B- ja C-rata seka vanhat pelit) yhdella yleisella kuvalla: ero radan omalla vertailukuvalla tehtyyn keskimaarin 0,1-2 harmaatasoa, pesat puhtaita.
"""
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

TAMA_KANSIO = os.path.dirname(os.path.abspath(__file__))
YLEINEN_KUVA = os.path.join(TAMA_KANSIO, "vertailukuva_yleinen.png")
YLEINEN_KALIBROINTI = os.path.join(TAMA_KANSIO, "vertailukuva_yleinen.json")

SOVITUS_Y0 = 90           # kiertamattoman puoliskon rivit tasta alas (koko kuvan rivi 280): jaa; ylempana nurkkien pesakuvat, laidat ja tulostaulu (painot 1 = tavallinen mediaani)
PAINO_Y0 = 0              # painot lasketaan tasta rivista alas (kaukaisimmalla kameralla hackin alue ulottuu riville ~40; jaan ulkopuoli saa aukon -> tavallinen mediaani)
REUNA_PX = 8              # puoliskon vasen ja oikea reuna: painot 1
T_SAMA, T_ERI = 18.0, 40.0                  # ero (harmaatasoa, suurin kanavista): alle T_SAMA = tyhja, yli T_ERI = kohde, valilla liukuen
SIGMA_POS = (6.0, 2.0)                      # (x, y) px pesan kohdalla: jaa on perspektiivissa ~3x litteampi pystysuunnassa
SIGMA_NEG = (18.0, 6.0)
K_NEG = 2.5
PEITTO_MIN = 3.0          # painojen summa (ruutua), jota pienempi = pikselia ei nahty tyhjana tarpeeksi usein -> tavallinen mediaani
ECC_MIN = 0.9             # hienosovituksen korrelaatio vahintaan (testivideoilla 0,97-0,999)
PUUTE_MAX = 0.4           # ensimmaisen kierroksen aukkoja jaan alueesta enintaan (testivideoilla 0-20 %): muuten vertailukuva ei sovi videoon
KAISTA = 32               # painotetun mediaanin rivikaista
SAIKEET = max(1, min(4, os.cpu_count() or 1))
SUMENNUS_TASOT = np.array([0.6, 0.8, 1.0, 1.15, 1.3])


def skaala(y_koko):
    """Perspektiivi: kohteet lahempana (kuvan alaosassa) isompia. Karkea lineaarinen arvio koko kuvan rivin mukaan (kivi: ylhaalla ~36 px, pesassa ~50, alhaalla ~60)."""
    return np.clip(0.75 + 0.5 * (np.asarray(y_koko, np.float64) - 300.0) / 780.0, 0.6, 1.3)


def sumennus(a, sigma, y0, askel=1):
    """Gaussin sumennus, jonka leveys skaalautuu rivin mukaan (skaala): rivi r vastaa koko kuvan rivia y0 + askel * r, sigma kuvan a pikseleina. Lasketaan muutamalla leveydella
    ja interpoloidaan riveittain."""
    s = skaala(y0 + askel * np.arange(a.shape[0]))
    pino = np.stack([cv2.GaussianBlur(a, (0, 0), sigmaX=sigma[0] * t, sigmaY=sigma[1] * t) for t in SUMENNUS_TASOT])
    i = np.clip(np.searchsorted(SUMENNUS_TASOT, s) - 1, 0, len(SUMENNUS_TASOT) - 2)
    w = ((s - SUMENNUS_TASOT[i]) / (SUMENNUS_TASOT[i + 1] - SUMENNUS_TASOT[i]))[:, None].astype(np.float32)
    r = np.arange(a.shape[0])
    return pino[i, r] * (1 - w) + pino[i + 1, r] * w


# ---------------------------------------------------------------------------------------------------------------------
# yleinen vertailukuva
# ---------------------------------------------------------------------------------------------------------------------
_VERTAILU = {}


def lue_vertailu(kuva=YLEINEN_KUVA, kalibrointi=YLEINEN_KALIBROINTI):
    """(koko ruutu 1920 x 1080, {puoli: Malli}) tai None, ellei tiedostoja ole. Malli on kierretyn puoliskon kalibrointi (kuten kalibrointi_<puoli>.json)."""
    from kalibrointi_netti import Malli
    avain = (kuva, kalibrointi)
    if avain not in _VERTAILU:
        if not (os.path.exists(kuva) and os.path.exists(kalibrointi)):
            return None
        with open(kalibrointi) as f:
            kal = json.load(f)
        _VERTAILU[avain] = (cv2.imread(kuva), {p: Malli(k["H_kuva_fyysinen"], k["k1"], k["kuvan_keskipiste"]) for p, k in kal["puolet"].items()})
    return _VERTAILU[avain]


def karkea_kohdistus(ref_puolisko, m_ref, m_koh):
    """Vertailukuvan kiertamaton puolisko videon puoliskon geometriaan: videon pikseli -> fyysinen (m_koh) -> vertailukuvan pikseli (m_ref). Mallit ovat kierretyn kuvan
    (90 astetta vastapaivaan): kiertamaton (x, y) = kierretty (y, w - 1 - x). Kuva-alan ulkopuolelle osuvat: reunan toisto (eroavat -> ei painoa)."""
    h, w = ref_puolisko.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    kierretty = np.column_stack([yy.ravel(), (w - 1 - xx).ravel()])
    with np.errstate(all="ignore"):
        r = m_ref.fyysinen_kuvaksi(m_koh.kuva_fyysiseksi(kierretty))
    mx = (w - 1 - r[:, 1]).reshape(h, w).astype(np.float32)
    my = r[:, 0].reshape(h, w).astype(np.float32)
    huono = ~(np.isfinite(mx) & np.isfinite(my))
    mx[huono], my[huono] = -1.0, -1.0
    return cv2.remap(ref_puolisko, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def savy(ref_s, kuva, maski):
    """Vertailukuvan varisavy kuvaan: kanavittain kerroin + vakio (robusti, harva otos maskista), sitten hidas paikallinen vakio 160 px lohkoissa niista pikseleista, jotka jo
    tasmaavat (iso kohde ei voi selittya varisavyksi). -> float32."""
    ulos = np.empty(ref_s.shape, np.float32)
    harva = np.zeros(maski.shape, bool)
    harva[::3, ::3] = True
    sel = (maski > 0) & harva
    for c in range(3):
        r, f = ref_s[..., c].astype(np.float32), kuva[..., c].astype(np.float32)
        rs, fs = r[sel], f[sel]
        a, b = 1.0, 0.0
        for _ in range(4):
            res = fs - (a * rs + b)
            m = np.median(res)
            hyva = np.abs(res - m) < max(6.0, 2.5 * np.median(np.abs(res - m)))
            if hyva.sum() < 10:
                break
            a, b = np.linalg.lstsq(np.column_stack([rs[hyva], np.ones(hyva.sum())]), fs[hyva], rcond=None)[0]
        ulos[..., c] = a * r + b
    res = kuva.astype(np.float32) - ulos
    h, w = maski.shape
    B = 160
    ny, nx = (h + B - 1) // B, (w + B - 1) // B
    korj = np.zeros((ny, nx, 3), np.float32)
    for j in range(ny):
        for i in range(nx):
            blk = (slice(j * B, (j + 1) * B, 2), slice(i * B, (i + 1) * B, 2))
            ok = (maski[blk] > 0) & (np.abs(res[blk]).max(axis=2) < 25)
            if ok.sum() > 0.2 * ok.size:
                korj[j, i] = np.clip(np.median(res[blk][ok], axis=0), -20, 20)
    korj = cv2.GaussianBlur(cv2.resize(korj, (w, h), interpolation=cv2.INTER_LINEAR), (0, 0), 40)
    return np.clip(ulos + korj, 0, 255)


def _ecc(ref, kuva, maski, W0):
    """ECC-homografia puolikkaassa koossa: W (kuvan piste -> vertailukuvan piste), korrelaatio."""
    S = np.diag([0.5, 0.5, 1.0])
    g = [cv2.GaussianBlur(cv2.resize(cv2.cvtColor(k, cv2.COLOR_BGR2GRAY), None, fx=0.5, fy=0.5), (0, 0), 1.5).astype(np.float32) for k in (ref, kuva)]
    m = cv2.resize(maski, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_NEAREST)
    W = (S @ W0 @ np.linalg.inv(S)).astype(np.float32)
    cc, W = cv2.findTransformECC(g[1], g[0], W, cv2.MOTION_HOMOGRAPHY, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-7), m, 5)
    return np.linalg.inv(S) @ W @ S, float(cc)


def hienosovitus(ref_k, tav, maski, kierrokset=3):
    """Karkeasti kohdistettu vertailukuva ref_k tarkasti tavalliseen mediaaniin tav: ECC-homografia, jokaisella kierroksella selvasti eroavat kohdat (yli T_ERI, laajennettuna) pois.
    -> (sovitettu kuva, korrelaatio, W)."""
    h, w = tav.shape[:2]
    W, cc = np.eye(3), 0.0
    for _ in range(kierrokset):
        ref_s = cv2.warpPerspective(ref_k, W, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        d = np.abs(cv2.GaussianBlur(tav, (3, 3), 0).astype(np.float32) - cv2.GaussianBlur(savy(ref_s, tav, maski), (3, 3), 0)).max(axis=2)
        m2 = maski.copy()
        m2[cv2.dilate((d > T_ERI).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0] = 0
        try:
            W, cc = _ecc(ref_k, tav, m2, W)
        except cv2.error:
            break
    return cv2.warpPerspective(ref_k, W, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE), cc, W


# ---------------------------------------------------------------------------------------------------------------------
# painot ja painotettu mediaani
# ---------------------------------------------------------------------------------------------------------------------
def painot(ruudut, ref_s, tav, maski, y0):
    """(K, h, w) float16: ruutujen painot riveilta PAINO_Y0 alas (ilman REUNA_PX-reunoja), muualla 1. ref_s = videoon sovitettu vertailukuva; varisavy sovitetaan kerran tavalliseen
    mediaaniin (valaistus ei muutu muutamassa minuutissa), ruudulle vain kanavittainen vakiokorjaus. Painot lasketaan puolikkaassa koossa (painokartta on muutenkin pehmea).
    y0 = puoliskon ylarivi koko kuvassa (perspektiivin skaala)."""
    K, h, w = ruudut.shape[:3]
    hp, wp = h // 2, w // 2
    sav_p = cv2.resize(savy(ref_s, tav, maski), (wp, hp), interpolation=cv2.INTER_AREA)
    m_p = cv2.resize(maski, (wp, hp), interpolation=cv2.INTER_NEAREST) > 0
    otos = np.zeros_like(m_p)
    otos[::3, ::3] = True
    otos &= m_p
    ulos = np.ones((K, h, w), np.float16)
    y1, x0, x1 = PAINO_Y0, REUNA_PX, w - REUNA_PX
    sig_pos = (SIGMA_POS[0] / 2, SIGMA_POS[1] / 2)
    sig_neg = (SIGMA_NEG[0] / 2, SIGMA_NEG[1] / 2)

    def yksi(k):
        f = cv2.resize(ruudut[k], (wp, hp), interpolation=cv2.INTER_AREA).astype(np.float32)
        res = f[otos] - sav_p[otos]
        lahella = np.abs(res).max(axis=1) < 25
        vakio = np.median(res[lahella], axis=0) if lahella.sum() > 100 else np.zeros(3, np.float32)
        d = np.abs(f - (sav_p + vakio)).max(axis=2)
        pos = np.clip((T_ERI - d) / (T_ERI - T_SAMA), 0, 1).astype(np.float32)
        S = sumennus(pos, sig_pos, y0, 2) - K_NEG * sumennus(1.0 - pos, sig_neg, y0, 2)
        p = cv2.resize(np.clip(S, 0, 1).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        ulos[k, y1:, x0:x1] = p[y1:, x0:x1]

    with ThreadPoolExecutor(SAIKEET) as ex:
        list(ex.map(yksi, range(K)))
    return ulos


def painotettu_mediaani(arvot, w):
    """arvot (K, H, W, C) uint8, w (K, H, W) -> pikselikohtainen painotettu mediaani kanavittain (pienin arvo, jossa painojen kertymä >= puolet summasta). Rivikaistoittain,
    ruutuakseli viimeiseksi (jatkuva muisti -> nopea lajittelu)."""
    K, H, Wd, C = arvot.shape
    ulos = np.empty((H, Wd, C), np.uint8)

    def kaista(y):
        ww = np.ascontiguousarray(np.moveaxis(w[:, y:y + KAISTA].astype(np.float32), 0, -1))
        puolet = ww.sum(axis=-1, keepdims=True) / 2.0
        for c in range(C):
            v = np.ascontiguousarray(np.moveaxis(arvot[:, y:y + KAISTA, :, c], 0, -1))
            idx = np.argsort(v, axis=-1, kind="stable")
            cum = np.cumsum(np.take_along_axis(ww, idx, -1), axis=-1)
            j = np.argmax(cum >= puolet, axis=-1)[..., None]
            ulos[y:y + KAISTA, :, c] = np.take_along_axis(np.take_along_axis(v, idx, -1), j, -1)[..., 0]

    with ThreadPoolExecutor(SAIKEET) as ex:
        list(ex.map(kaista, range(0, H, KAISTA)))
    return ulos


def _jaa_alue(h, w):
    jaa = np.zeros((h, w), bool)
    jaa[SOVITUS_Y0:, REUNA_PX:w - REUNA_PX] = True
    return jaa


def kierros(ruudut, ref_s, tav, maski, y0):
    """Yksi painotettu kierros -> (tulos, peitto = painojen summa)."""
    w = painot(ruudut, ref_s, tav, maski, y0)
    return painotettu_mediaani(ruudut, w), w.sum(axis=0, dtype=np.float32)


def painotettu_moodikuva(ruudut, puoli, malli, puolisko_xywh, tulosta=print, vertailu=None):
    """Puoliskon painotettu moodikuva. ruudut: (K, h, w, 3) uint8 kiertamattomat puoliskot (rajaus puolisko_xywh koko ruudusta), malli: saman videon tavallisen mediaanin
    kalibrointi (kalibroi_puoli). vertailu: (kuva, {puoli: Malli}), oletus yleinen vertailukuva. -> (moodikuva kierrettyna 90 astetta vastapaivaan kuten moodikuva_<puoli>.png,
    tiedot) tai None, jos vertailukuva puuttuu tai ei sovi videoon (syy tulostetaan; silloin kaytetaan tavallista mediaania)."""
    t0 = time.time()
    vertailu = vertailu if vertailu is not None else lue_vertailu()
    if vertailu is None:
        tulosta(f"painotettu moodikuva ({puoli}): yleista vertailukuvaa ei ole ({os.path.basename(YLEINEN_KUVA)}): kaytetaan tavallista mediaania")
        return None
    ref_kuva, ref_mallit = vertailu
    if puoli not in ref_mallit or malli is None:
        tulosta(f"painotettu moodikuva ({puoli}): ei kalibrointia: kaytetaan tavallista mediaania")
        return None
    x, y, w, h = puolisko_xywh
    K = ruudut.shape[0]
    tav = np.median(ruudut, axis=0).astype(np.uint8)
    maski = np.zeros((h, w), np.uint8)
    maski[SOVITUS_Y0:] = 255
    ref_k = karkea_kohdistus(ref_kuva[y:y + h, x:x + w], ref_mallit[puoli], malli)
    ref_s, cc, W = hienosovitus(ref_k, tav, maski)
    siirto = float(np.linalg.norm(W[:2, 2]))
    if cc < ECC_MIN:
        tulosta(f"painotettu moodikuva ({puoli}): vertailukuva ei sovi videoon (ECC {cc:.3f} < {ECC_MIN}): kaytetaan tavallista mediaania")
        return None
    jaa = _jaa_alue(h, w)
    t1, p1 = kierros(ruudut, ref_s, tav, maski, y)
    puute1 = float((p1[jaa] < PEITTO_MIN).mean())
    if puute1 > PUUTE_MAX:
        tulosta(f"painotettu moodikuva ({puoli}): vertailukuva ei sovi videoon ({puute1 * 100:.0f} % jaasta ei nahty tyhjana, raja {PUUTE_MAX * 100:.0f} %): "
                "kaytetaan tavallista mediaania")
        return None
    ref2 = t1.copy()
    ref2[p1 < PEITTO_MIN] = tav[p1 < PEITTO_MIN]
    t2, p2 = kierros(ruudut, ref2, tav, maski, y)
    puute = p2 < PEITTO_MIN
    t2[puute] = tav[puute]
    tiedot = dict(ruutuja=K, ecc=cc, siirto_px=siirto, puute1=puute1, puute=float(puute[jaa].mean()), peitto=float(p2[jaa].mean()), aika_s=time.time() - t0,
                  peitto1=cv2.rotate(p1, cv2.ROTATE_90_COUNTERCLOCKWISE))   # 1. kierroksen peitto (yleiseen kuvaan verrattuna) moodikuvan koordinaateissa: hackin tarkistus
    tulosta(f"painotettu moodikuva ({puoli}): {K} ruutua, vertailukuva sovitettu (ECC {cc:.3f}, siirto {siirto:.1f} px), tyhjana nahty keskimaarin {tiedot['peitto']:.0f} / {K} "
            f"ruudussa, aukkoja 1. kierroksella {puute1 * 100:.1f} %, lopuksi {tiedot['puute'] * 100:.2f} % (tavallinen mediaani), {tiedot['aika_s']:.0f} s")
    return cv2.rotate(t2, cv2.ROTATE_90_COUNTERCLOCKWISE), tiedot
