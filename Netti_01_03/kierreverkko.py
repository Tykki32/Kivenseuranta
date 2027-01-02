"""Kierteen mittaus neuroverkolla heitto- ja kaukopäässä sekä kierteen hidastumislaki (NumPy + OpenCV, ei uusia riippuvuuksia).

Sama rajapinta kuin netti_kierre.arvioi_posteriori / arvioi_posteriori_kauko: havainnot = [(t, f, X, Y, leike, cx0, cy0)], tulos = dict(omega_deg_s, omega_sd_deg_s, p_suunta, varma, f_keski, ...)
tai dict(virhe=...). Oletuksena käytössä, pois: NETTI_KIERRE_VERKKO=0 (netti_seuranta.kierto_laske). Verkko (kierreverkko_paino.npz, 0,48 M parametria) saa yhden top-down-leikkeen kivestä ja antaa kahvan kulman
jakauman (60 lokeroa, jakso 180 astetta); ruudut yhdistetään kiertoradaksi, joka noudattaa hidastumislakia

    d |omega| / dt = -(A + B |omega|) / v^Q      (omega astetta/s, v = kiven vauhti m/s, A, B, Q = HIDASTUMINEN_A, HIDASTUMINEN_B, HIDASTUMINEN_Q)

eli kierre hidastuu sitä nopeammin, mitä hitaammin kivi kulkee, ja hidas kierre suhteessa nopeammin kuin nopea."""
import os

import cv2
import numpy as np

import kivi_netti as kv
import kulmaverkko as ku

HIDASTUMINEN_A, HIDASTUMINEN_B, HIDASTUMINEN_Q = 0.64, 0.0128, 0.9   # 2056 heittoa (39 peliä), joiden kiertymä päästä päähän on luettu kahvan kulmista, ja 2131 kaukopään sarjaa (README_kierreverkko.md)
KOKO, PX_CM, Z_CM = 56, 1.75, 20.0          # verkon syöte: 56 x 56 px, 1,75 px / cm, kahvan palkin taso z = 20 cm
KANSI_RIVI, KANSI_SARAKE = 45.0, 27.5       # matalan kameran halli (kivi_asetus kahva_tumma: Turku): kahvan kannen yläosa tuodaan tähän kohtaan leikettä, koska seurannan paikka heiluu +-8 cm
MAX_RUUTUJA = 90
HAKURAJA, HAKURAJA_NOPEA = 420.0, 1080.0      # astetta/s; nopeampaa haetaan vain, jos mikään hitaampi ei istu lukemiin
ALKU_ETU_S = 0.6         # heittopää: osa pelaajista irrottaa aikaisin, joten mittaus alkaa näin paljon ennen ohjelman irrotushetkeä (verkko jättää itse pois kuvat, joissa käsi on kahvalla)
ALKU_HAKU_S = 2.0        # heittopää: kierteen alkua haetaan kulmista näin kaukaa ennen ohjelman irrotushetkeä
ALKU_IKKUNA_S = 0.7      # kierteen alun jälkeen on jäätävä vähintään näin pitkä mittausjakso
ALKU_HYOTY, ALKU_MUUTOS = 15.0, 25.0          # taite on selvä, kun se parantaa sovitusta vähintään näin paljon ja kierre (astetta/s) muuttuu siinä vähintään näin paljon
RATA_ASTE, RATA_TAUKO_S = 5.0, 0.3            # ellei taitetta ole: alku siirtyy aikaisemmaksi niin kauan kuin lukemat osuvat samalle radalle (viiden mediaani enintään näin monta astetta, aukko enintään näin pitkä)
PYSAHTYNYT_CM = 8.0      # kaukopää: ruudut, joissa kivi on enintään näin lähellä lopullista paikkaansa, jätetään pois
HIDAS_SD = 4.0           # hidas kierre: mittaus on varma myös ilman varmaa suuntaa, kun hajonta (astetta/s) on enintään tämä
MIN_PUNAISTA = 0.13
LUKU_RAJA = 0.7          # lukema on varma, kun seitsemän todennäköisintä lokeroa (21 astetta) saavat yhteensä yli tämän osuuden; rajalla 0,5 verkko lukee käsivarren suunnan kahvana, kun kahva on kokonaan käden takana
LAHI_SD_MATALA = 1.1                        # Turku: heittopään toteutunut hajonta / laskettu epävarmuus (testipelit 1080p 0,8 ja 720p 1,2)
_KANSIO = os.path.dirname(os.path.abspath(__file__))
PAINOT = os.path.join(_KANSIO, "kierreverkko_paino.npz")                  # yhteinen verkko: Hyvinkää ja Turku
PAINOT_MATALA = None                                                      # vain kokeisiin: matalan kameran (Turku) omat painot
PAINOT_KIVI = os.path.join(_KANSIO, "kivi_paino.npz")                       # kivi / ei kivi: hylkää väärät kohteet (pää, hattu, takki, käsivarsi, nauha)
KIVI_RAJA = -1.0                            # keskiarvo tämän alle = ei kivi (ristiintestaus: 64 / 72 väärää kohdetta löytyi, 2060 selvästä kivestä ei yhtään hylätty)
SUUNTA_KUVIA = 12                          # kahvan suunta (kummin päin) luetaan enintään näin monesta kuvasta
SUUNTA_RAJA = 1.5                          # kuvien keskimääräinen log-suhde, josta alkaen suuntaan luotetaan
LUKITUS_P = 0.9                            # kierrosmäärä lukitaan kahvan kulmiin, kun oikea kierros on vähintään näin todennäköinen
LUKITUS_HAJONTA = ((0.73, 1.0), (0.27, 2.0))      # kiertymän ennusteen todellinen virhe / laskettu epävarmuus: (osuus, kerroin); 411 testiheittoa, ks. README
LUKITUS_YLLATYS, LUKITUS_SUUNTA = 0.011, 0.995    # täysin pielessä olevien ennusteiden osuus ja suunnan luotettavuus päästä päähän
LUKITUS_SD = 5.0                           # kulmista saadun kiertymän epävarmuus (aste)
RISTIRIITA_CHI2 = 9.0                      # päiden kierteet ovat ristiriidassa hidastumislain kanssa (3 hajontaa): kierrosmäärää ei lukita kulmiin, ja se lasketaan heittopäästä
LUKITUS_YLLATYS_EPAVARMA = 0.15            # kuten LUKITUS_YLLATYS, kun kaukopään kierre on epävarma: kohde voi olla väärä kivi (Turun pelissä 26 / 92), jonka kulma ei kerro kiertymästä mitään. Lukitaan vain lähelle ennustetta (noin 60 astetta)
KIVI_KUVIA = 16                             # näin monta tasavälein valittua kuvaa riittää
_VERKKO = {}


def verkko(matala=False):
    polku = PAINOT_MATALA if matala and PAINOT_MATALA else PAINOT
    if polku not in _VERKKO:
        _VERKKO[polku] = ku.lataa(polku)
    return _VERKKO[polku]


def kivi_luku(kuvat):
    """Kivi / ei kivi: kuvien (56 x 56) keskiarvo (> 0 kivi, < KIVI_RAJA ei kivi) tai None, ellei painoja ole."""
    if len(kuvat) == 0 or not os.path.exists(PAINOT_KIVI):
        return None
    if PAINOT_KIVI not in _VERKKO:
        _VERKKO[PAINOT_KIVI] = ku.lataa(PAINOT_KIVI)
    j = np.unique(np.linspace(0, len(kuvat) - 1, KIVI_KUVIA).astype(int))
    return float(ku.kivi_luku(_VERKKO[PAINOT_KIVI], np.array([kuvat[k] for k in j], np.uint8)).mean())


def kivi_radasta(cam, vari, hav):
    """Kaukopäähän saapuvan radan tarkistus ennen hyväksymistä: hav = [(t, f, X, Y, leike, cx0, cy0)] -> kivi_luku tai None (liian vähän kuvia)."""
    hav = [h for h in hav if h[4] is not None]
    if len(hav) < 3:
        return None
    kl = [leike(cam, h[2], h[3], h[4], h[5], h[6], koko=80) for h in hav]; kl = [k for k, u in kl if u <= 0.4]
    if len(kl) < 3:
        return None
    if kv.kivi_asetus(cam, "kahva_tumma", False):                              # matala kamera: kannen paikka leikkeessä heiluu, joten kohdistus tehdään kuva kerrallaan
        P = kannet(kl, vari); out = []
        for k, p in zip(kl, P):
            dx, dy = (p[0] - KANSI_SARAKE, p[1] - KANSI_RIVI) if np.isfinite(p[0]) else (12.0, 27.0)
            out.append(cv2.warpAffine(k, np.float32([[1, 0, -np.clip(dx, 0, 24)], [0, 1, -np.clip(dy, 0, 24)]]), (KOKO, KOKO), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
        return kivi_luku(out)
    return kivi_luku([k[12:68, 12:68] for k in kl])


def kaytossa():
    return kv.verkko_valittu() and os.path.exists(PAINOT)


def _maski(im, vari):
    h = cv2.cvtColor(im, cv2.COLOR_BGR2HSV); H, S, V = h[..., 0], h[..., 1], h[..., 2]
    if vari == "sininen":
        return (kv.sininen_maski(im) > 0).astype(np.uint8)
    return (((H >= 17) & (H <= 40) & (S > 85) & (V > 85)) if vari == "keltainen" else (((H <= 8) | (H >= 168)) & (S > 100) & (V > 55))).astype(np.uint8)


def kannet(kuvat, vari, koko=(33.0, 24.0)):
    """Kahvan värillisen kannen paikka (sarake, rivi) leikkeittäin tai nan. Rivi = kohta, johon mennessä kannesta on ylhäältä laskien kertynyt vakioala (ei riipu siitä, leikkautuuko alaosa pois)."""
    out = np.full((len(kuvat), 2), np.nan); c = (kuvat[0].shape[1] - 1) / 2.0; A0 = np.pi / 4 * koko[0] * koko[1]; Ay = 0.45 * A0
    for i, im in enumerate(kuvat):
        k, L, st, ce = cv2.connectedComponentsWithStats(cv2.morphologyEx(_maski(im, vari), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))); paras = None
        for q in range(1, k):
            if st[q, 4] < 0.45 * A0 or st[q, 2] > 1.8 * koko[0]:
                continue
            p = min(st[q, 4] / A0, 1.5) - np.hypot(ce[q, 0] - c, (ce[q, 1] - c - 15) * 0.6) / 40
            if paras is None or p > paras[0]:
                paras = (p, q)
        if paras is None:
            continue
        r = L == paras[1]; cr = np.cumsum(r.sum(axis=1)); j = int(np.searchsorted(cr, Ay)); y = j - (cr[j] - Ay) / max(r[j].sum(), 1)
        xs = np.where(r[max(0, j - 6):j + 6].any(axis=0))[0]; out[i] = ((xs.min() + xs.max()) / 2.0, y)
    return out


def _tasoita(t, x, ok):
    """Kannen rata ilman ruutukohtaista kohinaa, aukot täytetään: robusti polynomi koko ikkunaan + jäännöksen robusti paikallinen suora (0,3 s hajonta).
    Ilman polynomia paikallisen suoran vakautus loiventaa radan ikkunan päissä, ja leike liukuu nopean kiven päältä (heittopäässä jopa 40 px)."""
    T, Z, y = t[ok], x[ok], np.empty(len(t)); u = np.polynomial.Polynomial; w = np.ones(len(T)); aste = min(3, max(1, len(T) // 6)) if len(T) > 3 else 1
    for _ in range(6):
        k = u.fit(T, Z, aste, w=w); r = Z - k(T); w = 1.0 / np.maximum(1.0, np.abs(r) / (2.0 * (1.5 * np.median(np.abs(r)) + 0.5)))
    trendi = k(np.clip(t, T.min(), T.max())) + k.deriv()(np.clip(t, T.min(), T.max())) * (t - np.clip(t, T.min(), T.max())); Z = Z - k(T)
    for i, ti in enumerate(t):
        w = np.exp(-0.5 * ((T - ti) / 0.3) ** 2) + 1e-6; ww = w.copy()
        for _ in range(4):
            W = ww.sum(); m = (ww * (T - ti)).sum() / W; z = (ww * Z).sum() / W
            b = (ww * (T - ti - m) * (Z - z)).sum() / W / ((ww * (T - ti - m) ** 2).sum() / W + 0.02); a = z - b * m; r = Z - (a + b * (T - ti))
            s = 1.5 * np.median(np.abs(r[w > 0.2])) if (w > 0.2).sum() > 3 else 2.0; ww = w / np.maximum(1.0, np.abs(r) / (1.5 * s + 0.8))
        y[i] = a
    return y + trendi


def _leikkeet_matala(cam, vari, t, X, Y, hav):
    """Matala kamera: leikkeet kannen mukaan keskitettyinä. Palauttaa (kuvat, Y cm kannen radasta) tai None, ellei kantta löydy."""
    N = 112; iso = [leike(cam, X[k], Y[k], hav[k][4], hav[k][5], hav[k][6], koko=N)[0] for k in range(len(t))]; P = kannet(iso, vari); ok = np.isfinite(P[:, 0])
    if ok.sum() < max(5, 0.15 * len(t)):
        return None
    c = (N - 1) / 2.0; mx, my = -X * PX_CM, Y * PX_CM; gx, gy = _tasoita(t, mx + P[:, 0] - c, ok), _tasoita(t, my + P[:, 1] - c, ok)
    return [cv2.warpAffine(im, np.float32([[1, 0, KANSI_SARAKE - (gx[k] - mx[k] + c)], [0, 1, KANSI_RIVI - (gy[k] - my[k] + c)]]), (KOKO, KOKO), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            for k, im in enumerate(iso)], gy / PX_CM


def leike(cam, X, Y, roi, cx0, cy0, koko=KOKO):
    """Top-down-leike (koko x koko x 3) kiven akselin ympäriltä: sarake = -X, rivi = +Y (sama suunta kuin tools/kierre_leikkeet.py). Palauttaa (kuva, leikkeen ulkopuolelle jäävä osuus)."""
    j, i = np.meshgrid(np.arange(koko), np.arange(koko)); c = (koko - 1) / 2.0
    P = np.column_stack([(X - (j - c) / PX_CM).ravel(), (Y + (i - c) / PX_CM).ravel(), np.full(koko * koko, Z_CM)])
    u, v = kv.kivimalli.project_3d(cam.K, cam.R, cam.t, P)
    mx, my = (u.reshape(koko, koko) - cx0).astype(np.float32), (v.reshape(koko, koko) - cy0).astype(np.float32)
    ulk = float(np.mean((mx < 0) | (my < 0) | (mx > roi.shape[1] - 1) | (my > roi.shape[0] - 1)))
    return cv2.remap(roi, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), ulk


def vauhti(t, Y, vmin=0.08):
    """Kiven vauhti (m/s) ruuduittain robustista polynomista Y(t)."""
    x = t - t.mean(); n = min(3 if len(t) > 60 else 2, len(t) - 1); w = np.ones(len(t))
    for _ in range(4):
        p = np.polyfit(x, Y, n, w=w); r = Y - np.polyval(p, x)
        w = 1.0 / np.maximum(1.0, np.abs(r) / (2.0 * (1.5 * np.median(np.abs(r)) + 0.3)))
    return np.clip(np.abs(np.polyval(np.polyder(p), x)) / 100.0, vmin, 6.0)


def kierreradat(t, v, ref, om, A=None, B=None):
    """Kulmat th[k, i] = kiertorata hetkinä t[i], kun kierre hetkellä ref on om[k] (astetta/s) ja d |omega| / dt = -(A + B |omega|) / v^Q. th = 0 hetkellä ref; kierre ei vaihda suuntaa."""
    A = HIDASTUMINEN_A if A is None else A; B = HIDASTUMINEN_B if B is None else B; r = A / B
    k = B / np.asarray(v, float) ** HIDASTUMINEN_Q; dt = np.diff(t); K = np.r_[0.0, np.cumsum((k[1:] + k[:-1]) / 2 * dt)]; E = np.exp(-(K - np.interp(ref, t, K)))
    om = np.asarray(om, float); W = np.maximum((np.abs(om)[:, None] + r) * E[None] - r, 0.0); th = np.concatenate([np.zeros((len(om), 1)), np.cumsum((W[:, 1:] + W[:, :-1]) / 2 * dt[None], axis=1)], axis=1)
    j = int(np.clip(np.searchsorted(t, ref) - 1, 0, len(t) - 2)); q = (ref - t[j]) / max(t[j + 1] - t[j], 1e-9); th -= ((1 - q) * th[:, j] + q * th[:, j + 1])[:, None]
    return th * np.where(om < 0, -1.0, 1.0)[:, None]


def kierre_myohemmin(om, phi, k=1.0):
    """|omega| lain mukaan, kun int dt / v^Q on kasvanut määrällä phi (k = heittokohtainen kerroin lakiin)."""
    r = HIDASTUMINEN_A / HIDASTUMINEN_B
    return np.maximum((np.abs(om) + r) * np.exp(-HIDASTUMINEN_B * k * np.asarray(phi)) - r, 0.0)


def _rangaistus(p, lam=0.5, katkaisu=6.0):
    l = -np.log(np.clip(p, 1e-6, None))
    return np.minimum((l - l.min(axis=1, keepdims=True)) * lam, katkaisu)


def punaista(kuvat):
    """Punaisen kannen osuus leikkeen keskellä (säde 17 px), 90. prosenttipiste ruuduista. Kivellä yli 0,2 vaikka jalat peittäisivät sen osan ajasta; väärällä kohteella (esim. ihmisen pää) alle 0,12."""
    x = np.asarray(kuvat, np.int16); c = (x.shape[1] - 1) / 2.0; j, i = np.meshgrid(np.arange(x.shape[2]), np.arange(x.shape[1])); q = x[:, (j - c) ** 2 + (i - c) ** 2 < 17 ** 2]
    return float(np.percentile((q[..., 2] - np.maximum(q[..., 0], q[..., 1]) > 45).mean(axis=1), 90))


def _pinta(P, th):
    """J[k, th0] = summa ruuduittain rangaistus kulmassa th0 + th[k, ruutu] (Fourier-siirto, jakso 180)."""
    F = np.fft.rfft(P, axis=1); m = np.arange(F.shape[1]); J = np.empty((len(th), F.shape[1]), complex)
    for a in range(0, len(th), 256):
        J[a:a + 256] = (np.exp(2j * np.pi * m * (th[a:a + 256, :, None] / 180.0)) * F[None]).sum(axis=1)
    return np.fft.irfft(J, ku.NB, axis=1)


def _ennakko(om, mediaani=65.0, sigma=0.8):
    a = np.maximum(np.abs(om), 1.0)
    return 0.5 * (np.log(a / mediaani) / sigma) ** 2 + np.log(a)


def _sovitus(M, y, kierroksia=8):
    """Robusti (Cauchy, 3 astetta) pienimmän neliösumman sovitus -> (kertoimet, kustannus)."""
    w = np.ones(len(y))
    for _ in range(kierroksia):
        W = M * w[:, None]; x = np.linalg.solve(W.T @ W + 1e-6 * np.eye(M.shape[1]), W.T @ (y * w)); r = y - M @ x; w = 1.0 / np.sqrt(1.0 + (r / 3.0) ** 2)
    return x, float(np.log1p((r / 3.0) ** 2).sum())


def kierteen_alku(t, ero, suunta, ikkuna=ALKU_IKKUNA_S):
    """Taite, josta alkaen kierre on tasainen: pelaaja pitää kahvaa ensin lähes paikallaan. t, ero = varmat lukemat ajassa, ero = lukema - rata (astetta), suunta = kierteen etumerkki.
    Ennen taitetta kierre saa olla mikä tahansa vakio, taitteen jälkeen se poikkeaa radasta enintään hieman. Palauttaa ajan tai None, ellei taite ole selvä."""
    if len(t) < 16:
        return None
    d = np.array(ero, float)
    for i in range(len(d) - 2, -1, -1):                                   # 180 asteen hypyt auki lopusta alkuun
        m = np.median(d[i + 1:i + 6]); d[i] = m + (d[i] - m + 90.0) % 180.0 - 90.0
    yksi, x, y = np.r_[np.ones(len(t)), 0.0], np.r_[t - t[-1], 3.0 / 8.0], np.r_[d, 0.0]; suora = _sovitus(np.c_[yksi, x], y)[1]; paras = None      # viimeinen rivi: radan kierre saa muuttua noin 8 astetta/s
    for a in np.arange(t[0] + 0.15, t[-1] - ikkuna, 0.04):
        if (t < a).sum() >= 4 and (t >= a).sum() >= 8:
            k, hinta = _sovitus(np.c_[yksi, x, np.r_[np.minimum(t - a, 0.0), 0.0]], y)
            if paras is None or hinta < paras[0]:
                paras = (hinta, a, k[2])
    return float(paras[1]) if paras and (suora - paras[0]) * min(1.0, 60.0 / len(t)) > ALKU_HYOTY and -paras[2] * suunta > ALKU_MUUTOS else None


def irti_radan_mukaan(t, ero, hyva, alku):
    """Käsi näkyy kiven päällä vielä irrotuksen jälkeen: jatketaan hetkeä alku taaksepäin niin kauan kuin varmat lukemat (ero = lukema - rata, astetta) osuvat samalle radalle."""
    k = np.nonzero(hyva & (t < alku + 0.15))[0][::-1]; tulos = edellinen = alku
    for q in range(len(k)):
        if edellinen - t[k[q]] > RATA_TAUKO_S or abs(np.median(ero[k[q:q + 5]])) > RATA_ASTE:
            break
        edellinen = t[k[q]]; tulos = min(tulos, edellinen)
    return float(tulos)


def alku_pois(t, ero, hyva, alku, ikkuna=ALKU_IKKUNA_S):
    """Mittauksen alku myöhemmäksi niin kauan kuin ensimmäiset varmat lukemat ovat yhtenäisesti sivussa radasta (viiden mediaani yli 1,4 x RATA_ASTE tai ensimmäinen yli 3 x RATA_ASTE)."""
    k = np.nonzero(hyva & (t >= alku))[0]; q = 0
    while q + 5 < len(k) and t[k[q]] <= t[-1] - ikkuna and (abs(np.median(ero[k[q:q + 5]])) > 1.4 * RATA_ASTE or abs(ero[k[q]]) > 3.0 * RATA_ASTE):
        q += 1
    return float(alku if q == 0 else t[k[q]])


def arvioi(cam, vari, havainnot, t_alku, kauko=False, omega_ennakko=None):
    matala = bool(kv.kivi_asetus(cam, "kahva_tumma", False))
    hav = [h for h in havainnot if kauko or h[0] >= t_alku - ALKU_HAKU_S]
    if len(hav) < 8:
        return dict(virhe=f"liian vahan kelvollisia ruutuja ({len(hav)})", ruutuja=len(hav))
    hav = sorted(hav, key=lambda h: h[0])
    t = np.array([h[0] for h in hav], float); f = np.array([h[1] for h in hav], float); X = np.array([h[2] for h in hav], float); Y = np.array([h[3] for h in hav], float)
    if kauko and PYSAHTYNYT_CM > 0 and len(t) >= 16:                                          # pysähtynyt kivi ei pyöri: ruudut pysähtymisen jälkeen pois sovituksesta
        kaukana = np.hypot(Y - np.median(Y[-7:]), X - np.median(X[-7:])) > PYSAHTYNYT_CM; j = int(np.nonzero(kaukana)[0][-1]) + 2 if kaukana.any() else len(t)
        if 8 <= j < len(t):
            t, f, X, Y, hav = t[:j], f[:j], X[:j], Y[:j], hav[:j]
    i = np.arange(len(t)) if len(t) <= MAX_RUUTUJA else np.unique(np.linspace(0, len(t) - 1, MAX_RUUTUJA).astype(int))
    kansi = _leikkeet_matala(cam, vari, t[i], X[i], Y[i], [hav[k] for k in i]) if matala else None
    if kansi is not None:
        kuvat = kansi[0]; Y = np.interp(t, t[i], kansi[1])
    else:
        kl = [leike(cam, X[k], Y[k], hav[k][4], hav[k][5], hav[k][6]) for k in i]; ok = np.array([u <= 0.3 for _, u in kl]); i = i[ok]; kuvat = [im for (im, _), o in zip(kl, ok) if o]
        if len(i) < 8:
            return dict(virhe=f"liian vahan kelvollisia ruutuja ({len(i)})", ruutuja=len(i))
    tark = [im for im, k in zip(kuvat, i) if t[k] >= t_alku - ALKU_ETU_S] if not kauko else kuvat                  # kivi / ei kivi: käsi kahvalla -kuvat eivät saa hylätä kiveä
    if len(tark) < 8:
        return dict(virhe=f"liian vahan kelvollisia ruutuja ({len(tark)})", ruutuja=len(tark))
    z_kivi = kivi_luku(tark)
    if z_kivi is not None and z_kivi < KIVI_RAJA:
        return dict(virhe="seurattu kohde ei ole kivi", ruutuja=len(i), ei_kivi=True, kivi_luku=z_kivi)
    if not matala and vari == "punainen" and punaista(tark) < MIN_PUNAISTA:
        return dict(virhe="seurattu kohde ei ole punainen kivi", ruutuja=len(i), ei_kivi=True)
    p = ku.ennusta([verkko(matala)], np.array(kuvat, np.uint8), kierrot=(0,))
    if kauko:
        return _lisaa_suunta(_mittaa(t, f, Y, i, p, matala, kauko, omega_ennakko), t, Y, i, p, kuvat, matala)
    ti = t[i]; luot = np.sort(p, axis=1)[:, -7:].sum(axis=1); hyva, luettu = luot > LUKU_RAJA, luot > 0.5; g = np.nonzero(t >= ti[0])[0]; vg = vauhti(t[g], Y[g])

    def alkaen(a):                                                        # mittaus vain kuvista hetkestä a alkaen
        k = np.nonzero(t >= a)[0]; m = ti >= a
        return _mittaa(t[k], f[k], Y[k], i[m] - k[0], p[m], matala, kauko, omega_ennakko) if m.sum() >= 8 else dict(virhe="liian vahan ruutuja irrotuksen jalkeen", ruutuja=int(m.sum()))

    def ero_radasta(r, a):                                                # lukemien poikkeama mitatusta radasta, jatkettuna myös ennen hetkeä a
        rata = np.interp(ti, t[g], kierreradat(t[g], vg, r["t_keski"], np.array([r["omega_ml_deg_s"]]))[0])
        e = ku.ero180(ku.KUL[p.argmax(axis=1)], (r["theta0_deg"] + rata) % 180.0); m = hyva & (ti >= a)
        return e - np.median(e[m]) if m.any() else e
    ennen = alkaen(t_alku - ALKU_ETU_S); a = min(t_alku + 0.2, ti[-1] - 1.0); r = alkaen(a)
    if not r.get("varma"):                                                # lyhyt loppuosa ei riitä: kiinteä alku kuten ennen
        r, a = ennen, t_alku - ALKU_ETU_S
        if not r.get("varma"):
            return _lisaa_suunta(r, t, Y, i, p, kuvat, matala, a)
    for _ in range(2):                                                    # kierteen alku kulmien taitteesta (paikallaan -> tasainen kierre); rata tarkentuu, joten haku kahdesti
        e = ero_radasta(r, a); b = kierteen_alku(ti[luettu], e[luettu], r["suunta"])
        if b is None:
            b = irti_radan_mukaan(ti, e, hyva, a)
            if ennen.get("varma"):                                        # kiinteä alku on hyvä, jos sen omat ensimmäiset lukemat osuvat radalle
                b = min(b, alku_pois(ti, ero_radasta(ennen, t_alku - ALKU_ETU_S), hyva, t_alku - ALKU_ETU_S))
        r2 = alkaen(b)
        if not r2.get("varma"):
            break
        r, a = r2, b
    for _ in range(3):                                                    # ensimmäiset lukemat vielä yhtenäisesti sivussa radasta: alku myöhemmäksi
        b = alku_pois(ti, ero_radasta(r, a), hyva, a); r2 = alkaen(b) if b > a + 0.02 else {}
        if not r2.get("varma"):
            break
        r, a = r2, b
    k = np.nonzero(hyva & (ti >= a))[0]; r["t_irti"] = float(ti[k[0]] if len(k) else a)
    return _lisaa_suunta(r, t, Y, i, p, kuvat, matala, r["t_irti"])


def _lisaa_suunta(r, t, Y, i, p, kuvat, matala, alku=None):
    """Kummin päin kahva on: tulokseen kulma360_deg = kahvan täysi kulma hetkellä t_keski (0...360, oman pään leikkeessä, 90 = oman pään hackiin päin) ja suunta360 = log-suhde (suuri = varma). Kuvat: enintään SUUNTA_KUVIA varmaa lukemaa radalta."""
    m = verkko(matala)
    if "virhe" in r or "u1/w" not in m["P"]:
        return r
    ti = t[i]; rata = np.interp(ti, t, kierreradat(t, vauhti(t, Y), r["t_keski"], np.array([r["omega_ml_deg_s"]]))[0]); kulma = r["theta0_deg"] + rata
    k = np.nonzero((np.sort(p, axis=1)[:, -7:].sum(axis=1) > LUKU_RAJA) & (np.abs(ku.ero180(ku.KUL[p.argmax(axis=1)], kulma)) < 12.0) & (ti >= (alku if alku is not None else ti[0])))[0]
    if len(k) < 5:
        return r
    k = k[np.unique(np.linspace(0, len(k) - 1, SUUNTA_KUVIA).astype(int))]; lo = ku.suuntaluku(m, np.array([kuvat[j] for j in k], np.uint8), kulma[k] % 360.0)
    ka = float(np.mean(lo)); r["kulma360_deg"] = float((r["theta0_deg"] + (180.0 if ka < 0 else 0.0)) % 360.0); r["suunta360"] = abs(ka); r["suunta360_osuus"] = float(np.mean(lo * ka > 0))
    return r


def _mittaa(t, f, Y, i, p, matala, kauko, omega_ennakko):
    """Kiertoradan sovitus: t, f, Y = kiven rata (kaikki ruudut), i = ruudut, joista on kuva, p = niiden kulmajakaumat (n, 60)."""
    v = vauhti(t, Y)
    luot = np.sort(p, axis=1)[:, -7:].sum(axis=1); hyva = luot > LUKU_RAJA
    ref = float(np.average(t[i], weights=luot ** 2)); T = float(max(t[i][-1] - t[i][0], 0.3))
    d = max(min(3.0, 8.0 / T), 0.8); P = _rangaistus(p); kerroin = min(1.0, 60.0 / len(i))      # peräkkäiset ruudut eivät ole riippumattomia
    rata = lambda o: np.stack([np.interp(t[i], t, x) for x in kierreradat(t, v, ref, o)]) if len(i) < len(t) else kierreradat(t, v, ref, o)

    def hae(raja):
        om = np.arange(-raja, raja + d, d)
        J = _pinta(P, rata(om)) * kerroin + _ennakko(om)[:, None]
        if omega_ennakko is not None and abs(float(omega_ennakko[0])) > 1:                         # heittopään varma mittaus: heikko ennakko (sama suunta, suuruus hidastumislaista)
            dt = ref - float(omega_ennakko[1]); vm = max(float(np.interp(ref, t, v)), 0.3); mu = np.log(max(float(kierre_myohemmin(float(omega_ennakko[0]), dt / max((vm + 2.0) / 2, 0.5) ** HIDASTUMINEN_Q)), 2.0))
            J = J + np.minimum(0.5 * ((np.log(np.maximum(np.abs(om), 1.0)) - mu) / 0.3) ** 2 + np.where(om * float(omega_ennakko[0]) < 0, 4.0, 0.0), 6.0)[:, None]
        o2 = np.unique(np.round(np.concatenate([om[k] + np.linspace(-d, d, 17) for k in np.argsort(J.min(axis=1))[:40]]), 3))                     # tarkennus huippujen ympäriltä
        lw = -J; lw -= lw.max(); w = np.exp(lw); w /= w.sum(); po = w.sum(axis=1)
        p_ccw = float(po[om > 0].sum()); s = 1 if p_ccw >= 0.5 else -1; m = om * s > 0; q = po[m] / max(po[m].sum(), 1e-300)
        mu_om = float((q * om[m]).sum()); sd = float(np.sqrt((q * (om[m] - mu_om) ** 2).sum())); J2 = _pinta(P, rata(o2)) * kerroin + _ennakko(o2)[:, None]; J2[o2 * s <= 0] = np.inf
        a, b = np.unravel_index(int(np.argmin(J2)), J2.shape); om_ml, th0 = float(o2[a]), float(ku.KUL[b])
        kulma = (th0 + rata(np.array([om_ml]))[0]) % 180.0; res = np.abs(ku.ero180(ku.KUL[p.argmax(axis=1)], kulma)); nh = int(hyva.sum())
        med = float(np.median(res[hyva])) if nh >= 4 else 99.0; osuus = float((res[hyva] < 12).mean()) if nh >= 4 else 0.0; ok = nh >= 8 and med < 7.0 and osuus >= 0.65
        mu0 = float((po * om).sum()); sd0 = float(np.sqrt((po * (om - mu0) ** 2).sum()))
        return mu0, sd0, mu_om, sd, om_ml, th0, om, q, m, s, p_ccw, nh, med, osuus, ok

    tulos = hae(HAKURAJA)
    if tulos[-4] >= 8 and (not tulos[-1] or abs(tulos[4]) > 0.9 * HAKURAJA):                                                     # lukemat eivät istu radalle: kokeile tavallista nopeampia kierteitä
        nopea = hae(HAKURAJA_NOPEA)
        if nopea[-1] and abs(nopea[4]) > 0.9 * HAKURAJA:
            tulos = nopea
    mu0, sd0, mu_om, sd, om_ml, th0, om, q, m, s, p_ccw, nh, med, osuus, ok = tulos
    hidas = bool(ok and np.hypot(sd0, 2.0) <= HIDAS_SD and abs(mu0) < 27.0)
    if hidas and max(p_ccw, 1.0 - p_ccw) < 0.99:
        mu_om, sd = mu0, sd0
    p_s = max(p_ccw, 1.0 - p_ccw); sd = float(np.hypot(sd, 2.0)) * (1.0 if ok else 2.0) * (LAHI_SD_MATALA if matala and not kauko else 1.0)
    return dict(omega_deg_s=mu_om, omega_sd_deg_s=sd, omega_ml_deg_s=om_ml, omega_sovitus_deg_s=om_ml, omega_theilsen_deg_s=mu_om, theta0_deg=th0, p_suunta=p_s, suunta=int(s), p_ccw=p_ccw,
                t_keski=ref, f_keski=float(np.interp(ref, t, f)), ruutuja=int(len(i)), ruutuja_puhdas=nh, hylatty_kasi=int(len(i) - nh), n_eff=float(nh), keskittyneisyys=float(q[np.abs(om[m] - om_ml) <= max(3 * sd, 3.0)].sum()),
                ikkuna_s=T, varma=bool(hidas or (p_s >= 0.99 and ok and (not kauko or sd / max(abs(mu_om), 1.0) <= 0.15))), hidas=hidas, marginaali=float("nan"), jaannos_deg=med, sopivia=osuus, vauhti=float(np.interp(ref, t, v)),
                muoto=None, menetelma="verkko_kauko" if kauko else "verkko")


def paiden_kulmat(kn, kf):
    """Kahvan täydet kulmat kummassakin päässä (yhdista_laki: kulmat) tai None, ellei suunta ole molemmissa varma. kn, kf = arvioi-tulokset.
    Kaukopään kierre saa olla epävarma (lyhyt sarja, hidas kierre), kunhan lukemat istuvat samalle radalle: silloin sen keskikohdan kulma on luotettava, vaikka nopeus ei olisi."""
    for k in (kn, kf):
        if not k or "virhe" in k or k.get("kulma360_deg") is None or k["suunta360"] < SUUNTA_RAJA or k["suunta360_osuus"] < 0.75:
            return None
    if kf.get("varma") is False and not (kf.get("ruutuja_puhdas", 0) >= 8 and kf.get("jaannos_deg", 99.0) < 7.0 and kf.get("sopivia", 0.0) >= 0.65):
        return None
    return float(kn["kulma360_deg"]), float(kf["kulma360_deg"])


def yhdista_laki(mn, mf, t1, t2, v1, v2=None, matka_m=21.945, sigma_suht=0.30, kulmat=None):
    """Kierrosmäärä hog-hog-välillä [t1, t2] hidastumislailla d |omega| / dt = -k (A + B |omega|) / v^Q: mn, mf kuten netti_kierre.yhdista (t, omega rad/s, sigma, varma), v1, v2 = vauhti hog-viivoilla (v2 matkasta, ellei annettu).
    k sovitetaan heittokohtaisesti (ennakko 1, hajonta sigma_suht). Palauttaa dict(N, N_sigma, kerroin, k (keskimääräinen 1/s), omega1, omega2, lahde, ristiriita).
    kulmat = (kulma heittopäässä, kulma kaukopäässä) täysinä kulmina (kulma360_deg) hetkinä mn[0] ja mf[0], kun kahvan suunta on varma molemmissa: kiertymä päästä päähän tiedetään silloin täysiä kierroksia vaille.
    Kaukopään kamera katsoo vastakkaiseen suuntaan, joten ilman kierrettä kulma olisi siellä 180 astetta suurempi. Jos nopeuksista laskettu kiertymä ratkaisee kierrosluvun (todennäköisyys >= LUKITUS_P), tulos lukitaan kulmiin: lahde 'kulmista', p_lukitus.
    Jos päiden kierteet ovat ristiriidassa (RISTIRIITA_CHI2), ei lukita: toisessa päässä on mitattu väärää kiveä tai kivi on törmännyt. Jos vain heittopää on varma, kiertymä ennustetaan siitä, ja kaukopäästä
    käytetään pelkkää kulmaa (lahde 'kulmista (kauko epavarma)'); kaukopään epävarman kierteen pitää silti sopia ennusteeseen."""
    T = t2 - t1; mit = [m for m in (mn, mf) if m is not None]
    if not mit or T <= 0:
        return None
    v2 = 2.0 * matka_m / T - v1 if v2 is None else v2
    v1, v2 = max(float(v1), 0.3), max(float(v2), 0.15); a = (v1 - v2) / T
    q_ = 1.0 - HIDASTUMINEN_Q
    phi = lambda t: ((t - t1) / v1 ** HIDASTUMINEN_Q if abs(a) < 1e-3 else (v1 ** q_ - np.maximum(v1 - a * (t - t1), 0.08) ** q_) / (a * q_))      # int dt / v^Q hetkestä t1 (vauhti muuttuu tasaisesti)
    vain_kulma = kulmat is not None and len(mit) == 2 and bool(mn[3]) and not mf[3]
    if len(mit) == 2 and bool(mn[3]) != bool(mf[3]):                         # vain toinen pää varma: käytetään sitä (epävarma kaukopää on usein väärä kohde: Turun pelissä 26 / 92, joista yksikään ei ollut varma)
        mit = [mn if mn[3] else mf]
    ristiriita = len(mit) == 2 and np.sign(mn[1]) != np.sign(mf[1])
    if ristiriita:
        mit = [mn if mn[3] else min(mit, key=lambda m: (not m[3], m[2] / max(abs(m[1]), 1e-6)))]
    s = 1.0 if mit[0][1] >= 0 else -1.0; r = HIDASTUMINEN_A / HIDASTUMINEN_B; B = HIDASTUMINEN_B
    ph = np.array([phi(m[0]) for m in mit]); y = np.degrees(np.array([abs(m[1]) for m in mit])); w = 1.0 / np.maximum(np.degrees(np.array([m[2] for m in mit])), 1e-3)
    jaannos = lambda x: np.r_[((x[0] + r) * np.exp(-B * x[1] * ph) - r - y) * w, (x[1] - 1.0) / sigma_suht]                              # x = (kierre hetkellä t1 astetta/s, kerroin k)
    x = np.array([(y[0] + r) * np.exp(B * ph[0]) - r, 1.0])
    for _ in range(12):
        e = np.exp(-B * x[1] * ph); D = np.vstack([np.column_stack([e * w, -(x[0] + r) * B * ph * e * w]), [0.0, 1.0 / sigma_suht]]); x = x - np.linalg.solve(D.T @ D, D.T @ jaannos(x)); x = np.array([max(x[0], 0.5), np.clip(x[1], 0.05, 4.0)])
    p_lukitus = None; chi2 = float((jaannos(x) ** 2).sum()) if len(mit) == 2 else None; yllatys = LUKITUS_YLLATYS
    lukittavissa = kulmat is not None and len(mit) == 2 and not ristiriita and mn[3] and mf[3] and chi2 <= RISTIRIITA_CHI2
    if vain_kulma:                                                           # kaukopään epävarma kierre ei ole sovituksessa, mutta se ei saa olla ristiriidassa heittopäästä ennustetun kanssa
        pf = phi(mf[0]); f = lambda x: float(kierre_myohemmin(x[0], pf, x[1])); g = np.array([(f(x + [0.05, 0]) - f(x - [0.05, 0])) * 10.0, (f(x + [0, 0.01]) - f(x - [0, 0.01])) * 50.0])
        lukittavissa = (s * np.degrees(mf[1]) - f(x)) ** 2 <= RISTIRIITA_CHI2 * (np.degrees(mf[2]) ** 2 + g @ np.linalg.inv(D.T @ D) @ g); yllatys = LUKITUS_YLLATYS_EPAVARMA
    if lukittavissa and mf[0] > mn[0]:
        tk = np.linspace(mn[0], mf[0], 160); fk = phi(tk); R = lambda x: float(np.trapezoid(kierre_myohemmin(x[0], fk, x[1]), tk))      # kiertymä (astetta, aina +) mittaushetkien välillä
        gr = lambda x: np.array([(R(x + [0.05, 0]) - R(x - [0.05, 0])) * 10.0, (R(x + [0, 0.01]) - R(x - [0, 0.01])) * 50.0]); g = gr(x); sd = float(np.sqrt(max(g @ np.linalg.inv(D.T @ D) @ g, 25.0)))
        ero = (s * (kulmat[1] - kulmat[0] - 180.0) - R(x) + 180.0) % 360.0 - 180.0; n1 = lambda e: (1.0 - yllatys) * sum(o * np.exp(-0.5 * (e / (k * sd)) ** 2) / (k * sd * 2.5066) for o, k in LUKITUS_HAJONTA)
        gs = lambda e: sum(n1(e + 360.0 * m) for m in (-2, -1, 0, 1, 2)) + yllatys / 360.0; oikea = n1(ero) + yllatys / 1080.0
        p_lukitus = float(LUKITUS_SUUNTA * oikea / (LUKITUS_SUUNTA * gs(ero) + (1.0 - LUKITUS_SUUNTA) * gs(ero + 180.0)))
        if p_lukitus >= LUKITUS_P:
            tavoite = R(x) + ero
            for _ in range(8):
                e = np.exp(-B * x[1] * ph); D = np.vstack([np.column_stack([e * w, -(x[0] + r) * B * ph * e * w]), [0.0, 1.0 / sigma_suht], gr(x) / LUKITUS_SD]); x = x - np.linalg.solve(D.T @ D, D.T @ np.r_[jaannos(x), (R(x) - tavoite) / LUKITUS_SD]); x = np.array([max(x[0], 0.5), np.clip(x[1], 0.05, 4.0)])
        else:
            tavoite = None
    lukittu = p_lukitus is not None and p_lukitus >= LUKITUS_P
    H = np.linalg.inv(D.T @ D)
    if chi2 is not None and chi2 > RISTIRIITA_CHI2:
        if mn[3]:                                                            # kaukopään kivi on voinut törmätä tai olla väärä: arvo varmasta heittopäästä, merkintä ristiriita jää
            x1 = yhdista_laki(mn, None, t1, t2, v1, v2, matka_m, sigma_suht)
            return dict(x1, N_sigma=2.0 * x1["N_sigma"], lahde="ristiriita", ristiriita=True, chi2=chi2)
        ristiriita = True
    tt = np.linspace(t1, t2, 200); om = lambda x: kierre_myohemmin(x[0], phi(tt), x[1]); N = lambda x: s * np.trapezoid(om(x), tt) / 360.0
    J = np.array([N(x + [0.05, 0]) - N(x - [0.05, 0]), (N(x + [0, 0.01]) - N(x - [0, 0.01])) * 5.0]) * [10.0, 10.0]
    o1, o2 = float(x[0]), float(kierre_myohemmin(x[0], phi(t2), x[1])); g2 = np.array([(kierre_myohemmin(x[0] + 0.05, phi(t2), x[1]) - kierre_myohemmin(x[0] - 0.05, phi(t2), x[1])) * 10.0, (kierre_myohemmin(x[0], phi(t2), x[1] + 0.01) - kierre_myohemmin(x[0], phi(t2), x[1] - 0.01)) * 50.0])
    return dict(N=float(N(x)), N_sigma=float(np.sqrt(max(J @ H @ J, 0.0))) * (2.0 if ristiriita else 1.0), kerroin=float(x[1]), k=float(np.log(o1 / max(o2, 0.05 * o1)) / T), omega1=float(np.radians(s * o1)), omega2=float(np.radians(s * o2)),
                lahde="ristiriita" if ristiriita else ("kulmista (kauko epavarma)" if vain_kulma else "kulmista") if lukittu else ("kaksi mittausta" if len(mit) == 2 else ("heittopaa" if mit[0] is mn else "kaukopaa")), ristiriita=bool(ristiriita), t_ref=float(t1), chi2=chi2, p_lukitus=p_lukitus if lukittu else None,
                v1=v1, v2=v2, omega1_sd=float(np.sqrt(max(H[0, 0], 0.0))), omega2_sd=float(np.sqrt(max(g2 @ H @ g2, 0.0))))


def koko_rata(r, t_irti, t1, t2, t_pys, v_irti=None):
    """Kierrosmäärä irrotuksesta pysähtymiseen: hog-hog-tulos r (yhdista_laki) + alku (irrotus -> heittopään hog) + loppu (kaukopään hog -> pysähtyminen) samalla hidastumislailla. Alussa vauhti muuttuu tasaisesti,
    lopussa se hiipuu nollaan kuten kivellä jäällä (dv/dt ~ v^-0,25 eli v^1,25 laskee tasaisesti). Palauttaa (N, N_sigma)."""
    s = 1.0 if r["omega1"] >= 0 else -1.0; o1, o2 = abs(np.degrees(r["omega1"])), abs(np.degrees(r["omega2"])); k = r["kerroin"]; u = np.linspace(0.0, 1.0, 101)
    kert = lambda x: np.r_[0.0, np.cumsum((x[1:] + x[:-1]) / 2)] / (len(u) - 1)
    Ta, Tl = max(float(t1 - t_irti), 0.0), max(float(t_pys - t2), 0.0); va = r["v1"] if not v_irti else max(float(v_irti), r["v1"])
    alku = np.trapezoid(kierre_myohemmin(o1, -Ta * kert((r["v1"] + (va - r["v1"]) * u) ** -HIDASTUMINEN_Q), k), u) * Ta / 360.0
    p = 1.0 - 0.8 * HIDASTUMINEN_Q; loppu = np.trapezoid(kierre_myohemmin(o2, Tl * r["v2"] ** -HIDASTUMINEN_Q * (1.0 - (1.0 - u) ** p) / p, k), u) * Tl / 360.0      # int dt / v^Q suljetussa muodossa
    suht = lambda o, sd: np.hypot(sd / max(o, 1.0), 0.05)
    return float(r["N"] + s * (alku + loppu)), float(np.sqrt(r["N_sigma"] ** 2 + (alku * suht(o1, r["omega1_sd"])) ** 2 + (loppu * suht(o2, r["omega2_sd"])) ** 2))
