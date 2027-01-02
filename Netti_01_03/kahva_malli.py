"""Kahvan muovin kiintean kokoinen malli (oppimisvaihe): kaikilla kahvoilla oletetaan sama muovin koko.

Muovin juuri on vaakasuora soikio (puoliakselit A sivusuunnassa (X), B radan suunnassa (Y)), jonka keskipiste on kiven akselilla
korkeudella Z0_CM. Soikio projisoidaan kameralla kuvaan; per ruutu sovitetaan vain akselin paikka (X, Y). Koko (A, B), kromahavainnon
vakiosiirtymat ja painot on kalibroitu käyttäjän käsin merkitsemistä ellipseistä (kalibroi_kahvamalli.py); lopullisessa koodissa kokoa ei voi
olettaa, sillä kahvat voivat erota.

Havainto ja malli (alipikseli, kuvan sumeus huomioiden):
* havainto p (0..1): muovin vari (keltainen: b*, punainen: a*) taustasta (moodikuva) muovin tasanteeseen
* malli: soikion peitto sumennettuna kromakanavan pistelevityksella SIGMA_PX (a*, b* ovat videossa n. 2,1 px:n sumeita, L vain 0,8 px;
  mitattu renkaiden reunoista) -> varikynnyksellä saatu silhuetti ja erityisesti sen karjet jaavat sisaanpain, malli korjaa tamän
* vahvistus ja siirto ratkaistaan ruuduittain lineaarisesti (kahvan varjostus ei vaikuta muotoon)
* kasi, hanska ja iho ovat "ei valia" -aluetta (paino 0): kasi ellipsin sisalla ei haittaa, vain jaa ei saa nakya
* vain etupuoli (kameran puoli) sovitetaan: takaosan muovi (kupu, kahvapalkki) ja kasi eivat vaikuta; tipat tulevat koosta."""
import numpy as np
import cv2
from scipy.optimize import least_squares

import kivi_netti as kv

Z0_CM = 15.0              # soikion korkeus kalibrointitasosta (korjattu kamera; tarkennetaan rungon akselin ja kahvan sateen leikkauksesta)
A_CM = 11.4               # puoliakseli sivusuunnassa (kuvan mittakaavassa; kalibroitu kasin merkityista ellipseista, kalibroi_kahvamalli.py)
B_CM = 8.6                # puoliakseli radan suunnassa (samoin)
SIGMA_PX = 2.1            # kromakanavan (a*, b*) pistelevitys px (renkaiden reunoista; L: 0,8 px)
W_YLI = 0.6               # paino kun malli > havainto (heijastus, valo muovin sisalla): painaa vahemman kuin muovi mallin ulkopuolella
SIIRTO_PX = {"keltainen": (0.34, 0.58), "punainen": (-0.50, 0.58)}   # kromahavainnon siirtyma geometriaan nahden (px, kuvan x ja y), kasin merkityista
H = 56                    # leikkeen puolikas (px)
N = 2 * H
SS = 4                    # peiton ylinaytteistus
TH = np.linspace(0.0, 2.0 * np.pi, 120, endpoint=False)
CT, ST = np.cos(TH), np.sin(TH)


def lataa_asetukset(kansio=None, puoli="vasen"):
    """Oletusasetukset, ja jos tulokset/kahvamalli_asetukset_<puoli>.json on olemassa, sen arvot (kalibroi_kahvamalli.py)."""
    import json
    import os
    a = dict(A_cm=A_CM, B_cm=B_CM, z0_cm=Z0_CM, sigma_px=SIGMA_PX, w_yli=W_YLI, siirto_px={k: list(v) for k, v in SIIRTO_PX.items()})
    if kansio is not None:
        p = os.path.join(kansio, f"kahvamalli_asetukset_{puoli}.json")
        if os.path.exists(p):
            a.update(json.load(open(p)))
    return a


class Kevyt:
    """Vain kameran asento (K, R, t): kevyt, jotta monisaikeisuus ei kopioi linssikorjauskarttoja."""

    def __init__(self, cam):
        self.K, self.R, self.t = cam.K, cam.R, cam.t


def soikio_kuvaan(cam, X, Y, z0=Z0_CM, A=A_CM, B=B_CM):
    """Soikion reuna kuvassa (120 pistetta, kuvapikselit)."""
    pts = np.column_stack([X + A * CT, Y + B * ST, np.full_like(TH, z0)])
    u, v = kv.kivimalli.project_3d(cam.K, cam.R, cam.t, pts)
    return np.column_stack([u, v])


def _peitto_koko(q, sigma):
    m = np.zeros((N * SS, N * SS), np.uint8)
    cv2.fillConvexPoly(m, np.round(q * 16).astype(np.int32), 255, cv2.LINE_8, 4)
    c = cv2.resize(m, (N, N), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return cv2.GaussianBlur(c, (0, 0), sigmaX=sigma, sigmaY=sigma)


def peitto(poly, x0, y0, sigma=SIGMA_PX):
    """Soikion peitto leikkeessa (alipikseli, SS-kertainen ylinaytteistus) sumennettuna.
    Lasketaan vain siina osassa, johon soikio ja sumennus ulottuvat (tulos bitilleen sama kuin koko leikkeesta laskettu, _peitto_koko): fillConvexPoly piirtaa vain karkipisteiden
    rajauslaatikkoon (+-2 px varaa), INTER_AREA-lohko riippuu vain omista pikseleistaan, ja sumennettava rivikaista on taysilevyinen (samat SIMD-kaistat) ja ulottuu 2 sateen
    paahan, joten tulosriveilla ei kaytetta reunanheijastusta, jota koko kuvassa ei olisi."""
    q = (poly - np.array([x0, y0]) + 0.5) * SS - 0.5
    if not np.isfinite(q).all() or np.abs(q).max() > 1e6:
        return _peitto_koko(q, sigma)
    qi = np.round(q * 16).astype(np.int32)
    bx0 = max(0, (int(qi[:, 0].min()) >> 4) - 2) // SS
    by0 = max(0, (int(qi[:, 1].min()) >> 4) - 2) // SS
    bx1 = min(N - 1, ((int(qi[:, 0].max()) >> 4) + 3) // SS)
    by1 = min(N - 1, ((int(qi[:, 1].max()) >> 4) + 3) // SS)
    if bx1 < bx0 or by1 < by0:
        return _peitto_koko(q, sigma)
    m = np.zeros(((by1 - by0 + 1) * SS, (bx1 - bx0 + 1) * SS), np.uint8)
    cv2.fillConvexPoly(m, qi - np.array([bx0 * SS * 16, by0 * SS * 16], np.int32), 255, cv2.LINE_8, 4)
    osa = cv2.resize(m, (bx1 - bx0 + 1, by1 - by0 + 1), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    R = (int(round(sigma * 8 + 1)) | 1) // 2                       # GaussianBlurin ytimen sade float-kuvalle (ksize = cvRound(8 sigma + 1) | 1)
    a, b = max(0, by0 - 2 * R), min(N - 1, by1 + 2 * R)
    c = np.zeros((b - a + 1, N), np.float32)
    c[by0 - a:by1 - a + 1, bx0:bx1 + 1] = osa
    s = cv2.GaussianBlur(c, (0, 0), sigmaX=sigma, sigmaY=sigma)
    out = np.zeros((N, N), np.float32)
    ra, rb = max(0, by0 - R), min(N - 1, by1 + R)
    out[ra:rb + 1] = s[ra - a:rb - a + 1]
    return out


def leike(cam, frame, uv0):
    """Leike (kehys, moodikuva) kuvapisteen uv0 ymparilta, reunat replikoiden. Palauttaa (crop, mode, x0, y0)."""
    h, w = frame.shape[:2]
    x0, y0 = int(round(uv0[0])) - H, int(round(uv0[1])) - H
    xs = np.clip(np.arange(x0, x0 + N), 0, w - 1)
    ys = np.clip(np.arange(y0, y0 + N), 0, h - 1)
    return frame[np.ix_(ys, xs)].copy(), cam.mode[np.ix_(ys, xs)].copy(), x0, y0


def havainto(crop, mode, vari):
    """Muovin peitto p (0..1), huomioitavat pikselit w0 (0/1) ja kontrasti (tasanne - tausta) tai None jos muovia ei loydy."""
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    lm = cv2.cvtColor(mode, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0] * (100.0 / 255.0)
    a, b = lab[..., 1] - 128.0, lab[..., 2] - 128.0
    am, bm = lm[..., 1] - 128.0, lm[..., 2] - 128.0
    if vari == "keltainen":
        f, fm = b, bm
        ei_valia = ((a > 10) & (b > 4)) | (L < 30)                       # iho, hanska
        karkea = ((b - bm) >= 14) & (a <= 10)
    elif vari == "sininen":
        f, fm = -b, -bm
        ei_valia = (L < 12) | ((L > 52) & (b > 8) & (a > 8))
        karkea = ((bm - b) >= 14) & (b <= -20)
    else:
        f, fm = a, am
        ei_valia = (L < 25) | ((L > 52) & (b > 8) & (a > 8))             # hanska, iho
        karkea = ((a - am) >= 18) & (L <= 65)
    karkea = cv2.morphologyEx(karkea.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab_c, st, cen = cv2.connectedComponentsWithStats(karkea)
    ehdokkaat = [i for i in range(1, n) if st[i, 4] >= 30]
    if not ehdokkaat:
        return None
    k = min(ehdokkaat, key=lambda i: np.hypot(cen[i][0] - H, cen[i][1] - H))
    kontrasti = float(np.percentile((f - fm)[lab_c == k], 75))
    if kontrasti < 12.0:
        return None
    p = np.clip((f - fm) / kontrasti, 0.0, 1.0).astype(np.float32)
    return p, (~ei_valia).astype(np.float32), kontrasti


PALKKI_ERO_R0 = 8.0        # Turku (kahva_tumma): kahvan peitto p kasvaa, kun pikselin etaisyys (Lab) taustan ja kannen varin valisesta janasta ylittaa taman ...
PALKKI_ERO_RS = 20.0       # ... ja on 1, kun etaisyys on R0 + RS


def palkki_kannella(crop, mode, vari):
    """Hallin kiviprofiili kahva_tumma (Turku): kiven koko ylapinnan peittaa varillinen kansi, ja kahva on harmaa / musta varsi, joka ulottuu kannen reunan yli (Hyvinkaalla kahva on
    kannen varista muovia). Kahvan peitto p (0..1) on pikselin etaisyys (Lab) janasta tausta (moodikuva) - kannen vari: jaa, kansi ja niiden sekoitus (kannen sumea reuna) antavat
    p = 0, harmaa / tumma kahva p > 0. Palauttaa (p, w0, kansi) tai None: w0 = kelvolliset pikselit (iho pois kuten havainto), kansi = kannen alue (kannen varillisen komponentin
    kupera peite, 1 px laajennettu), joka poistetaan kahvan sovitusalueelta kuten Hyvinkaan kiekko."""
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    lm = cv2.cvtColor(mode, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, Lm = lab[..., 0] * (100.0 / 255.0), lm[..., 0] * (100.0 / 255.0)
    a, b = lab[..., 1] - 128.0, lab[..., 2] - 128.0
    am, bm = lm[..., 1] - 128.0, lm[..., 2] - 128.0
    if vari == "keltainen":
        karkea = ((b - bm) >= 14) & (a <= 10)
        iho = (a > 10) & (b > 4) & ~karkea
    elif vari == "sininen":
        karkea = ((bm - b) >= 14) & (b <= -20)
        iho = (L > 52) & (b > 8) & (a > 8) & ~karkea
    else:
        karkea = ((a - am) >= 18) & (L <= 65)
        iho = (L > 52) & (b > 8) & (a > 8) & ~karkea
    karkea = cv2.morphologyEx(karkea.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab_c, st, cen = cv2.connectedComponentsWithStats(karkea)
    ehdokkaat = [i for i in range(1, n) if st[i, 4] >= 30]
    if not ehdokkaat:
        return None
    k = min(ehdokkaat, key=lambda i: np.hypot(cen[i][0] - H, cen[i][1] - H))
    kansi = np.zeros(karkea.shape, np.uint8)
    cv2.fillConvexPoly(kansi, cv2.convexHull(cv2.findNonZero((lab_c == k).astype(np.uint8))), 1)
    kansi = cv2.dilate(kansi, np.ones((3, 3), np.uint8)) > 0
    X = np.stack([L, a, b], axis=-1)
    Bm = np.stack([Lm, am, bm], axis=-1)
    d = np.median(X[lab_c == k], axis=0)[None, None, :] - Bm
    t = np.clip(np.sum((X - Bm) * d, axis=-1) / np.maximum(np.sum(d * d, axis=-1), 1.0), 0.0, 1.0)
    r = np.linalg.norm(X - (Bm + t[..., None] * d), axis=-1)
    p = np.clip((r - PALKKI_ERO_R0) / PALKKI_ERO_RS, 0.0, 1.0).astype(np.float32)
    return p, (~iho).astype(np.float32), kansi


def _lin(cv, po, wv):
    """Vahvistus ja siirto (pienimman neliosumman) -> jaannos."""
    M = np.column_stack([cv, np.ones_like(cv)]) * wv[:, None]
    s = np.linalg.lstsq(M, po * wv, rcond=None)[0]
    g = float(np.clip(s[0], 0.6, 1.6))
    o = float(np.clip(s[1], -0.25, 0.25))
    return g, o, (g * cv + o - po) * wv


RUUDUKKO_DX = np.arange(-5.0, 5.01, 1.0)         # vaiheen (1) ruudukko uv0:sta saatavan paikan ymparilla (cm)
RUUDUKKO_DY = np.arange(-10.0, 10.01, 2.0)
RUUDUKKO_LOHKO = 2                                # ennusteen ymparilla ensin tutkittava lohko: +-LOHKO ruudukkopistetta kummassakin suunnassa


def sovita(cam, crop, mode, x0, y0, vari, uv0, A=None, B=None, z0=None, sigma=None, w_yli=None, siirto=None, ennuste=None):
    """Akselin (X, Y) sovitus ruutuun kiintean kokoisella soikiolla. uv0 = karkea kuvapiste (kahvan vari-seuranta).
    Vaiheet: (1) ruudukkohaku etupuolen peittovirheella, (2) tarkennus pienimmalla neliosumma etureunan kaistalla (soft-L1).
    siirto = kromahavainnon vakiosiirtyma geometriaan nahden (px; havainto piirretaan polygoni + siirto); palautettu poly on geometrinen.
    ennuste = (dX, dY) cm: odotettu akselin siirtyma uv0:sta saatavasta paikasta (edellisten ruutujen tulos; B:n ja kahvamallin akselien ero on ruudusta toiseen lahes vakio). Ruudukosta
    haetaan silloin ensin vain ennusteen ymparilla oleva lohko (25 pistetta 121:n sijaan); jos lohkon paras piste on sen reunalla (minimi voi olla ulkopuolella), haku laajennetaan koko
    ruudukkoon, joten tulos on sama kuin ilman ennustetta aina kun minimi on ennusteen lahella (ruudukko on yhteinen ja jarjestys sama).
    Palauttaa dict (X, Y, poly, rms, n, vahvistus, siirto, kontrasti, X0, Y0) tai None; X0, Y0 = uv0:sta saatu paikka."""
    A = A_CM if A is None else A
    B = B_CM if B is None else B
    z0 = Z0_CM if z0 is None else z0
    sigma = SIGMA_PX if sigma is None else sigma
    w_yli = W_YLI if w_yli is None else w_yli
    sh = np.array(SIIRTO_PX.get(vari, (0.0, 0.0)) if siirto is None else siirto, float)
    h = havainto(crop, mode, vari)
    if h is None:
        return None
    p, w0, kontrasti = h
    X0, Y0 = kv.maan_paikka(cam, uv0[0], uv0[1], z=z0)
    cols = np.arange(N, dtype=np.float32)[None, :] * np.ones((N, 1), np.float32)
    rows = np.arange(N, dtype=np.float32)[:, None] * np.ones((1, N), np.float32)

    def kuva(X, Y):
        poly = soikio_kuvaan(cam, X, Y, z0, A, B)
        return poly, peitto(poly + sh, x0, y0, sigma)

    # (1) ruudukko: etupuolen (u >= keskipiste - 2) pikselit soikion korkeusvalilla, vahvistus ja siirto vapaat
    arvot = {}

    def virhe(i, j):
        if (i, j) not in arvot:
            poly, c = kuva(X0 + RUUDUKKO_DX[i], Y0 + RUUDUKKO_DY[j])
            uc, vmin, vmax = poly[:, 0].mean() - x0, poly[:, 1].min() - y0, poly[:, 1].max() - y0
            sel = (cols >= uc - 2.0) & (rows >= vmin - 6.0) & (rows <= vmax + 6.0) & (w0 > 0) & (c < 0.99)
            if sel.sum() < 40:
                arvot[(i, j)] = None
            else:
                g, o, r = _lin(c[sel], p[sel], np.ones(int(sel.sum()), np.float32))
                arvot[(i, j)] = float(np.mean(r ** 2))
        return arvot[(i, j)]

    def paras(iv, jv):
        """Ruudukon paras piste (e, i, j) annetuilla indekseilla (jarjestys kuten alkuperaisessa silmukassa: dX ulompi, dY sisempi; tasatilanteessa ensimmainen) tai None."""
        b_ = None
        for i in iv:
            for j in jv:
                e = virhe(i, j)
                if e is not None and (b_ is None or e < b_[0]):
                    b_ = (e, i, j)
        return b_

    ni, nj = len(RUUDUKKO_DX), len(RUUDUKKO_DY)
    best = None
    if ennuste is not None:
        ci = int(np.clip(round((ennuste[0] - RUUDUKKO_DX[0]) / (RUUDUKKO_DX[1] - RUUDUKKO_DX[0])), 0, ni - 1))
        cj = int(np.clip(round((ennuste[1] - RUUDUKKO_DY[0]) / (RUUDUKKO_DY[1] - RUUDUKKO_DY[0])), 0, nj - 1))
        i0, i1, j0, j1 = max(ci - RUUDUKKO_LOHKO, 0), min(ci + RUUDUKKO_LOHKO, ni - 1), max(cj - RUUDUKKO_LOHKO, 0), min(cj + RUUDUKKO_LOHKO, nj - 1)
        best = paras(range(i0, i1 + 1), range(j0, j1 + 1))
        if best is not None:
            _, bi, bj = best
            sisalla = (i0 < bi < i1 or (bi in (i0, i1) and bi in (0, ni - 1))) and (j0 < bj < j1 or (bj in (j0, j1) and bj in (0, nj - 1)))
            if not sisalla:
                best = None                                   # minimi lohkon reunalla: voi olla lohkon ulkopuolella
    if best is None:
        best = paras(range(ni), range(nj))                    # koko ruudukko (lohkon pisteet valimuistista)
    if best is None:
        return None
    Xg, Yg = X0 + RUUDUKKO_DX[best[1]], Y0 + RUUDUKKO_DY[best[2]]
    # (2) tarkennus: etureunan kaista (siirtymavyohyke +- 3 px), kiinteat pikselit
    poly0, c0 = kuva(Xg, Yg)
    uc0 = poly0[:, 0].mean() - x0
    trans = ((c0 > 0.01) & (c0 < 0.99)).astype(np.uint8)
    kaista = cv2.dilate(trans, np.ones((7, 7), np.uint8)) > 0
    sel = (cols >= uc0 - 2.0) & kaista & (w0 > 0)
    idx = np.where(sel)
    if len(idx[0]) < 40:
        return None
    wv, po = w0[idx], p[idx]

    def res(q):
        poly = soikio_kuvaan(cam, q[0], q[1], z0, A, B)
        c = peitto(poly + sh, x0, y0, sigma)
        r = _lin(c[idx], po, wv)[2]
        return np.where(r > 0, w_yli * r, r)      # malli > havainto (heijastus, valo) painaa vahemman kuin muovi mallin ulkopuolella

    sol = least_squares(res, [Xg, Yg], loss="soft_l1", f_scale=0.25, diff_step=1e-3, max_nfev=40,
                        bounds=([Xg - 2.0, Yg - 4.0], [Xg + 2.0, Yg + 4.0]))
    r = res(sol.x)
    poly = soikio_kuvaan(cam, sol.x[0], sol.x[1], z0, A, B)
    cfin = peitto(poly + sh, x0, y0, sigma)
    g, o, _ = _lin(cfin[idx], po, wv)
    return dict(X=float(sol.x[0]), Y=float(sol.x[1]), poly=poly, rms=float(np.sqrt(np.mean(r ** 2))), n=int(len(idx[0])),
                cost=float(np.sum(r ** 2)), vahvistus=g, siirto=o, kontrasti=kontrasti, X0=float(X0), Y0=float(Y0))


def sovita_asetuksilla(cam, crop, mode, x0, y0, vari, uv0, ast, ennuste=None):
    """sovita() asetuksilla ast (lataa_asetukset); ennuste = (dX, dY): ks. sovita."""
    return sovita(cam, crop, mode, x0, y0, vari, uv0, A=ast["A_cm"], B=ast["B_cm"], z0=ast["z0_cm"], sigma=ast["sigma_px"], w_yli=ast["w_yli"],
                  siirto=ast["siirto_px"].get(vari), ennuste=ennuste)
