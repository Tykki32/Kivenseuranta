"""Kierteen mittaus neuroverkolla heitto- ja kaukopäässä sekä kierteen hidastumislaki (NumPy + OpenCV, ei uusia riippuvuuksia).

Sama rajapinta kuin netti_kierre.arvioi_posteriori / arvioi_posteriori_kauko: havainnot = [(t, f, X, Y, leike, cx0, cy0)], tulos = dict(omega_deg_s, omega_sd_deg_s, p_suunta, varma, f_keski, ...)
tai dict(virhe=...). Käyttöön: NETTI_KIERRE_VERKKO=1 (netti_seuranta.kierto_laske). Verkko (kierreverkko_paino.npz, 0,48 M parametria) saa yhden top-down-leikkeen kivestä ja antaa kahvan kulman
jakauman (60 lokeroa, jakso 180 astetta); ruudut yhdistetään kiertoradaksi, joka noudattaa hidastumislakia

    d omega / dt = -C omega / v        (v = kiven vauhti m/s, C = HIDASTUMINEN_C m/s^2)

eli kierre hidastuu sitä nopeammin, mitä hitaammin kivi kulkee: 1,2 %/s vauhdilla 2 m/s, 2,5 %/s vauhdilla 1 m/s ja 4,9 %/s vauhdilla 0,5 m/s."""
import os

import cv2
import numpy as np

import kivi_netti as kv
import kulmaverkko as ku

HIDASTUMINEN_C = 0.0246                     # 1496 heittoa, 19 peliä; peleittäin 0,017-0,041 (jään mukaan)
KOKO, PX_CM, Z_CM = 56, 1.75, 20.0          # verkon syöte: 56 x 56 px, 1,75 px / cm, kahvan palkin taso z = 20 cm
KANSI_RIVI, KANSI_SARAKE = 45.0, 27.5       # matalan kameran halli (kivi_asetus kahva_tumma: Turku): kahvan kannen yläosa tuodaan tähän kohtaan leikettä, koska seurannan paikka heiluu +-8 cm
MAX_RUUTUJA = 90
MIN_PUNAISTA = 0.13
LAHI_SD_MATALA = 1.5                        # Turku: heittopäässä kivi näkyy vain 0,8 s ja hajonta oli 1,5 kertaa laskettu epävarmuus (121 heittoa); kaukopää (6 s) saa vastaavasti enemmän painoa
_KANSIO = os.path.dirname(os.path.abspath(__file__))
PAINOT = os.path.join(_KANSIO, "kierreverkko_paino.npz")                  # Hyvinkään hallin kamerat
PAINOT_MATALA = os.path.join(_KANSIO, "kierreverkko_paino_matala.npz")    # matala kamera (Turku)
_VERKKO = {}


def verkko(matala=False):
    polku = PAINOT_MATALA if matala and os.path.exists(PAINOT_MATALA) else PAINOT
    if polku not in _VERKKO:
        _VERKKO[polku] = ku.lataa(polku)
    return _VERKKO[polku]


def kaytossa():
    return os.environ.get("NETTI_KIERRE_VERKKO", "").strip().lower() in ("1", "on", "kylla") and os.path.exists(PAINOT)


def _maski(im, vari):
    h = cv2.cvtColor(im, cv2.COLOR_BGR2HSV); H, S, V = h[..., 0], h[..., 1], h[..., 2]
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
    """Robusti paikallinen suora (0,3 s hajonta): kannen rata ilman ruutukohtaista kohinaa, aukot täytetään."""
    T, Z, y = t[ok], x[ok], np.empty(len(t))
    for i, ti in enumerate(t):
        w = np.exp(-0.5 * ((T - ti) / 0.3) ** 2) + 1e-6; ww = w.copy()
        for _ in range(4):
            W = ww.sum(); m = (ww * (T - ti)).sum() / W; z = (ww * Z).sum() / W
            b = (ww * (T - ti - m) * (Z - z)).sum() / W / ((ww * (T - ti - m) ** 2).sum() / W + 0.02); a = z - b * m; r = Z - (a + b * (T - ti))
            s = 1.5 * np.median(np.abs(r[w > 0.2])) if (w > 0.2).sum() > 3 else 2.0; ww = w / np.maximum(1.0, np.abs(r) / (1.5 * s + 0.8))
        y[i] = a
    return y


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


def kiertoaika(t, v, ref, C=None):
    """tau(t): kulma = th0 + omega(ref) tau(t), kun d omega / dt = -C omega / v."""
    C = HIDASTUMINEN_C if C is None else C
    k = C / v; dt = np.diff(t)
    g = np.exp(-np.r_[0.0, np.cumsum((k[1:] + k[:-1]) / 2 * dt)]); T = np.r_[0.0, np.cumsum((g[1:] + g[:-1]) / 2 * dt)]
    return (T - np.interp(ref, t, T)) / np.interp(ref, t, g)


def _rangaistus(p, lam=0.5, katkaisu=6.0):
    l = -np.log(np.clip(p, 1e-6, None))
    return np.minimum((l - l.min(axis=1, keepdims=True)) * lam, katkaisu)


def punaista(kuvat):
    """Punaisen kannen osuus leikkeen keskellä (säde 17 px), 90. prosenttipiste ruuduista. Kivellä yli 0,2 vaikka jalat peittäisivät sen osan ajasta; väärällä kohteella (esim. ihmisen pää) alle 0,12."""
    x = np.asarray(kuvat, np.int16); c = (x.shape[1] - 1) / 2.0; j, i = np.meshgrid(np.arange(x.shape[2]), np.arange(x.shape[1])); q = x[:, (j - c) ** 2 + (i - c) ** 2 < 17 ** 2]
    return float(np.percentile((q[..., 2] - np.maximum(q[..., 0], q[..., 1]) > 45).mean(axis=1), 90))


def _pinta(P, tau, om):
    """J[om, th0] = summa ruuduittain rangaistus kulmassa th0 + om tau (Fourier-siirto, jakso 180)."""
    F = np.fft.rfft(P, axis=1); m = np.arange(F.shape[1]); J = np.empty((len(om), F.shape[1]), complex)
    for a in range(0, len(om), 256):
        J[a:a + 256] = (np.exp(2j * np.pi * m * (om[a:a + 256, None, None] * tau[None, :, None] / 180.0)) * F[None]).sum(axis=1)
    return np.fft.irfft(J, ku.NB, axis=1)


def _ennakko(om, mediaani=65.0, sigma=0.8):
    a = np.maximum(np.abs(om), 1.0)
    return 0.5 * (np.log(a / mediaani) / sigma) ** 2 + np.log(a)


def arvioi(cam, vari, havainnot, t_alku, kauko=False, omega_ennakko=None):
    matala = bool(kv.kivi_asetus(cam, "kahva_tumma", False))
    hav = [h for h in havainnot if kauko or h[0] >= t_alku]
    if len(hav) < 8:
        return dict(virhe=f"liian vahan kelvollisia ruutuja ({len(hav)})", ruutuja=len(hav))
    hav = sorted(hav, key=lambda h: h[0])
    t = np.array([h[0] for h in hav], float); f = np.array([h[1] for h in hav], float); X = np.array([h[2] for h in hav], float); Y = np.array([h[3] for h in hav], float)
    i = np.arange(len(t)) if len(t) <= MAX_RUUTUJA else np.unique(np.linspace(0, len(t) - 1, MAX_RUUTUJA).astype(int))
    kansi = _leikkeet_matala(cam, vari, t[i], X[i], Y[i], [hav[k] for k in i]) if matala else None
    if kansi is not None:
        kuvat = kansi[0]; Y = np.interp(t, t[i], kansi[1])
    else:
        kl = [leike(cam, X[k], Y[k], hav[k][4], hav[k][5], hav[k][6]) for k in i]; ok = np.array([u <= 0.3 for _, u in kl]); i = i[ok]; kuvat = [im for (im, _), o in zip(kl, ok) if o]
        if len(i) < 8:
            return dict(virhe=f"liian vahan kelvollisia ruutuja ({len(i)})", ruutuja=len(i))
    if not matala and vari == "punainen" and punaista(kuvat) < MIN_PUNAISTA:
        return dict(virhe="seurattu kohde ei ole punainen kivi", ruutuja=len(i), ei_kivi=True)
    v = vauhti(t, Y)
    p = ku.ennusta([verkko(matala)], np.array(kuvat, np.uint8), kierrot=(0,))
    luot = np.sort(p, axis=1)[:, -7:].sum(axis=1); hyva = luot > 0.5
    ref = float(np.average(t[i], weights=luot ** 2)); tau = np.interp(t[i], t, kiertoaika(t, v, ref)); T = float(max(t[i][-1] - t[i][0], 0.3))
    d = max(min(3.0, 8.0 / T), 0.8); om = np.arange(-420.0, 420.0 + d, d); P = _rangaistus(p); kerroin = min(1.0, 60.0 / len(i))      # peräkkäiset ruudut eivät ole riippumattomia
    J = _pinta(P, tau, om) * kerroin + _ennakko(om)[:, None]
    if omega_ennakko is not None and abs(float(omega_ennakko[0])) > 1:                         # heittopään varma mittaus: heikko ennakko (sama suunta, suuruus hidastumislaista)
        dt = ref - float(omega_ennakko[1]); vm = max(float(np.interp(ref, t, v)), 0.3); mu = np.log(abs(float(omega_ennakko[0]))) - HIDASTUMINEN_C * dt / max((vm + 2.0) / 2, 0.5)
        J = J + np.minimum(0.5 * ((np.log(np.maximum(np.abs(om), 1.0)) - mu) / 0.3) ** 2 + np.where(om * float(omega_ennakko[0]) < 0, 4.0, 0.0), 6.0)[:, None]
    o2 = np.unique(np.round(np.concatenate([om[k] + np.linspace(-d, d, 17) for k in np.argsort(J.min(axis=1))[:40]]), 3))                     # tarkennus huippujen ympäriltä
    lw = -J; lw -= lw.max(); w = np.exp(lw); w /= w.sum(); po = w.sum(axis=1)
    p_ccw = float(po[om > 0].sum()); s = 1 if p_ccw >= 0.5 else -1; m = om * s > 0; q = po[m] / max(po[m].sum(), 1e-300)
    mu_om = float((q * om[m]).sum()); sd = float(np.sqrt((q * (om[m] - mu_om) ** 2).sum())); J2 = _pinta(P, tau, o2) * kerroin + _ennakko(o2)[:, None]; J2[o2 * s <= 0] = np.inf
    a, b = np.unravel_index(int(np.argmin(J2)), J2.shape); om_ml, th0 = float(o2[a]), float(ku.KUL[b])
    kulma = (th0 + om_ml * tau) % 180.0; res = np.abs(ku.ero180(ku.KUL[p.argmax(axis=1)], kulma)); nh = int(hyva.sum())
    med = float(np.median(res[hyva])) if nh >= 4 else 99.0; osuus = float((res[hyva] < 12).mean()) if nh >= 4 else 0.0; ok = nh >= 8 and med < 7.0 and osuus >= 0.65
    p_s = max(p_ccw, 1.0 - p_ccw); sd = float(np.hypot(sd, 2.0)) * (1.0 if ok else 2.0) * (LAHI_SD_MATALA if matala and not kauko else 1.0)
    return dict(omega_deg_s=mu_om, omega_sd_deg_s=sd, omega_ml_deg_s=om_ml, omega_sovitus_deg_s=om_ml, omega_theilsen_deg_s=mu_om, theta0_deg=th0, p_suunta=p_s, suunta=int(s), p_ccw=p_ccw,
                t_keski=ref, f_keski=float(np.interp(ref, t, f)), ruutuja=int(len(i)), ruutuja_puhdas=nh, hylatty_kasi=int(len(i) - nh), n_eff=float(nh), keskittyneisyys=float(q[np.abs(om[m] - om_ml) <= max(3 * sd, 3.0)].sum()),
                ikkuna_s=T, varma=bool(p_s >= 0.99 and ok and (not kauko or sd / max(abs(mu_om), 1.0) <= 0.15)), marginaali=float("nan"), jaannos_deg=med, sopivia=osuus, vauhti=float(np.interp(ref, t, v)),
                muoto=None, menetelma="verkko_kauko" if kauko else "verkko")


def yhdista_laki(mn, mf, t1, t2, v1, v2=None, matka_m=21.945, C=None, sigma_suht=0.35):
    """Kierrosmäärä hog-hog-välillä [t1, t2] hidastumislailla d omega / dt = -c omega / v: mn, mf kuten netti_kierre.yhdista (t, omega rad/s, sigma, varma), v1, v2 = vauhti hog-viivoilla (v2 matkasta, ellei annettu).
    c sovitetaan heittokohtaisesti (ennakko C, suhteellinen hajonta sigma_suht). Palauttaa dict(N, N_sigma, c, k (keskimääräinen 1/s), omega1, omega2, lahde, ristiriita)."""
    C = HIDASTUMINEN_C if C is None else C; T = t2 - t1; mit = [m for m in (mn, mf) if m is not None]
    if not mit or T <= 0:
        return None
    v2 = 2.0 * matka_m / T - v1 if v2 is None else v2
    v1, v2 = max(float(v1), 0.3), max(float(v2), 0.15); a = (v1 - v2) / T
    phi = lambda t: ((t - t1) / v1 if abs(a) < 1e-3 else -np.log(np.maximum(1.0 - a * (t - t1) / v1, 0.08 / v1)) / a)                 # int dt / v hetkestä t1
    ristiriita = len(mit) == 2 and np.sign(mn[1]) != np.sign(mf[1])
    if ristiriita:
        mit = [min(mit, key=lambda m: (not m[3], m[2] / max(abs(m[1]), 1e-6)))]
    s = 1.0 if mit[0][1] >= 0 else -1.0
    A = np.array([[1.0, -phi(m[0])] for m in mit] + [[0.0, 1.0]]); y = np.array([np.log(max(abs(m[1]), 1e-3)) for m in mit] + [C]); w = np.array([abs(m[1]) / max(m[2], 1e-6) for m in mit] + [1.0 / (sigma_suht * C)])
    H = np.linalg.inv((A * w[:, None] ** 2).T @ A); la, c = H @ ((A * w[:, None] ** 2).T @ y)
    chi2 = float((((A @ np.array([la, c]) - y) * w) ** 2).sum()) if len(mit) == 2 else None
    if chi2 is not None and chi2 > 9.0:
        ristiriita = True
    tt = np.linspace(t1, t2, 200); N = lambda la, c: s * np.trapezoid(np.exp(la - max(c, 0.0) * phi(tt)), tt) / (2 * np.pi)
    J = np.array([(N(la + 1e-3, c) - N(la - 1e-3, c)) / 2e-3, (N(la, c + 1e-4) - N(la, c - 1e-4)) / 2e-4])
    return dict(N=float(N(la, c)), N_sigma=float(np.sqrt(max(J @ H @ J, 0.0))) * (2.0 if ristiriita else 1.0), c=float(c), k=float(c * phi(t2) / T), omega1=float(s * np.exp(la)), omega2=float(s * np.exp(la - c * phi(t2))),
                lahde="ristiriita" if ristiriita else ("kaksi mittausta" if len(mit) == 2 else ("heittopaa" if mit[0] is mn else "kaukopaa")), ristiriita=bool(ristiriita), t_ref=float(t1), chi2=chi2)
