#!/usr/bin/env python3
"""Etsintäverkon opetus (JAX, näytönohjain tai prosessori).

  python3 opeta.py --data paketti --ulos tulos --nimi keski --tunnit 1 --testi saarelainen

Verkko oppii yksittäisistä kuvista. Opetuskuviin liitetään lisää kiviä uusiin paikkoihin ja niiden päälle pelaajia muista saman kameran kuvista, jolloin kiven oikea paikka tiedetään myös silloin, kun nykyinen ohjelma ei
löytäisi kiveä. Kohdat, joista ei tiedetä onko niissä kivi, eivät vaikuta opetukseen. Tila tallentuu muutaman minuutin välein, ja sama komento jatkaa keskeytyneestä kohdasta."""
import argparse, json, mmap, multiprocessing as mp, os, pickle, queue, time
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np

A = 4                                                        # verkon askel (px), sama kuin etsintaverkko.ASKEL
HILA = int(os.environ.get("KIVIHAKU_HILA", "2"))             # ulostulossa jokainen askel on jaettu HILA x HILA ruutuun: kaksi kosketuksissa olevaa kiveä on radan suunnassa vain noin 5 px päässä toisistaan
R = A // HILA                                                # ulostulon ruutu (px)
KOOT = dict(pieni=(12, 24, 32, 32), keski=(16, 32, 48, 48, 48), iso=(24, 48, 64, 64, 64, 64)); LAAJ = (1, 2, 2, 1)
# Mitat (px) kahdelle kuvatyypille. kamera: oikaistu kuva joka kolmannesta pikselistä. jaa: jää suoraan ylhäältä, 2 cm / px (etsintaverkko.Jaa), jossa kivi on aina samankokoinen ja kosketuksissa olevat kivet ovat 14,5 px päässä toisistaan.
# ikkuna = opetusikkuna (K, L); kivi = liitettävän kiven alue (säteet ja siirto: kahva näkyy kiven takana); runko = alue, josta kiven peittyminen lasketaan; siirto = liitettävän kiven siirto radan suunnassa; skaala = koon vaihtelu;
# sigma = lämpökartan leveys; et = löytö enintään näin kaukana kivestä; vieri = vierekkäiset kivet; erota = kaksi löytöä samasta kivestä; vaara = väärä löytö vähintään näin kaukana kivestä ja merkitsemättömästä kohdasta
MITAT = dict(kamera=dict(ikkuna=(256, 192), kivi=(9.5, 9.5, 1.5), runko=(8.5, 8.5, 1.5), siirto=22, skaala=(0.8, 1.25), sigma=1.6, et=3.5, vieri=9.0, erota=2.5, vaara=(7.0, 11.0)),
             jaa=dict(ikkuna=(192, 256), kivi=(13.0, 9.0, 4.0), runko=(9.0, 7.5, 1.5), siirto=40, skaala=(0.93, 1.07), sigma=1.8, et=5.0, vieri=18.0, erota=6.0, vaara=(7.25, 11.0)))
VALI_JAA = 14.4                                              # kiven halkaisija jääkuvan pikseleinä: lähempänä ei voi olla toista kiveä


class Aineisto:
    """Yksi tai useampi merkitse.py:n tekemä paketti (kansiot)"""

    def __init__(self, kansiot, testi=(), jaa=False):
        self.m = MITAT["jaa" if jaa else "kamera"]; self.jaa, self.kartta = jaa, {}; self.raaka, self.pelit, self.puolet, self.tausta, self.sall, self.kivet, self.ohi, K, W = [], [], [], [], [], [], [], [], []
        for a, k in enumerate(kansiot):
            I = np.load(os.path.join(k, "indeksi.npz")); self.raaka.append(None if jaa else np.memmap(os.path.join(k, "kuvat.bin"), np.uint8, "r")); q = I["kuvat"].copy(); n = len(q); q[:, 0] += len(self.pelit); K.append(q); al = I["alku"]; W.append(np.column_stack([np.full(n, a), al[:-1], al[1:]])); nk = len(I["pelit"])
            self.pelit += [str(p) for p in I["pelit"]]; self.puolet += [str(p) for p in I["puolet"]]; self.tausta += [I[f"tausta{i}"] for i in range(nk)]; self.sall += [I[f"sallittu{i}"] for i in range(nk)]
            J = I["kivet"]; J = J if J.shape[1] == 10 else np.insert(J, 7, -1.0, 1); self.kivet += np.split(J[:, 1:], np.searchsorted(J[:, 0], np.arange(1, n))); J = I["ohita"]; self.ohi += np.split(J[:, 1:3], np.searchsorted(J[:, 0], np.arange(1, n)))
            self._jaakuvat(k, a, I, n, nk, jaa, W)
        self.kuvat, self.missa = np.concatenate(K), np.concatenate(W); t = np.array([self.pelit[c] in testi for c in self.kuvat[:, 0]]); on = self.missa[:, 2] > self.missa[:, 1]; self.opetus, self.testi = np.nonzero(~t & on)[0], np.nonzero(t & on)[0]; self.kam = {c: np.nonzero((self.kuvat[:, 0] == c) & on)[0] for c in range(len(self.pelit))}
        if jaa:                                              # jääkuvan oikea reuna on kameran näkymän ulkopuolella
            self.lev = max(min((int(np.nonzero(self.sall[c].any(0))[0].max()) + 16) // 8 * 8, self.sall[c].shape[1]) for c in self.kartta); self.tausta, self.sall = [t[:, :self.lev] for t in self.tausta], [m[:, :self.lev] for m in self.sall]
        self.hyvat = {c: [(i, q) for i in ix for q, s in enumerate(self.kivet[i]) if s[4] >= 0.8 and s[5] > 5 and s[2] >= 0 and (s[6] >= 0.4 or s[6] < 0) and (np.hypot(self.kivet[i][:, 0] - s[0], self.kivet[i][:, 1] - s[1]) < 1.4 * max(self.m["vieri"], 12.0)).sum() == 1] for c, ix in self.kam.items()}

        self.muisti = {}

    def _jaakuvat(self, k, a, I, n, nk, jaa, W):
        """Paketin jääkuvat (jaakuvat.py: jaa.npz ja jaa_kuvat.bin samassa kansiossa): kartta harvennetun kuvan pikselistä jääkuvan pikseliin, ja jaa = True: kuvat, taustat ja merkinnät vaihdetaan jääkuviin"""
        t, c0 = os.path.join(k, "jaa.npz"), len(self.pelit) - nk
        if not os.path.exists(t):
            if jaa:
                raise SystemExit(f"{k}: jääkuvia (jaa.npz) ei ole")
            return
        J = np.load(t); omat = {(str(p), str(q)): i for i, (p, q) in enumerate(zip(I["pelit"], I["puolet"]))}; vast = {i: omat[(str(p), str(q))] for i, (p, q) in enumerate(zip(J["pelit"], J["puolet"])) if (str(p), str(q)) in omat and f"kartta{i}" in J.files}
        for i, c in vast.items():
            self.kartta[c0 + c] = J[f"kartta{i}"]
        if not jaa:
            return
        self.raaka[a] = np.memmap(os.path.join(k, "jaa_kuvat.bin"), np.uint8, "r"); os_ = {(vast[int(c)], int(f)): (int(p), int(p + m)) for (c, f, *_), (p, m) in zip(J["kuvat"], J["osoite"]) if m > 0 and int(c) in vast}; kuvat, w = I["kuvat"], W[-1]
        for i in range(n):
            w[i, 1:] = os_.get((int(kuvat[i, 0]), int(kuvat[i, 1])), (0, 0))
        for i, c in vast.items():
            self.tausta[c0 + c], self.sall[c0 + c] = J[f"tausta{i}"], J[f"sallittu{i}"]
        for L in (self.kivet, self.ohi):
            for i in range(n):
                q = L[len(L) - n + i]; c = c0 + int(kuvat[i, 0])
                if len(q) and c in self.kartta:
                    q = q.copy(); q[:, :2] = self.jaahan(c, q[:, 0], q[:, 1]); h_, w_ = self.sall[c].shape[:2]; L[len(L) - n + i] = q[(q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] < w_) & (q[:, 1] < h_)] if L is self.kivet else q      # jääkuvan ulkopuolella oleva kivi pois

    def jaahan(self, c, x, y):
        """Harvennetun kuvan pikselit -> jääkuvan pikselit (n, 2)"""
        x, y = (np.asarray(q, np.float32).reshape(-1, 1) for q in (x, y)); return np.column_stack([cv2.remap(m, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0] for m in self.kartta[c]])

    def lahekkain(self, c, x, y, kivet):
        """Osuisiko kohtaan (x, y) liitetty kivi johonkin kiveen"""
        if not kivet:
            return False
        x1, y1 = np.array([k[0] for k in kivet]), np.array([k[1] for k in kivet])
        if c not in self.kartta:
            return bool((np.hypot(x - x1, y - y1) < 17).any())
        if not self.jaa:
            (x, y), (x1, y1) = self.jaahan(c, [x], [y])[0], self.jaahan(c, x1, y1).T
        return bool((np.hypot(x - x1, y - y1) < VALI_JAA).any())

    def varaa(self, ix, osuus=0.5):
        """Puretaan kuvat ix valmiiksi muistiin (enintään osuus vapaasta muistista): JPEG-purku vie kolmanneksen kuvien valmistelusta"""
        try:
            tilaa = int(osuus * 1024 * next(int(r.split()[1]) for r in open("/proc/meminfo") if r.startswith("MemAvailable")))
        except (OSError, StopIteration):
            return 0
        ix = [int(i) for i in ix][:max(0, tilaa // max(self.kuva(ix[0]).nbytes, 1))]
        with ThreadPoolExecutor(os.cpu_count() or 2) as ex:
            self.muisti = dict(zip(ix, ex.map(self.kuva, ix)))
        return len(self.muisti)

    def kuva(self, i):
        """Purettu kuva; muistissa oleva taulukko on yhteinen, joten sitä ei saa muuttaa"""
        im = self.muisti.get(int(i))
        if im is None:
            a, b, c = self.missa[i]; im = cv2.imdecode(np.asarray(self.raaka[a][b:c]), cv2.IMREAD_COLOR)
            if self.jaa:
                im = im[:, :self.lev].copy()
        return im

    def etuala(self, im, c):
        """0 ... 1: kuinka selvästi pikseli poikkeaa taustasta (pelaaja, harja tai kivi)"""
        return self.ero(im, self.tausta[c])

    @staticmethod
    def ero(im, t):
        b, g, r = cv2.split(cv2.absdiff(im, t)); d = cv2.GaussianBlur(cv2.max(cv2.max(b, g), r).astype(np.float32), (3, 3), 0.7); return np.clip((d - 12.0) * (1 / 14.0), 0, 1)


def kivimaski(x, y, h, w, rx=9.5, ry=9.5, si=1.5):
    """(y0, y1, x0, x1, maski): kivialue vain kiven ympäriltä (koko kuvan maski on hidas)"""
    R = int(max(rx, ry) + si) + 3; x0, x1, y0, y1 = max(int(x) - R - 1, 0), min(int(x) + R + 1, w), max(int(y) - R, 0), min(int(y) + R + 1, h)
    if x1 <= x0 or y1 <= y0:
        return 0, 0, 0, 0, np.zeros((0, 0), np.float32)
    dx, dy = (np.arange(x0, x1, dtype=np.float32) - x + si) / rx, (np.arange(y0, y1, dtype=np.float32) - y) / ry; return y0, y1, x0, x1, np.clip((1.0 - np.sqrt(dx[None] ** 2 + dy[:, None] ** 2)) * 5 + 0.5, 0, 1).astype(np.float32)


def nayte(D, i, r, lisaa=True):
    """Yksi opetuskuva -> (kuva, tausta) uint8-liukuluvut, tavoite (KH/R, KW/R, 6): lämpö, dx, dy, väri, paino, paikka"""
    m_ = D.m; (KH, KW), sii = m_["ikkuna"], m_["siirto"]; c = int(D.kuvat[i, 0]); im = D.kuva(i).copy(); t = D.tausta[c]; h, w = im.shape[:2]; # neljäs luku: paikan luotettavuus. Tarkka sovitus voi olla renkaiden päällä 5-10 cm pielessä (vähän kelvollisia pikseleitä), joten paikka opitaan luotettavista sovituksista ja liitetyistä kivistä
    kivet = [list(k[:3]) + [1.0 if k[4] >= 0.6 and k[6] >= 0.35 else 0.05] for k in D.kivet[i]]; ohi = [tuple(o) for o in D.ohi[i]]; sall = D.sall[c].copy()
    if lisaa and D.hyvat[c] and r.random() < 0.6:                                   # kiviä uusiin paikkoihin (samalle etäisyydelle kamerasta, jolloin koko on oikea)
        for _ in range(r.integers(1, 4)):
            j, q = D.hyvat[c][r.integers(len(D.hyvat[c]))]; s = D.kivet[j][q]; sx, sy = float(s[0]), float(s[1]); dx, dy = int(r.integers(-sii, sii + 1)), int(r.integers(-h // 2, h // 2)); x, y = sx + dx, sy + dy
            if kivet and r.random() < 0.35:                                         # aivan toisen kiven viereen: juuri nämä verkko erottaa huonoimmin
                k = kivet[r.integers(len(kivet))]; kulma, e = r.uniform(0, 2 * np.pi), r.uniform(1.0, 1.5) * (VALI_JAA if D.jaa else 15.0); dx, dy = int(round(k[0] + np.cos(kulma) * e * (1.0 if D.jaa else 0.5) - sx)), int(round(k[1] + np.sin(kulma) * e - sy)); x, y = sx + dx, sy + dy
                if abs(dx) > 2 * sii:
                    continue
            if not (12 <= x < w - 12 and 12 <= y < h - 12 and 14 <= sx < w - 14 and 14 <= sy < h - 14) or not sall[int(y), int(x)] or D.lahekkain(c, x, y, kivet):
                continue
            y0, y1, x0, x1, a = kivimaski(sx, sy, h, w, *m_["kivi"])
            if y0 + dy < 0 or y1 + dy > h or x0 + dx < 0 or x1 + dx > w:
                continue
            g = D.kuva(j)[y0:y1, x0:x1]; a = (a * D.ero(g, D.tausta[c][y0:y1, x0:x1]))[..., None]; K = im[y0 + dy:y1 + dy, x0 + dx:x1 + dx]; edessa = [(k, kivimaski(k[0], k[1], h, w, *m_["kivi"])) for k in kivet if k[0] > x and np.hypot(k[0] - x, k[1] - y) < 34]; alta = [(z[:4], im[z[0]:z[1], z[2]:z[3]].copy(), (z[4] * D.ero(im[z[0]:z[1], z[2]:z[3]], D.tausta[c][z[0]:z[1], z[2]:z[3]]))[..., None]) for _, z in edessa]
            K[:] = (K * (1 - a) + g * a + 0.5).astype(np.uint8)
            for (b0, b1, l0, l1), v_, z in alta:                                     # kameraa lähempänä oleva kivi peittää liitetyn eikä toisin päin
                Q = im[b0:b1, l0:l1]; Q[:] = (Q * (1 - z) + v_ * z + 0.5).astype(np.uint8)
            kivet.append([x, y, s[2], 1.0 if s[6] >= 0.4 else 0.05]); ohi = [o for o in ohi if np.hypot(o[0] - x, o[1] - y) > 12]
    if lisaa and r.random() < 0.55:                                                 # pelaajia toisesta saman kameran kuvasta kivien päälle
        j = int(D.kam[c][r.integers(len(D.kam[c]))]); g = D.kuva(j); a = D.etuala(g, c)
        for k in D.kivet[j]:
            y0, y1, x0, x1, z = kivimaski(k[0], k[1], h, w, m_["kivi"][0] + 3.5, m_["kivi"][1] + 3.5, m_["kivi"][2]); a[y0:y1, x0:x1] *= 1 - z
        a[~D.sall[c]] = 0; yy, xx = np.nonzero(a > 0.6)
        if len(xx) > 60:
            if kivet and r.random() < 0.8:                                          # siirretään niin, että pelaajan jokin kohta osuu kiven lähelle
                k = kivet[r.integers(len(kivet))]; q = r.integers(len(xx)); dx, dy = int(np.clip(k[0] + r.normal(0, 7) - xx[q], -40, 40)), int(k[1] + r.normal(0, 7) - yy[q])
            else:
                dx, dy = int(r.integers(-20, 21)), int(r.integers(-60, 61))
            M = np.float32([[1, 0, dx], [0, 1, dy]]); a = cv2.warpAffine(a, M, (w, h)); g = cv2.warpAffine(g, M, (w, h)); u = []
            for k in kivet:
                y0, y1, x0, x1, z = kivimaski(k[0], k[1], h, w, *m_["runko"]); nak = 1 - float((z * a[y0:y1, x0:x1]).sum() / max(z.sum(), 1e-6)); (u if nak > 0.3 else ohi).append([k[0], k[1], k[2], k[3]] if nak > 0.3 else (k[0], k[1]))
            kivet = u; ohi += [(o[0] + dx, o[1] + dy) for o in D.ohi[j] if all(np.hypot(o[0] + dx - k[0], o[1] + dy - k[1]) > 10 for k in kivet)]; im = cv2.blendLinear(im, g, 1 - a, a)
    s = float(np.exp(r.uniform(*np.log(m_["skaala"])))) if lisaa else 1.0; vino = float(r.normal(0, 0.03)) if lisaa else 0.0; sxx, syy = s * float(np.exp(r.normal(0, 0.02 if D.jaa else 0.05))), s
    if kivet and r.random() < 0.75:
        k = kivet[r.integers(len(kivet))]; cx, cy = k[0] + r.uniform(-70, 70) / s, k[1] + r.uniform(-90, 90) / s
    else:
        cx, cy = r.uniform(0, w), r.uniform(0, h)
    cx, cy = (np.clip(cx, KW / 2 / s - 8, max(w - KW / 2 / s + 8, KW / 2 / s - 8)), np.clip(cy, KH / 2 / s - 8, max(h - KH / 2 / s + 8, KH / 2 / s - 8))); peili = lisaa and r.random() < 0.5
    M = np.array([[sxx, vino], [-vino, syy]]); M = np.column_stack([M, np.array([KW / 2, KH / 2]) - M @ (cx, cy)])
    if peili:
        M[1] *= -1; M[1, 2] += KH - 1
    f = cv2.INTER_AREA if s < 0.9 else cv2.INTER_LINEAR; W = lambda q, M=M, f=cv2.INTER_LINEAR, b=cv2.BORDER_REPLICATE: cv2.warpAffine(q, M, (KW, KH), flags=f, borderMode=b); M2 = M.copy()
    if lisaa:
        M2[:, 2] += r.normal(0, 0.35, 2)
    im, t = W(im), W(t, M2); m = W(sall.astype(np.uint8), f=cv2.INTER_NEAREST, b=cv2.BORDER_CONSTANT)
    if lisaa and r.random() < 0.2:                                                  # valotus, sävy ja kohina lisätään näytönohjaimella (valotus)
        b = int(r.integers(2, 5)); im = cv2.blur(im, (b, 1) if r.random() < 0.7 else (1, b))
    H, L = KH // R, KW // R; gy, gx = np.mgrid[0:H, 0:L]; Y = np.zeros((H, L, 6), np.float32); Y[..., 3] = -1; Y[..., 4] = cv2.erode(m, np.ones((5, 5), np.uint8))[R // 2::R, R // 2::R]; pa = lambda x, y: (M @ (x, y, 1) + 0.5) / R - 0.5
    for o in ohi:
        x, y = pa(*o[:2]); Y[..., 4][np.hypot(gx - x, gy - y) < 12.8 / R * s] = 0
    for k in kivet:
        x, y = pa(k[0], k[1]); d = np.hypot(gx - x, gy - y); g = np.exp(-d ** 2 / (2 * (m_["sigma"] / R * s) ** 2)); g[g < 0.02] = 0; n = d < 3.1 / R
        if not (-0.5 <= x < L - 0.5 and -0.5 <= y < H - 0.5):
            Y[..., 4][d < 12.0 / R] = 0; continue
        Y[..., 4][d < 10.4 / R * s] = 1; Y[..., 0] = np.maximum(Y[..., 0], g); l = n & ((Y[..., 5] == 0) | (d < np.hypot(Y[..., 1], Y[..., 2]))); Y[l, 1], Y[l, 2], Y[l, 3], Y[l, 5] = (x - gx)[l], (y - gy)[l], k[2], 0.3 * k[3]
        i_, j_ = int(round(y)), int(round(x)); Y[i_, j_, 0] = 1; Y[i_, j_, 5] = k[3]
    return im, t, Y


def valotus(x, t, avain):
    """Valotus, sävy ja kohina satunnaisesti koko erälle (JAX); tausta muuttuu erikseen vain vähän (kuten videossa)"""
    import jax, jax.numpy as jnp
    A_ = jax.random.split(avain, 9); n = x.shape[0]; N = lambda q, *m: jax.random.normal(A_[q], (n, *m)); g, o = jnp.exp(0.14 * N(0, 1, 1, 1)), 9 * N(1, 1, 1, 1) + 4 * N(2, 1, 1, 3); x, t = (x - 128) * g + 128 + o, (t - 128) * g + 128 + o
    t = t * jnp.exp(0.02 * N(3, 1, 1, 1)) + 2.5 * N(4, 1, 1, 1) + 1.2 * N(5, 1, 1, 3); t = jnp.where(jax.random.uniform(A_[6], (n, 1, 1, 1)) < 0.06, x.mean((1, 2), keepdims=True) + 5 * N(5, 1, 1, 3), t)      # ilman kunnon taustakuvaa: kivi pitää tunnistaa myös pelkästä kuvasta
    return jnp.clip(jnp.round(x + 4 * jax.random.uniform(A_[7], (n, 1, 1, 1)) * N(8, *x.shape[1:])), 0, 255), jnp.clip(jnp.round(t), 0, 255)


# ---- verkko: 3x3-konvoluutioita, normalisointi sulautetaan painoihin tallennettaessa (vie.py), joten ohjelmassa ajetaan vain konvoluutiot ja ReLU ----
def alusta(koko, siemen, tausta):
    r = np.random.default_rng(siemen); P, S, c = {}, {}, 6 if tausta else 3
    for n, k in enumerate(KOOT[koko]):
        P[f"c{n}/w"] = r.normal(0, np.sqrt(2 / (9 * c)), (3, 3, c, k)); P[f"c{n}/g"] = np.ones(k); P[f"c{n}/b"] = np.zeros(k); S[f"c{n}/m"] = np.zeros(k); S[f"c{n}/v"] = np.ones(k); c = k
    P["u/w"] = r.normal(0, 0.01, (1, 1, c, 6 * HILA ** 2)); P["u/b"] = np.array([-4.0, 0, 0, 0, 0, 0] * HILA ** 2); return [{k: v.astype(np.float32) for k, v in Q.items()} for Q in (P, S)]


def eteen(P, S, x, opetus=False):
    import jax, jax.numpy as jnp
    N = sum(k.endswith("/g") for k in P); uusi = {}; con = lambda x, w, s, d: jax.lax.conv_general_dilated(x, w, (s, s), [(d * (w.shape[0] // 2),) * 2] * 2, rhs_dilation=(d, d), dimension_numbers=("NHWC", "HWIO", "NHWC"))
    for n in range(N):
        x = con(x, P[f"c{n}/w"], 2 if n < 2 else 1, 1 if n < 2 else LAAJ[n - 2])
        if opetus:
            m, v = x.mean((0, 1, 2)), x.var((0, 1, 2)); uusi[f"c{n}/m"], uusi[f"c{n}/v"] = m, v
        else:
            m, v = S[f"c{n}/m"], S[f"c{n}/v"]
        x = jax.nn.relu((x - m) / jnp.sqrt(v + 1e-3) * P[f"c{n}/g"] + P[f"c{n}/b"])
    o = con(x, P["u/w"], 1, 1) + P["u/b"]; n, h, w, k = o.shape; q = int(round((k // 6) ** 0.5)); return o.reshape(n, h, w, q, q, 6).transpose(0, 1, 3, 2, 4, 5).reshape(n, h * q, w * q, 6), uusi


def kanavat(P, im, t, xp=np):
    """Verkon syöte: kuva, ja 6-kanavaisella verkolla lisäksi ero taustakuvaan (sama kuin etsintaverkko.syote)"""
    x = (im - 128) / 255; return xp.concatenate([x, (im - t) / 255], -1) if P["c0/w"].shape[2] == 6 else x


def tappio(P, S, x, Y):
    import jax, jax.numpy as jnp
    o, u = eteen(P, S, x, True); z = o[..., 0]; p = jnp.clip(jax.nn.sigmoid(z), 1e-6, 1 - 1e-6); h, w, n = Y[..., 0], Y[..., 4], Y[..., 5]; pos = (h >= 0.999).astype(jnp.float32); N = jnp.maximum(pos.sum(), 1.0)
    L1 = -((1 - p) ** 2 * jax.nn.log_sigmoid(z) * pos).sum() / N - ((1 - h) ** 4 * p ** 2 * jax.nn.log_sigmoid(-z) * w * (1 - pos)).sum() / N; L2 = (jnp.abs(o[..., 1:3] - Y[..., 1:3]).sum(-1) * n).sum() / jnp.maximum(n.sum(), 1.0)
    v = Y[..., 3].astype(jnp.int32); q = (v >= 0) * (n > 0); L3 = -(jnp.take_along_axis(jax.nn.log_softmax(o[..., 3:6]), jnp.maximum(v, 0)[..., None], -1)[..., 0] * q).sum() / jnp.maximum(q.sum(), 1.0); return L1 + L2 + 0.3 * L3, (u, jnp.stack([L1, L2, L3]))


def mittaa(D, ix, P, S, raja=0.3, kuvia=1500):
    """Testikuvat kokonaisina: osuus kivistä, jotka löytyvät (et px:n päästä, jokainen löytö kelpaa vain yhdelle kivelle), ja väärät löydöt kuvaa kohden. Kivet jaetaan näkyvyyden mukaan; vierekkäinen = toinen kivi aivan vieressä."""
    import jax
    et, vieri, erota, (va, vo) = (D.m[q] for q in ("et", "vieri", "erota", "vaara")); f = jax.jit(lambda P, S, x: eteen(P, S, x)[0]); ix = ix[np.linspace(0, len(ix) - 1, min(kuvia, len(ix))).astype(int)]; M = {k: [0, 0] for k in ("selvä", "osin peitossa", "liikkuva", "vierekkäinen")}; E, vv = [], [0, 0]; RA = {q: [0, 0, 0, 0] for q in (0.15, 0.3, 0.5, 0.7)}; PE = {}
    for i in ix:
        c = int(D.kuvat[i, 0]); im, t = D.kuva(i).astype(np.float32), D.tausta[c].astype(np.float32); o = np.asarray(f(P, S, kanavat(P, im, t)[None]))[0]; ru = im.shape[0] / o.shape[0]; p = 1 / (1 + np.exp(-o[..., 0])); a, b = np.nonzero((p >= cv2.dilate(p, np.ones((3, 3), np.uint8))) & (p >= 0.1)); j = np.argsort(-p[a, b]); a, b = a[j], b[j]
        x, y = (b + 0.5 + o[a, b, 1]) * ru - 0.5, (a + 0.5 + o[a, b, 2]) * ru - 0.5; j = [n for n in range(len(x)) if (np.hypot(x[:n] - x[n], y[:n] - y[n]) > erota).all()]; a, b, x, y = a[j], b[j], x[j], y[j]; pp = p[a, b]; K, O = D.kivet[i], D.ohi[i]; sal = D.sall[c][np.clip(y.round().astype(int), 0, im.shape[0] - 1), np.clip(x.round().astype(int), 0, im.shape[1] - 1)]
        e = np.hypot(x[None] - K[:, :1], y[None] - K[:, 1:2]) if len(K) else np.zeros((0, len(x)))
        for q in RA:
            s = pp >= q; pari = {}; e2 = np.where(s[None], e, 99.0)
            while e2.size and e2.min() < et:
                k, j = np.unravel_index(np.argmin(e2), e2.shape); pari[int(k)] = int(j); e2[k], e2[:, j] = 99.0, 99.0
            RA[q][0] += len(pari); RA[q][1] += len(K)
            for k in range(len(K)) if q == raja else ():
                ok = k in pari; g = PE.setdefault(D.pelit[c], [0, 0]); g[0] += ok; g[1] += 1
                for nimi in ["selvä" if K[k][4] >= 0.7 else "osin peitossa"] + ["liikkuva"] * bool(K[k][3]) + ["vierekkäinen"] * bool((np.hypot(K[:, 0] - K[k][0], K[:, 1] - K[k][1]) < vieri).sum() > 1):
                    M[nimi][0] += ok; M[nimi][1] += 1
                if ok:
                    j = pari[k]; E.append(e[k, j]); vv[0] += K[k][2] < 0 or int(np.argmax(o[a[j], b[j], 3:6])) == int(K[k][2]); vv[1] += 1
            for j in np.nonzero(s & sal)[0]:
                d = e[:, j].min() if len(K) else 99; RA[q][2] += d >= va and not any(np.hypot(x[j] - k[0], y[j] - k[1]) < vo for k in O); RA[q][3] += d < va and j not in pari.values()
    n = len(ix); return dict(kuvia=n, **{k: round(a / max(b, 1), 4) for k, (a, b) in M.items()}, maarat={k: b for k, (a, b) in M.items()}, peleittain={k: round(a / b, 4) for k, (a, b) in PE.items()}, virhe_px=round(float(np.median(E)), 2) if E else None, vari=round(vv[0] / max(vv[1], 1), 4), rajat={str(q): dict(loytyy=round(a / max(b, 1), 4), vaaria_kuvassa=round(v / n, 4), ylimaaraisia_kuvassa=round(u / n, 4)) for q, (a, b, v, u) in RA.items()})


class Valmistelija:
    """Opetuserät omissa prosesseissa ja yhteisessä muistissa: säikeillä Pythonin lukko jättäisi puolet prosessorista käyttämättä. Luodaan ennen JAXin käynnistystä (fork)"""

    def __init__(self, D, cdf, B, siemen, n=None, paikkoja=8):
        KH, KW = D.m["ikkuna"]; self.n = n or max(2, os.cpu_count() or 2); paikkoja = max(paikkoja, self.n + 3); K = mp.get_context("fork"); self.koot = [((B, KH, KW, 3), np.uint8), ((B, KH, KW, 3), np.uint8), ((B, KH // R, KW // R, 6), np.float32)]; self.vapaat, self.valmiit = K.Queue(), K.Queue()
        self.erat = [[np.frombuffer(mmap.mmap(-1, int(np.prod(m)) * np.dtype(t).itemsize), t).reshape(m) for m, t in self.koot] for _ in range(paikkoja)]; [self.vapaat.put(i) for i in range(paikkoja)]
        self.pr = [K.Process(target=self.tee, args=(D, cdf, B, siemen + 7919 * i), daemon=True) for i in range(self.n)]; [p.start() for p in self.pr]

    def tee(self, D, cdf, B, siemen):
        cv2.setNumThreads(1); r = np.random.default_rng(siemen)
        while True:
            i = self.vapaat.get(); e = self.erat[i]
            for j, q in enumerate(np.minimum(np.searchsorted(cdf, r.random(B)), len(D.opetus) - 1)):
                for a, b in zip(e, nayte(D, int(D.opetus[q]), r)):
                    a[j] = b
            self.valmiit.put(i)

    def hae(self):
        while True:
            try:
                i = self.valmiit.get(timeout=20); break
            except queue.Empty:
                if not all(p.is_alive() for p in self.pr):
                    raise RuntimeError("kuvien valmistelu kaatui (muisti loppui?)")
        e = [a.copy() for a in self.erat[i]]; self.vapaat.put(i); return e

    def jonossa(self):
        return self.valmiit.qsize()

    def lopeta(self):
        [p.terminate() for p in self.pr]


def main():
    ap = argparse.ArgumentParser(); G = ap.add_argument; G("--data", required=True, help="paketti tai useampi pilkulla erotettuna"); G("--ulos", required=True); G("--nimi", default="keski"); G("--koko", default="keski", choices=KOOT); G("--tunnit", type=float, default=1.0); G("--askelia", type=int, default=40000); G("--B", type=int, default=32); G("--lr", type=float, default=2e-3)
    G("--testi", default="saarelainen"); G("--siemen", type=int, default=1); G("--tausta", type=int, default=0, help="1 = verkko näkee myös eron taustakuvaan"); G("--jaa", type=int, default=0, help="1 = opetus jääkuvista (jaakuvat.py) kameran kuvien sijaan"); G("--alku", default=""); G("--valein", type=float, default=5.0, help="tallennus ja mittaus (min)"); a = ap.parse_args(); os.makedirs(a.ulos, exist_ok=True)
    lokit = open(f"{a.ulos}/{a.nimi}_loki.txt", "a"); loki = lambda *x: (print(time.strftime("%H:%M:%S"), *x, flush=True), lokit.write(" ".join(map(str, x)) + "\n"), lokit.flush()); D = Aineisto(a.data.split(","), a.testi.split(","), bool(a.jaa))
    w = np.array([{0: 1.0, 1: 0.7, 2: 0.4, 3: 1.0}[int(s)] * (1.0 if len(D.kivet[i]) else 0.5) for i, s in zip(D.opetus, D.kuvat[D.opetus, 2])]); cdf = np.cumsum(w / w.sum())
    cv2.setNumThreads(1); tila = f"{a.ulos}/{a.nimi}_v4_tila.pkl"; t0 = time.time(); nm = D.varaa(D.opetus); jono = Valmistelija(D, cdf, a.B, a.siemen + 1000 + int(os.path.exists(tila)) * int(t0)); loki(f"kuvia muistiin {nm}, {time.time() - t0:.0f} s, valmistelijoita {jono.n}")
    import jax, jax.numpy as jnp
    loki("laite", jax.devices()[0].device_kind, "| opetuskuvia", len(D.opetus), "testikuvia", len(D.testi), "| kiviä", sum(len(k) for k in D.kivet), "| pelit", sorted(set(D.pelit)), "testi", a.testi, "| taustakuva", a.tausta); P, S = alusta(a.koko, a.siemen, a.tausta); k0, kaytetty, hist = 0, 0.0, []
    if a.alku:
        q = np.load(a.alku); P = {k: q[k] for k in P}; S = {k: q[k] for k in S}
    O = ({k: np.zeros_like(v) for k, v in P.items()}, {k: np.zeros_like(v) for k, v in P.items()}); E = dict(P)
    if os.path.exists(tila):
        P, S, O, E, k0, kaytetty, hist = pickle.load(open(tila, "rb")); loki("jatketaan askeleesta", k0, "| käytetty", round(kaytetty / 60, 1), "min")

    @jax.jit
    def askel(P, S, O, E, x, t, Y, lr, k):
        x, t = valotus(x.astype(jnp.float32), t.astype(jnp.float32), jax.random.PRNGKey(k.astype(jnp.int32) + 7919 * a.siemen)); X = kanavat(P, x, t, jnp); (l, (u, osat)), g = jax.value_and_grad(tappio, has_aux=True)(P, S, X, Y); gn = jnp.sqrt(sum((v ** 2).sum() for v in g.values())); sk = jnp.minimum(1.0, 5.0 / (gn + 1e-9)); m, v = O
        m = {q: 0.9 * m[q] + 0.1 * g[q] * sk for q in P}; v = {q: 0.999 * v[q] + 0.001 * (g[q] * sk) ** 2 for q in P}; P = {q: P[q] - lr * (m[q] / (1 - 0.9 ** k) / (jnp.sqrt(v[q] / (1 - 0.999 ** k)) + 1e-8) + (1e-4 * P[q] if q.endswith("/w") else 0)) for q in P}
        d = jnp.minimum(0.998, (1 + k) / (10 + k)); return P, {q: 0.98 * S[q] + 0.02 * u[q] for q in S}, (m, v), {q: d * E[q] + (1 - d) * P[q] for q in P}, l, osat
    t0 = t1 = time.time(); k = k0; ka = np.zeros(3); nka = 0; yht = a.tunnit * 3600

    def talleta():
        nonlocal ka, nka
        Pn, Sn, En = ({q: np.asarray(v) for q, v in Q.items()} for Q in (P, S, E)); np.savez(f"{a.ulos}/{a.nimi}.npz", **En, **Sn, jaa=np.int64(a.jaa)); r = mittaa(D, D.testi, En, Sn) if len(D.testi) else {}; r.update(askel=k, minuutit=round((kaytetty + time.time() - t0) / 60, 1), tappiot=[round(float(x), 4) for x in ka / max(nka, 1)]); hist.append(r); loki(json.dumps(r, ensure_ascii=False)); ka = np.zeros(3); nka = 0
        pickle.dump((Pn, Sn, jax.tree_util.tree_map(np.asarray, O), En, k, kaytetty + time.time() - t0, hist), open(tila + ".uusi", "wb")); os.replace(tila + ".uusi", tila); json.dump(hist, open(f"{a.ulos}/{a.nimi}_tulos.json", "w"), ensure_ascii=False)
    while k < a.askelia and kaytetty + time.time() - t0 < yht:
        x, t, Y = jono.hae(); ed = max(k / a.askelia, (kaytetty + time.time() - t0) / yht); lr = a.lr * min(1.0, (k + 1) / 300) * (0.5 * (1 + np.cos(np.pi * min(ed, 1.0))) + 0.01); k += 1; P, S, O, E, l, osat = askel(P, S, O, E, x, t, Y, lr, jnp.float32(k)); ka += np.asarray(osat); nka += 1
        if k in (50, 200, 500):
            loki(f"askel {k}: tappiot {np.round(ka / nka, 3)}, {(time.time() - t0) / (k - k0):.3f} s/askel, jonossa {jono.jonossa()}")
        if time.time() - t1 > 60 * a.valein:
            talleta(); t1 = time.time()
    talleta(); jono.lopeta(); loki("VALMIS")


if __name__ == "__main__":
    main()
