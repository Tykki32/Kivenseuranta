"""Kiven etsintä neuroverkolla: missä päin kuvaa kivi on. Ei anna lopullista paikkaa.

Nykyinen haku löytää kiven kahvan väristä tai graniitin sävystä. Kun harjaajat peittävät osan kivestä tai vaatteissa on samoja värejä, haku hukkaa kiven tai tarttuu väärään kohteeseen.
Tämä verkko katsoo koko hakualuetta kerralla ja antaa ehdokkaat (X, Y, varmuus, väri). Ehdokas on vain alkuarvo: lopullisen paikan laskee aina tarkka sovitus (kivi_tarkka / netti_fit, B) kuten ennenkin.

Syöte: oikaistu kuva harvennettuna (joka DECI. pikseli, sama harvennus kuin netti_seuranta.Saapuminen), 3 kanavaa: pelkkä yksittäinen kuva (kokeiluversiossa 6: lisäksi ero taustakuvaan). Ulostulo 1/ASKEL-tarkkuudella, 6 kanavaa:
kiven todennäköisyys (logit), tarkennus x ja y (ruutuina), väri (keltainen, punainen, sininen). Kiven piste kuvassa on akselin kohta korkeudella Z_KIVI.
Verkko (etsintaverkko.onnx) ajetaan OpenCV:n dnn-osalla, joten uusia riippuvuuksia ei ole. Opetus: tools/etsintaverkko_opetus/."""
import os

import cv2
import numpy as np

import kivi_netti as kv
import kivimalli

DECI, ASKEL, Z_KIVI = 3, 4, 7.0          # harvennus (px), verkon ulostulon askel (harvennettuina pikseleinä), kiven pisteen korkeus (cm)
VARIT = ("keltainen", "punainen", "sininen")
RAJA = 0.3                               # ehdokkaan pienin todennäköisyys
_KANSIO = os.path.dirname(os.path.abspath(__file__))
ALUEET = (((-215.0, 215.0), (-195.0, 1150.0)), ((-110.0, 110.0), (-390.0, -195.0)))   # (X, Y) cm: rata ja pesä, hackin seutu
PAINOT = os.environ.get("NETTI_ETSINTAVERKKO_PAINOT") or os.path.join(_KANSIO, "etsintaverkko.onnx")


def kaytossa():
    """Etsintäverkko käytössä: painot ovat kansiossa eikä NETTI_ETSINTAVERKKO=0."""
    return os.path.exists(PAINOT) and os.environ.get("NETTI_ETSINTAVERKKO", "1").strip().lower() not in ("0", "off", "ei", "pois")


def kuvapiste(cam, X, Y):
    """Kiven piste oikaistussa kuvassa (px): akseli korkeudella Z_KIVI."""
    X = np.atleast_1d(np.asarray(X, float)); u, v = kivimalli.project_3d(cam.K, cam.R, cam.t, np.column_stack([X, np.atleast_1d(np.asarray(Y, float)), np.full(len(X), Z_KIVI)]))
    return u, v


def syote(kuva, tausta=None):
    """Verkon syöte (3, h, w) float32: kuva. Taustakuvan kanssa (6, h, w): kuva ja ero taustaan. Arvot noin -0,5 ... 0,5."""
    k = kuva.astype(np.float32)
    if tausta is None:
        return ((k - 128.0) / 255.0).transpose(2, 0, 1)
    t = tausta.astype(np.float32); return np.concatenate([(k - 128.0) / 255.0, (k - t) / 255.0], axis=2).transpose(2, 0, 1)


def pura(ulos, raja=RAJA, sade=1, enintaan=12):
    """Verkon ulostulo (6, H, W) -> [(x, y, p, väri-indeksi)] harvennetun alueen pikseleinä, varmin ensin: paikalliset huiput, joiden p >= raja."""
    p = 1.0 / (1.0 + np.exp(-np.clip(ulos[0], -30, 30))); iso = cv2.dilate(p, np.ones((2 * sade + 1, 2 * sade + 1), np.uint8)); I, J = np.nonzero((p >= raja) & (p >= iso))
    jarj = np.argsort(-p[I, J])[:enintaan]; out = []
    for i, j in zip(I[jarj], J[jarj]):
        x, y = (j + 0.5 + float(ulos[1, i, j])) * ASKEL - 0.5, (i + 0.5 + float(ulos[2, i, j])) * ASKEL - 0.5
        if all(np.hypot(x - q[0], y - q[1]) > ASKEL for q in out):
            out.append((x, y, float(p[i, j]), int(np.argmax(ulos[3:6, i, j]))))
    return out


class Alue:
    """Harvennettu hakualue oikaistusta kuvasta: poiminta suoraan alkuperäisestä ruudusta. Alueen koko on ASKELin monikerta kumpaankin suuntaan."""

    def __init__(self, mittari, X=None, Y=None, marg=10, deci=DECI):
        self.m, self.deci = mittari, int(deci); k, d = mittari.kuvain, int(deci); x0, y0, x1, y1 = 0, 0, k.w, k.h
        if X is not None:
            u, v = kivimalli.project_3d(mittari.cam.K, mittari.cam.R, mittari.cam.t, np.array([(x, y, z) for x in X for y in Y for z in (0.0, 22.0)]))
            x0, y0, x1, y1 = max(int(u.min()) - marg, 0), max(int(v.min()) - marg, 0), min(int(u.max()) + marg, k.w), min(int(v.max()) + marg, k.h)
        n = d * ASKEL; w, h = max((x1 - x0 + n - 1) // n, 4) * n, max((y1 - y0 + n - 1) // n, 4) * n; x0, y0 = max(min(x0, k.w - w), 0), max(min(y0, k.h - h), 0)
        w, h = min(w, k.w // n * n), min(h, k.h // n * n); self.x0, self.y0 = x0, y0; sl = (slice(y0, y0 + h, d), slice(x0, x0 + w, d))
        self.mx, self.my, self.tausta = (np.ascontiguousarray(a[sl]) for a in (k.mx, k.my, mittari.cam.mode)); self.koko = self.mx.shape

    def sallittu(self, alueet=ALUEET):
        """Harvennetut pikselit (bool), joista kiviä etsitään: rata ja hack ilman TV-grafiikkaa. Pesän takana kulmissa säilytetään kiviä, jotka eivät ole pelissä, joten ne eivät kuulu alueeseen."""
        c = self.m.cam; m = np.zeros((c.h, c.w), np.uint8)
        for X, Y in alueet:
            u, v = kivimalli.project_3d(c.K, c.R, c.t, np.array([(x, y, z) for x in X for y in Y for z in (0.0, 22.0)])); cv2.fillConvexPoly(m, cv2.convexHull(np.column_stack([u, v]).astype(np.float32)).astype(np.int32), 255)
        p = kv.kn.peite_maski(c.puoli); x0, y0, cw, ch = kv.kn.PUOLET[c.puoli]
        if p is not None:
            m &= cv2.remap(p, c.map1, c.map2, cv2.INTER_NEAREST, borderValue=255)
        elif y0 < 272:                                   # minikartta (sama alue kuin kivi_netti.Kamera._lane_mask)
            m[cw - 1 - 285:, 0:int(272 - y0) + 4] = 0
        d = self.deci; return m[self.y0:self.y0 + self.koko[0] * d:d, self.x0:self.x0 + self.koko[1] * d:d] > 0

    def kuva(self, ruutu):
        return cv2.remap(ruutu, self.mx, self.my, cv2.INTER_LINEAR)

    def ruudukkoon(self, X, Y):
        """Maapisteet -> alueen harvennetut pikselit (x, y)."""
        u, v = kuvapiste(self.m.cam, X, Y); return (u - self.x0) / self.deci, (v - self.y0) / self.deci

    def maahan(self, x, y):
        return kv.maan_paikka(self.m.cam, self.x0 + self.deci * x, self.y0 + self.deci * y, z=Z_KIVI)


class Etsija:
    """Kiven etsintä ruudusta verkolla: etsi(ruutu) -> [(X, Y, p, väri)] maakoordinaateissa (cm), varmin ensin. Yksi olio vain yhteen säikeeseen."""

    def __init__(self, mittari, X=None, Y=None, painot=PAINOT):
        self.alue = Alue(mittari, X, Y); self.ok = self.alue.sallittu(); self.net = cv2.dnn.readNetFromONNX(painot)

    def etsi(self, ruutu, raja=RAJA, keski=None, koko=(160, 160)):
        """keski = (X, Y): tutkitaan vain koko-kokoinen (harvennettua px) ikkuna sen ympäriltä."""
        a = self.alue; H, W = a.koko; x0 = y0 = 0; h, w = H, W
        if keski is not None:
            h, w = min(koko[0], H), min(koko[1], W); x, y = a.ruudukkoon(*keski); x0, y0 = (int(min(max(round(float(q)) - n // 2, 0), N - n)) // ASKEL * ASKEL for q, n, N in ((x[0], w, W), (y[0], h, H)))
        sl = (slice(y0, y0 + h), slice(x0, x0 + w)); kuva = cv2.remap(ruutu, a.mx[sl], a.my[sl], cv2.INTER_LINEAR); self.net.setInput(syote(kuva)[None]); out = []
        for x, y, p, c in pura(self.net.forward()[0], raja):
            x, y = x + x0, y + y0
            if self.ok[min(max(int(round(y)), 0), H - 1), min(max(int(round(x)), 0), W - 1)]:
                out.append((*a.maahan(x, y), p, VARIT[c]))
        return out
