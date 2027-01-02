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


def pura(ulos, raja=RAJA, sade=1, enintaan=20, erota=None):
    """Verkon ulostulo -> [(x, y, p, väri-indeksi)] harvennetun alueen pikseleinä, varmin ensin: paikalliset huiput, joiden p >= raja.
    erota = kaksi löytöä tätä lähempänä (px) on sama kivi. Ulostulossa on 6 kanavaa jokaista ruutua kohden, tai 24: jokainen ruutu on jaettu neljään osaan, jotta kaksi kosketuksissa olevaa kiveä erottuu toisistaan."""
    k, H, W = ulos.shape; r = int(round((k // 6) ** 0.5))
    if r > 1:
        ulos = ulos.reshape(r, r, 6, H, W).transpose(2, 3, 0, 4, 1).reshape(6, H * r, W * r)
    erota = erota or (ASKEL if r == 1 else 2.5); a = ASKEL / r; p = 1.0 / (1.0 + np.exp(-np.clip(ulos[0], -30, 30))); iso = cv2.dilate(p, np.ones((2 * sade + 1, 2 * sade + 1), np.uint8)); I, J = np.nonzero((p >= raja) & (p >= iso))
    jarj = np.argsort(-p[I, J]); out = []
    for i, j in zip(I[jarj], J[jarj]):
        x, y = (j + 0.5 + float(ulos[1, i, j])) * a - 0.5, (i + 0.5 + float(ulos[2, i, j])) * a - 0.5
        if all(np.hypot(x - q[0], y - q[1]) > erota for q in out):
            out.append((x, y, float(p[i, j]), int(np.argmax(ulos[3:6, i, j]))))
        if len(out) >= enintaan:
            break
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

    def kuva(self, ruutu, sl=(slice(None), slice(None))):
        """Alueen (tai sen osan sl) kuva alkuperäisestä ruudusta"""
        return cv2.remap(ruutu, self.mx[sl], self.my[sl], cv2.INTER_LINEAR)

    def ruudukkoon(self, X, Y):
        """Maapisteet -> alueen harvennetut pikselit (x, y)."""
        u, v = kuvapiste(self.m.cam, X, Y); return (u - self.x0) / self.deci, (v - self.y0) / self.deci

    def maahan(self, x, y):
        return kv.maan_paikka(self.m.cam, self.x0 + self.deci * x, self.y0 + self.deci * y, z=Z_KIVI)


JAA_CM = 2.0                             # jääkuvan pikseli (cm)
JAA_X0, JAA_Y0, JAA_H, JAA_W = -216.0, -390.0, 216, 768      # jääkuvan alku (cm) ja koko (px): X -216 ... 216 alaspäin, Y -390 ... 1146 oikealle


class Jaa:
    """Jää suoraan ylhäältä: kuva tasosta z = Z_KIVI, JAA_CM cm / px. Kivi on joka kohdassa ja joka hallissa samankokoinen, ja kosketuksissa olevat kivet ovat aina yhtä kaukana toisistaan.
    Kameran kuvassa kivi on radan suunnassa hyvin litteä (pesän kohdalla noin 15 x 50 px), joten tasainen harvennus hukkaa juuri sen suunnan, jossa tarkkuutta on vähiten."""

    def __init__(self, mittari, X=None, Y=None, moni=2, n=32):
        """X, Y: vain tämä osa jäästä (cm), koko n px:n monikertana"""
        x0, y0, h, w = 0, 0, JAA_H, JAA_W
        if X is not None:
            y0, x0 = max(int((X[0] - JAA_X0) / JAA_CM), 0) // 8 * 8, max(int((Y[0] - JAA_Y0) / JAA_CM), 0) // 8 * 8; h, w = (min(-(-int(np.ceil((q - o) / JAA_CM) - a) // n) * n, N - a) for q, o, a, N in ((X[1], JAA_X0, y0, JAA_H), (Y[1], JAA_Y0, x0, JAA_W)))
        self.x0, self.y0 = x0, y0; self.m, self.moni, c, k = mittari, int(moni), mittari.cam, mittari.kuvain; n = self.moni; X = JAA_X0 + JAA_CM * (y0 + (np.arange(h * n) + 0.5) / n); Y = JAA_Y0 + JAA_CM * (x0 + np.arange(w) + 0.5); YY, XX = np.meshgrid(Y, X)
        u, v = (a.reshape(XX.shape).astype(np.float32) for a in kuvapiste(c, XX.ravel(), YY.ravel())); ulkona = ~((u >= 0) & (u <= k.w - 1) & (v >= 0) & (v <= k.h - 1))
        if not ulkona.all():                         # kameran näkymän ulkopuolinen pää pois
            w = min(-(-(int(np.nonzero(~ulkona.all(0))[0].max()) + 9) // 8) * 8, w); u, v, ulkona = u[:, :w].copy(), v[:, :w].copy(), ulkona[:, :w].copy()
        self.koko, self.u, self.v = (h, w), u, v
        self.mx, self.my = (cv2.remap(np.asarray(a, np.float32), u, v, cv2.INTER_LINEAR) for a in (k.mx, k.my)); self.mx[ulkona] = self.my[ulkona] = -1e4; self.tausta = self._pienenna(cv2.remap(c.mode, np.where(ulkona, -1e4, u).astype(np.float32), v, cv2.INTER_LINEAR))

    def _pienenna(self, kuva):
        return cv2.resize(kuva, (kuva.shape[1], kuva.shape[0] // self.moni), interpolation=cv2.INTER_AREA) if self.moni > 1 else kuva

    def kuva(self, ruutu, sl=(slice(None), slice(None))):
        """Jääkuva alkuperäisestä ruudusta. Radan poikki kuva harvenee eniten, joten siinä suunnassa otetaan moni-kertainen määrä näytteitä ja keskiarvo."""
        n, (a, b) = self.moni, sl; a = slice(None if a.start is None else a.start * n, None if a.stop is None else a.stop * n); return self._pienenna(cv2.remap(ruutu, self.mx[a, b], self.my[a, b], cv2.INTER_LINEAR))

    def sallittu(self, alueet=ALUEET):
        a = Alue(self.m); s = a.sallittu(alueet).astype(np.uint8); n = self.moni; return cv2.remap(s, ((self.u[n // 2::n] - a.x0) / a.deci).astype(np.float32), ((self.v[n // 2::n] - a.y0) / a.deci).astype(np.float32), cv2.INTER_NEAREST, borderValue=0) > 0

    def ruudukkoon(self, X, Y):
        return np.atleast_1d((np.asarray(Y, float) - JAA_Y0) / JAA_CM - 0.5 - self.x0), np.atleast_1d((np.asarray(X, float) - JAA_X0) / JAA_CM - 0.5 - self.y0)

    def maahan(self, x, y):
        return JAA_X0 + JAA_CM * (self.y0 + float(y) + 0.5), JAA_Y0 + JAA_CM * (self.x0 + float(x) + 0.5)


class Etsija:
    """Kiven etsintä ruudusta verkolla: etsi(ruutu) -> [(X, Y, p, väri)] maakoordinaateissa (cm), varmin ensin. Yksi olio vain yhteen säikeeseen."""

    def __init__(self, mittari, X=None, Y=None, painot=PAINOT, tarkistaja=None):
        self.net = cv2.dnn.readNetFromONNX(painot); self.tarkistaja = tarkistaja; self.jaa = "jaa" in self.net.getUnconnectedOutLayersNames()      # jääkuvilla opetetun verkon ulostulon nimi (vie.py)
        self.alue = (Jaa if self.jaa else Alue)(mittari, X, Y); self.ok = self.alue.sallittu()
        try:                                         # verkko, joka näkee myös eron taustakuvaan, ei hyväksy kolmea kanavaa
            self.net.setInput(np.zeros((1, 3, 32, 32), np.float32)); self.net.forward(); self.taustalla = False
        except cv2.error:
            self.taustalla = True; self.net = cv2.dnn.readNetFromONNX(painot)

    def etsi(self, ruutu, raja=RAJA, keski=None, koko=(160, 160)):
        """keski = (X, Y): tutkitaan vain koko-kokoinen (harvennettua px) ikkuna sen ympäriltä. Pieni verkko (tarkistaja) hylkää ehdotukset, jotka eivät ole kiviä, ja tarkentaa paikan."""
        a = self.alue; H, W = a.koko; x0 = y0 = 0; h, w = H, W
        if keski is not None:
            h, w = min(koko[0], H), min(koko[1], W); x, y = a.ruudukkoon(*keski); x0, y0 = (int(min(max(round(float(q)) - n // 2, 0), N - n)) // ASKEL * ASKEL for q, n, N in ((x[0], w, W), (y[0], h, H)))
        sl = (slice(y0, y0 + h), slice(x0, x0 + w)); kuva = a.kuva(ruutu, sl); self.net.setInput(syote(kuva, a.tausta[sl] if self.taustalla else None)[None]); out = []
        for x, y, p, c in pura(self.net.forward()[0], raja, erota=6.0 if self.jaa else None):
            x, y = x + x0, y + y0
            if self.ok[min(max(int(round(y)), 0), H - 1), min(max(int(round(x)), 0), W - 1)]:
                X, Y = a.maahan(x, y)
                if self.tarkistaja is not None:
                    p2, X2, Y2 = self.tarkistaja.tarkista(ruutu, X, Y)
                    if p2 < RAJA_PIENI or any(np.hypot(X2 - q[0], Y2 - q[1]) < 8.0 for q in out):
                        continue
                    X, Y, p = X2, Y2, 0.5 * (p + p2)
                out.append((X, Y, p, VARIT[c]))
        return out


IKKUNA = 72                              # pienen verkon ikkuna (px, täysi tarkkuus); verkko tuntee kiven, jonka piste on enintään 18 px ikkunan keskeltä
RAJA_PIENI = 0.3                         # etsintäverkon ehdotus hylätään, kun pienen verkon todennäköisyys on alle tämän
PAINOT_PIENI = os.environ.get("NETTI_TARKISTUSVERKKO_PAINOT") or os.path.join(_KANSIO, "kivitarkistus.onnx")


def tarkistus_kaytossa():
    """Pieni tarkistusverkko käytössä: etsintäverkko on käytössä, ja myös pienen verkon painot ovat kansiossa."""
    return kaytossa() and os.path.exists(PAINOT_PIENI)


class Tarkistaja:
    """Pieni verkko katsoo täystarkkaa 72 x 72 px ikkunaa: onko siinä kivi, ja missä kohdassa. Etsintäverkon ehdotus (esim. pelaajan pää) hylätään, ja kiven paikka saadaan myös silloin, kun tarkka sovitus
    jää epävarmaksi pesän värillisillä renkailla tai kivi on osin peitossa. Yksi olio vain yhteen säikeeseen."""

    def __init__(self, mittari, painot=PAINOT_PIENI):
        self.m = mittari; self.net = cv2.dnn.readNetFromONNX(painot)

    def _aja(self, ruutu, P):
        k = self.m.kuvain; q = [(int(round(u)) - IKKUNA // 2, int(round(v)) - IKKUNA // 2) for u, v in P]; X = []
        for x0, y0 in q:
            jx, jy = np.clip(np.arange(x0, x0 + IKKUNA), 0, k.w - 1), np.clip(np.arange(y0, y0 + IKKUNA), 0, k.h - 1); ix = np.ix_(jy, jx); X.append(((cv2.remap(ruutu, k.mx[ix], k.my[ix], cv2.INTER_LINEAR).astype(np.float32) - 128.0) / 255.0).transpose(2, 0, 1))
        out = []
        for (x0, y0), x in zip(q, X):
            self.net.setInput(np.ascontiguousarray(x)[None]); o = np.asarray(self.net.forward(), float).reshape(3); out.append((1.0 / (1.0 + np.exp(-np.clip(o[0], -30, 30))), x0 + IKKUNA / 2.0 - 0.5 + 10.0 * o[1], y0 + IKKUNA / 2.0 - 0.5 + 10.0 * o[2]))
        return out

    def tarkista(self, ruutu, X, Y):
        """(p, X', Y'): kiven todennäköisyys kohdassa (X, Y) ja kiven paikka (cm). Jos kivi on ikkunan reunalla, katsotaan uudestaan sen kohdalta."""
        u, v = kuvapiste(self.m.cam, X, Y); u, v = float(np.ravel(u)[0]), float(np.ravel(v)[0])
        if not (np.isfinite(u) and np.isfinite(v)):
            return 0.0, float(X), float(Y)
        p, x, y = self._aja(ruutu, [(u, v)])[0]
        if p >= 0.3 and np.hypot(x - u, y - v) > 6.0:
            p, x, y = self._aja(ruutu, [(x, y)])[0]
        a, b = kv.maan_paikka(self.m.cam, x, y, z=Z_KIVI); return float(p), float(a), float(b)
