#!/usr/bin/env python3
"""Etsintäverkon opetus (JAX, näytönohjain tai prosessori).

  python3 opeta.py --data paketti --ulos tulos --nimi keski --tunnit 1 --testi saarelainen

Verkko oppii yksittäisistä kuvista. Opetuskuviin liitetään lisää kiviä uusiin paikkoihin ja niiden päälle pelaajia muista saman kameran kuvista, jolloin kiven oikea paikka tiedetään myös silloin, kun nykyinen ohjelma ei
löytäisi kiveä. Kohdat, joista ei tiedetä onko niissä kivi, eivät vaikuta opetukseen. Tila tallentuu muutaman minuutin välein, ja sama komento jatkaa keskeytyneestä kohdasta."""
import argparse, json, os, pickle, queue, threading, time
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np

A = 4                                                        # ulostulon askel (px), sama kuin etsintaverkko.ASKEL
KOOT = dict(pieni=(12, 24, 32, 32), keski=(16, 32, 48, 48, 48), iso=(24, 48, 64, 64, 64, 64)); LAAJ = (1, 2, 2, 1)
KH, KW = 256, 192                                            # opetusikkuna (px)


class Aineisto:
    """Yksi tai useampi merkitse.py:n tekemä paketti (kansiot)"""

    def __init__(self, kansiot, testi=()):
        self.raaka, self.pelit, self.puolet, self.tausta, self.sall, self.kivet, self.ohi, K, W = [], [], [], [], [], [], [], [], []
        for a, k in enumerate(kansiot):
            I = np.load(os.path.join(k, "indeksi.npz")); self.raaka.append(np.memmap(os.path.join(k, "kuvat.bin"), np.uint8, "r")); q = I["kuvat"].copy(); n = len(q); q[:, 0] += len(self.pelit); K.append(q); al = I["alku"]; W.append(np.column_stack([np.full(n, a), al[:-1], al[1:]])); nk = len(I["pelit"])
            self.pelit += [str(p) for p in I["pelit"]]; self.puolet += [str(p) for p in I["puolet"]]; self.tausta += [I[f"tausta{i}"] for i in range(nk)]; self.sall += [I[f"sallittu{i}"] for i in range(nk)]
            J = I["kivet"]; J = J if J.shape[1] == 10 else np.insert(J, 7, -1.0, 1); self.kivet += np.split(J[:, 1:], np.searchsorted(J[:, 0], np.arange(1, n))); J = I["ohita"]; self.ohi += np.split(J[:, 1:3], np.searchsorted(J[:, 0], np.arange(1, n)))
        self.kuvat, self.missa = np.concatenate(K), np.concatenate(W); t = np.array([self.pelit[c] in testi for c in self.kuvat[:, 0]]); self.opetus, self.testi = np.nonzero(~t)[0], np.nonzero(t)[0]; self.kam = {c: np.nonzero(self.kuvat[:, 0] == c)[0] for c in range(len(self.pelit))}
        self.hyvat = {c: [(i, q) for i in ix for q, s in enumerate(self.kivet[i]) if s[4] >= 0.8 and s[5] > 5 and s[2] >= 0 and (s[6] >= 0.4 or s[6] < 0)] for c, ix in self.kam.items()}

    def kuva(self, i):
        a, b, c = self.missa[i]; return cv2.imdecode(np.asarray(self.raaka[a][b:c]), cv2.IMREAD_COLOR)

    def etuala(self, im, c):
        """0 ... 1: kuinka selvästi pikseli poikkeaa taustasta (pelaaja, harja tai kivi)"""
        d = np.abs(im.astype(np.int16) - self.tausta[c]).max(2).astype(np.float32); return np.clip((cv2.GaussianBlur(d, (3, 3), 0.7) - 12.0) / 14.0, 0, 1)


def kivialue(x, y, h, w, rx=9.5, ry=9.5):
    yy, xx = np.mgrid[0:h, 0:w]; return np.clip((1.0 - np.hypot((xx - x + 1.5) / rx, (yy - y) / ry)) * 5 + 0.5, 0, 1).astype(np.float32)


def nayte(D, i, r, lisaa=True):
    """Yksi opetuskuva -> (kuva, tausta) uint8-liukuluvut, tavoite (KH/A, KW/A, 5): lämpö, dx, dy, väri, paino, paikka"""
    c = int(D.kuvat[i, 0]); im = D.kuva(i).astype(np.float32); t = D.tausta[c].astype(np.float32); h, w = im.shape[:2]; # neljäs luku: paikan luotettavuus. Tarkka sovitus voi olla renkaiden päällä 5-10 cm pielessä (vähän kelvollisia pikseleitä), joten paikka opitaan luotettavista sovituksista ja liitetyistä kivistä
    kivet = [list(k[:3]) + [1.0 if k[4] >= 0.6 and k[6] >= 0.35 else 0.05] for k in D.kivet[i]]; ohi = [tuple(o) for o in D.ohi[i]]; sall = D.sall[c].copy()
    if lisaa and D.hyvat[c] and r.random() < 0.6:                                   # kiviä uusiin paikkoihin (samalle etäisyydelle kamerasta, jolloin koko on oikea)
        for _ in range(r.integers(1, 4)):
            j, q = D.hyvat[c][r.integers(len(D.hyvat[c]))]; s = D.kivet[j][q]; sx, sy = s[0], s[1]; dx, dy = int(r.integers(-22, 23)), int(r.integers(-h // 2, h // 2)); x, y = sx + dx, sy + dy
            if not (12 <= x < w - 12 and 12 <= y < h - 12 and 14 <= sx < w - 14 and 14 <= sy < h - 14) or not sall[int(y), int(x)] or any(np.hypot(x - k[0], y - k[1]) < 17 for k in kivet):
                continue
            g = D.kuva(j); a = D.etuala(g, c) * kivialue(sx, sy, h, w); a = np.roll(a, (dy, dx), (0, 1))[..., None]; u = np.roll(g, (dy, dx), (0, 1)).astype(np.float32); im = im * (1 - a) + u * a; kivet.append([x, y, s[2], 1.0 if s[6] >= 0.4 else 0.05]); ohi = [o for o in ohi if np.hypot(o[0] - x, o[1] - y) > 12]
    if lisaa and r.random() < 0.55:                                                 # pelaajia toisesta saman kameran kuvasta kivien päälle
        j = int(D.kam[c][r.integers(len(D.kam[c]))]); g = D.kuva(j); a = D.etuala(g, c)
        for k in D.kivet[j]:
            a *= 1 - kivialue(k[0], k[1], h, w, 13, 13)
        a[~D.sall[c]] = 0; yy, xx = np.nonzero(a > 0.6)
        if len(xx) > 60:
            if kivet and r.random() < 0.8:                                          # siirretään niin, että pelaajan jokin kohta osuu kiven lähelle
                k = kivet[r.integers(len(kivet))]; q = r.integers(len(xx)); dx, dy = int(np.clip(k[0] + r.normal(0, 7) - xx[q], -40, 40)), int(k[1] + r.normal(0, 7) - yy[q])
            else:
                dx, dy = int(r.integers(-20, 21)), int(r.integers(-60, 61))
            M = np.float32([[1, 0, dx], [0, 1, dy]]); a = cv2.warpAffine(a, M, (w, h)); g = cv2.warpAffine(g, M, (w, h)).astype(np.float32); u = []
            for k in kivet:
                z = kivialue(k[0], k[1], h, w, 8.5, 8.5); nak = 1 - float((z * a).sum() / max(z.sum(), 1e-6)); (u if nak > 0.3 else ohi).append([k[0], k[1], k[2], k[3]] if nak > 0.3 else (k[0], k[1]))
            kivet = u; ohi += [(o[0] + dx, o[1] + dy) for o in D.ohi[j] if all(np.hypot(o[0] + dx - k[0], o[1] + dy - k[1]) > 10 for k in kivet)]; im = im * (1 - a[..., None]) + g * a[..., None]
    s = float(np.exp(r.uniform(np.log(0.8), np.log(1.25)))) if lisaa else 1.0; vino = float(r.normal(0, 0.03)) if lisaa else 0.0; sxx, syy = s * float(np.exp(r.normal(0, 0.05))), s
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
    if lisaa:                                                                       # valotus, sävy, sumennus, kohina; tausta muuttuu erikseen vain vähän (kuten videossa)
        g, o = np.exp(r.normal(0, 0.14)), r.normal(0, 9) + r.normal(0, 4, 3); im, t = (im - 128) * g + 128 + o, (t - 128) * g + 128 + o; t = t * np.exp(r.normal(0, 0.02)) + r.normal(0, 2.5) + r.normal(0, 1.2, 3)
        if r.random() < 0.2:
            b = int(r.integers(2, 5)); im = cv2.blur(im, (b, 1) if r.random() < 0.7 else (1, b))
        if r.random() < 0.06:
            t = im * 0 + np.median(im, (0, 1)) + r.normal(0, 6, 3)                  # ilman kunnon taustakuvaa: kivi pitää tunnistaa myös pelkästä kuvasta
        im = im + r.normal(0, r.uniform(0, 4), im.shape)
    H, L = KH // A, KW // A; gy, gx = np.mgrid[0:H, 0:L]; Y = np.zeros((H, L, 6), np.float32); Y[..., 3] = -1; Y[..., 4] = cv2.erode(m, np.ones((5, 5), np.uint8))[A // 2::A, A // 2::A]; pa = lambda x, y: (M @ (x, y, 1) + 0.5) / A - 0.5
    for o in ohi:
        x, y = pa(*o[:2]); Y[..., 4][np.hypot(gx - x, gy - y) < 3.2 * s] = 0
    for k in kivet:
        x, y = pa(k[0], k[1]); d = np.hypot(gx - x, gy - y); g = np.exp(-d ** 2 / (2 * (0.9 * s) ** 2)); g[g < 0.02] = 0; n = d < 1.05
        if not (-0.5 <= x < L - 0.5 and -0.5 <= y < H - 0.5):
            Y[..., 4][d < 3] = 0; continue
        Y[..., 4][d < 2.6 * s] = 1; Y[..., 0] = np.maximum(Y[..., 0], g); l = n & ((Y[..., 5] == 0) | (d < np.hypot(Y[..., 1], Y[..., 2]))); Y[l, 1], Y[l, 2], Y[l, 3], Y[l, 5] = (x - gx)[l], (y - gy)[l], k[2], 0.3 * k[3]
        i_, j_ = int(round(y)), int(round(x)); Y[i_, j_, 0] = 1; Y[i_, j_, 5] = k[3]
    return np.clip(im, 0, 255), np.clip(t, 0, 255), Y


# ---- verkko: 3x3-konvoluutioita, normalisointi sulautetaan painoihin tallennettaessa (vie.py), joten ohjelmassa ajetaan vain konvoluutiot ja ReLU ----
def alusta(koko, siemen, tausta):
    r = np.random.default_rng(siemen); P, S, c = {}, {}, 6 if tausta else 3
    for n, k in enumerate(KOOT[koko]):
        P[f"c{n}/w"] = r.normal(0, np.sqrt(2 / (9 * c)), (3, 3, c, k)); P[f"c{n}/g"] = np.ones(k); P[f"c{n}/b"] = np.zeros(k); S[f"c{n}/m"] = np.zeros(k); S[f"c{n}/v"] = np.ones(k); c = k
    P["u/w"] = r.normal(0, 0.01, (1, 1, c, 6)); P["u/b"] = np.array([-4.0, 0, 0, 0, 0, 0]); return [{k: v.astype(np.float32) for k, v in Q.items()} for Q in (P, S)]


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
    return con(x, P["u/w"], 1, 1) + P["u/b"], uusi


def kanavat(P, im, t, xp=np):
    """Verkon syöte: kuva, ja 6-kanavaisella verkolla lisäksi ero taustakuvaan (sama kuin etsintaverkko.syote)"""
    x = (im - 128) / 255; return xp.concatenate([x, (im - t) / 255], -1) if P["c0/w"].shape[2] == 6 else x


def tappio(P, S, x, Y):
    import jax, jax.numpy as jnp
    o, u = eteen(P, S, x, True); z = o[..., 0]; p = jnp.clip(jax.nn.sigmoid(z), 1e-6, 1 - 1e-6); h, w, n = Y[..., 0], Y[..., 4], Y[..., 5]; pos = (h >= 0.999).astype(jnp.float32); N = jnp.maximum(pos.sum(), 1.0)
    L1 = -((1 - p) ** 2 * jax.nn.log_sigmoid(z) * pos).sum() / N - ((1 - h) ** 4 * p ** 2 * jax.nn.log_sigmoid(-z) * w * (1 - pos)).sum() / N; L2 = (jnp.abs(o[..., 1:3] - Y[..., 1:3]).sum(-1) * n).sum() / jnp.maximum(n.sum(), 1.0)
    v = Y[..., 3].astype(jnp.int32); q = (v >= 0) * (n > 0); L3 = -(jnp.take_along_axis(jax.nn.log_softmax(o[..., 3:6]), jnp.maximum(v, 0)[..., None], -1)[..., 0] * q).sum() / jnp.maximum(q.sum(), 1.0); return L1 + L2 + 0.3 * L3, (u, jnp.stack([L1, L2, L3]))


def mittaa(D, ix, P, S, raja=0.3, kuvia=1500, et=3.5):
    """Testikuvat kokonaisina: osuus kivistä, jotka löytyvät (et px:n päästä), ja väärät löydöt kuvaa kohden. Kivet jaetaan näkyvyyden mukaan."""
    import jax
    f = jax.jit(lambda P, S, x: eteen(P, S, x)[0]); ix = ix[np.linspace(0, len(ix) - 1, min(kuvia, len(ix))).astype(int)]; R = {k: [0, 0] for k in ("selvä", "osin peitossa", "liikkuva")}; vaarat, E, vv = 0, [], [0, 0]; RA = {q: [0, 0, 0] for q in (0.15, 0.3, 0.5, 0.7)}; PE = {}
    for i in ix:
        c = int(D.kuvat[i, 0]); im, t = D.kuva(i).astype(np.float32), D.tausta[c].astype(np.float32); o = np.asarray(f(P, S, kanavat(P, im, t)[None]))[0]; p = 1 / (1 + np.exp(-o[..., 0])); H = (p >= cv2.dilate(p, np.ones((3, 3), np.uint8))) & (p >= 0.1); a, b = np.nonzero(H)
        x, y = (b + 0.5 + o[a, b, 1]) * A - 0.5, (a + 0.5 + o[a, b, 2]) * A - 0.5; pp = p[a, b]; K, O = D.kivet[i], D.ohi[i]; sal = D.sall[c][np.clip(y.round().astype(int), 0, im.shape[0] - 1), np.clip(x.round().astype(int), 0, im.shape[1] - 1)]
        for q in RA:
            s = pp >= q
            for k in K:
                e = np.hypot(x - k[0], y - k[1]); ok = bool((s & (e < et)).any()); RA[q][0] += ok; RA[q][1] += 1
                if q == raja:
                    g = PE.setdefault(D.pelit[c], [0, 0]); g[0] += ok; g[1] += 1
                    for nimi in ["selvä" if k[4] >= 0.7 else "osin peitossa"] + (["liikkuva"] if k[3] else []):
                        R[nimi][0] += ok; R[nimi][1] += 1
                    if ok:
                        j = int(np.argmin(np.where(s, e, 99))); E.append(e[j]); vv[0] += k[2] < 0 or int(np.argmax(o[a[j], b[j], 3:6])) == int(k[2]); vv[1] += 1
            for j in np.nonzero(s & sal)[0]:
                RA[q][2] += not any(np.hypot(x[j] - k[0], y[j] - k[1]) < 7 for k in K) and not any(np.hypot(x[j] - k[0], y[j] - k[1]) < 11 for k in O)
    n = len(ix); return dict(kuvia=n, **{k: round(a / max(b, 1), 4) for k, (a, b) in R.items()}, maarat={k: b for k, (a, b) in R.items()}, peleittain={k: round(a / b, 4) for k, (a, b) in PE.items()}, virhe_px=round(float(np.median(E)), 2) if E else None, vari=round(vv[0] / max(vv[1], 1), 4), rajat={str(q): dict(loytyy=round(a / max(b, 1), 4), vaaria_kuvassa=round(v / n, 4)) for q, (a, b, v) in RA.items()})


def main():
    ap = argparse.ArgumentParser(); G = ap.add_argument; G("--data", required=True, help="paketti tai useampi pilkulla erotettuna"); G("--ulos", required=True); G("--nimi", default="keski"); G("--koko", default="keski", choices=KOOT); G("--tunnit", type=float, default=1.0); G("--askelia", type=int, default=40000); G("--B", type=int, default=32); G("--lr", type=float, default=2e-3)
    G("--testi", default="saarelainen"); G("--siemen", type=int, default=1); G("--tausta", type=int, default=0, help="1 = verkko näkee myös eron taustakuvaan"); G("--alku", default=""); G("--valein", type=float, default=5.0, help="tallennus ja mittaus (min)"); a = ap.parse_args(); os.makedirs(a.ulos, exist_ok=True); import jax, jax.numpy as jnp
    lokit = open(f"{a.ulos}/{a.nimi}_loki.txt", "a"); loki = lambda *x: (print(time.strftime("%H:%M:%S"), *x, flush=True), lokit.write(" ".join(map(str, x)) + "\n"), lokit.flush()); D = Aineisto(a.data.split(","), a.testi.split(","))
    loki("laite", jax.devices()[0].device_kind, "| opetuskuvia", len(D.opetus), "testikuvia", len(D.testi), "| kiviä", sum(len(k) for k in D.kivet), "| pelit", sorted(set(D.pelit)), "testi", a.testi, "| taustakuva", a.tausta); P, S = alusta(a.koko, a.siemen, a.tausta); tila = f"{a.ulos}/{a.nimi}_tila.pkl"; k0, kaytetty, hist = 0, 0.0, []
    if a.alku:
        q = np.load(a.alku); P = {k: q[k] for k in P}; S = {k: q[k] for k in S}
    O = ({k: np.zeros_like(v) for k, v in P.items()}, {k: np.zeros_like(v) for k, v in P.items()}); E = dict(P)
    if os.path.exists(tila):
        P, S, O, E, k0, kaytetty, hist = pickle.load(open(tila, "rb")); loki("jatketaan askeleesta", k0, "| käytetty", round(kaytetty / 60, 1), "min")
    w = np.array([{0: 1.0, 1: 0.7, 2: 0.4, 3: 1.0}[int(s)] * (1.0 if len(D.kivet[i]) else 0.5) for i, s in zip(D.opetus, D.kuvat[D.opetus, 2])]); cdf = np.cumsum(w / w.sum())

    @jax.jit
    def askel(P, S, O, E, x, t, Y, lr, k):
        x, t = x.astype(jnp.float32), t.astype(jnp.float32); X = kanavat(P, x, t, jnp); (l, (u, osat)), g = jax.value_and_grad(tappio, has_aux=True)(P, S, X, Y); gn = jnp.sqrt(sum((v ** 2).sum() for v in g.values())); sk = jnp.minimum(1.0, 5.0 / (gn + 1e-9)); m, v = O
        m = {q: 0.9 * m[q] + 0.1 * g[q] * sk for q in P}; v = {q: 0.999 * v[q] + 0.001 * (g[q] * sk) ** 2 for q in P}; P = {q: P[q] - lr * (m[q] / (1 - 0.9 ** k) / (jnp.sqrt(v[q] / (1 - 0.999 ** k)) + 1e-8) + (1e-4 * P[q] if q.endswith("/w") else 0)) for q in P}
        d = jnp.minimum(0.998, (1 + k) / (10 + k)); return P, {q: 0.98 * S[q] + 0.02 * u[q] for q in S}, (m, v), {q: d * E[q] + (1 - d) * P[q] for q in P}, l, osat
    jono, seis = queue.Queue(8), threading.Event(); ex = ThreadPoolExecutor(max(2, os.cpu_count() or 2)); cv2.setNumThreads(1); sr = np.random.default_rng(a.siemen + 1000 + k0)

    def syota():
        while not seis.is_set():
            ix = D.opetus[np.minimum(np.searchsorted(cdf, sr.random(a.B)), len(D.opetus) - 1)]; q = list(ex.map(lambda z: nayte(D, int(z[0]), np.random.default_rng(z[1])), zip(ix, sr.integers(0, 2 ** 62, a.B)))); e = [np.stack([z[j] for z in q]) for j in range(3)]; e = [e[0].round().astype(np.uint8), e[1].round().astype(np.uint8), e[2]]
            while not seis.is_set():
                try:
                    jono.put(e, timeout=1); break
                except queue.Full:
                    pass
    threading.Thread(target=syota, daemon=True).start(); t0 = t1 = time.time(); k = k0; ka = np.zeros(3); nka = 0; yht = a.tunnit * 3600

    def talleta():
        nonlocal ka, nka
        Pn, Sn, En = ({q: np.asarray(v) for q, v in Q.items()} for Q in (P, S, E)); np.savez(f"{a.ulos}/{a.nimi}.npz", **En, **Sn); r = mittaa(D, D.testi, En, Sn) if len(D.testi) else {}; r.update(askel=k, minuutit=round((kaytetty + time.time() - t0) / 60, 1), tappiot=[round(float(x), 4) for x in ka / max(nka, 1)]); hist.append(r); loki(json.dumps(r, ensure_ascii=False)); ka = np.zeros(3); nka = 0
        pickle.dump((Pn, Sn, jax.tree_util.tree_map(np.asarray, O), En, k, kaytetty + time.time() - t0, hist), open(tila + ".uusi", "wb")); os.replace(tila + ".uusi", tila); json.dump(hist, open(f"{a.ulos}/{a.nimi}_tulos.json", "w"), ensure_ascii=False)
    while k < a.askelia and kaytetty + time.time() - t0 < yht:
        x, t, Y = jono.get(); ed = max(k / a.askelia, (kaytetty + time.time() - t0) / yht); lr = a.lr * min(1.0, (k + 1) / 300) * (0.5 * (1 + np.cos(np.pi * min(ed, 1.0))) + 0.01); k += 1; P, S, O, E, l, osat = askel(P, S, O, E, x, t, Y, lr, float(k)); ka += np.asarray(osat); nka += 1
        if k in (50, 200, 500):
            loki(f"askel {k}: tappiot {np.round(ka / nka, 3)}, {(time.time() - t0) / (k - k0):.3f} s/askel, jonossa {jono.qsize()}")
        if time.time() - t1 > 60 * a.valein:
            talleta(); t1 = time.time()
    talleta(); seis.set(); loki("VALMIS")


if __name__ == "__main__":
    main()
