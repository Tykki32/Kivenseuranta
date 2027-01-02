#!/usr/bin/env python3
"""Pienen tarkistusverkon opetus: täystarkka 72 x 72 px ikkuna -> onko siinä kivi, ja missä kohdassa (JAX).

  python3 opeta_pieni.py --data paketti --ulos tulos --nimi pieni --tunnit 0.3 --testi saarelainen

Kiven paikka on ohjelman tarkasta sovituksesta tai radasta. Ikkuna otetaan satunnaisesti siirrettynä, joten oikea paikka ikkunassa tiedetään aina. Osa kivistä peitetään harjalla, jalalla tai palalla toista kuvaa, ja
verkko oppii kertomaan paikan myös näkyvän osan perusteella. Kielteisiä ovat etsintäverkon väärät ehdotukset (päät, lippikset, kengät) ja satunnaiset kohdat."""
import argparse, json, os, queue, threading, time
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np

IKKUNA, LAHELLA, KAUKANA = 72, 18.0, 32.0                    # px; kivi on "tässä ikkunassa", kun sen piste on enintään LAHELLA keskeltä; yli KAUKANA = ei kiveä
LEV = (16, 24, 32, 48, 64)                                    # konvoluutiot: 3x3, askel 2 neljässä ensimmäisessä -> 5 x 5 ruutua -> 64 -> 3 lukua (kivi, dx, dy)


class Palat:
    def __init__(self, kansiot, testi=()):
        self.raaka, self.missa, self.pelit, self.peli, self.kivet, self.ohi = [], [], [], [], [], []
        for a, k in enumerate(kansiot):
            I = np.load(os.path.join(k, "palat.npz")); n = len(I["palat"])
            if not n:
                self.raaka.append(None); continue
            self.raaka.append(np.memmap(os.path.join(k, "palat.bin"), np.uint8, "r")); al = I["alku"]; self.missa.append(np.column_stack([np.full(n, a), al[:-1], al[1:]])); self.peli += [str(I["pelit"][c]) for c in I["palat"][:, 0]]
            KI = I["kivet"]; KI = KI if KI.shape[1] == 8 else np.insert(KI, 7, 0.0, 1)         # ensimmäisissä paketeissa ei ole kelvollisten pisteiden osuutta: paikkaa ei opeteta niistä
            for L, J in ((self.kivet, KI), (self.ohi, I["ohita"])):
                L += np.split(J[:, 1:], np.searchsorted(J[:, 0], np.arange(1, n)))
        self.missa = np.concatenate(self.missa); t = np.isin(self.peli, list(testi)); self.opetus, self.testi = np.nonzero(~t)[0], np.nonzero(t)[0]

    def kuva(self, i):
        a, b, c = self.missa[i]; return cv2.imdecode(np.asarray(self.raaka[a][b:c]), cv2.IMREAD_COLOR)


def nayte(D, i, r, lisaa=True, ix=None):
    """(ikkuna uint8, y = 1 kivi | 0 ei | -1 ei tiedetä, dx, dy, näkyvä osuus); dx, dy = kiven pisteen etäisyys ikkunan keskeltä (px)"""
    im = D.kuva(i); h, w = im.shape[:2]; K, O = D.kivet[i], D.ohi[i]; s = float(np.exp(r.uniform(np.log(0.8), np.log(1.25)))) if lisaa else 1.0; m = IKKUNA / 2.0
    sis = [k for k in K if 8 <= k[0] < w - 8 and 8 <= k[1] < h - 8]
    if sis and r.random() < 0.65:
        k = sis[r.integers(len(sis))]; cx, cy = k[0] + r.uniform(-LAHELLA, LAHELLA) * 0.7 / s, k[1] + r.uniform(-LAHELLA, LAHELLA) * 0.7 / s
    elif r.random() < 0.6:                                                    # palan keskellä on etsintäverkon ehdotus
        cx, cy = w / 2 + r.normal(0, 6), h / 2 + r.normal(0, 6)
    else:
        cx, cy = r.uniform(12, w - 12), r.uniform(12, h - 12)
    peili = lisaa and r.random() < 0.5; M = np.array([[s, r.normal(0, 0.04) * lisaa], [r.normal(0, 0.04) * lisaa, s]]); M = np.column_stack([M, np.array([m - 0.5, m - 0.5]) - M @ (cx, cy)])
    if peili:
        M[1] *= -1; M[1, 2] += IKKUNA - 1
    x = cv2.warpAffine(im, M, (IKKUNA, IKKUNA), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32); P = [(M @ (k[0], k[1], 1)) - (m - 0.5) for k in K]; e = [float(np.hypot(*p)) for p in P]; y, dx, dy, nak, luo = 0, 0.0, 0.0, 1.0, 1.0
    if e and min(e) <= LAHELLA:
        j = int(np.argmin(e)); y, dx, dy, luo = 1, float(P[j][0]), float(P[j][1]), 1.0 if K[j][4] >= 0.6 and K[j][6] >= 0.35 else 0.0     # renkaiden päällä sovituksen paikka ei ole luotettava: ei opeteta paikkaa
    elif e and min(e) < KAUKANA or any(np.hypot(*((M @ (o[0], o[1], 1)) - (m - 0.5))) < KAUKANA for o in O):
        y = -1
    if lisaa and r.random() < 0.45:                                           # peitto: harjan varsi, jalka tai pala toista kuvaa
        g = np.zeros((IKKUNA, IKKUNA), np.float32); a = r.uniform(0, np.pi); lev = r.choice([r.uniform(3, 7), r.uniform(12, 30)]); c = np.array([m + dx, m + dy]) + r.normal(0, 12, 2); d = np.array([np.cos(a), np.sin(a)]); p, q = c - d * (120 if r.random() < 0.5 else r.uniform(0, 25)), c + d * 120
        cv2.line(g, tuple(int(v) for v in p), tuple(int(v) for v in q), 1.0, int(lev), cv2.LINE_AA); g = cv2.GaussianBlur(g, (3, 3), 0.7)[..., None]
        if r.random() < 0.5:
            t = D.kuva(int(ix[r.integers(len(ix))]) if ix is not None else i); u, v = r.integers(0, t.shape[1] - IKKUNA + 1), r.integers(0, t.shape[0] - IKKUNA + 1); t = t[v:v + IKKUNA, u:u + IKKUNA].astype(np.float32)
        else:
            t = np.ones_like(x) * (r.uniform(10, 60) if r.random() < 0.7 else r.uniform(60, 240)) + r.normal(0, 14, 3)
        yy, xx = np.mgrid[0:IKKUNA, 0:IKKUNA]; z = np.hypot(xx - m - dx, (yy - m - dy)) < 19 * s; nak = 1 - float(g[..., 0][z].mean()); x = x * (1 - g) + t * g
        if y == 1 and nak < 0.3:
            y = -1
    if lisaa:
        x = (x - 128) * np.exp(r.normal(0, 0.15)) + 128 + r.normal(0, 10) + r.normal(0, 5, 3)
        if r.random() < 0.3:
            b = int(r.integers(2, 6)); x = cv2.blur(x, (b, 1) if r.random() < 0.7 else (1, b))
        x = x + r.normal(0, r.uniform(0, 5), x.shape)
    return np.clip(x, 0, 255).round().astype(np.uint8), np.float32([y, dx, dy, luo * nak])


def alusta(siemen):
    r = np.random.default_rng(siemen); P, S, c = {}, {}, 3
    for n, k in enumerate(LEV):
        P[f"c{n}/w"] = r.normal(0, np.sqrt(2 / (9 * c)), (3, 3, c, k)); P[f"c{n}/g"] = np.ones(k); P[f"c{n}/b"] = np.zeros(k); S[f"c{n}/m"] = np.zeros(k); S[f"c{n}/v"] = np.ones(k); c = k
    P["d/w"] = r.normal(0, np.sqrt(2 / (25 * c)), (5, 5, c, 64)); P["d/b"] = np.zeros(64); P["u/w"] = r.normal(0, 0.01, (1, 1, 64, 3)); P["u/b"] = np.zeros(3); return [{k: v.astype(np.float32) for k, v in Q.items()} for Q in (P, S)]


def eteen(P, S, x, opetus=False):
    import jax, jax.numpy as jnp
    con = lambda x, w, s, p: jax.lax.conv_general_dilated(x, w, (s, s), [(p, p)] * 2, dimension_numbers=("NHWC", "HWIO", "NHWC")); uusi = {}; x = (x.astype(jnp.float32) - 128) / 255
    for n in range(len(LEV)):
        x = con(x, P[f"c{n}/w"], 2 if n < 4 else 1, 1)
        if opetus:
            m, v = x.mean((0, 1, 2)), x.var((0, 1, 2)); uusi[f"c{n}/m"], uusi[f"c{n}/v"] = m, v
        else:
            m, v = S[f"c{n}/m"], S[f"c{n}/v"]
        x = jax.nn.relu((x - m) / jnp.sqrt(v + 1e-3) * P[f"c{n}/g"] + P[f"c{n}/b"])
    o = con(jax.nn.relu(con(x, P["d/w"], 1, 0) + P["d/b"]), P["u/w"], 1, 0) + P["u/b"]; return o[:, 0, 0], uusi      # logit, dx / 10, dy / 10


def mittaa(D, P, S, n=6000):
    import jax
    f = jax.jit(lambda x: eteen(P, S, x)[0]); ix = D.testi[np.linspace(0, len(D.testi) - 1, min(n, len(D.testi) * 3)).astype(int)]; q = [nayte(D, int(i), np.random.default_rng(k), False) for k, i in enumerate(ix)]; X, Y = np.stack([a for a, _ in q]), np.stack([b for _, b in q]); o = np.concatenate([np.asarray(f(X[a:a + 250])) for a in range(0, len(X), 250)]); y = Y[:, 0]
    e = np.hypot(10 * o[:, 1] - Y[:, 1], 10 * o[:, 2] - Y[:, 2])[(y == 1) & (o[:, 0] > 0) & (Y[:, 3] > 0)]; return dict(kivia=int((y == 1).sum()), muita=int((y == 0).sum()), kivi_loytyy=round(float((o[y == 1, 0] > 0).mean()), 4), vaaria=round(float((o[y == 0, 0] > 0).mean()), 4), paikkavirhe_px=[round(float(np.percentile(e, v)), 2) for v in (50, 90, 99)] if len(e) else None)


def main():
    ap = argparse.ArgumentParser(); G = ap.add_argument; G("--data", required=True); G("--ulos", required=True); G("--nimi", default="pieni"); G("--tunnit", type=float, default=0.3); G("--B", type=int, default=128); G("--lr", type=float, default=2e-3); G("--testi", default="saarelainen"); G("--siemen", type=int, default=1); a = ap.parse_args(); os.makedirs(a.ulos, exist_ok=True)
    import jax, jax.numpy as jnp
    D = Palat(a.data.split(","), a.testi.split(",")); cv2.setNumThreads(1); print("paloja: opetus", len(D.opetus), "testi", len(D.testi), flush=True); P, S = alusta(a.siemen); O = tuple({k: np.zeros_like(v) for k, v in P.items()} for _ in range(2)); E = dict(P)

    def tappio(P, S, x, Y):
        o, u = eteen(P, S, x, True); y = Y[:, 0]; t = (y >= 0); k = (y == 1).astype(jnp.float32); b = jnp.maximum(o[:, 0], 0) - o[:, 0] * k + jnp.log1p(jnp.exp(-jnp.abs(o[:, 0]))); d = jnp.abs(o[:, 1:] - Y[:, 1:3] / 10); h = jnp.where(d < 0.1, 5 * d ** 2, d - 0.05).sum(1)
        return (b * t).sum() / jnp.maximum(t.sum(), 1) + (h * k * Y[:, 3]).sum() / jnp.maximum(k.sum(), 1), u

    @jax.jit
    def askel(P, S, O, E, x, Y, lr, k):
        (l, u), g = jax.value_and_grad(tappio, has_aux=True)(P, S, x, Y); gn = jnp.sqrt(sum((v ** 2).sum() for v in g.values())); sk = jnp.minimum(1.0, 5.0 / (gn + 1e-9)); m, v = O; m = {q: 0.9 * m[q] + 0.1 * g[q] * sk for q in P}; v = {q: 0.999 * v[q] + 0.001 * (g[q] * sk) ** 2 for q in P}
        P = {q: P[q] - lr * (m[q] / (1 - 0.9 ** k) / (jnp.sqrt(v[q] / (1 - 0.999 ** k)) + 1e-8) + (1e-3 * P[q] if q.endswith("/w") else 0)) for q in P}; d = jnp.minimum(0.998, (1 + k) / (10 + k)); return P, {q: 0.98 * S[q] + 0.02 * u[q] for q in S}, (m, v), {q: d * E[q] + (1 - d) * P[q] for q in P}, l
    jono, ex, r = queue.Queue(8), ThreadPoolExecutor(max(2, os.cpu_count() or 2)), np.random.default_rng(a.siemen)

    def syota():
        while True:
            ix = D.opetus[r.integers(len(D.opetus), size=a.B)]; q = list(ex.map(lambda z: nayte(D, int(z[0]), np.random.default_rng(z[1]), True, D.opetus), zip(ix, r.integers(0, 2 ** 62, a.B)))); jono.put((np.stack([z[0] for z in q]), np.stack([z[1] for z in q])))
    threading.Thread(target=syota, daemon=True).start(); t0, k, L, hist, seur = time.time(), 0, [], [], 0.1
    while (ed := (time.time() - t0) / (3600 * a.tunnit)) < 1:
        x, Y = jono.get(); k += 1; P, S, O, E, l = askel(P, S, O, E, x, Y, a.lr * min(1.0, k / 200) * (0.5 * (1 + np.cos(np.pi * ed)) + 0.01), float(k)); L.append(float(l))
        if ed >= seur:
            seur += 0.3; hist.append(dict(askel=k, tappio=round(float(np.mean(L[-200:])), 4), **(mittaa(D, E, S) if len(D.testi) else {}))); print(time.strftime("%H:%M:%S"), json.dumps(hist[-1], ensure_ascii=False), flush=True)
    hist.append(dict(askel=k, tappio=round(float(np.mean(L[-200:])), 4), **(mittaa(D, E, S) if len(D.testi) else {}))); print(json.dumps(hist[-1], ensure_ascii=False), flush=True); np.savez(f"{a.ulos}/{a.nimi}.npz", **{q: np.asarray(v) for q, v in E.items()}, **{q: np.asarray(v) for q, v in S.items()}); json.dump(hist, open(f"{a.ulos}/{a.nimi}_tulos.json", "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
