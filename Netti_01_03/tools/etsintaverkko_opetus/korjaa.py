#!/usr/bin/env python3
"""Silmin katsotut merkinnät valmiiseen opetuspakettiin: kuvia ei tarvitse kerätä eikä siirtää uudestaan, vain pieni korjaustiedosto.

  python korjaa.py paketti korjaukset.json [lisää.json ...]

Korjaukset: [[peli, puoli, ruutu, x, y, "kivi" | "ei" | "auki"], ...], x ja y paketin harvennetun kuvan pikseleinä. kivi = tässä on kivi, ei = tässä ei ole kiveä, auki = ei tiedetä (ei vaikuta opetukseen).
Muuttaa paketin tiedostoja indeksi.npz ja palat.npz. Alkuperäiset säilyvät nimellä *_alku.npz, ja korjaukset tehdään aina niistä, joten ajon voi toistaa."""
import json, os, shutil, sys
import numpy as np

DECI, SAMA = 3, 4.5                      # harvennus (px), näin lähellä (harvennettuja px) napautus ja merkintä tarkoittavat samaa kiveä; kahden vierekkäisen kiven väli on pienimmillään noin 3,5 px


def _muuta(kivet, ohi, nro, P, r):
    """Rivit, joiden 1. sarake on nro: kivet (nro, x, y, väri, liikkuu, peitto, z, kelv ...), ohi (nro, x, y ...). P = [(x, y, laji)]. Palauttaa uudet rivit."""
    K = [k for k in kivet]; O = [o for o in ohi]; d = lambda q, x, y: np.hypot(q[1] - x, q[2] - y)
    for x, y, t in sorted(P, key=lambda p: ("ei", "auki", "kivi").index(p[2])):        # "kivi" viimeisenä, jotta viereisen kohdan "ei" ei poista sitä
        O = [o for o in O if d(o, x, y) > r]; l = min(K, key=lambda k: d(k, x, y), default=None)
        if t != "kivi":
            K = [k for k in K if d(k, x, y) > r]; O += [np.r_[nro, x, y, np.full(ohi.shape[1] - 3, np.nan)]] if t == "auki" else []
        elif l is None or d(l, x, y) > r:                                     # paikka on vain suunnilleen: kelvollisten osuus 0, joten tarkkaa paikkaa ei opeteta tästä
            K.append(np.r_[nro, x, y, -1.0, 0.0, 0.7, 15.0, 0.0, np.full(kivet.shape[1] - 8, np.nan)])
    return K, O


def _tee(polku, avaimet, rivit, r, siirto):
    alku = polku[:-4] + "_alku.npz"
    if not os.path.exists(alku):
        shutil.copyfile(polku, alku)
    d = dict(np.load(alku)); ryhmat = {}; KI, OH = d["kivet"], d["ohita"]
    for a, x, y, t in rivit:
        for nro in avaimet.get(a, ()):
            p = siirto(nro, x, y)
            if p is not None:
                ryhmat.setdefault(nro, []).append((*p, t))
    m, h = np.isin(KI[:, 0], list(ryhmat)), np.isin(OH[:, 0], list(ryhmat)); K, O = [KI[~m]], [OH[~h]]
    for nro, P in ryhmat.items():
        a, b = _muuta(KI[KI[:, 0] == nro], OH[OH[:, 0] == nro], nro, P, r); K += [np.array(a, np.float32)] if a else []; O += [np.array(b, np.float32)] if b else []
    K, O = np.concatenate(K), np.concatenate(O); d["kivet"], d["ohita"] = K[np.argsort(K[:, 0], kind="stable")], O[np.argsort(O[:, 0], kind="stable")]
    np.savez_compressed(polku + ".uusi.npz", **d); os.replace(polku + ".uusi.npz", polku); return len(ryhmat), len(d["kivet"]) - len(KI), len(d["ohita"]) - len(OH)


def korjaa(paketti, L):
    """Tekee korjaukset L pakettiin. Muiden pakettien pelit ohitetaan. Palauttaa käytettyjen korjausten määrän."""
    p = os.path.join(paketti, "indeksi.npz"); d = np.load(p); nimi = list(zip(map(str, d["pelit"]), map(str, d["puolet"]))); A = {}
    for i, (c, f, _) in enumerate(d["kuvat"]):
        A.setdefault((*nimi[c], int(f)), []).append(i)
    R = [((q[0], q[1], int(q[2])), float(q[3]), float(q[4]), q[5]) for q in L if (q[0], q[1]) in nimi]; n = sum(q[0] in A for q in R); s = _tee(p, A, R, SAMA, lambda i, x, y: (x, y)); print(f"{paketti}: korjauksia {n}, kuvia {s[0]}, kiviä {s[1]:+d}, avoimia {s[2]:+d}")
    p = os.path.join(paketti, "palat.npz")
    if os.path.exists(p):
        q = np.load(p); Q = q["palat"]; B = {}
        for i, (c, f, _, _) in enumerate(Q):
            B.setdefault((*nimi[c], int(f)), []).append(i)
        siirto = lambda i, x, y: (x * DECI - Q[i, 2], y * DECI - Q[i, 3]) if -30 <= x * DECI - Q[i, 2] < 158 and -30 <= y * DECI - Q[i, 3] < 158 else None
        s = _tee(p, B, R, SAMA * DECI, siirto); print(f"  lähikuvia {s[0]}, kiviä {s[1]:+d}, avoimia {s[2]:+d}")
    return n


if __name__ == "__main__":
    L = [q for f in sys.argv[2:] for q in json.load(open(f))]; korjaa(sys.argv[1], L)
