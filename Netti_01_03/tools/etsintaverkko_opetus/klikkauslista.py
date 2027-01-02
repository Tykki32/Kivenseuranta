#!/usr/bin/env python3
"""Klikkauslista: kuvapalat, joista ihminen kertoo napauttamalla, missä kivi on vai onko sitä ollenkaan. Mukaan otetaan kohdat, joissa opetettu verkko on epävarma tai eri mieltä merkintöjen kanssa.

  python klikkauslista.py tee paketti [paketti ...] --iso kuva.onnx --pieni pieni.onnx --ulos lista --tunnus k1 [--n 240] [--katsottu korjaukset.json ...]
  python klikkauslista.py lue lista/avain.json vastaukset.json --ulos korjaukset_k1.json

paketti = purettu opetuspaketti (indeksi.npz, kuvat.bin, palat.npz, palat.bin), joten videota ei tarvita. tee kirjoittaa kansioon lista/sivu kuvat.json ja kuva-arkit kuvat/sNN.jpg (6 x 6 palaa, palan sivu SIVU px täyttä tarkkuutta)
ja sen viereen avain.json:n, joka kertoo, mistä kuvasta pala on. lue muuttaa vastaukset {tunnus: {t: kivi | ei | ehka, x, y}} korjauksiksi, jotka korjaa.py vie opetuspakettiin."""
import argparse, glob, json, os, sys
APP = os.environ.get("KIVI_APP", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path[:0] = [APP, os.path.dirname(os.path.abspath(__file__))]
import cv2, numpy as np
import etsintaverkko as ev
from korjaa import SAMA

SIVU, RUUTUJA, PALA, D = 192, 6, 128, ev.DECI        # näytettävän palan sivu (px, täysi tarkkuus), paloja arkin rivillä, palat.bin:n palan sivu, harvennus


def sigm(a):
    return float(1.0 / (1.0 + np.exp(-np.clip(a, -30, 30))))


def kuvana(raaka, alku, i):
    return cv2.imdecode(np.asarray(raaka[alku[i]:alku[i + 1]]), 1)


def pieni_p(net, pala, u, v):
    """Pienen verkon todennäköisyys palan kohdassa (u, v), tai None, jos ikkuna ei mahdu palaan."""
    a = ev.IKKUNA; x, y = int(round(u)) - a // 2, int(round(v)) - a // 2
    if min(x, y) < 0 or max(x, y) + a > PALA:
        return None
    net.setInput(np.ascontiguousarray(((pala[y:y + a, x:x + a].astype(np.float32) - 128.0) / 255.0).transpose(2, 0, 1))[None]); return sigm(np.asarray(net.forward()).reshape(3)[0])


def kiinnostavuus(tila, p):
    """Kuinka paljon ihmisen vastaus auttaa: suurin, kun verkko ja merkintä ovat eri mieltä tai verkko ei osaa päättää. None = ei kysytä."""
    if tila == "kivi":
        return 1.5 - p if p < 0.5 else None
    if tila == "ei":
        return 0.6 + p if p >= 0.35 else None
    return 1.0 - abs(p - 0.5) if p >= 0.15 else None


def ehdokkaat(k, iso, pieni, katsottu):
    I, Q = np.load(os.path.join(k, "indeksi.npz")), np.load(os.path.join(k, "palat.npz")); R, RP = (np.memmap(os.path.join(k, n), np.uint8, "r") for n in ("kuvat.bin", "palat.bin")); nimi = list(zip(map(str, I["pelit"]), map(str, I["puolet"]))); out, P = [], {}
    KU, KI, OH, al, pal = I["kuvat"], I["kivet"], I["ohita"], I["alku"], Q["alku"]; KI, OH = (np.split(J[:, 1:3], np.searchsorted(J[:, 0], np.arange(1, len(KU)))) for J in (KI, OH))
    for j, (c, f, x0, y0) in enumerate(Q["palat"]):
        P.setdefault((int(c), int(f)), []).append((int(x0), int(y0), j))
    for i, (c, f, _) in enumerate(KU):
        L = P.get((int(c), int(f)))
        if not L:
            continue
        im = kuvana(R, al, i); sal = I[f"sallittu{c}"]; iso.setInput(ev.syote(im)[None]); H = [(x, y, p) for x, y, p, _ in ev.pura(iso.forward()[0], 0.15, enintaan=30) if sal[min(max(int(round(y)), 0), sal.shape[0] - 1), min(max(int(round(x)), 0), sal.shape[1] - 1)]]
        H += [(float(x), float(y), 0.05) for x, y in KI[i] if all(np.hypot(x - h[0], y - h[1]) > 5.0 for h in H)]                                     # merkitty kivi, jota verkko ei löydä
        for x, y, p in H:
            if any(np.hypot(x - a, y - b) < SAMA for a, b in katsottu.get((*nimi[c], int(f)), ())):
                continue
            l = min(L, key=lambda l: np.hypot(D * x - l[0] - PALA / 2, D * y - l[1] - PALA / 2)); p2 = pieni_p(pieni, kuvana(RP, pal, l[2]), D * x - l[0], D * y - l[1])
            if p2 is None:
                continue
            d = lambda J: float(np.hypot(J[:, 0] - x, J[:, 1] - y).min()) if len(J) else 1e9; tila = "kivi" if d(KI[i]) < SAMA else "auki" if d(OH[i]) < SAMA else "ei"; e = kiinnostavuus(tila, 0.5 * (p + p2))
            if e is not None:
                out.append(dict(peli=nimi[c][0], puoli=nimi[c][1], f=int(f), x=round(float(x), 2), y=round(float(y), 2), iso=round(float(p), 3), pieni=round(p2, 3), tila=tila, e=float(e), _k=k, _i=i, _p=L))
    return out


def valitse(C, n, fps=30.0):
    """Kiinnostavimmat, mutta samaa kohtaa enintään kerran minuutissa ja kaikista peleistä tasaisesti."""
    out, maara = [], {}; raja = 2.0 * n / max(len({c["peli"] for c in C}), 1)
    for c in sorted(C, key=lambda c: -c["e"]):
        if maara.get(c["peli"], 0) >= raja or any(q["peli"] == c["peli"] and q["puoli"] == c["puoli"] and np.hypot(q["x"] - c["x"], q["y"] - c["y"]) < 8.0 and abs(q["f"] - c["f"]) < 60 * fps for q in out):
            continue
        out.append(c); maara[c["peli"]] = maara.get(c["peli"], 0) + 1
        if len(out) >= n:
            break
    return out


def kuvapala(c, auki={}):
    """SIVU x SIVU px pala ehdotuksen ympäriltä: harvennettu kuva suurennettuna, ja päälle täystarkat palat."""
    k = c["_k"]
    if k not in auki:
        auki[k] = (*(np.memmap(os.path.join(k, n), np.uint8, "r") for n in ("kuvat.bin", "palat.bin")), np.load(os.path.join(k, "indeksi.npz"))["alku"], np.load(os.path.join(k, "palat.npz"))["alku"])
    R, RP, al, pal = auki[k]; u, v = D * c["x"], D * c["y"]; x0, y0 = int(round(u)) - SIVU // 2, int(round(v)) - SIVU // 2
    g = cv2.warpAffine(kuvana(R, al, c["_i"]), np.array([[1.0 / D, 0, x0 / D], [0, 1.0 / D, y0 / D]]), (SIVU, SIVU), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT)
    for px, py, j in sorted(c["_p"], key=lambda q: -np.hypot(q[0] + PALA / 2 - u, q[1] + PALA / 2 - v)):
        a0, b0, a1, b1 = max(px, x0), max(py, y0), min(px + PALA, x0 + SIVU), min(py + PALA, y0 + SIVU)
        if a1 > a0 and b1 > b0:
            g[b0 - y0:b1 - y0, a0 - x0:a1 - x0] = kuvana(RP, pal, j)[b0 - py:b1 - py, a0 - px:a1 - px]
    return g, x0, y0


def lue_json(L):
    return [q for f in L or () for q in json.load(open(f))]


def tee(a):
    iso, pieni = (cv2.dnn.readNetFromONNX(os.path.abspath(q)) for q in (a.iso, a.pieni)); katsottu, C = {}, []
    for q in lue_json(a.katsottu):
        katsottu.setdefault((q[0], q[1], int(q[2])), []).append(q[3:5])
    for k in a.tiedostot:
        c = ehdokkaat(k, iso, pieni, katsottu); C += c; print(f"{k}: {len(c)} epävarmaa", {q: sum(x["tila"] == q for x in c) for q in ("kivi", "auki", "ei")}, flush=True)
    V = valitse(C, a.n); S = os.path.join(a.ulos, "sivu"); os.makedirs(S + "/kuvat", exist_ok=True); avain, rivit, nn = {}, [], RUUTUJA ** 2
    for q in glob.glob(S + "/kuvat/s*.jpg"):
        os.remove(q)
    for k in range(0, len(V), nn):
        arkki = np.zeros((RUUTUJA * SIVU, RUUTUJA * SIVU, 3), np.uint8)
        for n, c in enumerate(V[k:k + nn]):
            g, x0, y0 = kuvapala(c); r, s = divmod(n, RUUTUJA); arkki[r * SIVU:(r + 1) * SIVU, s * SIVU:(s + 1) * SIVU] = g; nimi = f"{a.tunnus}_{k + n:04d}"; rivit.append(dict(id=nimi, s=k // nn, i=n))
            avain[nimi] = {**{q: w for q, w in c.items() if q[0] != "_" and q != "e"}, "x0": x0, "y0": y0}
        cv2.imwrite(f"{S}/kuvat/s{k // nn:02d}.jpg", arkki, [cv2.IMWRITE_JPEG_QUALITY, 88])
    open(S + "/kuvat.json", "w").write("[\n" + ",\n".join(json.dumps(r) for r in rivit) + "\n]\n"); json.dump(avain, open(os.path.join(a.ulos, "avain.json"), "w"), indent=0, ensure_ascii=False); print(f"{len(C)} ehdokasta, listalla {len(V)}", {q: sum(x["tila"] == q for x in V) for q in ("kivi", "auki", "ei")})


def lue(a):
    avain, V, out = json.load(open(a.tiedostot[0])), json.load(open(a.tiedostot[1])), []
    for nimi, v in sorted(V.items()):
        c = avain.get(nimi)
        if c is None or v.get("t") not in ("kivi", "ei", "ehka"):
            continue
        k = (c["peli"], c["puoli"], c["f"]); x, y = c["x"], c["y"]
        if v["t"] == "kivi":
            x2, y2 = (c["x0"] + v["x"] * SIVU) / D, (c["y0"] + v["y"] * SIVU) / D
            if np.hypot(x2 - x, y2 - y) <= SAMA:                               # ehdotus oli oikea: verkon paikka on tarkempi kuin napautus
                out.append([*k, x, y, "kivi"]); continue
            out.append([*k, round(x2, 2), round(y2, 2), "kivi"])               # lähin kivi on muualla: ehdotuksen kohdassa ei ole kiveä
        out.append([*k, x, y, "auki" if v["t"] == "ehka" else "ei"])           # jos ihminenkään ei osaa sanoa, kohta ei vaikuta opetukseen
    json.dump(out, open(a.ulos, "w"), indent=0); print({t: sum(q[5] == t for q in out) for t in ("kivi", "ei", "auki")})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("tyo", choices=("tee", "lue")); ap.add_argument("tiedostot", nargs="+"); ap.add_argument("--iso"); ap.add_argument("--pieni"); ap.add_argument("--katsottu", nargs="*", help="jo katsotut kohdat (sama muoto kuin korjauksissa): niitä ei kysytä uudestaan"); ap.add_argument("--ulos", required=True); ap.add_argument("--tunnus", default="k1"); ap.add_argument("--n", type=int, default=240)
    a = ap.parse_args(); (tee if a.tyo == "tee" else lue)(a)
