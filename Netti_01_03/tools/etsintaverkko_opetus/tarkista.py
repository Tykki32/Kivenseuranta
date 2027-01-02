#!/usr/bin/env python3
"""Toinen kierros: opetettu etsintäverkko ehdottaa kiviä kerätyistä kuvista, ja täystarkasta videosta tarkistetaan, onko ehdotus kivi.

  python tools/etsintaverkko_opetus/tarkista.py peli.mp4 data/peli_00700.pkl --verkko kuva.onnx [--kansio kalibrointi]

Tulos data/peli_00700.verkko.pkl: jokaiselle kuvalle verkon löydöt (X, Y, p), tarkka sovitus (B, peitto, rms) ja "kivi / ei kivi" -verkon luku z. merkitse.py lukee tiedoston, jos se on olemassa.
Lisäksi data/peli_00700.palat.pkl: täystarkat kuvapalat (PALA x PALA px) ehdotusten ympäriltä pienemmän, kiven tarkistavan ja paikantavan verkon opetusta varten.
Näin aineistoon tulevat kivet, joita nykyinen ohjelma ei löydä, ja verkon omat erehdykset (päät, lippikset, harjat) opetetaan kohtina, joissa ei ole kiveä."""
import argparse, os, pickle, sys, time
APP = os.environ.get("KIVI_APP", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, APP)
import cv2, numpy as np
import etsintaverkko as ev, kierreverkko, kulmaverkko as ku, netti_live as nl, netti_seuranta as ns

PALA, PALA_VALI, PALOJA = 128, 3, 6                                # palan koko (px, täysi tarkkuus), joka kolmas kuva, enintään näin monta palaa kuvasta


def palat(m, kuva, i, T):
    """Kuvan i ehdotusten ympäriltä oikaistusta täystarkasta kuvasta [(i, x0, y0, JPEG)]"""
    out = []; h, w = kuva.shape[:2]
    for c in sorted(T, key=lambda c: -c["p"])[:PALOJA]:
        u, v = ev.kuvapiste(m.cam, c["X"], c["Y"]); x0, y0 = int(round(float(u[0]))) - PALA // 2, int(round(float(v[0]))) - PALA // 2; x0, y0 = min(max(x0, 0), w - PALA), min(max(y0, 0), h - PALA)
        out.append((i, x0, y0, cv2.imencode(".jpg", kuva[y0:y0 + PALA, x0:x0 + PALA], [cv2.IMWRITE_JPEG_QUALITY, 91, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])[1].tobytes()))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("video"); ap.add_argument("tiedosto"); ap.add_argument("--verkko", required=True); ap.add_argument("--kansio"); ap.add_argument("--raja", type=float, default=0.25); a = ap.parse_args(); cv2.setNumThreads(1); t0 = time.time()
    D = pickle.load(open(a.tiedosto, "rb")); M = {p: ns.Mittari(a.kansio or D["kansio"], p) for p in ("vasen", "oikea")}; al = {p: ev.Alue(m) for p, m in M.items()}; sal = {p: v.sallittu() for p, v in al.items()}; net = cv2.dnn.readNetFromONNX(a.verkko); V = ku.lataa(kierreverkko.PAINOT_KIVI); T, haku, L2 = {}, {}, []
    for i, s in enumerate(D["S"]):
        im = cv2.imdecode(np.frombuffer(s["jpg"], np.uint8), 1); net.setInput(ev.syote(im)[None]); L = [q for q in ev.pura(net.forward()[0], a.raja, enintaan=30) if sal[s["puoli"]][min(max(int(round(q[1])), 0), im.shape[0] - 1), min(max(int(round(q[0])), 0), im.shape[1] - 1)]]; T[i] = []
        for x, y, p, c in L:
            X, Y = al[s["puoli"]].maahan(x, y); T[i].append(dict(X=float(X), Y=float(Y), p=p, vari=ev.VARIT[c], B=None, peitto=0.0, rms=9.0, kelv=0.0))
        for c in T[i]:                                                        # nykyinen haku on jo tutkinut saman kohdan: tulos sieltä
            e = next((e for e in s["ehd"] if e["B"] and e["peitto"] >= 0.6 and e["z"] > 0 and np.hypot(e["B"][0] - c["X"], e["B"][1] - c["Y"]) < 10), None)
            if e:
                c.update(B=e["B"], peitto=e["peitto"], rms=e["rms"], kelv=e["kelv"], z=e["z"])
        if any("z" not in c for c in T[i]) or L and i % PALA_VALI == 0:
            haku.setdefault(s["f"], []).append(i)
    fps = D["fps"]; F = sorted(haku); l = nl.Lahde(tiedosto=a.video, alku_s=max(0.0, F[0] / fps - 1.0), loppu_s=F[-1] / fps + 1.0) if F else None
    for f, r in l.ruudut() if l else ():
        for i in haku.pop(f, ()):
            m = M[D["S"][i]["puoli"]]; kuva = m.cam.muunna(r); K = []
            U = [c for c in T[i] if "z" not in c]
            for c in U:
                s = m.tarkka(r, c["X"], c["Y"])
                if s is not None and "virhe" not in s:
                    c.update(B=(float(s["X"]), float(s["Y"])), peitto=float(s.get("peitto", 0)), rms=float(s["rms"]), kelv=float(s["kelvolliset"]))
                K.append(kierreverkko.leike(m.cam, c["X"], c["Y"], kuva, 0, 0)[0])
            for c, z in zip(U, ku.kivi_luku(V, np.array(K, np.uint8)) if U else ()):
                c["z"] = float(z)
            if i % PALA_VALI == 0:
                L2 += palat(m, kuva, i, T[i])
        if not haku:
            break
    pickle.dump(L2, open(a.tiedosto[:-4] + ".palat.pkl", "wb"), protocol=4); ulos = a.tiedosto[:-4] + ".verkko.pkl"; pickle.dump(T, open(ulos + ".osa", "wb"), protocol=4); os.replace(ulos + ".osa", ulos); print(f"{os.path.basename(ulos)}: {sum(map(len, T.values()))} löytöä, {len(L2)} palaa, {len(F)} kuvaa, puuttui {len(haku)}, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
