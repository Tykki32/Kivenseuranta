#!/usr/bin/env python3
"""Toinen kierros: opetettu etsintäverkko ehdottaa kiviä kerätyistä kuvista, ja täystarkasta videosta tarkistetaan, onko ehdotus kivi.

  python tools/etsintaverkko_opetus/tarkista.py peli.mp4 data/peli_00700.pkl --verkko kuva.onnx [--kansio kalibrointi]

Tulos data/peli_00700.verkko.pkl: jokaiselle kuvalle verkon löydöt (X, Y, p), tarkka sovitus (B, peitto, rms) ja "kivi / ei kivi" -verkon luku z. merkitse.py lukee tiedoston, jos se on olemassa.
Näin aineistoon tulevat kivet, joita nykyinen ohjelma ei löydä, ja verkon omat erehdykset (päät, lippikset, harjat) opetetaan kohtina, joissa ei ole kiveä."""
import argparse, os, pickle, sys, time
APP = os.environ.get("KIVI_APP", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, APP)
import cv2, numpy as np
import etsintaverkko as ev, kierreverkko, kulmaverkko as ku, netti_live as nl, netti_seuranta as ns


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("video"); ap.add_argument("tiedosto"); ap.add_argument("--verkko", required=True); ap.add_argument("--kansio"); ap.add_argument("--raja", type=float, default=0.25); a = ap.parse_args(); cv2.setNumThreads(1); t0 = time.time()
    D = pickle.load(open(a.tiedosto, "rb")); M = {p: ns.Mittari(a.kansio or D["kansio"], p) for p in ("vasen", "oikea")}; al = {p: ev.Alue(m) for p, m in M.items()}; sal = {p: v.sallittu() for p, v in al.items()}; net = cv2.dnn.readNetFromONNX(a.verkko); V = ku.lataa(kierreverkko.PAINOT_KIVI); T, haku = {}, {}
    for i, s in enumerate(D["S"]):
        im = cv2.imdecode(np.frombuffer(s["jpg"], np.uint8), 1); net.setInput(ev.syote(im)[None]); L = [q for q in ev.pura(net.forward()[0], a.raja, enintaan=30) if sal[s["puoli"]][min(max(int(round(q[1])), 0), im.shape[0] - 1), min(max(int(round(q[0])), 0), im.shape[1] - 1)]]; T[i] = []
        for x, y, p, c in L:
            X, Y = al[s["puoli"]].maahan(x, y); T[i].append(dict(X=float(X), Y=float(Y), p=p, vari=ev.VARIT[c], B=None, peitto=0.0, rms=9.0, kelv=0.0))
        for c in T[i]:                                                        # nykyinen haku on jo tutkinut saman kohdan: tulos sieltä
            e = next((e for e in s["ehd"] if e["B"] and e["peitto"] >= 0.6 and e["z"] > 0 and np.hypot(e["B"][0] - c["X"], e["B"][1] - c["Y"]) < 10), None)
            if e:
                c.update(B=e["B"], peitto=e["peitto"], rms=e["rms"], kelv=e["kelv"], z=e["z"])
        if any("z" not in c for c in T[i]):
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
            for c, z in zip(U, ku.kivi_luku(V, np.array(K, np.uint8))):
                c["z"] = float(z)
        if not haku:
            break
    ulos = a.tiedosto[:-4] + ".verkko.pkl"; pickle.dump(T, open(ulos + ".osa", "wb"), protocol=4); os.replace(ulos + ".osa", ulos); print(f"{os.path.basename(ulos)}: {sum(map(len, T.values()))} löytöä, {len(F)} kuvaa, puuttui {len(haku)}, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
