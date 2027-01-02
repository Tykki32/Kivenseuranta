#!/usr/bin/env python3
"""Merkinnät etsintäverkolle: keraa.py:n tiedostot -> opetuspaketti (kuvat.bin, indeksi.npz).

  python tools/etsintaverkko_opetus/merkitse.py data/*.pkl --ulos paketti

Kivi merkitään, kun todisteet riittävät: tarkka sovitus löytää graniittirungon, ja lisäksi kiven väri, "kivi / ei kivi" -verkko tai rata ovat samaa mieltä. Paikallaan olevat kivet tunnistetaan siitä,
että sama kohta toistuu kuvissa. Epävarmat kohdat (esimerkiksi kokonaan harjaajan takana oleva kivi) jätetään opetuksessa huomiotta: niistä ei palkita eikä rangaista."""
import argparse, collections, json, os, pickle, sys, zipfile
APP = os.environ.get("KIVI_APP", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, APP)
import cv2, numpy as np
import etsintaverkko as ev, netti_seuranta as ns

LIIKE_CM = 20.0            # ehdokas on seurattu kivi, kun se on enintään näin kaukana radasta
PAIKKA_CM = 9.0            # paikallaan oleva kivi: havainnot enintään näin kaukana toisistaan
TAUKO_S = 150.0            # paikallaan olevan kiven havaintojen suurin väli


def paikka(r):
    return r[2] or r[3]


class Rata:
    """Seuratun kiven rata: tarkat paikat, lyhyet aukot täytetään sileällä käyrällä."""

    def __init__(self, rata, vari, kauko):
        q = [(r[0], *paikka(r), r[5] or 0.0, r[6] or 0.0) for r in rata if paikka(r)]; self.vari, self.kauko = vari, kauko; self.P = np.array(sorted(q), float).reshape(-1, 5); self.F = self.P[:, 0]

    def kohdassa(self, f):
        """(X, Y, peitto | None, nopeus cm/ruutu, kelvolliset) tai None. peitto = None: paikka on aukossa ja se on laskettu molemmin puolin olevista paikoista."""
        if len(self.F) < 6 or not self.F[0] <= f <= self.F[-1]:
            return None
        i = int(np.searchsorted(self.F, f)); j = np.nonzero(np.abs(self.F - f) <= 24)[0]; ed = self.F[self.F <= f]; se = self.F[self.F >= f]
        if len(j) < 5 or not len(ed) or not len(se) or se[0] - ed[-1] > 40:
            return None
        t = self.F[j] - f; a = 2 if len(j) >= 9 and np.ptp(t) > 20 else 1; x = np.median(self.P[j, 1]) if np.ptp(t) == 0 else np.polyval(cx := np.polyfit(t, self.P[j, 1], a), 0.0); cy = np.polyfit(t, self.P[j, 2], a); y = np.polyval(cy, 0.0)
        if np.median(np.abs(self.P[j, 2] - np.polyval(cy, t))) > 6.0:
            return None
        v = float(np.hypot(cx[-2], cy[-2]))
        if i < len(self.F) and self.F[i] == f and np.hypot(self.P[i, 1] - x, self.P[i, 2] - y) < 10.0:
            return float(self.P[i, 1]), float(self.P[i, 2]), float(self.P[i, 3]), v, float(self.P[i, 4])
        return float(x), float(y), None, v, 0.0


def pala(im, al, X, Y, s=8):
    """Kiven kohta kuvasta (17 x 17 px) tai None, jos se on kuvan reunalla"""
    x, y = al.ruudukkoon(X, Y); x, y = int(round(float(x[0]))) - 1, int(round(float(y[0]))); h, w = im.shape[:2]; return im[y - s:y + s + 1, x - s:x + s + 1].astype(np.float32) if s <= x < w - s and s <= y < h - s else None


YMP = (np.hypot(*np.mgrid[-8:9, -8:9]) <= 7.5)[..., None]


def ero(a, b):
    return float((np.abs(a - b - np.median(a - b, (0, 1))) * YMP).sum() / (3 * YMP.sum()))


def merkitse(D, al, T=None, kasin=None):
    """[(näyte, kivet [(X, Y, väri | -1, liikkuu, peitto, z, kelvolliset)], ohita [(X, Y)])]: yhden tiedoston merkinnät. kasin: {(kuva, X, Y): "kivi" | "ohi" | "ei"} silmin katsotut ehdotukset."""
    kasin = kasin or {}
    fps = D["fps"]; R = {p: [Rata(h["rata"], h["vari"], False) for h in D["H"] if h["puoli"] == p] + [Rata(k["rata"], k["vari"], True) for k in D["K"] if k["puoli"] == p] for p in ("vasen", "oikea")}; out, ehka = [], {}
    for p in R:                                                               # radan "kivi / ei kivi": mediaani kuvista, joissa radan kohdalla on ehdokas
        for r in R[p]:
            z = []
            for s in D["S"]:
                k = r.kohdassa(s["f"]) if s["puoli"] == p else None; l = [c["z"] for c in s["ehd"] if k and c["B"] and np.hypot(c["B"][0] - k[0], c["B"][1] - k[1]) <= 10.0]; z += [max(l)] if l else []
            r.z = float(np.median(z)) if z else None
    for i, s in enumerate(D["S"]):
        kivet, ohi = [], []; E = s["ehd"]; vk = [(c["X"], c["Y"], ev.VARIT.index(c["vari"])) for c in E if c["vari"]]
        def vari(X, Y):
            q = sorted((np.hypot(X - a, Y - b), v) for a, b, v in vk); return q[0][1] if q and q[0][0] <= 13.0 else -1
        for r in R[s["puoli"]]:
            k = r.kohdassa(s["f"])
            if k is None:
                continue
            l = [c for c in E if c["B"] and np.hypot(c["B"][0] - k[0], c["B"][1] - k[1]) <= 10.0]; z = max((c["z"] for c in l), default=None)
            if r.z is not None and r.z < 0 and (z is None or z < 3):           # koko rata on "ei kivi": seuranta on tarttunut esimerkiksi raitapaitaan
                ohi.append((k[0], k[1])); continue
            if k[2] is not None and k[2] >= 0.35 and (z is None or z > -4):
                kivet.append((k[0], k[1], ev.VARIT.index(r.vari), k[3] > 0.3, k[2], 0.0 if z is None else z, k[4]))
            else:
                l = [c for c in E if c["B"] and np.hypot(c["B"][0] - k[0], c["B"][1] - k[1]) <= LIIKE_CM and c["peitto"] >= 0.3]
                c = max(l, key=lambda c: c["peitto"], default=None); (kivet.append((*c["B"], ev.VARIT.index(r.vari), k[3] > 0.3, c["peitto"], c["z"], c["kelv"])) if c else ohi.append((k[0], k[1])))
        for c in sorted(E, key=lambda c: -(c.get("peitto") or 0)):
            if c["B"] is None:
                continue
            X, Y = c["B"]; p, z, v, d = c["peitto"], c["z"], vari(X, Y), np.hypot(X - c["X"], Y - c["Y"])
            if any(np.hypot(X - q[0], Y - q[1]) < 16.0 for q in kivet) or d > 22.0:
                continue
            if c["rms"] <= 0.3 and ((v >= 0 and (p >= 0.6 and z > -4 or p >= 0.45 and z > 3 or p >= 0.33 and z > 9)) or (v < 0 and p >= 0.7 and z > 1)):
                kivet.append((X, Y, v, False, p, z, c["kelv"]))
            elif p >= 0.4 or z > 0 and p >= 0.25 or z > 4:
                ohi.append((X, Y))
        for c in T[i] if T else ():                                            # etsintäverkon ehdotukset, jotka tarkista.py on tarkistanut täystarkasta kuvasta
            X, Y, z = c["X"], c["Y"], c["z"]; runko = c["B"] is not None and c["peitto"] >= 0.7 and c["rms"] <= 0.3 and np.hypot(X - c["B"][0], Y - c["B"][1]) <= 12.0
            if any(np.hypot(X - q[0], Y - q[1]) < 16.0 for q in kivet):
                continue
            q = kasin.get((i, round(X, 1), round(Y, 1)))
            if q:                                                             # silmin katsottu kuvapala ratkaisee
                if q == "kivi":
                    kivet.append((X, Y, ev.VARIT.index(c["vari"]), False, 0.6, max(z, 0.0), 0.0))
                elif q == "ohi":
                    ohi.append((X, Y))
                else:                                                         # ei kiveä: muutkaan säännöt eivät jätä kohtaa auki
                    ohi = [o for o in ohi if np.hypot(o[0] - X, o[1] - Y) > 14.0]
                ehka.setdefault(s["puoli"], []).append((i, X, Y, ev.VARIT.index(c["vari"]), c["peitto"], z, q)); continue
            if c["p"] >= 0.4 and z >= 7.5 or c["p"] >= 0.35 and runko and z > 0.0:      # pään ääriviiva voi sopia rungoksi, mutta silloin z on negatiivinen
                kivet.append((*(c["B"] if runko else (X, Y)), ev.VARIT.index(c["vari"]), False, max(c["peitto"], 0.6), max(z, 0.0), c["kelv"] if runko else 0.0))
            else:                                                             # ei päätetä: säännöllä "pieni z ja peitto = ei kivi" joka kymmenes oli oikea kivi
                ohi.append((X, Y)); ehka.setdefault(s["puoli"], []).append((i, X, Y, ev.VARIT.index(c["vari"]), c["peitto"], z, None))
        out.append([s, kivet, ohi])
    for p, L in ehka.items():                                                 # epävarma ehdotus, joka pysyy pitkään täsmälleen samassa paikassa, on kivi (ihminen liikkuu)
        while L:
            r = [q for q in L if np.hypot(q[1] - L[0][1], q[2] - L[0][2]) <= 5.0]; L = [q for q in L if q not in r]; f = [D["S"][q[0]]["f"] for q in r]
            H = [q for q in r if q[6]]; pysyy = len(r) >= 8 and max(f) - min(f) >= 40 * fps and sum(1 for q in H if q[6] == "kivi") >= 0.5 * len(H)
            for i, X, Y, v, pt, z, q in r:                                    # silmin todettu kivi on samassa paikassa myös lähikuvissa (20 s)
                if q is None and (pysyy or any(h[6] == "kivi" and abs(D["S"][h[0]]["f"] - D["S"][i]["f"]) <= 20 * fps for h in H)):
                    if not any(np.hypot(X - k[0], Y - k[1]) < 16.0 for k in out[i][1]):
                        out[i][1].append((X, Y, v, False, 0.6, max(z, 0.0), 0.0))
    for p in ("vasen", "oikea"):                                              # paikallaan olevat kivet: sama kohta eri kuvissa
        T = [o for o in out if o[0]["puoli"] == p]; ry = []
        for o in T:
            for k in o[1]:
                if k[3]:
                    continue
                g = next((g for g in ry if np.hypot(g["X"] - k[0], g["Y"] - k[1]) <= PAIKKA_CM and o[0]["f"] - g["f1"] <= TAUKO_S * fps), None)
                if g is None:
                    ry.append(dict(X=k[0], Y=k[1], f0=o[0]["f"], f1=o[0]["f"], n=1, v=collections.Counter([k[2]]), k=[k[6]]))
                elif o[0]["f"] != g["f1"]:
                    g["n"] += 1; g["f1"] = o[0]["f"]; g["v"][k[2]] += 1; g["k"].append(k[6]); w = 1.0 / min(g["n"], 15); g["X"] += w * (k[0] - g["X"]); g["Y"] += w * (k[1] - g["Y"])
        kuvat = {}; kuva = lambda o: kuvat.setdefault(id(o), cv2.imdecode(np.frombuffer(o[0]["jpg"], np.uint8), 1)); tau = al[p].tausta
        for g in ry:
            g["vari"] = next((a for a, b in g["v"].most_common() if a >= 0), -1); g["malli"] = []
        for o in T:
            f = o[0]["f"]; uusi = []
            for k in o[1]:                                                    # yksittäinen havainto ilman rataa, väriä tai toistoa on epävarma
                g = next((g for g in ry if np.hypot(g["X"] - k[0], g["Y"] - k[1]) <= PAIKKA_CM and g["f0"] <= f <= g["f1"]), None)
                if k[3] or g is None or g["n"] >= 3 or k[2] >= 0 and (k[4] >= 0.6 or k[5] > 9):
                    uusi.append((*k[:2], g["vari"] if k[2] < 0 and g else k[2], *k[3:]))
                    if g and g["n"] >= 2 and not k[3]:
                        q = pala(kuva(o), al[p], g["X"], g["Y"]); g["malli"] += [(f, q)] if q is not None else []
                else:
                    o[2].append(k[:2])
            o[1] = uusi
        for o in T:                                                           # sama kivi samassa paikassa muissa kuvissa, joissa ohjelma ei löydä sitä: näyttääkö kohta samalta?
            f = o[0]["f"]
            for g in ry:
                if g["n"] < 2 or not g["f0"] - 15 * fps <= f <= g["f1"] + 15 * fps or any(np.hypot(g["X"] - k[0], g["Y"] - k[1]) < 20.0 for k in o[1]):
                    continue
                q = pala(kuva(o), al[p], g["X"], g["Y"]); sis = g["f0"] < f < g["f1"]
                if q is None or not g["malli"]:
                    o[2] += [(g["X"], g["Y"])] if sis else []; continue
                m = sorted(g["malli"], key=lambda m: abs(m[0] - f))[:3]; e = min(ero(q, a) for _, a in m); t = pala(tau, al[p], g["X"], g["Y"]); et = ero(q, t)
                if e < 9.0 and et > 1.8 * e and et > 12.0:
                    o[1].append((g["X"], g["Y"], g["vari"], False, 0.65, 5.0, float(np.median(g["k"]))))
                elif sis and g["n"] >= 3 or e < 0.8 * et and et > 10.0:
                    o[2].append((g["X"], g["Y"]))                             # joku on kiven edessä, tai kivi on vasta tulossa tai juuri lähdössä
            o[2] = [q for q in o[2] if not any(np.hypot(q[0] - k[0], q[1] - k[1]) < 14.0 for k in o[1])]
    for p in R:                                                               # kivi näkyy jo hetken ennen kuin ohjelma alkaa seurata sitä: kohta auki, jos muuta merkintää ei ole
        for r in R[p]:
            j = r.F <= r.F[0] + fps if len(r.F) else np.zeros(0, bool)
            if not r.kauko or j.sum() < 6 or np.ptp(r.F[j]) < 0.3 * fps:
                continue
            cx, cy = (np.polyfit(r.F[j] - r.F[0], r.P[j, n], 1) for n in (1, 2))
            for s, kivet, ohi in out:
                t = s["f"] - r.F[0]
                if s["puoli"] == p and -1.5 * fps <= t < 0:
                    X, Y = float(np.polyval(cx, t)), float(np.polyval(cy, t))
                    if not any(np.hypot(X - k[0], Y - k[1]) < 30.0 for k in kivet):
                        ohi.append((X, Y))
    for o in out:                                                             # kaksi kiveä ei mahdu alle 29 cm:n päähän toisistaan: lähekkäisistä merkinnöistä jää luotettavin
        L = []
        for k in sorted(o[1], key=lambda k: -(k[4] + 0.02 * min(k[5], 15.0))):
            if all(np.hypot(k[0] - q[0], k[1] - q[1]) >= 23.0 for q in L):
                L.append(k)
        o[1] = L
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("tiedostot", nargs="+"); ap.add_argument("--kasin", help="silmin katsotut ehdotukset (json: {tiedosto: [[kuva, X, Y, kivi | ohi | ei], ...]})"); ap.add_argument("--ulos", required=True); ap.add_argument("--zip", help="tee myös jaettavat zip-tiedostot: polun alku, esim. kivihaku_hyvinkaa"); ap.add_argument("--harvenna", type=float, default=1.0, help="hackin puolen kuvista mukaan näin suuri osa"); ap.add_argument("--testi", default="", help="testipelit pilkulla erotettuna: näistä mukaan enintään --testikuvia"); ap.add_argument("--testikuvia", type=int, default=1500); a = ap.parse_args(); os.makedirs(a.ulos, exist_ok=True); KASIN = json.load(open(a.kasin)) if a.kasin else {}
    A, kam, I, KI, OH, pit, alku = {}, {}, [], [], [], 0, [0]; PA, PK, PO, pala_alku = [], [], [], [0]; g2 = open(os.path.join(a.ulos, "palat.bin"), "wb"); r = np.random.default_rng(5); testi = [t for t in a.testi.split(",") if t]; tt = [t for t in a.tiedostot if os.path.basename(t).rsplit("_", 1)[0] in testi and not t.endswith((".verkko.pkl", ".palat.pkl"))]; tosuus = min(1.0, a.testikuvia / max(880 * len(tt), 1))
    with open(os.path.join(a.ulos, "kuvat.bin"), "wb") as g:
        for t in sorted(t for t in a.tiedostot if not t.endswith((".verkko.pkl", ".palat.pkl"))):
            D = pickle.load(open(t, "rb")); kid = {}; tv = t[:-4] + ".verkko.pkl"; T = pickle.load(open(tv, "rb")) if os.path.exists(tv) else None
            for p in ("vasen", "oikea"):
                av = (D["nimi"], p)
                if av not in A:
                    al = ev.Alue(ns.Mittari(D["kansio"], p, runko=False)) if os.path.isdir(D["kansio"]) else None; A[av] = (al, len(kam)); kam[av] = (al.tausta, al.sallittu())
                kid[p] = A[av]
            R = merkitse(D, {p: kid[p][0] for p in kid}, T, {tuple(q[:3]): q[3] for q in KASIN.get(os.path.basename(t)[:-4], ())}); tp = t[:-4] + ".palat.pkl"
            katsottu = {q[0] for q in KASIN.get(os.path.basename(t)[:-4], ())}
            for nro, (s, kivet, ohi) in enumerate(R):
                if D["nimi"] in testi:
                    if r.random() > tosuus:
                        continue
                elif s["syy"] in ("liike", "lepo") and nro not in katsottu and r.random() > a.harvenna:
                    continue
                al, n = kid[s["puoli"]]; i = len(I); I.append((n, s["f"], ("kauko", "liike", "lepo", "muu").index(s["syy"]))); pit += g.write(s["jpg"]); alku.append(pit)
                for L, M in ((kivet, KI), (ohi, OH)):
                    for k in L:
                        x, y = al.ruudukkoon(k[0], k[1]); M.append((i, float(x[0]), float(y[0]), *(k[2:] if L is kivet else ()), float(k[0]), float(k[1])))
            for i, x0, y0, jpg in pickle.load(open(tp, "rb")) if os.path.exists(tp) else ():       # täystarkat palat: samat merkinnät palan pikseleinä
                s, kivet, ohi = R[i]; al, n = kid[s["puoli"]]; q = len(PA); PA.append((n, s["f"], x0, y0)); pala_alku.append(pala_alku[-1] + g2.write(jpg))
                for L, M in ((kivet, PK), (ohi, PO)):
                    for k in L:
                        u, v = ev.kuvapiste(al.m.cam, k[0], k[1]); x, y = float(u[0]) - x0, float(v[0]) - y0
                        if -30 <= x < 158 and -30 <= y < 158:
                            M.append((q, x, y, *(k[2:] if L is kivet else ())))
            print(os.path.basename(t), "kuvia", len(I), "kiviä", len(KI), "ohitettavia", len(OH), "paloja", len(PA), flush=True)
    np.savez_compressed(os.path.join(a.ulos, "indeksi.npz"), alku=np.array(alku, np.int64), kuvat=np.array(I, np.int64), kivet=np.array(KI, np.float32), ohita=np.array(OH, np.float32).reshape(-1, 5), pelit=np.array([k[0] for k in kam]), puolet=np.array([k[1] for k in kam]),
                        **{f"tausta{i}": v[0] for i, v in enumerate(kam.values())}, **{f"sallittu{i}": v[1] for i, v in enumerate(kam.values())})
    g2.close(); np.savez_compressed(os.path.join(a.ulos, "palat.npz"), alku=np.array(pala_alku, np.int64), palat=np.array(PA, np.int64).reshape(-1, 4), kivet=np.array(PK, np.float32).reshape(-1, 8), ohita=np.array(PO, np.float32).reshape(-1, 3), pelit=np.array([k[0] for k in kam]))
    if a.zip:                                                                 # kuvat noin 180 Mt:n osina ja osat.txt; JPEG ei pakkaudu, joten vain talletus
        with open(os.path.join(a.ulos, "kuvat.bin"), "rb") as f:
            n = 0
            while (b := f.read(180_000_000)):
                n += 1
                with zipfile.ZipFile(f"{a.zip}_{n:02d}.zip", "w", zipfile.ZIP_STORED) as z:
                    z.writestr(f"kuvat_{n:02d}.bin", b)
                    if n == 1:
                        z.write(os.path.join(a.ulos, "indeksi.npz"), "indeksi.npz")
        with zipfile.ZipFile(f"{a.zip}_palat.zip", "w", zipfile.ZIP_STORED) as z:
            for b in ("palat.bin", "palat.npz"):
                z.write(os.path.join(a.ulos, b), b)
        print("zip-tiedostoja", n, "| kuvia yhteensä", pit // 1_000_000, "Mt")


if __name__ == "__main__":
    main()
