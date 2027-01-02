"""Mitattu vai laskettu: CSV:n lahdesarakkeet, jaan hidastuvuus hog-viivalta hog-viivalle, pelaajatilaston ja matkan tarkistuksen uudet sarakkeet: python tools/testaa_mitattu_laskettu.py"""
import contextlib
import csv
import io
import os
import sys
import tempfile
import types

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
import numpy as np

import matkan_tarkistus as mt
import netti_live as nl
import netti_seuranta as ns
import pelaajatilasto as pt
import yhteenveto as yv

VIRHEITA = []
FPS = 30.0


def tarkista(nimi, ehto, lisa=""):
    print(("ok    " if ehto else "VIRHE ") + nimi + (f"  ({lisa})" if lisa and not ehto else ""), flush=True)
    if not ehto:
        VIRHEITA.append(nimi)


def heitto(v1=2.0, a=0.068, T=None, lahde="B-rata", kauko=True):
    """Heitto, jonka nopeus heittopaan hog-viivalla on v1 ja jaan hidastuvuus a; T = ylitysten vali, jos se ei ole jaan mukainen."""
    D = (ns.ETAISYYS_CM - 2.0 * ns.HOG_KESKI_CM) / 100.0
    v2 = np.sqrt(v1 ** 2 - 2 * a * D)
    h = ns.Heitto(1, "vasen", "keltainen", 0, (0.0, -330.0))
    h.f_alku, h.f_loppu, h.tila, h.kivi_nro, h.hog1_f = 100, 400, "valmis", 1, 350.0
    h.viivat = dict(nopeus_hog1=v1, nopeus_jalkeen=v1 + 0.03, irr_Y=450.0)
    if kauko:
        h.hog2_f = h.hog1_f + FPS * ((v1 - v2) / a if T is None else T)
        h.kauko = dict(tila="pysahtyi", f_pys=h.hog2_f + 300, X_pys=0.0, Y_pys=0.0, f_hog2=h.hog2_f, hog2_lahde=lahde, v_hog_cm_s=100.0 * v2, X_hog2=0.0)
        h.kulku = ns.heiton_kulku(h, FPS)
    return h


def testaa_hidastuvuus():
    print("jaan hidastuvuus hog-viivalta hog-viivalle")
    for a in (0.055, 0.068, 0.085):
        x = ns.hog_hog_hidastuvuus(heitto(a=a), FPS)
        tarkista(f"jaa {a:.3f} m/s2: mitattu {x if x is None else round(x, 4)}", x is not None and abs(x - a) < 5e-4)
    tarkista("poltettu kivi, ekstrapoloitu ylitys ja puuttuva kaukopaa: tyhja", all(ns.hog_hog_hidastuvuus(h, FPS) is None for h in (heitto(T=22.0), heitto(lahde="ekstrapolointi"), heitto(kauko=False))))


def testaa_kello():
    print("miettimisaika: mitattu vai arvio")
    an = ns.Analyysi.__new__(ns.Analyysi)
    an.fps, an.heitot, an.viim_f = FPS, [], 1e9
    an.mukana, an.kivi_liikkeessa = (lambda h: True), (lambda h, f: False)

    def lisaa(tunnus, f_alku, tviiva, tila=None, ulos=None):
        an.heitot.append(types.SimpleNamespace(tunnus=tunnus, f_alku=f_alku, puoli="vasen", vari=("keltainen", "punainen")[tunnus % 2], tila="valmis", lopullinen=True, tviiva_f=lambda: tviiva,
                                               kauko=None if tila is None else dict(tila=tila, f_pys=f_alku + 700.0, f_ulos=ulos)))
    an.malli_pysahtyi_f = lambda h: h.f_alku + 720.0
    lisaa(1, 0, 100.0, "pysahtyi")
    lisaa(2, 1000, 1100.0, "hukassa")                # edellinen mitattu, oma T-viiva mitattu
    lisaa(3, 2000, 2100.0, "hukassa", 2650.0)         # edellinen hukattu: arvio
    lisaa(4, 3000, None, None)                        # edellinen ulkona pelista (mitattu), oma T-viiva arvio
    lisaa(5, 4000, 4100.0, "pysahtyi")                # edellisesta vain malli: arvio
    lisaa(6, 5000, 5100.0, "pysahtyi")
    k = an.kello()
    tarkista("vain kummastakin paasta mitattu aika on mitattu", [k[i]["mitattu"] for i in range(1, 7)] == [None, True, False, False, False, True] and k[2]["aika_s"] > 0, str([k[i]["mitattu"] for i in range(1, 7)]))
    kirj = nl.Kirjaaja(None, hiljaa=True, fps=FPS)
    paa = dict(paa=1, heitto_paassa=1)

    def rivi(h, mitattu):
        h.viivat = None
        r = kirj._rivi(1, h, dict(f_stop=None, aika_s=None if mitattu is None else 20.0, mitattu=mitattu, joukkue_yht_s=0.0), paa)
        return dict(zip(kirj.OTSIKKO, r)), len(r)
    (r1, n1), (r2, _), (r3, _) = rivi(heitto(), True), rivi(heitto(), False), rivi(heitto(), None)
    tarkista("CSV: miettimisaika_lahde mitattu | arvio | tyhja", n1 == len(kirj.OTSIKKO) and [r["miettimisaika_lahde"] for r in (r1, r2, r3)] == ["mitattu", "arvio", ""])


def rivit(n=8, **muut):
    out = []
    for i in range(n):
        out.append(dict({"heitto": str(i + 1), "vari": "keltainen", "kivi_nro": str(i + 1), "puoli": "vasen", "paa": "1", "kierre": "2.0", "liuku_T_cm": "1", "heitto_T_cm": "2", "liuku_merkista_cm": "10",
                         "heitto_merkista_cm": "20", "nopeus_ennen_m_s": "2.00", "nopeus_jalkeen_m_s": "2.05", "liun_hidastuvuus_m_s2": "0.09", "hidastuvuus_m_s2": "0.20", "vakaa": "1"}, **muut))
    return out


def tilasto(R, **k):
    return pt.laske(R, list(R[0]), {"keltainen": [8]}, **k)


def testaa_tilasto():
    print("pelaajatilasto: vain mitatut arvot")
    R = rivit(irroitus_rajalla="0", hidastuvuus_hog_hog_m_s2="0.070", kalibrointi_laatu="hyva")
    R[0].update(irroitus_rajalla="1", nopeus_jalkeen_m_s="2.90", heitto_merkista_cm="300")
    R[1].update(hidastuvuus_hog_hog_m_s2="", kulku="poikkeava")
    R[2].update(vakaa="0", hidastuvuus_hog_hog_m_s2="0.060")
    (t,), huom = tilasto(R, hidastuvuus="vapaa")
    tarkista("irroitus rajalla: ei Heitto- eika Tönäisy-luvuissa, Liuku on", t["n"][:3] == (8, 7, 7) and t["mediaani"][1] == 20.0 and abs(t["mediaani"][2] - 0.05) < 1e-9 and any("irroituksen kohtaa ei loytynyt" in h for h in huom), f"{t['n']} {huom}")
    tarkista("vapaa hidastuvuus hog-viivalta hog-viivalle: poltettu puuttuu, vakaa-lippu ei vaikuta", t["n"][6] == 7 and abs(t["mediaani"][6] - 0.070) < 1e-9 and not any("vanha CSV" in h for h in huom), f"{t['n']} {t['mediaani']}")
    (t,), huom = tilasto(rivit(), hidastuvuus="vapaa")
    tarkista("vanha CSV: entinen sarake ja huomautus", abs(t["mediaani"][6] - 0.20) < 1e-9 and any("ei kuvaa jaan hidastuvuutta" in h for h in huom))
    (t,), huom = tilasto(rivit())
    tarkista("vanha CSV, liukuvaihe: ei uusia huomautuksia", t["n"] == (8, 8, 8, 0, 0, 0, 8) and not huom, str(huom))
    tarkista("huomautus kalibroinnista", any("vanha kalibrointi" in h for h in tilasto(rivit(kalibrointi_laatu="vara"))[1]) and any("pari prosenttia" in h for h in tilasto(rivit(kalibrointi_laatu="heikko"))[1]))


def testaa_matka():
    print("matkan tarkistus ja yhteenveto")
    R = [dict(heitto=str(i), puoli="vasen", hog1_s=f"{100 * i:.2f}", hog2_s=f"{100 * i + 14.0:.2f}", nopeus_hog1_m_s="1.90", nopeus_hog2_cm_s="122", kulku="normaali", matka_ero_pros="0.1") for i in range(10)]
    R[3].update(hog2_s="329.00", kulku="poikkeava")
    t = mt.arvioi(R)
    tarkista("ohjelman merkitsema poltettu kivi ei ole ristiriita", t["tilat"][3] == mt.POLTETTU and t["tila"] == mt.OK, f"{t['tila']} {t['tilat']}")
    R[3]["kulku"] = ""
    tarkista("sama ilman merkintaa (vanha CSV): ristiriita", mt.arvioi(R)["tilat"][3] == mt.RISTIRIITA)
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "peli.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, list(R[0]))
            w.writeheader()
            w.writerows(R)
        with open(mt.tallenna(p, tmp, R, mt.arvioi(R)), encoding="utf-8") as f:
            otsikko = f.readline().strip().split(",")
        tarkista("--tallenna: matka_ero_pros vain kerran", otsikko.count("matka_ero_pros") == 1 and otsikko[-2:] == mt.UUDET, str(otsikko))
    b = io.StringIO()
    with contextlib.redirect_stdout(b):
        yv.kello([dict(vari="keltainen", paa="1", miettimisaika_s="20", miettimisaika_lahde=x) for x in ("mitattu", "arvio", "arvio")])
        yv.irroitus(rivit(hidastuvuus_hog_hog_m_s2="0.071"))
    tarkista("yhteenveto: arvioiden maara ja mitattu hidastuvuus", "2 miettimisaikaa on arvioita" in b.getvalue() and "mediaani 0.071 m/s2 (8 heittoa)" in b.getvalue(), b.getvalue())


def main():
    testaa_hidastuvuus()
    testaa_kello()
    testaa_tilasto()
    testaa_matka()
    print("\nVIRHEITA: " + ", ".join(VIRHEITA) if VIRHEITA else "\nkaikki ok")
    return 1 if VIRHEITA else 0


if __name__ == "__main__":
    sys.exit(main())
