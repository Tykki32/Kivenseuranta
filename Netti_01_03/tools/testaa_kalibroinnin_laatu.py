"""Kalibroinnin laatu: hog-viiva ja keskiviiva varmistetaan, kapea hog-viiva mitataan, laatu kirjataan CSV:hen ja vaarasta mittakaavasta varoitetaan: python tools/testaa_kalibroinnin_laatu.py"""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import types

TYOKALUT = os.path.dirname(os.path.abspath(__file__))
OHJELMA = os.path.abspath(os.path.join(TYOKALUT, ".."))
sys.path[:0] = [TYOKALUT, OHJELMA]
import cv2
import numpy as np

import kalibrointi_netti as kn
import kalibrointi_valinta as kval
import netti_live as nl
import uusi_kalibrointi as uk

VIRHEITA = []


def tarkista(nimi, ehto, lisa=""):
    print(("ok    " if ehto else "VIRHE ") + nimi + (f"  ({lisa})" if lisa and not ehto else ""), flush=True)
    if not ehto:
        VIRHEITA.append(nimi)


def kalibroi(kuva, puoli, tmp):
    """-> (malli tai None, residuaalit, tuloste tai virhe)"""
    ulos, b = tempfile.mkdtemp(dir=tmp), io.StringIO()
    try:
        with contextlib.redirect_stdout(b):
            malli = kn.kalibroi_puoli(None, puoli, ulos, moodi=(kuva, 24))[0]
    except RuntimeError as e:
        return None, {}, str(e)
    with open(os.path.join(ulos, f"kalibrointi_{puoli}.json")) as f:
        return malli, json.load(f)["residuaalit_cm_rms"], b.getvalue()


def testaa_viivat(tmp):
    print("hog-viiva ja keskiviiva (oikea moodikuva, josta viivoja peitetaan)")
    kuva = cv2.imread(os.path.join(OHJELMA, "tulokset", "moodikuva_vasen.png"))
    m0, res0, _ = kalibroi(kuva, "vasen", tmp)
    tarkista("peittamaton kuva: molemmat viivat varmistettu", kn.puuttuvat_viivat(res0) == [] and res0["hog_ulkoreuna"]["n"] >= 40, str(res0))
    jaa, rng = np.median(kuva.reshape(-1, 3)[::7], axis=0), np.random.default_rng(0)

    def alue(x0, x1, y0, y1, n=40):
        reuna = [(x, y0) for x in np.linspace(x0, x1, n)] + [(x, y1) for x in np.linspace(x1, x0, n)]
        M = np.zeros(kuva.shape[:2], np.uint8)
        cv2.fillPoly(M, [np.round(m0.fyysinen_kuvaksi(np.array(reuna, float)) * 16).astype(np.int32)], 255, shift=4)
        return M > 0

    def peita(alueet, pohja=None, vari=None):
        k = (kuva if pohja is None else pohja).copy()
        for a in alueet:
            M = alue(*a)
            k[M] = np.clip((jaa if vari is None else np.array(vari)) + rng.normal(0, 2, (int(M.sum()), 3)), 0, 255)
        return k
    hog, keski, t = [(-240, 240, 615, 675)], [(-10, 10, 186, 900), (-10, 10, -440, -186)], [(-240, -186, -12, 12), (186, 240, -12, 12)]
    P = np.array([[0.0, 300.0], [0.0, 631.8]])

    def mittakaavavirhe(m):
        q = m.kuva_fyysiseksi(m0.fyysinen_kuvaksi(P))
        return 100.0 * ((q[1, 1] - q[0, 1]) / (P[1, 1] - P[0, 1]) - 1.0)
    m, res, teksti = kalibroi(peita(hog), "vasen", tmp)
    tarkista("hog-viiva peitossa: hyvaksytaan, mutta merkitaan", m is not None and kn.puuttuvat_viivat(res) == ["hog-viiva"] and "HUOM: hog-viiva ei nay" in teksti, teksti[-300:])
    m, res, teksti = kalibroi(peita(hog + keski + t), "vasen", tmp)
    tarkista("kaikki viivat peitossa (suunta jai ennen 2 astetta vaaraksi): hylataan", m is None and ("keskiviivaa" in teksti or "keskilinjaa" in teksti), teksti)
    kapea = peita([(-240, 240, kn.HOG_Y_CM, kn.HOG_Y_CM + 5.0)], peita(hog), (70, 60, 60))
    m, res, teksti = kalibroi(kapea, "vasen", tmp)
    n = res.get("hog_sisareuna", {}).get("n", 0)
    tarkista(f"5 cm levea hog-viiva mitataan sisareunasta ({n} pistetta), mittakaava {mittakaavavirhe(m):+.2f} % peittamattomaan", n >= 30 and "hog_ulkoreuna" not in res and abs(mittakaavavirhe(m)) < 0.4, str(res))
    naarmu = peita([(x, x + 5, y, y + 4) for x, y in zip(range(-200, 200, 20), rng.uniform(620.0, 665.0, 20))], peita(hog), (70, 60, 60))
    _, res, _ = kalibroi(naarmu, "vasen", tmp)
    tarkista("hajallaan olevat naarmut eivat ole hog-viiva", kn.puuttuvat_viivat(res) == ["hog-viiva"], str(res.get("hog_sisareuna")))
    tarkista("rajat 10 ja 20 pistetta, tiedoston ja sovituksen muoto", kn.puuttuvat_viivat({"hog_sisareuna": (0.1, 0.0, 9), "keskiviiva": (0.1, 0.0, 20)}) == ["hog-viiva"]
             and kn.puuttuvat_viivat({"hog_sisareuna": {"n": 10}}) == ["keskiviiva"])


def testaa_laatu(tmp):
    print("kansion laatu (kalibrointi_valinta.laatu) ja toinen yritys")
    tarkista("valmiit kansiot ovat hyvia", all(kval.laatu(os.path.join(OHJELMA, k))[0] == "hyva" for k in ("tulokset", "tulokset_nettivideo2", "tulokset_nettivideo3")))

    def kansio(nimi, puuttuu):
        k = os.path.join(tmp, nimi)
        os.makedirs(k, exist_ok=True)
        for p in ("vasen", "oikea"):
            res = {a: {"n": 0 if (p, a) in puuttuu else 50} for a in ("hog_sisareuna", "keskiviiva")}
            with open(os.path.join(k, f"kalibrointi_{p}.json"), "w") as f:
                json.dump({"puoli": p, "residuaalit_cm_rms": res, "nimi": nimi}, f)
        return k
    heikko = kansio("heikko", {("oikea", "hog_sisareuna")})
    tarkista("hog-viiva puuttuu oikeasta paasta: heikko", kval.laatu(heikko) == ("heikko", "oikea: hog-viiva ei nay"), str(kval.laatu(heikko)))
    tarkista("vara: kalibrointi epaonnistui, lahin vanha kansio", kval.laatu(heikko, "automaattinen kalibrointi epaonnistui (x); kaytetaan kansiota tulokset (tulokset epatarkkoja)")[0] == "vara")
    tarkista("vara: --kansio, joka ei sovi videoon", kval.laatu(heikko, "kansio ei sovi videoon")[0] == "vara")
    tarkista("sopiva vanha kansio: laatu kansion omista tiedoista", kval.laatu(kansio("h", set()), "automaattinen kalibrointi epaonnistui (x); kaytetaan vanhaa kansiota h, joka sopii videoon (vasen: p90 0.30 px)")[0] == "hyva")
    tarkista("puuttuvat tiedostot: tuntematon", kval.laatu(os.path.join(tmp, "eiole"))[0] == "tuntematon")
    alkup = uk._aja
    try:
        for nimi, toinen_puuttuu, koodi, odotus in (("parempi", set(), 0, "toinen"), ("yhta huono", {("vasen", "hog_sisareuna")}, 0, "ulos"), ("epaonnistuu", None, 1, "ulos")):
            ajot = []

            def aja(komento, aikaraja_s, tulosta):
                ajot.append(komento)
                if toinen_puuttuu is not None:
                    kansio(os.path.relpath(komento[komento.index("--ulos") + 1], tmp), toinen_puuttuu)
                return koodi
            uk._aja = aja
            shutil.rmtree(os.path.join(tmp, "toinen"), ignore_errors=True)
            ulos = kansio("ulos", {("oikea", "hog_sisareuna")})
            r = uk._paranna_heikkoa(["python", "kalibrointi_netti.py", "v.mp4", "--ulos", ulos], ulos, os.path.join(tmp, "toinen"), 60, lambda *a: None)
            with open(os.path.join(ulos, "kalibrointi_oikea.json")) as f:
                kaytetty = json.load(f)["nimi"]
            tarkista(f"toinen yritys koko videon yli, {nimi}: kaytetaan kansiota {odotus}", r == 0 and kaytetty == odotus and ajot[0][-2:] == ["--koko-video", "40"] and len(ajot) == 1, f"{r} {kaytetty} {ajot}")
        ajot, ulos = [], kansio("ulos", set())
        uk._aja = lambda *a: ajot.append(a) or 0
        uk._paranna_heikkoa(["x", "--ulos", ulos], ulos, os.path.join(tmp, "toinen"), 60, lambda *a: None)
        tarkista("viivat varmistettu: ei toista yritysta", not ajot)
    finally:
        uk._aja = alkup


def testaa_kirjaus():
    print("CSV ja varoitus vaarasta mittakaavasta")
    kirj = nl.Kirjaaja(None, kalibrointi=("tulokset_auto_x", "heikko"))
    tulosteet = []
    kirj._tulosta = tulosteet.append

    def an(erot):
        return types.SimpleNamespace(heitot=[types.SimpleNamespace(kulku=None if e is None else dict(tila="x", matka_ero=e)) for e in erot])
    kirj._mittakaava_ilmoita(an([0.02, 0.01, None, -0.03, 0.45, 0.02]))
    tarkista("yksi poltettu kivi: ei varoitusta", not tulosteet)
    kirj._mittakaava_ilmoita(an([0.24, 0.26, 0.22]))
    tarkista("kolme heittoa: viela liian vahan", not tulosteet)
    for _ in range(2):
        kirj._mittakaava_ilmoita(an([0.24, 0.26, None, 0.22, 0.02, 0.25]))
    tarkista("useimmat heitot +24 %: varoitus kerran", len(tulosteet) == 1 and "VAROITUS" in tulosteet[0] and "+24 %" in tulosteet[0], str(tulosteet))
    tarkista("CSV:n sarakkeet kalibrointi ja kalibrointi_laatu", kirj.OTSIKKO.count("kalibrointi") == 1 and kirj.OTSIKKO.count("kalibrointi_laatu") == 1 and kirj.kalibrointi == ("tulokset_auto_x", "heikko"))


def main():
    tmp = tempfile.mkdtemp(prefix="kalibroinnin_laatu_")
    try:
        testaa_viivat(tmp)
        testaa_laatu(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    testaa_kirjaus()
    print("\nVIRHEITA: " + ", ".join(VIRHEITA) if VIRHEITA else "\nkaikki ok")
    return 1 if VIRHEITA else 0


if __name__ == "__main__":
    sys.exit(main())
