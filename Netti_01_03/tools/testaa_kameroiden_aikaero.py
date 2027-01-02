"""kameroiden_aikaero.py:n testit keinotekoisilla CSV:illa: python tools/testaa_kameroiden_aikaero.py"""
import contextlib
import csv
import io
import os
import random
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import etsi_hidas_kello as ehk
import kameroiden_aikaero as ka

VIRHEITA = []
SARAKKEET = ["heitto", "puoli", "hog_hog_s", "hog1_s", "hog2_s", "hog2_lahde", "nopeus_hog1_m_s", "nopeus_hog2_cm_s"]


def tarkista(nimi, ehto):
    print(("ok    " if ehto else "VIRHE ") + nimi)
    if not ehto:
        VIRHEITA.append(nimi)


def peli(d, n=80, kerroin=1.0, puolet=("oikea", "vasen"), siemen=1):
    """n heittoa, 16 kerrallaan samasta paasta. d = oikean paan kuvan viive (s) tai funktio heiton numerosta; kerroin = nopeus_hog1 mitattu / tosi."""
    rng, rivit = random.Random(siemen), []
    for k in range(n):
        puoli = puolet[(k // 16) % len(puolet)]
        v1 = rng.uniform(1.95, 2.9)
        v2 = (v1 * v1 - 2 * 0.066 * ehk.MATKA_M) ** 0.5
        viive = d(k) if callable(d) else d
        T = (v1 - v2) / 0.066 - viive * (1 if puoli == "oikea" else -1) + rng.gauss(0, 0.06)
        if k % 25 == 7:
            T += rng.choice((-3.0, 2.5))                          # mittausvirhe
        t1 = 100 + 60 * k
        rivit.append(dict(zip(SARAKKEET, (k + 1, puoli, f"{T:.2f}", f"{t1:.2f}", f"{t1 + T:.2f}", "B-rata", f"{v1 * kerroin:.3f}", f"{100 * v2:.1f}"))))
    return rivit


def kirjoita(polku, rivit, erotin=","):
    with open(polku, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, SARAKKEET, delimiter=erotin)
        w.writeheader()
        w.writerows({k: str(v).replace(".", ",") if erotin == ";" else v for k, v in r.items()} for r in rivit)


def aja(*arg):
    ulos = io.StringIO()
    with contextlib.redirect_stdout(ulos):
        ka.main(list(arg))
    return ulos.getvalue()


def main():
    for d in (0.28, -0.14, 1.7):
        t = ka.arvioi(peli(d))
        tarkista(f"aikaero {d:+.2f} s loytyy ({t['tila']}, {t['d']:+.3f})", t["tila"] == ka.AIKAERO and abs(t["d"] - d) < 0.04)
    virheelliset = [s for s in range(50) if ka.arvioi(peli(0.0, siemen=s))["tila"] != ka.OK]
    tarkista("ei aikaeroa: 50 pelia -> ok", not virheelliset)
    tarkista("aikaero kasvaa pelin aikana -> vaihtelee", ka.arvioi(peli(lambda k: 0.01 * k))["tila"] == ka.VAIHTELEE)
    tarkista("kello vaarin (nopeus_hog1 17 % pieni) -> ei aikaeroa", ka.arvioi(peli(0.0, kerroin=0.83))["tila"] == ka.KELLO)
    tarkista("heittoja vain toisesta paasta -> ei arviota", ka.arvioi(peli(0.28, puolet=("oikea",)))["tila"] == ka.EI_ARVIOTA)
    tarkista("tyhja CSV -> ei arviota", ka.arvioi([])["tila"] == ka.EI_ARVIOTA)

    rivit = peli(0.28)
    rivit[0]["hog_hog_s"], rivit[1]["hog_hog_s"] = "99.00", ""   # mallista laskettu ja puuttuva
    uudet, n = ka.korjaa(rivit, 0.28)
    tarkista("korjaus: oikea +0,28, vasen -0,28", all(abs(float(u["hog_hog_s"]) - float(r["hog_hog_s"]) - (0.28 if r["puoli"] == "oikea" else -0.28)) < 0.006 for r, u in list(zip(rivit, uudet))[2:]))
    tarkista("korjaus: mallista laskettu ja puuttuva aika ennallaan", n == len(rivit) - 2 and uudet[0]["hog_hog_s"] == "99.00" and uudet[1]["hog_hog_s"] == "" and uudet[0]["kameroiden_aikaero_s"] == "")

    with tempfile.TemporaryDirectory() as d:
        kirjoita(os.path.join(d, "a.csv"), peli(0.28))
        kirjoita(os.path.join(d, "b.csv"), peli(0.0))
        kirjoita(os.path.join(d, "excel.csv"), peli(0.28), ";")
        lue = lambda: {n: open(os.path.join(d, n), "rb").read() for n in sorted(os.listdir(d))}
        ennen = lue()
        aja(d)
        tarkista("ilman --tallenna ei kirjoiteta mitaan", lue() == ennen)
        t = aja(d, "--tallenna", d)
        jalkeen = lue()
        tarkista("--tallenna: uusi CSV vain peleista, joissa on aikaero; vanhat ennallaan", set(jalkeen) - set(ennen) == {"a_aikaero.csv", "excel_aikaero.csv"} and all(jalkeen[n] == ennen[n] for n in ennen))
        rivi = ehk.lue(os.path.join(d, "excel_aikaero.csv"))[2]
        tarkista("Excel-muoto sailyy (erotin ;, desimaalipilkku)", "," in rivi["hog_hog_s"] and "," in rivi["kameroiden_aikaero_s"])
        t = aja(d, "--tallenna", d)
        tarkista("toinen ajo: ei korvata, eika korjattua CSV:ta korjata uudelleen", lue() == jalkeen and "on jo olemassa" in t and "3 heitto-CSV:tä" in t)
    print("\nVIRHEITA: " + ", ".join(VIRHEITA) if VIRHEITA else "\nkaikki ok")
    return 1 if VIRHEITA else 0


if __name__ == "__main__":
    sys.exit(main())
