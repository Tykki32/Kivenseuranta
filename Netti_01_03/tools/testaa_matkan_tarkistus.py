"""matkan_tarkistus.py:n testit keinotekoisilla CSV:illa: python tools/testaa_matkan_tarkistus.py"""
import contextlib
import csv
import io
import os
import random
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import etsi_hidas_kello as ehk
import matkan_tarkistus as mt

VIRHEITA = []
SARAKKEET = ["heitto", "puoli", "hog1_s", "hog2_s", "hog2_lahde", "nopeus_jalkeen_m_s", "nopeus_hog1_m_s", "nopeus_hog2_cm_s"]


def tarkista(nimi, ehto):
    print(("ok    " if ehto else "VIRHE ") + nimi)
    if not ehto:
        VIRHEITA.append(nimi)


def liuku(v1, a0=0.070, p=0.2, dt=0.002):
    """(aika, nopeus) kauemmalla hog-viivalla, kun hidastuvuus on a0 * nopeus^-p; None, jos kivi pysahtyy ennen viivaa. Laskettu askelittain eika skriptin kaavalla."""
    s, v, t = 0.0, v1, 0.0
    while s < ehk.MATKA_M:
        if v < 0.05:
            return None
        v2 = v - a0 * v ** -p * dt
        s, v, t = s + 0.5 * (v + v2) * dt, v2, t + dt
    return t, v


def peli(n=64, siemen=1, kerroin=lambda puoli: 1.0, viive=0.0):
    """n heittoa, 16 kerrallaan samasta paasta. kerroin = mitattu / tosi nopeus, viive = oikean paan kuvan viive (s)."""
    rng, rivit = random.Random(siemen), []
    for k in range(n):
        puoli = ("oikea", "vasen")[(k // 16) % 2]
        v1 = rng.uniform(1.85, 2.9)
        T, v2 = liuku(v1)
        t1, c = 100 + 60 * k, kerroin(puoli) * (1 + rng.gauss(0, 0.007))
        t2 = t1 + T - viive * (1 if puoli == "oikea" else -1)
        rivit.append(dict(zip(SARAKKEET, (str(k + 1), puoli, f"{t1:.2f}", f"{t2:.2f}", "B-rata", f"{v1 * c:.3f}", f"{v1 * c:.3f}", f"{100 * v2 * c:.1f}"))))
    return rivit


def kirjoita(polku, rivit, erotin=","):
    with open(polku, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, SARAKKEET, delimiter=erotin)
        w.writeheader()
        w.writerows({k: v.replace(".", ",") if erotin == ";" else v for k, v in r.items()} for r in rivit)


def aja(*arg):
    ulos = io.StringIO()
    with contextlib.redirect_stdout(ulos):
        mt.main(list(arg))
    return ulos.getvalue()


def main():
    hitain = min((v for v in (1.70 + 0.01 * k for k in range(30)) if liuku(v)), key=lambda v: v)
    T, v2 = liuku(hitain)
    tarkista(f"juuri viivan ylittava kivi ({v2:.2f} m/s) ei ole ristiriita", abs(mt.keskinopeus(hitain, v2) * T / ehk.MATKA_M - 1) < 0.01)
    tarkista("pelkka nopeuksien keskiarvo antaisi sille yli 4 % lyhyen matkan", mt.keskinopeus(hitain, v2, 0.0) * T / ehk.MATKA_M - 1 < -0.04)
    tarkista("sama nopeus molemmilla viivoilla", abs(mt.keskinopeus(2.0, 2.0) - 2.0) < 1e-9 and abs(mt.keskinopeus(2.0, 1.997) - 1.9985) < 1e-3)

    virheelliset = [s for s in range(20) if mt.arvioi(peli(siemen=s))["tila"] != mt.OK]
    tarkista("kunnossa oleva peli: 20 pelia -> ok", not virheelliset)

    rivit = peli()
    rivit[5]["hog2_s"] = f"{float(rivit[5]['hog2_s']) + 6:.2f}"                     # vaara kivi: aika liian pitka
    rivit[9]["nopeus_hog2_cm_s"] = ""
    rivit[12]["nopeus_hog1_m_s"] = ""                                                # kaytetaan nopeutta irroituksen jalkeen
    t = mt.arvioi(rivit)
    tarkista("vaara aika -> vain se heitto on ristiriita", [i for i, x in enumerate(t["tilat"]) if x == mt.RISTIRIITA] == [5] and t["erot"][5] > mt.RAJA and t["tila"] == mt.RISTIRIITA)
    tarkista("nopeus puuttuu -> ei mitattu", t["tilat"][9] == mt.EI_MITATTU and t["tilat"][12] == mt.OK and t["n"] == len(rivit) - 1)

    rivit = peli()
    rivit[20]["hog2_s"] = rivit[21]["hog2_s"]                                        # heitto 21 sai heiton 22 kiven
    t = mt.arvioi(rivit)
    tarkista("sama kivi kahdella heitolla -> merkinta vain vaaralle", t["tilat"][20] == mt.SAMA and t["tilat"][21] == mt.OK and t["samat"] == [[20, 21]])
    rivit[21]["nopeus_hog2_cm_s"] = ""
    t = mt.arvioi(rivit)
    tarkista("sama kivi, eika omistajaa voi paatella -> merkinta molemmille", t["tilat"][20] == t["tilat"][21] == mt.SAMA)
    rivit = peli()
    rivit[3]["hog2_s"] = rivit[30]["hog2_s"]
    tarkista("eri paista heitetyt eivat ole sama kivi", mt.arvioi(rivit)["samat"] == [])

    t = mt.arvioi(peli(kerroin=lambda p: 1.5 if p == "oikea" else 1.0))
    tarkista("toisen paan kalibrointi vaarin -> kentanpaa", t["tila"] == mt.PUOLI and t["puolet"]["oikea"][0] > 0.4 and abs(t["puolet"]["vasen"][0]) < 0.02)
    tarkista("kello vaarin (nopeudet 10 % pienet) -> kentanpaa", mt.arvioi(peli(kerroin=lambda p: 0.9))["tila"] == mt.PUOLI)
    aikaero = peli(viive=0.28)
    tarkista("kameroiden aikaero 0,28 s -> kentanpaa", mt.arvioi(aikaero)["tila"] == mt.PUOLI)
    tarkista("aikaero korjattu (kameroiden_aikaero_s) -> ok", mt.arvioi([dict(r, kameroiden_aikaero_s="0.28") for r in aikaero])["tila"] == mt.OK)
    tarkista("tyhja CSV -> ei arviota", mt.arvioi([])["tila"] == mt.EI_ARVIOTA)

    with tempfile.TemporaryDirectory() as d:
        rivit = peli()
        rivit[20]["hog2_s"] = rivit[21]["hog2_s"]
        kirjoita(os.path.join(d, "a.csv"), rivit)
        kirjoita(os.path.join(d, "excel.csv"), rivit, ";")
        with open(os.path.join(d, "muu.csv"), "w", encoding="utf-8") as f:
            f.write("a,b\n1,2\n")
        lue = lambda: {n: open(os.path.join(d, n), "rb").read() for n in sorted(os.listdir(d))}
        ennen = lue()
        t = aja(d, "--heitot")
        tarkista("ilman --tallenna ei kirjoiteta mitaan", lue() == ennen)
        tarkista("--heitot nayttaa heiton ja kiven oikean omistajan", t.count("heitto 21 (vasen): SAMA KIVI") == 2 and "sama ylitys kuin heitolla 22" in t and "2 heitto-CSV:tä" in t)
        aja(d, "--tallenna", d)
        jalkeen = lue()
        tarkista("--tallenna: uudet CSV:t, vanhat ennallaan", set(jalkeen) - set(ennen) == {"a_matka.csv", "excel_matka.csv"} and all(jalkeen[n] == ennen[n] for n in ennen))
        a, e = (ehk.lue(os.path.join(d, n)) for n in ("a_matka.csv", "excel_matka.csv"))
        tarkista("uudessa CSV:ssa on heiton tila, ja muut sarakkeet ovat ennallaan", a[20]["matka_tila"] == mt.SAMA and a[21]["matka_tila"] == mt.OK and all({k: u[k] for k in SARAKKEET} == r for u, r in zip(a, rivit)))
        tarkista("Excel-muoto sailyy (erotin ;, desimaalipilkku)", "," in e[20]["matka_ero_pros"] and "," in e[20]["hog2_s"])
        t = aja(d, "--tallenna", d)
        tarkista("toinen ajo: ei korvata, eika tarkistettua CSV:ta tarkisteta uudelleen", lue() == jalkeen and "on jo olemassa" in t and "2 heitto-CSV:tä" in t)
    print("\nVIRHEITA: " + ", ".join(VIRHEITA) if VIRHEITA else "\nkaikki ok")
    return 1 if VIRHEITA else 0


if __name__ == "__main__":
    sys.exit(main())
