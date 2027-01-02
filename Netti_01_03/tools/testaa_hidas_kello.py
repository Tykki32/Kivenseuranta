"""etsi_hidas_kello.py:n testit keinotekoisilla CSV:illa: python tools/testaa_hidas_kello.py"""
import contextlib
import csv
import hashlib
import io
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import etsi_hidas_kello as ehk

VIRHEITA = []


def tarkista(nimi, ehto):
    print(("ok    " if ehto else "VIRHE ") + nimi)
    if not ehto:
        VIRHEITA.append(nimi)


def heitto(k, kerroin=1.0, lahde="B-rata"):
    """Tasaisesti hidastuva kivi (0,068 m/s2); kerroin = nopeus_hog1 mitattu / tosi."""
    v1 = 2.1 + 0.02 * (k % 20)
    v2 = (v1 * v1 - 2 * 0.068 * ehk.MATKA_M) ** 0.5
    return dict(heitto=k + 1, hog1_s=f"{100 + 60 * k:.2f}", hog2_s=f"{100 + 60 * k + (v1 - v2) / 0.068:.2f}", hog2_lahde=lahde, nopeus_hog1_m_s=f"{v1 * kerroin:.3f}", nopeus_hog2_cm_s=f"{100 * v2:.1f}")


def kirjoita(polku, rivit, erotin=","):
    with open(polku, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ehk.TARVITAAN, delimiter=erotin)
        w.writeheader()
        w.writerows({k: str(v).replace(".", ",") if erotin == ";" and k != "hog2_lahde" else v for k, v in r.items()} for r in rivit)


def aja(*arg):
    ulos, virhe = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(ulos), contextlib.redirect_stderr(virhe):
        ehk.main(list(arg))
    return ulos.getvalue()


def tila(rivit):
    return ehk.arvioi(rivit)["tila"]


def main():
    tarkista("oikea kello -> ok", tila([heitto(k) for k in range(20)]) == ehk.OK)
    tarkista("kaikki nopeudet 17 % pienia -> epailyttava", tila([heitto(k, 0.83) for k in range(20)]) == ehk.EPAILYTTAVA)
    tarkista("5 / 17 heitosta (kuten THeEAsTpjXo) -> epailyttava", tila([heitto(k, 0.83 if k < 5 else 1.0) for k in range(17)]) == ehk.EPAILYTTAVA)
    tarkista("kaikki 10 % pienia (alle heittokohtaisen rajan) -> tarkista", tila([heitto(k, 0.90) for k in range(20)]) == ehk.TARKISTA)
    tarkista("yksittainen mittausvirhe (1 / 20, 2 / 61) -> ok", tila([heitto(k, 0.83 if k == 3 else 1.0) for k in range(20)]) == tila([heitto(k, 0.83 if k < 2 else 1.0) for k in range(61)]) == ehk.OK)
    tarkista("2 / 21 poikkeaa -> tarkista", tila([heitto(k, 0.83 if k < 2 else 1.0) for k in range(21)]) == ehk.TARKISTA)
    tarkista("liian suuret nopeudet (kuten 4hX6eJKux18) -> tarkista, ei epailyttava", tila([heitto(k, 1.5) for k in range(15)]) == ehk.TARKISTA)
    tarkista("alle 5 mitattua heittoa tai ekstrapoloitu ylitys -> ei arviota", tila([heitto(k, 0.83) for k in range(4)] + [heitto(k, 0.83, "ekstrapolointi") for k in range(20)]) == ehk.EI_ARVIOTA)

    with tempfile.TemporaryDirectory() as d:
        os.mkdir(os.path.join(d, "ali"))
        huono, hyva = [heitto(k, 0.83) for k in range(20)], [heitto(k) for k in range(20)]
        kirjoita(os.path.join(d, "heitot_Peli A_yt_AAAAAAAAAA-_20261220_120000.csv"), huono)
        kirjoita(os.path.join(d, "heitot_Peli B_yt_BBBBBBBBBBB_20261220_120000.csv"), huono)
        kirjoita(os.path.join(d, "ali", "heitot_Peli B_yt_BBBBBBBBBBB_20270102_120000.csv"), hyva)
        kirjoita(os.path.join(d, "ali", "excel.csv"), huono, ";")
        with open(os.path.join(d, "heitot_x_kivet.csv"), "w") as f:
            f.write("vari,kivi_nro\npunainen,1\n")
        open(os.path.join(d, "tyhja.csv"), "w").close()

        def sormenjalki():
            return sorted((p, os.stat(p).st_mtime_ns, hashlib.sha256(open(p, "rb").read()).hexdigest()) for k, _, n in os.walk(d) for p in (os.path.join(k, x) for x in n))

        ennen = sormenjalki()
        t = aja(d, "--heitot")
        tarkista("yhteenveto: 3 epailyttavaa, 1 kunnossa, 2 muuta ohitettu", "4 heitto-CSV:tä: 3 epäilyttävää, 0 tarkistettavaa, 1 kunnossa" in t and "ohitettu 2" in t)
        tarkista("linkit: vain peli, jonka uusin ajo on epailyttava", aja(d, "--linkit").split() == ["https://www.youtube.com/watch?v=AAAAAAAAAA-"])
        tarkista("mitaan ei kirjoitettu", sormenjalki() == ennen)
    print("\nVIRHEITA: " + ", ".join(VIRHEITA) if VIRHEITA else "\nkaikki ok")
    return 1 if VIRHEITA else 0


if __name__ == "__main__":
    sys.exit(main())
