"""Kiertosuunnan korjaus jo kirjoitettuihin heitto-CSV:ihin kaukopaan kaarron perusteella (sama saanto kuin netti_seuranta.kaukokaarto / kierron_merkki).

    python tools/korjaa_kierre.py heitot.csv [heitot2.csv ...]            # kirjoittaa heitot_korjattu.csv jne. viereen
    python tools/korjaa_kierre.py heitot.csv --paikalleen                 # korjaa tiedoston itsensa (alkuperainen talteen: heitot.csv.bak)
    python tools/korjaa_kierre.py heitot.csv --kuiva                      # vain raportti, ei kirjoiteta

Hidas kierre (alle noin 1 kierros hog-hog) voi tulla kahvan kulmamittauksesta varmana mutta vaaraan suuntaan. Kaarto kertoo suunnan fysiikan kautta: myotapaivaan pyoriva kivi kaartaa
oikealle. Rivi korjataan, kun kivi pysahtyi tormaamatta (kauko_tila = pysahtyi, tormays_s tyhja), lepopaikan sivuero irroitussuorasta on vahintaan --raja cm (oletus 60, kuten
KAARTO_KAUKO_CM) ja kierre-sarakkeen etumerkki on ristiriidassa kaarron kanssa. Irroitussuora lepopaikan kohdalla: heitto_T_cm - tan(irroituksen_suunta_deg) * lepo_Y_cm.

Korjattavalla rivilla kaannetaan etumerkki sarakkeista, jotka riippuvat kiertosuunnasta: kierre, kierre_koko_rata, irroitus_delta_cm, liuku_merkista_cm, heitto_merkista_cm;
kierre_lahde = kaarto. Mitattu omega_deg_s / omega_kauko_deg_s jaavat ennalleen (mittauksen raaka-arvo). Kiven vakioita ja irroituksen uskottavuutta (vakio_*, irr_*) ei lasketa uudelleen:
ne vaatisivat radan (uudelleenajo antaa ne oikein).
Vain standardikirjasto."""
import argparse
import csv
import math
import os
import shutil
import sys

RAJA_CM = 60.0
KAANNETTAVAT = ("kierre", "kierre_koko_rata", "irroitus_delta_cm", "liuku_merkista_cm", "heitto_merkista_cm")


def _f(x):
    try:
        return float(str(x).replace(",", "."))
    except (TypeError, ValueError):
        return None


def sivuero(r):
    """Lepopaikan sivuero irroitussuorasta (cm, + = heittajan oikealle) tai None, jos rivi ei kelpaa (kivi ei pysahtynyt, tormays, sarakkeita puuttuu)."""
    if r.get("kauko_tila") != "pysahtyi" or (r.get("tormays_s") or "").strip():
        return None
    XT, a, X, Y = (_f(r.get(k)) for k in ("heitto_T_cm", "irroituksen_suunta_deg", "lepo_X_cm", "lepo_Y_cm"))
    if None in (XT, a, X, Y):
        return None
    return X - (XT - math.tan(math.radians(a)) * Y)


def kaanna(arvo):
    x = _f(arvo)
    if x is None or not str(arvo).strip():
        return arvo
    teksti = str(arvo).strip()
    des = len(teksti.split(".")[1]) if "." in teksti else 0
    return f"{-x:.{des}f}" if x != 0 else teksti


def korjaa(rivit, raja=RAJA_CM):
    """Korjaa rivit paikalleen. Palauttaa [(heitto, vari, kivi_nro, vanha kierre, uusi kierre, sivuero)] korjatuista ja tarkistettujen maaran."""
    muutos, tarkistettu = [], 0
    for r in rivit:
        s = sivuero(r)
        k = _f(r.get("kierre"))
        if s is None or abs(s) < raja or k is None or k == 0:
            continue
        tarkistettu += 1
        if (k > 0) == (s > 0):                    # kierre + = myotapaivaan = kaartaa oikealle (sivuero +): ristiriidaton
            continue
        vanha = r["kierre"]
        for c in KAANNETTAVAT:
            if c in r:
                r[c] = kaanna(r[c])
        if "kierre_lahde" in r:
            r["kierre_lahde"] = "kaarto"
        muutos.append((r.get("heitto"), r.get("vari"), r.get("kivi_nro"), vanha, r["kierre"], s))
    return muutos, tarkistettu


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="+", help="heitto-CSV(t)")
    ap.add_argument("--paikalleen", action="store_true", help="korjaa tiedosto itse (alkuperainen: <nimi>.bak)")
    ap.add_argument("--kuiva", action="store_true", help="vain raportti, ei kirjoiteta")
    ap.add_argument("--raja", type=float, default=RAJA_CM, help=f"pienin sivuero irroitussuorasta, cm (oletus {RAJA_CM:g})")
    a = ap.parse_args(argv)
    for polku in a.csv:
        if polku.endswith(("_kivet.csv", "_pelaajat.csv")):
            continue
        with open(polku, "r", encoding="utf-8-sig", newline="") as f:
            lukija = csv.DictReader(f)
            kentat, rivit = lukija.fieldnames, list(lukija)
        if not kentat or "kierre" not in kentat or "lepo_X_cm" not in kentat:
            print(f"{os.path.basename(polku)}: ei heitto-CSV (sarakkeita puuttuu), ohitetaan")
            continue
        muutos, tarkistettu = korjaa(rivit, a.raja)
        print(f"{os.path.basename(polku)}: {len(rivit)} heittoa, kaarrosta tarkistettavissa {tarkistettu}, kiertosuunta korjattu {len(muutos)}")
        for h, v, n, ennen, jalkeen, s in muutos:
            print(f"   heitto {h} {v} {n}: kierre {ennen} -> {jalkeen} (kaarto {s:+.0f} cm {'oikealle' if s > 0 else 'vasemmalle'})")
        if a.kuiva or not muutos:
            continue
        if a.paikalleen:
            shutil.copy2(polku, polku + ".bak")
            ulos = polku
        else:
            juuri, paate = os.path.splitext(polku)
            ulos = juuri + "_korjattu" + paate
        with open(ulos, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=kentat)
            w.writeheader()
            w.writerows(rivit)
        print(f"   kirjoitettu {ulos}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
