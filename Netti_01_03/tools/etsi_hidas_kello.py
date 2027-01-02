"""Etsii heitto-CSV:t, joissa heittopaan nopeudet ovat liian pienia aikaperustan (kellon) virheen takia (ks. UUSINTA_AJO.md). VAIN LUKEE: ei kirjoita, muuta eika poista mitaan.

    python tools/etsi_hidas_kello.py /data/ulos                 # kansio (myos alikansiot), yksi rivi / CSV
    python tools/etsi_hidas_kello.py /data/ulos --heitot        # lisaksi epailyttavien CSV:iden poikkeavat heitot
    python tools/etsi_hidas_kello.py /data/ulos --linkit        # vain uudelleen ajettavien YouTube-linkit, yksi rivilla (youtube.txt-muoto)

Ei tarvitse muuta kuin Pythonin (ei NumPya eika OpenCV:ta).

Tunnistus: virhe venytti heittopaan radan aikaa, joten nopeus_hog1_m_s (ja irroituksen nopeudet) jaivat liian pieniksi. Hog-ylitysten hetket (hog1_s, hog2_s) ja nopeus kaukopaan
hog-viivalla luetaan suoraan ruutunumeroista, joten ne ovat oikein. Hitaasti hidastuvan kiven keskinopeus (hog-hog-matka / aika) on lahes sama kuin paiden nopeuksien keskiarvo.
    ero = (matka / (hog2_s - hog1_s)) / ((nopeus_hog1 + nopeus_hog2) / 2) - 1
Heitto poikkeaa, kun ero on yli RAJA (8 %, sama kuin README_kierreverkko.md:n testissa). Koska vain toinen nopeus on vaarin, 8 %:n ero tarkoittaa noin 14 % liian pienta nopeus_hog1:ta;
lievempi virhe nakyy vain mediaanissa. Aikana ei kayteta saraketta hog_hog_s: kun kaukopaan ylitysta ei hyvaksytty, se on laskettu nopeus_hog1:sta ja peittaisi virheen.
"""
import argparse
import csv
import os
import re
import statistics
import sys

MATKA_M = 21.82            # hog-viivojen keskiviivojen vali, jolla ohjelma ajoittaa ylitykset: (HOUSE_DISTANCE_CM - 2 * HOG_KESKI_CM) / 100 (netti_seuranta.py)
RAJA = 0.08                # heiton ero, jonka yli heitto poikkeaa
MEDIAANI_RAJA = 0.04       # koko pelin mediaaniero (kumpaan suuntaan tahansa), jonka yli peli kannattaa tarkistaa, vaikka yksittaiset heitot eivat ylita RAJAa
TARKISTA_OSUUS = 0.05      # tarkista: poikkeavia (kumpaan suuntaan tahansa) vahintaan tama osuus ja vahintaan 2. Kunnossa olevissa peleissa yksittaisia mittausvirheita on 0-4 % heitoista
OSUUS_RAJA = 0.10          # epailyttava: poikkeavia vahintaan tama osuus ja vahintaan 2
MIN_HEITTOJA = 5           # alle taman ei arvioida
AIKA_MIN_S, AIKA_MAX_S = 3.0, 40.0
TARVITAAN = ("heitto", "hog1_s", "hog2_s", "hog2_lahde", "nopeus_hog1_m_s", "nopeus_hog2_cm_s")
EPAILYTTAVA, TARKISTA, OK, EI_ARVIOTA = "EPÄILYTTÄVÄ", "TARKISTA", "ok", "ei arviota"
JARJESTYS = {EPAILYTTAVA: 0, TARKISTA: 1, EI_ARVIOTA: 2, OK: 3}


def luku(s):
    try:
        x = float(str(s).strip().replace(",", "."))
    except ValueError:
        return None
    return x if x == x and abs(x) != float("inf") else None


def heiton_ero(r):
    """(ero, aika_s, v1, v2) tai None, jos heitosta puuttuu jokin mittaus (kaukopaan ylityksen pitaa olla mitattu radasta, ei ekstrapoloitu)."""
    if (r.get("hog2_lahde") or "").strip() != "B-rata":
        return None
    t1, t2, v1, v2 = (luku(r.get(s)) for s in ("hog1_s", "hog2_s", "nopeus_hog1_m_s", "nopeus_hog2_cm_s"))
    if None in (t1, t2, v1, v2) or v1 <= 0 or v2 <= 0 or not AIKA_MIN_S <= t2 - t1 <= AIKA_MAX_S:
        return None
    v2 /= 100.0
    return MATKA_M / (t2 - t1) / (0.5 * (v1 + v2)) - 1.0, t2 - t1, v1, v2


def arvioi(rivit):
    """CSV:n rivit (dict) -> dict(tila, heittoja, n, poikkeavia, vastakkaisia, mediaani, heitot)."""
    erot = [(r.get("heitto"), e) for r in rivit for e in [heiton_ero(r)] if e is not None]
    n = len(erot)
    poikkeavat = [(h, e) for h, e in erot if e[0] > RAJA]
    vastakkaisia = sum(e[0] < -RAJA for _, e in erot)          # liian suuri nopeus tai liian pitka hog-hog-aika: jokin muu vika kuin tama kello
    med = statistics.median(e[0] for _, e in erot) if erot else None
    if n < MIN_HEITTOJA:
        tila = EI_ARVIOTA
    elif len(poikkeavat) >= 2 and len(poikkeavat) >= OSUUS_RAJA * n:
        tila = EPAILYTTAVA
    elif abs(med) > MEDIAANI_RAJA or (len(poikkeavat) + vastakkaisia >= 2 and len(poikkeavat) + vastakkaisia >= TARKISTA_OSUUS * n):
        tila = TARKISTA
    else:
        tila = OK
    return dict(tila=tila, heittoja=len(rivit), n=n, poikkeavia=len(poikkeavat), vastakkaisia=vastakkaisia, mediaani=med, heitot=poikkeavat)


def lue(polku):
    """Heitto-CSV:n rivit, tai None, jos tiedosto ei ole heitto-CSV. Erotin , tai ; (Excel)."""
    with open(polku, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
        otsikko = f.readline()
        f.seek(0)
        lukija = csv.DictReader(f, delimiter=";" if otsikko.count(";") > otsikko.count(",") else ",")
        if not set(TARVITAAN) <= set(lukija.fieldnames or ()):
            return None
        return list(lukija)


def csv_tiedostot(polut):
    for p in polut:
        if os.path.isdir(p):
            for kansio, alikansiot, nimet in os.walk(p):
                alikansiot.sort()
                yield from (os.path.join(kansio, n) for n in sorted(nimet) if n.lower().endswith(".csv"))
        else:
            yield p


def nimesta(polku):
    """(YouTube-tunnus tai None, analyysin aikaleima tai "") tiedostonimesta heitot_<nimi>_yt_<tunnus>_<pvm>_<klo>.csv."""
    m = re.search(r"(?:_yt_([A-Za-z0-9_-]{11}))?_(\d{8}_\d{6})\.csv$", os.path.basename(polku))
    return (m.group(1), m.group(2)) if m else (None, "")


def main(argv=None):
    for virta in (sys.stdout, sys.stderr):
        if hasattr(virta, "reconfigure"):
            virta.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Listaa heitto-CSV:t, joissa nopeudet ovat epäilyttävän pieniä (vain lukee).")
    ap.add_argument("polut", nargs="+", help="kansio tai CSV-tiedosto")
    ap.add_argument("--heitot", action="store_true", help="näytä myös poikkeavat heitot")
    ap.add_argument("--linkit", action="store_true", help="tulosta vain epäilyttävien pelien YouTube-linkit")
    a = ap.parse_args(argv)

    tulokset, ohitettu, virheita = [], 0, 0
    for p in csv_tiedostot(a.polut):
        try:
            rivit = lue(p)
        except (OSError, csv.Error) as e:
            print(f"ei voitu lukea: {p} ({e})", file=sys.stderr)
            virheita += 1
            continue
        if rivit is None:
            ohitettu += 1
            continue
        tunnus, leima = nimesta(p)
        tulokset.append(dict(arvioi(rivit), polku=p, tunnus=tunnus, leima=leima))

    if a.linkit:                       # pelin uusin arvioitu ajo ratkaisee: korjatulla versiolla jo ajettua ei listata
        uusin = {}
        for t in sorted((t for t in tulokset if t["tunnus"] and t["tila"] != EI_ARVIOTA), key=lambda t: t["leima"]):
            uusin[t["tunnus"]] = t
        for tunnus, t in sorted(uusin.items()):
            if t["tila"] == EPAILYTTAVA:
                print(f"https://www.youtube.com/watch?v={tunnus}")
        for t in tulokset:
            if t["tila"] == EPAILYTTAVA and not t["tunnus"]:
                print(f"ei YouTube-tunnusta nimessä: {t['polku']}", file=sys.stderr)
        return 1 if virheita else 0

    print(f"{'tila':<12} {'poikkeavia':>10} {'mediaani':>9} {'vastakk.':>8} {'heittoja':>8}  tiedosto")
    for t in sorted(tulokset, key=lambda t: (JARJESTYS[t["tila"]], -t["poikkeavia"] / max(t["n"], 1), t["polku"])):
        med = "-" if t["mediaani"] is None else f"{100 * t['mediaani']:+.1f} %"
        osuus = f"{t['poikkeavia']} / {t['n']}"
        print(f"{t['tila']:<12} {osuus:>10} {med:>9} {t['vastakkaisia']:>8} {t['heittoja']:>8}  {t['polku']}")
        if a.heitot and t["tila"] in (EPAILYTTAVA, TARKISTA):
            for h, (ero, T, v1, v2) in t["heitot"]:
                print(f"      heitto {h}: ero {100 * ero:+.0f} %, hog1 {v1:.2f} m/s (ajasta laskien noin {2 * MATKA_M / T - v2:.2f}), hog2 {v2:.2f} m/s, hog-hog {T:.2f} s")
    n = {tila: sum(t["tila"] == tila for t in tulokset) for tila in JARJESTYS}
    print(f"\n{len(tulokset)} heitto-CSV:tä: {n[EPAILYTTAVA]} epäilyttävää, {n[TARKISTA]} tarkistettavaa, {n[OK]} kunnossa, {n[EI_ARVIOTA]} ilman arviota (alle {MIN_HEITTOJA} mitattua heittoa). "
          f"Muita CSV-tiedostoja ohitettu {ohitettu}." + (f" Lukuvirheitä {virheita}." if virheita else ""))
    return 1 if virheita else 0


if __name__ == "__main__":
    sys.exit(main())
