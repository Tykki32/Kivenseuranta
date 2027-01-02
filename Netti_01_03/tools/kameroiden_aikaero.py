"""Kameroiden aikaero heitto-CSV:sta: onko kentan toisen paan kuva tallenteessa toista jaljessa, ja hog-hog-ajat korjattuina UUTEEN CSV:hen. Vanhoja tiedostoja ei muuteta.

    python tools/kameroiden_aikaero.py /data/ulos                            # kansio tai CSV: vain tuloste, ei kirjoita mitaan
    python tools/kameroiden_aikaero.py peli.csv --tallenna /data/ulos        # lisaksi korjattu CSV <nimi>_aikaero.csv, jos peli on tilassa AIKAERO (olemassa olevaa ei korvata)

Miksi: hog-hog-aika luetaan kahdesta kuvasta (heittopaan ja kaukopaan kamera). Jos oikean paan kuva on d sekuntia jaljessa, oikeasta paasta heitetyn kiven aika on d liian lyhyt ja
vasemmasta heitetyn d liian pitka. Nopeudet mitataan kummankin kameran omasta kuvasta, joten ne ovat oikein, ja niista voi laskea, kuinka kauan matkan olisi pitanyt kestaa:
    matka / keskinopeus - mitattu aika = a * matka / keskinopeus + b * (nopeuden muutoksen osuus)^2 * matka / keskinopeus + d * suunta        (suunta: oikeasta +1, vasemmasta -1)
a on pelin yhteinen mittavirhe ja b kitkan kasvu hitaassa vauhdissa. Yksittaiset mittausvirheet eivat vaikuta (robusti sovitus). Arvio vaatii heittoja molemmista paista.

Korjattu CSV: hog_hog_s korjattuna (vain kahdesta kamerasta mitatut ajat), ja lopussa uudet sarakkeet hog_hog_alkup_s (aika ennen korjausta) ja kameroiden_aikaero_s (d). Muut sarakkeet
ovat ennallaan: hog1_s, hog2_s ja pysahtyi_s ovat videon aikoja, ja kierteen ja miettimisajan lukuihin aikaeroa ei korjata.
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import etsi_hidas_kello as ehk

RAJA_S = 0.10              # aikaero, jota pienempaa ei korjata: 45 tavallisessa pelissa arvio oli enintaan 0,08 s
VAIHTELU_S = 0.20          # pelin alku- ja loppupuolen arvioiden ero, jonka yli aikaero ei ole vakio eika sita voi korjata yhdella luvulla
MIN_HEITTOJA, MIN_SUUNTA = 20, 8       # mitattuja heittoja yhteensa ja kummastakin paasta vahintaan
HUBER_S = 0.15             # tata suurempi jaannos saa pienemman painon
ALKU_S = 1.0               # alkuarvaus: heitot, jotka ovat taman sisalla oman suuntansa mediaanista
AIKAERO, VAIHTELEE, KELLO, OK, EI_ARVIOTA = "AIKAERO", "VAIHTELEE", "KELLO VÄÄRIN", "ok", "ei arviota"
JARJESTYS = {AIKAERO: 0, VAIHTELEE: 1, KELLO: 2, EI_ARVIOTA: 3, OK: 4}
UUDET = ["hog_hog_alkup_s", "kameroiden_aikaero_s"]


def suunta(r):
    return {"oikea": 1, "vasen": -1}.get((r.get("puoli") or "").strip(), 0)


def sovita(s, T, v1, v2):
    """(d, d:n keskivirhe) robustilla sovituksella; None, jos heittoja on liian vahan jommastakummasta paasta."""
    if min((s > 0).sum(), (s < 0).sum()) < 3:
        return None
    t_nopeus = ehk.MATKA_M / (0.5 * (v1 + v2))
    y = t_nopeus - T
    X = np.c_[t_nopeus, t_nopeus * ((v1 - v2) / (0.5 * (v1 + v2))) ** 2, s]
    w = np.zeros(len(y))
    for k in (1, -1):
        w[s == k] = np.abs(y[s == k] - np.median(y[s == k])) < ALKU_S
    for _ in range(40):
        q = np.sqrt(w)
        c = np.linalg.lstsq(X * q[:, None], y * q, rcond=None)[0]
        j = np.abs(y - X @ c)
        w = np.where(j < HUBER_S, 1.0, HUBER_S / np.maximum(j, 1e-9)) * (j < ALKU_S)
    hyva = w > 0
    if hyva.sum() < 6:
        return None
    psi = (y - X @ c) * w                                       # Huberin keskivirhe (sandwich)
    H = np.linalg.pinv(X[hyva].T @ (X[hyva] * (np.abs(y - X @ c)[hyva] < HUBER_S)[:, None]))
    V = H @ (X.T @ (X * (psi ** 2)[:, None])) @ H
    return float(c[2]), float(np.sqrt(V[2, 2]))


def arvioi(rivit):
    """CSV:n rivit -> dict(tila, n_oikea, n_vasen, d, virhe, alku, loppu)."""
    M = [(suunta(r), e[1], e[2], e[3]) for r in rivit for e in [ehk.heiton_ero(r)] if e is not None and suunta(r)]
    A = np.array(M, float).reshape(-1, 4)
    s = A[:, 0]
    tulos = dict(tila=EI_ARVIOTA, n_oikea=int((s > 0).sum()), n_vasen=int((s < 0).sum()), d=None, virhe=None, alku=None, loppu=None)
    if len(A) < MIN_HEITTOJA or min(tulos["n_oikea"], tulos["n_vasen"]) < MIN_SUUNTA:
        return tulos
    koko = sovita(*A.T)
    if koko is None:
        return tulos
    d, virhe = koko
    puolet = [sovita(*B.T) for B in np.array_split(A, 2)]       # rivit ovat heittojarjestyksessa
    alku, loppu = (None if p is None else p[0] for p in puolet)
    tulos.update(d=d, virhe=virhe, alku=alku, loppu=loppu)
    # kellon virhe (etsi_hidas_kello.py) vaaristaa myos nopeudet: aikaeron poiston jalkeen heittojen pitaa olla kunnossa
    korjatut = [dict(r, hog2_s=str(ehk.luku(r["hog2_s"]) + d * suunta(r))) if ehk.luku(r.get("hog2_s")) is not None else r for r in rivit]
    if ehk.arvioi(korjatut)["tila"] == ehk.EPAILYTTAVA:
        tulos.update(tila=KELLO, d=None, virhe=None, alku=None, loppu=None)       # nopeudet ovat vaarin, joten niista laskettu aikaero ei kerro mitaan
    elif alku is not None and loppu is not None and abs(alku - loppu) > VAIHTELU_S and max(abs(alku), abs(loppu)) >= RAJA_S:
        tulos["tila"] = VAIHTELEE
    elif abs(d) >= RAJA_S and abs(d) > 3.0 * virhe:
        tulos["tila"] = AIKAERO
    else:
        tulos["tila"] = OK
    return tulos


def korjaa(rivit, d):
    """(rivit, joissa hog_hog_s on korjattu ja UUDET-sarakkeet taytetty; korjattujen maara). Mallista laskettu aika (ei sama kuin hog2_s - hog1_s) ja tyhja jaavat ennalleen."""
    ulos, n = [], 0
    for r in rivit:
        r = dict(r)
        T, t1, t2 = (ehk.luku(r.get(k)) for k in ("hog_hog_s", "hog1_s", "hog2_s"))
        r[UUDET[0]] = r[UUDET[1]] = ""
        if None not in (T, t1, t2) and suunta(r) and abs(t2 - t1 - T) <= 0.03:
            pilkku = "," in r["hog_hog_s"]
            muotoile = lambda x: f"{x:.2f}".replace(".", ",") if pilkku else f"{x:.2f}"
            r[UUDET[0]], r[UUDET[1]], r["hog_hog_s"] = r["hog_hog_s"], muotoile(d), muotoile(T + d * suunta(r))
            n += 1
        ulos.append(r)
    return ulos, n


def tallenna(polku, kansio, rivit, d):
    """Korjattu CSV uuteen tiedostoon; (polku, korjattujen maara). FileExistsError, jos tiedosto on jo olemassa."""
    with open(polku, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
        otsikko = f.readline()
    erotin = ";" if otsikko.count(";") > otsikko.count(",") else ","
    uudet, n = korjaa(rivit, d)
    ulos = os.path.join(kansio, os.path.splitext(os.path.basename(polku))[0] + "_aikaero.csv")
    with open(ulos, "x", encoding="utf-8-sig" if erotin == ";" else "utf-8", newline="") as f:
        w = csv.DictWriter(f, [k for k in rivit[0] if k is not None] + UUDET, delimiter=erotin, extrasaction="ignore")
        w.writeheader()
        w.writerows(uudet)
    return ulos, n


def main(argv=None):
    for virta in (sys.stdout, sys.stderr):
        if hasattr(virta, "reconfigure"):
            virta.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Kameroiden aikaero heitto-CSV:istä ja hog–hog-ajat korjattuina uuteen CSV:hen.")
    ap.add_argument("polut", nargs="+", help="kansio tai CSV-tiedosto")
    ap.add_argument("--tallenna", metavar="KANSIO", help="tallenna korjattu CSV (<nimi>_aikaero.csv) tähän kansioon niistä peleistä, joissa on aikaero")
    a = ap.parse_args(argv)
    if a.tallenna and not os.path.isdir(a.tallenna):
        ap.error(f"kansiota {a.tallenna} ei ole")

    tulokset, virheita = [], 0
    for p in list(ehk.csv_tiedostot(a.polut)):
        try:
            rivit = ehk.lue(p)
        except (OSError, csv.Error) as e:
            print(f"ei voitu lukea: {p} ({e})", file=sys.stderr)
            virheita += 1
            continue
        if rivit is None or (rivit and UUDET[1] in rivit[0]):    # muu CSV tai jo korjattu
            continue
        tulokset.append((p, rivit, arvioi(rivit)))

    nayta = lambda x: "-" if x is None else f"{x:+.2f}"
    print("aikaero = kuinka monta sekuntia oikean pään kuva on vasenta jäljessä (miinus: vasen jäljessä)\n")
    print(f"{'tila':<12} {'aikaero s':>9} {'virhe ±':>8} {'alku / loppu':>14} {'oik / vas':>9}  tiedosto")
    for p, rivit, t in sorted(tulokset, key=lambda x: (JARJESTYS[x[2]["tila"]], -abs(x[2]["d"] or 0), x[0])):
        virhe = "-" if t["virhe"] is None else f"{2 * t['virhe']:.2f}"
        puolet, heitot = f"{nayta(t['alku'])} / {nayta(t['loppu'])}", f"{t['n_oikea']} / {t['n_vasen']}"
        print(f"{t['tila']:<12} {nayta(t['d']):>9} {virhe:>8} {puolet:>14} {heitot:>9}  {p}")
        if a.tallenna and t["tila"] == AIKAERO:
            try:
                ulos, n = tallenna(p, a.tallenna, rivit, t["d"])
                print(f"      tallennettu: {ulos} ({n} hog–hog-aikaa korjattu)")
            except FileExistsError as e:
                print(f"      ei tallennettu: {e.filename} on jo olemassa")
            except OSError as e:
                print(f"      ei voitu tallentaa: {e}", file=sys.stderr)
                virheita += 1
    n = {tila: sum(t["tila"] == tila for _, _, t in tulokset) for tila in JARJESTYS}
    print(f"\n{len(tulokset)} heitto-CSV:tä: " + ", ".join(f"{tila} {k}" for tila, k in n.items()))
    return 1 if virheita else 0


if __name__ == "__main__":
    sys.exit(main())
