"""Matkan tarkistus heitto-CSV:lle: sopivatko heiton nopeudet ja hog-hog-aika yhteen. Loytaa heitot, joille on kirjattu kaukopaassa vaara kivi, ja kentanpaat, joiden kaikki luvut ovat
pielessa (kello, kalibrointi tai kameroiden aikaero). Analyysi ja vanhat tiedostot eivat muutu.

    python tools/matkan_tarkistus.py /data/ulos                          # kansio (myos alikansiot) tai CSV, yksi rivi / CSV; ei kirjoita mitaan
    python tools/matkan_tarkistus.py /data/ulos --heitot                 # lisaksi jokainen ristiriitainen heitto
    python tools/matkan_tarkistus.py peli.csv --tallenna /data/ulos      # lisaksi uusi CSV <nimi>_matka.csv, jossa jokaisella heitolla on tarkistuksen tulos (olemassa olevaa ei korvata)

Ei tarvitse muuta kuin Pythonin (ei NumPya eika OpenCV:ta).

Tarkistus: hog-viivojen vali on aina 21,82 m, ja kivi vain hidastuu. Nopeuksista ja ajasta laskettu matka on siis tunnettu:
    ero = keskinopeus(nopeus_hog1, nopeus_hog2) * (hog2_s - hog1_s) / 21,82 - 1
Keskinopeus lasketaan jaalle, jonka kitka kasvaa vauhdin hidastuessa: hidastuvuus ~ nopeus^-KITKA_P. Pelkka nopeuksien keskiarvo antaisi viivan juuri ja juuri ylittaneelle kivelle 3-5 %
liian lyhyen matkan, vaikka mittaus on oikein.

Heiton tila:
    SAMA KIVI    kaukopaassa on kirjattu sama ylitys kuin toisella heitolla. Jos matka sopii vain yhteen heittoon, kivi on sen, ja merkinta tulee muille
    RISTIRIITA   ero on yli RAJA. Plus: aika on liian pitka (vaara kivi tai pelaajien siirtama kivi). Miinus: aika on liian lyhyt tai nopeus hog-viivalla liian pieni
    KENTÄNPÄÄ    heitto ei poikkea muista, mutta koko kentanpaan mediaani tai paiden valinen ero on yli PUOLI_RAJA. Naissa paissa RISTIRIITA lasketaan paan mediaanista
    poltettu     ohjelma on jo itse merkinnyt heiton (CSV:n sarake kulku = poikkeava): kivi pysahtyi matkalle tai poltettiin ja siirrettiin perille, tai kaukopaan mittaus epaonnistui.
                 Hog-hog-aika ja kierrokset ovat silloin CSV:ssa tyhjia, joten heitto ei ole ristiriita
    ei mitattu   ylitysaika tai nopeus puuttuu, joten heittoa ei voi tarkistaa
Tarkistus ei nae virhetta, joka ei muuta matkaa: esimerkiksi vaaraa lepopaikkaa tai kierretta.
"""
import argparse
import csv
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import etsi_hidas_kello as ehk

KITKA_P = 0.2              # hidastuvuus ~ nopeus^-p: talla eron mediaani on hitaillakin kivilla (nopeus_hog2 yli 0,3 m/s) alle 1 % (48 pelia, 4314 heittoa)
RAJA = 0.12                # heiton ero, jonka yli heitto on ristiriitainen: eron tavallinen hajonta on 1 %, hitailla kivilla 2 %
PUOLI_RAJA = 0.03          # kentanpaan mediaaniero tai paiden mediaanien ero (kameroiden aikaero), jonka yli koko paan luvut ovat epailyttavia: kunnossa olevissa peleissa alle 2,3 %
MIN_PUOLI = 8              # kentanpaan mediaaniin tarvitaan vahintaan nain monta tarkistettua heittoa
SAMA_S = 0.05              # kaukopaan ylitykset nain lahella toisiaan ovat sama kivi
SAMA, RISTIRIITA, PUOLI, OK, EI_MITATTU = "SAMA KIVI", "RISTIRIITA", "KENTÄNPÄÄ", "ok", "ei mitattu"
POLTETTU = "poltettu"
EI_ARVIOTA = "ei arviota"
JARJESTYS = {PUOLI: 0, RISTIRIITA: 1, EI_ARVIOTA: 2, OK: 3}
UUDET = ["matka_ero_pros", "matka_tila"]


def keskinopeus(v1, v2, p=KITKA_P):
    """Matkan keskinopeus, kun nopeus laskee v1:sta v2:een ja hidastuvuus ~ nopeus^-p (p = 0: nopeuksien keskiarvo)."""
    a, b = max(v1, v2), min(v1, v2)
    if a - b < 1e-3 * a:
        return 0.5 * (a + b)
    return (p + 1) / (p + 2) * (a ** (p + 2) - b ** (p + 2)) / (a ** (p + 1) - b ** (p + 1))


def heiton_ero(r):
    """Nopeuksista ja ajasta laskettu matka / 21,82 m - 1, tai None, jos mittaus puuttuu. Ilman hog-viivan nopeutta kaytetaan nopeutta irroituksen jalkeen."""
    t1, t2, v1, v2 = (ehk.luku(r.get(k)) for k in ("hog1_s", "hog2_s", "nopeus_hog1_m_s", "nopeus_hog2_cm_s"))
    if v1 is None:
        v1 = ehk.luku(r.get("nopeus_jalkeen_m_s"))
    if None in (t1, t2, v1, v2) or v1 <= 0 or v2 <= 0 or t2 <= t1:
        return None
    T = t2 - t1
    d = ehk.luku(r.get("kameroiden_aikaero_s"))                 # kameroiden_aikaero.py:n korjaama CSV: hog2_s on siina yha videon aikaa
    if d is not None:
        T += d * {"oikea": 1, "vasen": -1}.get(r.get("puoli"), 0)
    return keskinopeus(v1, v2 / 100.0) * T / ehk.MATKA_M - 1.0


def samat_kivet(rivit):
    """Ryhmat [rivin indeksi, ...], joiden kaukopaan ylitys on sama (samasta paasta heitetyt, hog2_s enintaan SAMA_S erossa)."""
    A = sorted(((r.get("puoli") or "").strip(), t, i) for i, r in enumerate(rivit) for t in [ehk.luku(r.get("hog2_s"))] if t is not None)
    ryhmat = []
    for k, (puoli, t, i) in enumerate(A):
        if k and A[k - 1][0] == puoli and t - A[k - 1][1] <= SAMA_S:
            ryhmat[-1].append(i)
        else:
            ryhmat.append([i])
    return [sorted(g) for g in ryhmat if len(g) > 1]


def arvioi(rivit):
    """CSV:n rivit -> dict(tila, puolet {puoli: (mediaaniero tai None, n)}, huono {puoli}, erot [ero tai None], tilat [heiton tila], samat [ryhma], n = tarkistettuja heittoja)."""
    erot = [heiton_ero(r) for r in rivit]
    merkitty = [(r.get("kulku") or "").strip() == "poikkeava" for r in rivit]
    puoli = [(r.get("puoli") or "").strip() for r in rivit]
    puolet = {}
    for p in sorted(set(puoli)):
        e = [x for x, q, m in zip(erot, puoli, merkitty) if q == p and x is not None and not m]
        puolet[p] = (statistics.median(e) if len(e) >= MIN_PUOLI else None, len(e))
    med = {p: m for p, (m, _) in puolet.items() if m is not None}
    huono = {p for p, m in med.items() if abs(m) > PUOLI_RAJA or max(med.values()) - min(med.values()) > PUOLI_RAJA}
    poikkeama = [None if x is None else abs(x - (med[p] if p in huono else 0.0)) for x, p in zip(erot, puoli)]
    tilat = [EI_MITATTU if x is None else RISTIRIITA if x > RAJA else PUOLI if p in huono else OK for x, p in zip(poikkeama, puoli)]
    samat = samat_kivet(rivit)
    for g in samat:
        sopii = [i for i in g if poikkeama[i] is not None and poikkeama[i] <= RAJA]
        for i in g:
            if sopii != [i]:
                tilat[i] = SAMA
    tilat = [POLTETTU if m and t != SAMA else t for t, m in zip(tilat, merkitty)]
    n = sum(x is not None for x in erot)
    tila = PUOLI if huono else RISTIRIITA if any(t in (SAMA, RISTIRIITA) for t in tilat) else OK if med else EI_ARVIOTA
    return dict(tila=tila, puolet=puolet, huono=huono, erot=erot, tilat=tilat, samat=samat, n=n)


def tallenna(polku, kansio, rivit, t):
    """CSV, jonka lopussa ovat UUDET-sarakkeet, uuteen tiedostoon; palauttaa polun. FileExistsError, jos tiedosto on jo olemassa."""
    with open(polku, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
        otsikko = f.readline()
    excel = otsikko.count(";") > otsikko.count(",")
    ulos = os.path.join(kansio, os.path.splitext(os.path.basename(polku))[0] + "_matka.csv")
    with open(ulos, "x", encoding="utf-8-sig" if excel else "utf-8", newline="") as f:
        w = csv.DictWriter(f, [k for k in rivit[0] if k is not None and k not in UUDET] + UUDET, delimiter=";" if excel else ",", extrasaction="ignore")
        w.writeheader()
        for r, ero, tila in zip(rivit, t["erot"], t["tilat"]):
            x = "" if ero is None else f"{100 * ero:.1f}"
            w.writerow(dict(r, **dict(zip(UUDET, (x.replace(".", ",") if excel else x, tila)))))
    return ulos


def heittorivi(rivit, t, i):
    r, x = rivit[i], lambda k: (rivit[i].get(k) or "").strip() or "-"
    ero = "-" if t["erot"][i] is None else f"{100 * t['erot'][i]:+.0f} %"
    lisa, p = "", (r.get("puoli") or "").strip()
    if p in t["huono"]:
        ero += f" (pään mediaani {100 * t['puolet'][p][0]:+.0f} %)"
    for g in t["samat"]:
        if i in g:
            lisa = ", sama ylitys kuin heitolla " + " ja ".join((rivit[j].get("heitto") or "?") for j in g if j != i)
    v2 = ehk.luku(r.get("nopeus_hog2_cm_s"))
    return (f"      heitto {x('heitto')} ({x('puoli')}): {t['tilat'][i]}, matka {ero}, hog1 {x('hog1_s')} s, hog2 {x('hog2_s')} s, nopeudet {x('nopeus_hog1_m_s')} ja "
            f"{'-' if v2 is None else f'{v2 / 100:.2f}'} m/s{lisa}")


def main(argv=None):
    for virta in (sys.stdout, sys.stderr):
        if hasattr(virta, "reconfigure"):
            virta.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Tarkistaa heitto-CSV:istä, sopivatko nopeudet ja hog–hog-aika yhteen.")
    ap.add_argument("polut", nargs="+", help="kansio tai CSV-tiedosto")
    ap.add_argument("--heitot", action="store_true", help="näytä myös ristiriitaiset heitot")
    ap.add_argument("--tallenna", metavar="KANSIO", help="tallenna tähän kansioon uusi CSV (<nimi>_matka.csv), jossa on jokaisen heiton tarkistuksen tulos")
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
        if rivit is None or (rivit and UUDET[1] in rivit[0]):    # muu CSV tai jo tarkistettu
            continue
        tulokset.append((p, rivit, arvioi(rivit)))

    laske = lambda t, *tilat: sum(x in tilat for x in t["tilat"])
    med = lambda t, p: "-" if t["puolet"].get(p, (None,))[0] is None else f"{100 * t['puolet'][p][0]:+.1f} %"
    print("matka = nopeuksista ja ajasta laskettu hog-viivojen väli verrattuna oikeaan (21,82 m)\n")
    print(f"{'tila':<11} {'vasen':>8} {'oikea':>8} {'ristiriita':>10} {'sama kivi':>9} {'tarkistettu':>11}  tiedosto")
    for p, rivit, t in sorted(tulokset, key=lambda x: (JARJESTYS[x[2]["tila"]], -laske(x[2], SAMA, RISTIRIITA), x[0])):
        print(f"{t['tila']:<11} {med(t, 'vasen'):>8} {med(t, 'oikea'):>8} {laske(t, RISTIRIITA):>10} {laske(t, SAMA):>9} {t['n']:>5} / {len(rivit):<3}  {p}")
        if a.heitot:
            for i, tila in enumerate(t["tilat"]):
                if tila in (SAMA, RISTIRIITA):
                    print(heittorivi(rivit, t, i))
        if a.tallenna and rivit:
            try:
                print(f"            tallennettu: {tallenna(p, a.tallenna, rivit, t)}")
            except FileExistsError as e:
                print(f"            ei tallennettu, tiedosto on jo olemassa: {e.filename}")
            except OSError as e:
                print(f"ei voitu tallentaa: {p} ({e})", file=sys.stderr)
                virheita += 1
    n = {tila: sum(t["tila"] == tila for _, _, t in tulokset) for tila in JARJESTYS}
    print(f"\n{len(tulokset)} heitto-CSV:tä: {n[PUOLI]}:ssä koko kentänpään matka on väärin, {n[RISTIRIITA]}:ssä vain yksittäisiä heittoja, {n[OK]} kunnossa, {n[EI_ARVIOTA]} ilman arviota."
          + (f" Virheitä {virheita}." if virheita else ""))
    return 1 if virheita else 0


if __name__ == "__main__":
    sys.exit(main())
