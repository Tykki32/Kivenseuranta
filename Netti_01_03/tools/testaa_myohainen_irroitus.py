"""Irroitus hog-viivan lahella ja sen jalkeen (liuku_irroitus.irroitus_muutos, netti_seuranta.laske_viivat) synteettisilla radoilla: python tools/testaa_myohainen_irroitus.py"""
import json
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np

import netti_live as nl
import netti_piirto as npi
import netti_seuranta as ns
import testaa_vakiot as tv

VIRHEITA = []


def tarkista(nimi, ehto):
    print(("ok    " if ehto else "VIRHE ") + nimi, flush=True)
    if not ehto:
        VIRHEITA.append(nimi)


def rata(Y_irr, kesto, a, siemen, harha, Y_loppu):
    """Synteettinen rata, jossa tyonto (kesto s, a m/s2) paattyy paikassa Y_irr: tyonnon alku haetaan puolittamalla."""
    lo, hi = -100.0, Y_irr
    for _ in range(25):
        m = 0.5 * (lo + hi)
        y = tv._heitto_tyonnolla(m, kesto, a, np.random.default_rng(0), v_liuku=1.9, y_loppu=Y_loppu)[3]
        lo, hi = (m, hi) if y is not None and y < Y_irr else (lo, m)
    return tv._heitto_tyonnolla(hi, kesto, a, np.random.default_rng(siemen), kohouma=harha, v_liuku=1.9, y_loppu=Y_loppu)


def viivat(Y_irr, kesto=0.6, a=0.5, siemen=0, harha=0.0, Y_loppu=950.0, jatko=True):
    t, X, Y, _ = rata(Y_irr, kesto, a, siemen, harha, Y_loppu)
    ok = np.random.default_rng(100 + siemen).random(len(t)) > 0.1
    vanha = ns.ESTIMAATTI["Y_r_jatko"]
    ns.ESTIMAATTI["Y_r_jatko"] = vanha if jatko else None
    try:
        return ns.laske_viivat(t[ok] * 30, X[ok], Y[ok], 30.0, 30.0)
    finally:
        ns.ESTIMAATTI["Y_r_jatko"] = vanha


def main():
    print("irroitus hog-viivan lahella ja sen jalkeen (viiva Y = 646 cm)")
    for Y_loppu, paikat in ((950.0, (600.0, 650.0, 720.0, 800.0)), (750.0, (610.0, 650.0))):
        for harha in (0.0, 1.5):
            for Y_irr in paikat:
                r = [viivat(Y_irr, siemen=s, harha=harha, Y_loppu=Y_loppu) for s in range(3)]
                v = sorted(x["irr_Y"] - Y_irr for x in r)
                tarkista(f"kuva {Y_loppu:.0f} cm:iin, harha {harha:.1f} cm, irroitus {Y_irr:.0f} cm: virhe {v[1]:+.0f} cm ({v[0]:+.0f} ... {v[-1]:+.0f})", abs(v[1]) <= 35.0 and max(map(abs, v)) <= 55.0)
    vanha, uusi = viivat(720.0, jatko=False), viivat(720.0)
    tarkista(f"irroitus 720 cm: ilman jatkoa tulos jai rajalle ({vanha['irr_Y']:.0f} cm) ja tyonto nakyi liian suurena ({vanha['nopeus_jalkeen'] - vanha['nopeus_ennen']:+.2f}, nyt {uusi['nopeus_jalkeen'] - uusi['nopeus_ennen']:+.2f} m/s)",
             vanha["irr_Y"] <= ns.ESTIMAATTI["Y_r_max"] + 15.0 and vanha["irr_rajalla"] and not uusi["irr_rajalla"] and uusi["nopeus_jalkeen"] - uusi["nopeus_ennen"] < vanha["nopeus_jalkeen"] - vanha["nopeus_ennen"] - 0.05)
    for Y_irr in (380.0, 480.0):
        v, u = viivat(Y_irr, jatko=False), viivat(Y_irr)
        tarkista(f"irroitus {Y_irr:.0f} cm: jatko ei muuta mitaan", all(repr(v[k]) == repr(u[k]) for k in v))
    import liuku_irroitus as li
    vaarat, ehjat = [], 0
    for Y_loppu in (750.0, 950.0):                                       # kivi irroitetaan 420 cm:ssa, ja sen paikka vaaristyy kuvan reunalla eteenpain: se ei saa nayttaa tyonnolta hog-viivan yli
        for s in range(3):
            t, X, Y, Y_irr = rata(420.0, 1.2, 0.5, s, 0.0, Y_loppu)
            ehjat += int((~li._karsi_loppu(t, Y)).sum())
            Y = Y + 8.0 * np.clip((Y - (Y.max() - 70.0)) / 70.0, 0.0, None) ** 2
            r = li.irroitus_muutos(t, X, Y, ns.ESTIMAATTI["Y_r_min"], ns.ESTIMAATTI["Y_r_max"], ns.ESTIMAATTI["min_jalkeen"], Y_r_jatko=ns.ESTIMAATTI["Y_r_jatko"])
            vaarat.append(999.0 if r["rajalla"] else abs(r["Y_r"] - Y_irr))
    tarkista(f"kuvan reunalla vaaristynyt paikka ei siirra irroitusta viivan yli: virhe enintaan {max(vaarat):.0f} cm", max(vaarat) <= 45.0)
    tarkista("ehjan radan loppua ei karsita", ehjat == 0)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "testaa_myohainen_irroitus_radat.json"), encoding="utf-8") as tied:
        radat = json.load(tied)                                          # oikeita ratoja (Ahrenberg, 874, 4636, 5180, 8020, 1159 ja 4636 s); kasi_irti_cm on katsottu videolta. Neljassa ensimmaisessa vanha tulos jai hakualueen ylareunalle, kahdessa viimeisessa alareunalle
    for q in radat:
        r = ns.laske_viivat(np.array(q["f"], float), np.array(q["X"]), np.array(q["Y"]), 25.0, 30.0)
        tarkista(f"oikea rata, kasi irti videolla {q['kasi_irti_cm']} cm: tulos {r['irr_Y']:.0f} cm{' (rajalla)' if r['irr_rajalla'] else ''} ei ole hog-viivan jalkeen", r["irr_Y"] <= ns.ESTIMAATTI["Y_r_max"] + 1.0
                 and (r["irr_rajalla"] or abs(r["irr_Y"] - q["kasi_irti_cm"]) <= 110.0))
    r = viivat(900.0, Y_loppu=920.0)
    tarkista(f"kivea tyonnetaan radan loppuun asti: tulos ({r['irr_Y']:.0f} cm) merkitaan rajalle", r["irr_rajalla"] and r["irr_myohemmin"])

    def vakaa(r, lopullinen=True):
        h = types.SimpleNamespace(viivat_hist=[r["irr_Y"]], viivat_loki=[])
        ns.Analyysi._aseta_viivat(h, r, 100, lopullinen)
        return r["vakaa"]
    tarkista("viivan jalkeinen irroitus on vakaa, rajalle jaanyt ei", vakaa(uusi) and not vakaa(r))

    print("viivan jalkeinen irroitus muissa luvuissa")
    a = 0.068
    v = dict(nopeus_hog1=2.00, nopeus_jalkeen=2.20, irr_Y=ns.HOG_KESKI_CM + 100.0)
    tarkista("mallit kayttavat irroituksen jalkeista nopeutta, kun kivea tyonnettiin viela viivalla", abs(ns.vapaa_nopeus_hog1(v) - np.sqrt(2.2 ** 2 + 2 * a * 1.0)) < 1e-9 and ns.hog_hog_aika_malli(v) < ns.hog_hog_aika_malli(dict(v, irr_Y=500.0)))
    tarkista("viivaa ennen irroitettu: nopeus viivalla mitataan radasta", ns.vapaa_nopeus_hog1(dict(v, irr_Y=600.0)) == 2.0)
    h = ns.Heitto(1, "vasen", "keltainen", 0, (0.0, -330.0))
    h.f_alku, h.f_loppu, h.tila, h.kivi_nro, h.hog1_f, h.viivat = 100, 400, "valmis", 1, 350.0, dict(uusi, vakaa=True)
    s = ns.heiton_suureet(h, 30.0)
    kirj = nl.Kirjaaja(None, hiljaa=True)
    rivi = dict(zip(kirj.OTSIKKO, kirj._rivi(1, h, dict(f_stop=None, aika_s=None, joukkue_yht_s=0.0), dict(paa=1, heitto_paassa=1))))
    tarkista(f"CSV: irroitus_ennen_hogia_m {rivi['irroitus_ennen_hogia_m']} on negatiivinen ja rajalla 0", float(rivi["irroitus_ennen_hogia_m"]) < -0.5 and rivi["irroitus_rajalla"] == 0)
    tarkista("paneeli: hogin jälkeen", any("hogin jälkeen" in x[2] for x in npi.paneelin_rivit(h, s)))
    h.viivat["irr_rajalla"] = True
    tarkista("paneeli: epävarma, kun muutosta ei loytynyt", any("epävarma" in x[2] for x in npi.paneelin_rivit(h, ns.heiton_suureet(h, 30.0))))
    h.viivat["irr_myohemmin"] = True
    tarkista("paneeli: tai myöhemmin", any("tai myöhemmin" in x[2] for x in npi.paneelin_rivit(h, ns.heiton_suureet(h, 30.0))))
    print("\nVIRHEITA: " + ", ".join(VIRHEITA) if VIRHEITA else "\nkaikki ok")
    return 1 if VIRHEITA else 0


if __name__ == "__main__":
    sys.exit(main())
