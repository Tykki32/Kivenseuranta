"""Yksikkotestit kaukopaan seurannan jatkokasittelylle: kiven vakioiden sovitus (netti_vakiot), kierteen yhdistelma (netti_kierre.yhdista), pysahtymishetki ja kohteen vaihtuminen
(netti_seuranta), joukkueiden kello (Analyysi.kello / kello_nyt).

    python tools/testaa_vakiot.py

Vakioiden sovitus testataan simuloidulla radalla (rata_malli.simuloi): tunnetut A, kappa, v0, omega0 -> rata 25 r/s, kohina 2 cm (B) -> sovitus palauttaa A:n ja kappan.
Poistumiskoodi 1, jos jokin testi epaonnistuu."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import netti_kierre as nk  # noqa: E402
import netti_seuranta as ns  # noqa: E402
import liuku_irroitus as li  # noqa: E402
import lepo_haku as lh  # noqa: E402
import netti_vakiot as nv  # noqa: E402
import rata_malli as rm  # noqa: E402

VIRHEITA = []


def tarkista(nimi, ehto, teksti=""):
    print(("  OK   " if ehto else "  VIRHE ") + nimi + (f": {teksti}" if teksti else ""))
    if not ehto:
        VIRHEITA.append(nimi)


def simuloitu_rata(A, kappa, v0, w0, s, kohina=2.0, fps=25.0, siemen=1):
    """Kaukopaan rata (t, X', Y', vahva) hog-viivalta (Y' = 646) pysahtymiseen; tunnetut A, kappa, v0 (m/s), w0 (rad/s), kaarron suunta s (+-1 X':ssa)."""
    P = np.array([[646.0, v0, w0, A, kappa]])
    t, Y = rm.simuloi(P, 0.0, 0.0, pysahdykseen=True)
    Y = Y[:, :, 0]
    tt = np.arange(0.0, t[-1], 1.0 / fps)
    y = np.interp(tt, t, Y[:, 0])
    S = np.interp(tt, t, Y[:, 3])
    H = np.interp(tt, t, Y[:, 4])
    x = 60.0 - 0.01 * S + s * H
    rng = np.random.default_rng(siemen)
    return tt, x + rng.normal(0, kohina, len(tt)), y + rng.normal(0, kohina, len(tt)), np.ones(len(tt), bool), float(Y[-1, 0])


def testaa_vakiot():
    print("kiven vakiot (netti_vakiot.sovita), simuloitu rata")
    for A, kappa, v0, w0, s in ((0.0062, 2.6, 0.85, 1.0, -1), (0.0075, 3.5, 1.0, 1.3, 1), (0.0055, 2.0, 0.75, 0.8, -1)):
        t, X, Y, vahva, y_pys = simuloitu_rata(A, kappa, v0, w0, s)
        om_mit = (float(t[len(t) // 2]), w0 * 0.97, 0.1)                    # kierron mittaus (3 % pieleen)
        r = nv.sovita(t, X, Y, vahva=vahva, omega=om_mit)
        tarkista(f"A {A} kappa {kappa}: sovitus onnistuu", bool(r.get("ok")), r.get("syy") or "")
        if r.get("ok"):
            tarkista("  A osuu (+-8 %)", abs(r["A"] - A) <= 0.08 * A, f"{r['A']:.4f} vs {A}")
            tarkista("  kappa osuu (+-20 %)", abs(r["kappa"] - kappa) <= 0.2 * kappa, f"{r['kappa']:.2f} vs {kappa}")
            tarkista("  kaarron suunta", r["kaarto_merkki"] == s)
            tarkista("  pysahtymispaikka (Y +-10 cm)", abs(r["ennuste"]["pysahtyy_Y_cm"] - y_pys) <= 10.0, f"{r['ennuste']['pysahtyy_Y_cm']:.0f} vs {y_pys:.0f}")
            tarkista("  kappa_ok (kierre rajattu)", bool(r["kappa_ok"]))
    t, X, Y, vahva, _ = simuloitu_rata(0.0062, 2.6, 0.85, 1.0, -1)
    r = nv.sovita(t, X, Y, vahva=vahva, omega=None)
    tarkista("ilman kierron mittausta A silti sovitetaan, kappa ei ole luotettava", bool(r.get("ok")) and not r["kappa_ok"])
    r = nv.sovita(t[:50], X[:50], Y[:50], vahva=vahva[:50])
    tarkista("liian lyhyt rata hylataan", not r["ok"], r.get("syy", ""))
    e = nv.ennusta(0.0062, 2.6, 646.0, 0.85, 1.0, -1, x0_cm=60.0)
    t2, X2, Y2, v2, y_pys2 = simuloitu_rata(0.0062, 2.6, 0.85, 1.0, -1, kohina=0.0)
    tarkista("ennusta: pysahtymispaikka (Y)", abs(e["pysahtyy_Y_cm"] - y_pys2) <= 1.0, f"{e['pysahtyy_Y_cm']:.0f} vs {y_pys2:.0f}")
    tarkista("ennusta: kaarto kohti -X'", e["pysahtyy_X_cm"] < 60.0 - 5.0, f"{e['pysahtyy_X_cm']:.0f}")
    tarkista("ennusta: polku alkaa lahtopaikasta", abs(e["polku"][0][1] - 646.0) < 1e-6 and len(e["polku"]) > 5)


def testaa_yhdista():
    print("kierteen yhdistelma (netti_kierre.yhdista)")
    om1, k = np.radians(80.0), 0.021
    t1, t2, tn, tf = 10.0, 28.0, 8.0, 31.0
    mn = (tn, om1, np.radians(6.0), True)
    mf = (tf, om1 * np.exp(-k * (tf - tn)), np.radians(6.0), True)
    tosi = om1 / (2 * np.pi * k) * (np.exp(-k * (t1 - tn)) - np.exp(-k * (t2 - tn)))
    r = nk.yhdista(mn, mf, t1, t2)
    tarkista("kaksi mittausta: N osuu (+-0,05)", abs(r["N"] - tosi) <= 0.05, f"{r['N']:.2f} vs {tosi:.2f}")
    tarkista("kaksi mittausta: vaimeneminen osuu (+-0,004 / s)", abs(r["k"] - k) <= 0.004, f"{r['k']:.4f}")
    tarkista("kaksi mittausta: epavarmuus pieni", r["N_sigma"] < 0.3, f"{r['N_sigma']:.2f}")
    r1 = nk.yhdista(mn, None, t1, t2)
    tarkista("vain heittopaa: N osuu vakiovaimenemisella", abs(r1["N"] - tosi) <= 0.05 and r1["N_sigma"] > r["N_sigma"], f"{r1['N']:.2f} +- {r1['N_sigma']:.2f}")
    mf_v = (tf, -mf[1], mf[2], True)
    rv = nk.yhdista(mn, mf_v, t1, t2)
    tarkista("etumerkit ristiriidassa: ristiriita, heittopaan etumerkki", rv["ristiriita"] and rv["N"] > 0)
    mf_k = (tf, om1 * 1.6, np.radians(6.0), True)
    rk = nk.yhdista(mn, mf_k, t1, t2)
    tarkista("omega kasvaa: ristiriita", rk["ristiriita"])
    rk2 = nk.yhdista(mn, (tf, om1 * 1.4, np.radians(5.0), True), t1, t2)
    tarkista("omega kasvaa 40 % (pienet mittausvirheet; ennakon leveys ei peita): ristiriita, N lahella heittopaan arviota", rk2["ristiriita"] and abs(rk2["N"] - nk.yhdista(mn, None, t1, t2)["N"]) <= 2.0 * rk2["N_sigma"], f"N {rk2['N']:.2f} +- {rk2['N_sigma']:.2f}")
    import kierreverkko as kvk
    yksin = kvk.yhdista_laki(mn, None, t1, t2, 2.1)["N"]
    tk_ = np.arange(0.0, 3.0, 0.04); kohina_ = 1.5 * np.sin(37.0 * tk_)
    a_ = kvk.kierteen_alku(tk_, np.where(tk_ < 1.0, 70.0 * (1.0 - tk_), 0.0) + kohina_, 1); b_ = kvk.kierteen_alku(tk_, -np.where(tk_ < 1.0, 70.0 * (1.0 - tk_), 0.0) + kohina_, -1)
    tarkista("kierteen alku löytyy kulmien taitteesta (kumpikin suunta)", a_ is not None and b_ is not None and abs(a_ - 1.0) <= 0.08 and abs(b_ - 1.0) <= 0.08, f"{a_} {b_}")
    a_ = kvk.kierteen_alku(tk_, (np.where(tk_ < 1.5, 90.0 * (1.5 - tk_), 0.0) + 90.0) % 180.0 - 90.0, 1)
    tarkista("kierteen alku: yli 90 asteen poikkeama avataan oikein", a_ is not None and abs(a_ - 1.5) <= 0.08, str(a_))
    tarkista("kierteen alku: tasainen kierre alusta asti tai nopeampi alku -> ei taitetta", kvk.kierteen_alku(tk_, kohina_, 1) is None and kvk.kierteen_alku(tk_, -np.where(tk_ < 1.0, 70.0 * (1.0 - tk_), 0.0), 1) is None)
    ero_ = np.where(tk_ < 0.6, 60.0 * (0.6 - tk_), 0.0); b_ = kvk.irti_radan_mukaan(tk_, ero_, np.ones(len(tk_), bool), 1.0)
    tarkista("irrotus jatketaan taaksepäin radan mukaan, kunnes lukemat poikkeavat radasta", 0.45 <= b_ <= 0.62, f"{b_:.2f}")
    ero_ = np.where(tk_ < 0.8, 30.0, 1.0); b_ = kvk.alku_pois(tk_, ero_, np.ones(len(tk_), bool), 0.2)
    tarkista("alku siirtyy myöhemmäksi, kun ensimmäiset lukemat ovat yhtenäisesti sivussa radasta", 0.7 <= b_ <= 0.85, f"{b_:.2f}")
    tarkista("yksi hyvä alku ei siirry, eikä alku mene viimeisen mittausjakson yli", kvk.alku_pois(tk_, np.zeros(len(tk_)), np.ones(len(tk_), bool), 0.2) == 0.2
             and kvk.alku_pois(tk_, np.full(len(tk_), 30.0), np.ones(len(tk_), bool), 0.2) <= tk_[-1] - kvk.ALKU_IKKUNA_S + 0.05)
    tarkista("irrotusta ei jatketa aukon yli", kvk.irti_radan_mukaan(tk_, np.zeros(len(tk_)), tk_ > 0.8, 1.0) >= 0.78)
    # kierrosmäärän lukitus kahvan kulmiin: kiertymä päästä päähän tiedetään kulmista täysiä kierroksia vaille, ja kaukopään kamera katsoo vastakkaiseen suuntaan (+180 astetta)
    for suunta in (1.0, -1.0):
        w = np.radians(2.5); a_, b_ = (10.0, suunta * np.radians(75.0), w, True), (24.0, suunta * np.radians(60.0), w, True); r0 = kvk.yhdista_laki(a_, b_, 10.0, 24.0, 2.1, 0.9)
        for poikkeama in (-40.0, 0.0, 40.0):
            kiertyma = r0["N"] * 360.0 + poikkeama; r1 = kvk.yhdista_laki(a_, b_, 10.0, 24.0, 2.1, 0.9, kulmat=(37.0, (37.0 + 180.0 + kiertyma) % 360.0))
            tarkista(f"kulmiin lukittu kierrosmäärä ({suunta:+.0f}, poikkeama {poikkeama:+.0f} astetta)", r1["lahde"] == "kulmista" and abs(r1["N"] * 360.0 - kiertyma) < 3.0 and r1["N_sigma"] < 0.02 and r1["p_lukitus"] > 0.95, f"{r1['N'] * 360.0:.1f} / {kiertyma:.1f}, p {r1['p_lukitus']:.3f}")
        r2 = kvk.yhdista_laki(a_, b_, 10.0, 24.0, 2.1, 0.9, kulmat=(37.0, (37.0 + r0["N"] * 360.0) % 360.0))
        tarkista("puoli kierrosta pielessä olevaan kulmaan ei lukita", r2["lahde"] == "kaksi mittausta" and r2["p_lukitus"] is None and abs(r2["N"] - r0["N"]) < 1e-9)
        # päiden kierteet ristiriidassa (väärä kivi tai törmäys): sopivakaan kulma ei lukitse kierrosmäärää, vaan se lasketaan heittopäästä
        b_r = (24.0, suunta * np.radians(5.0), w, True); r3 = kvk.yhdista_laki(a_, b_r, 10.0, 24.0, 2.1, 0.9); yksin_ = kvk.yhdista_laki(a_, None, 10.0, 24.0, 2.1, 0.9); lukot = []
        for kulma_ in range(0, 360, 15):
            r3k = kvk.yhdista_laki(a_, b_r, 10.0, 24.0, 2.1, 0.9, kulmat=(0.0, float(kulma_))); lukot.append(r3k["lahde"] == "ristiriita" and r3k["ristiriita"] and r3k["p_lukitus"] is None and abs(r3k["N"] - yksin_["N"]) < 1e-9 and r3k["N_sigma"] == r3["N_sigma"])
        tarkista(f"ristiriitaiset päät: mikään kulma ei lukitse ({suunta:+.0f})", all(lukot), f"{sum(lukot)} / {len(lukot)}, chi2 {r3['chi2']:.0f}")
        # kaukopään kierre epävarma: kierrosmäärä lukitaan kaukopään kulmaan, kun se on lähellä heittopäästä laskettua ennustetta ja epävarma kierre sopii siihen
        b_e = (24.0, suunta * np.radians(52.0), 4.0 * w, False); r4 = kvk.yhdista_laki(a_, b_e, 10.0, 24.0, 2.1, 0.9); kul_ = lambda p_: (0.0, (180.0 + yksin_["N"] * 360.0 + p_) % 360.0)
        tarkista(f"epävarma kaukopää ilman kulmaa: pelkkä heittopää ({suunta:+.0f})", r4["lahde"] == "heittopaa" and abs(r4["N"] - yksin_["N"]) < 1e-9)
        for poikkeama in (-30.0, 0.0, 30.0):
            r5 = kvk.yhdista_laki(a_, b_e, 10.0, 24.0, 2.1, 0.9, kulmat=kul_(poikkeama)); kiertyma = yksin_["N"] * 360.0 + poikkeama
            tarkista(f"epävarma kaukopää: lukitus kulmaan ({suunta:+.0f}, poikkeama {poikkeama:+.0f} astetta)", r5["lahde"] == "kulmista (kauko epavarma)" and abs(r5["N"] * 360.0 - kiertyma) < 3.0 and r5["N_sigma"] < 0.02 and not r5["ristiriita"] and r5["p_lukitus"] >= kvk.LUKITUS_P, f"{r5['N'] * 360.0:.1f} / {kiertyma:.1f}")
        for nimi_, b_x, p_x in (("kulma kaukana ennusteesta", b_e, 100.0), ("kierre ei sovi ennusteeseen", (24.0, suunta * np.radians(5.0), w, False), 0.0), ("vastakkainen kierre", (24.0, -suunta * np.radians(52.0), 4.0 * w, False), 0.0)):
            r6 = kvk.yhdista_laki(a_, b_x, 10.0, 24.0, 2.1, 0.9, kulmat=kul_(p_x))
            tarkista(f"epävarma kaukopää, {nimi_}: ei lukitusta ({suunta:+.0f})", r6["lahde"] == "heittopaa" and r6["p_lukitus"] is None and abs(r6["N"] - yksin_["N"]) < 1e-9 and r6["N_sigma"] == yksin_["N_sigma"])
        r7 = kvk.yhdista_laki(a_[:3] + (False,), b_, 10.0, 24.0, 2.1, 0.9, kulmat=kul_(0.0))
        tarkista(f"epävarma heittopää: ei lukitusta ({suunta:+.0f})", r7["lahde"] == "kaukopaa" and r7["p_lukitus"] is None)
    # oikeat heitot, jotka on tarkistettu videolta (Kalmari, THeEAsTpjXo): 13 = kivi pyöri kaukopäässä nopeammin kuin heittopäässä (joku koski siihen), 17 = tavallinen hidas kierre
    a_ = lambda t_, w_: (t_, np.radians(w_), np.radians(4.0), True)
    r13 = kvk.yhdista_laki(a_(0.02, 47.11), a_(17.93, 76.12), 0.0, 16.575, 2.04, kulmat=(156.0, 33.0)); r17 = kvk.yhdista_laki(a_(0.03, -35.72), a_(11.57, -15.64), 0.0, 10.406, 2.523, kulmat=(117.0, 0.0))
    tarkista("oikea heitto 13: kierre kasvoi matkalla -> ristiriita, ei lukitusta", r13["ristiriita"] and r13["p_lukitus"] is None, f"N {r13['N']:.2f} +- {r13['N_sigma']:.2f}, chi2 {r13['chi2']:.0f}")
    tarkista("oikea heitto 17: kierrosmäärä lukittuu kulmiin kuten ennen", r17["lahde"] == "kulmista" and abs(r17["N"] + 0.755) < 0.02, f"N {r17['N']:.3f}, chi2 {r17['chi2']:.1f}")
    # hidastumislaki: suljettu muoto ja koko radan kierrokset vastaavat askel askeleelta laskettua d omega / dt = -(A + B omega) / v^Q
    A_, B_, Q_ = kvk.HIDASTUMINEN_A, kvk.HIDASTUMINEN_B, kvk.HIDASTUMINEN_Q
    def askeltaen(om_, v_, T_, n_=40000):
        u_ = (np.arange(n_) + 0.5) / n_; kiertyma_ = 0.0; vv_ = np.maximum(v_(u_), 1e-4) ** Q_; h_ = T_ / n_
        for x_ in vv_:
            om_ = max(om_ - h_ * (A_ + B_ * om_) / x_, 0.0); kiertyma_ += om_ * h_
        return om_, kiertyma_ / 360.0
    for s_ in (1.0, -1.0):
        r_ = kvk.yhdista_laki((10.0, s_ * np.radians(80.0), np.radians(2.5), True), None, 10.0, 24.0, 2.1, 0.9); o_, n_h = askeltaen(80.0, lambda u_: 2.1 - 1.2 * u_, 14.0)
        tarkista(f"hidastumislaki hog-hog = askeltaen laskettu ({s_:+.0f})", abs(np.degrees(r_["omega2"]) - s_ * o_) < 0.05 and abs(r_["N"] - s_ * n_h) < 0.003, f"{np.degrees(r_['omega2']):.2f} / {s_ * o_:.2f}, N {r_['N']:.3f} / {s_ * n_h:.3f}")
        N_, sN_ = kvk.koko_rata(r_, 9.0, 10.0, 24.0, 32.0, 2.1); _, n_l = askeltaen(o_, lambda u_: 0.9 * (1.0 - u_) ** 0.8, 8.0)
        tarkista(f"koko radan kierrokset: loppu pysähtymiseen samalla lailla ({s_:+.0f})", abs(N_ - r_["N"] - s_ * (n_l + 80.0 / 360.0)) < 0.01 and sN_ >= r_["N_sigma"], f"{N_:.3f} / {r_['N'] + s_ * (n_l + 80.0 / 360.0):.3f}")
    tarkista("koko radan kierrokset: ei alkua eikä loppua -> sama kuin hog-hog", abs(kvk.koko_rata(r_, 10.0, 10.0, 24.0, 24.0)[0] - r_["N"]) < 1e-9)
    hyva = dict(kulma360_deg=10.0, suunta360=4.0, suunta360_osuus=1.0)
    tarkista("kahvan suunta: epävarma pää estää lukituksen", kvk.paiden_kulmat(hyva, hyva) == (10.0, 10.0) and kvk.paiden_kulmat(hyva, dict(hyva, suunta360=0.5)) is None and kvk.paiden_kulmat(hyva, dict(virhe="x")) is None and kvk.paiden_kulmat(None, hyva) is None)
    epav_ = dict(hyva, varma=False, ruutuja_puhdas=9, jaannos_deg=3.0, sopivia=0.9)
    tarkista("kahvan suunta: epävarman kaukopään kulma kelpaa vain, kun lukemat istuvat radalle", kvk.paiden_kulmat(hyva, epav_) == (10.0, 10.0) and all(kvk.paiden_kulmat(hyva, dict(epav_, **m)) is None for m in (dict(ruutuja_puhdas=7), dict(jaannos_deg=7.5), dict(sopivia=0.6)))
             and kvk.paiden_kulmat(hyva, dict(hyva, varma=False)) is None)
    m_ = kvk.verkko(); kuvat_ = np.random.default_rng(0).integers(0, 255, (4, 56, 56, 3), np.uint8); l1, l2 = kvk.ku.suuntaluku(m_, kuvat_, [20.0] * 4), kvk.ku.suuntaluku(m_, kuvat_, [200.0] * 4)
    tarkista("suuntaluku: vastakkainen kulma vaihtaa merkin", np.allclose(l1, -l2, atol=1e-3))
    for nimi_, mf_ in (("vastakkainen suunta", (tf, -2.0 * mn[1], np.radians(2.0), True)), ("moninkertainen kierre", (tf, 4.0 * mn[1], np.radians(2.0), True))):
        rl = kvk.yhdista_laki((mn[0], mn[1], mn[2], True), mf_, t1, t2, 2.1)
        tarkista(f"hidastumislaki, kaukopaassa {nimi_}: ristiriita, kierrosmaara heittopaasta", rl["ristiriita"] and rl["lahde"] == "ristiriita" and abs(rl["N"] - yksin) < 1e-6, f"N {rl['N']:.2f} vs {yksin:.2f}")
    tarkista("omega kasvaa 10 % (mittausvirheiden sisalla): ei ristiriitaa", not nk.yhdista(mn, (tf, om1 * 1.1, np.radians(5.0), True), t1, t2)["ristiriita"])
    tarkista("nopea vaimeneminen (k = 0,040, ~1,3 hajontaa): ei ristiriitaa", not nk.yhdista(mn, (tf, om1 * np.exp(-0.040 * (tf - tn)), np.radians(4.0), True), t1, t2)["ristiriita"])
    tarkista("hidas vaimeneminen (k = 0,003): ei ristiriitaa", not nk.yhdista(mn, (tf, om1 * np.exp(-0.003 * (tf - tn)), np.radians(4.0), True), t1, t2)["ristiriita"])


def testaa_pysahtymishetki():
    print("pysahtymishetki ja kohteen vaihtuminen (netti_seuranta)")
    fps = 30.0
    rng = np.random.default_rng(3)
    t = np.arange(0.0, 20.0, 1.0 / 25.0)
    v0, a = 0.8, 0.1
    t_s = v0 / a                                                             # pysahtyy 8 s kohdalla
    y = 640.0 - 100.0 * np.where(t < t_s, v0 * t - 0.5 * a * t * t, 0.5 * v0 * t_s)
    P = np.column_stack([60.0 + rng.normal(0, 2.5, len(t)), y + rng.normal(0, 2.5, len(t))])       # kohina levossakin ~2,5 cm
    F = np.round(t * fps)
    f_pys, X, Y = ns.pysahtymishetki(F, P, fps)
    tarkista("pysahtymishetki +-1,5 s", abs(f_pys / fps - t_s) <= 1.5, f"{f_pys / fps:.1f} s vs {t_s:.1f} s")
    tarkista("lepopaikka +-3 cm", abs(Y - y[-1]) <= 3.0 and abs(X - 60.0) <= 3.0)
    tarkista("ei kiihtymiskohtaa vapaassa liu'ussa", ns.kiihtymiskohta(F, P, fps) is None)
    # harva rata levossa: hidas vaihe ja lepo naytteistetaan harvemmin (B ei tule joka ruudulle), joten 45 viimeista paikkaa kattaisi liikkeen: lepopaikka ajan mukaan
    Ff = np.arange(0.0, 100.0)                                              # liike: tihea (joka ruutu), 330 -> 160 cm
    yf = 160.0 + 170.0 * (1.0 - Ff / 99.0) ** 2
    Fc = np.arange(100.0, 160.0, 5.0)                                       # hiipiminen: joka 5. ruutu (2 s), 160 -> 100 cm
    yc = 160.0 - 60.0 * (Fc - 100.0) / 55.0
    Fl = np.arange(160.0, 280.0, 6.0)                                       # lepo: joka 6. ruutu (4 s)
    Fh = np.concatenate([Ff, Fc, Fl])
    yh = np.concatenate([yf, np.minimum(yc, 160.0), np.full(len(Fl), 100.0)])
    yh = np.maximum(yh, 100.0)
    Ph = np.column_stack([60.0 + rng.normal(0, 1.0, len(Fh)), yh + rng.normal(0, 1.0, len(Fh))])
    f_h, Xh, Yh = ns.pysahtymishetki(Fh, Ph, fps)
    tarkista("harva lepo: lepopaikka +-3 cm (45 paikan ikkuna olisi sisaltanyt liikkeen)", abs(Yh - 100.0) <= 3.0 and abs(Xh - 60.0) <= 3.0, f"Y {Yh:.1f} X {Xh:.1f}")
    tarkista("harva lepo: pysahtymishetki lepoon saapumisen (5 s) ja sen +3 s valilla", 5.0 <= f_h / fps <= 8.0, f"{f_h / fps:.1f} s")
    P2 = P.copy()
    i0 = int(np.searchsorted(t, 6.5))                                        # hidas kivi (~25 cm/s) -> 1 m/s: toinen kohde
    P2[i0:, 0] += 100.0 * (t[i0:] - t[i0])
    ik = ns.kiihtymiskohta(F, P2, fps)
    tarkista("kohteen vaihtuminen havaitaan", ik is not None and abs(t[ik] - 6.5) <= 1.5, "" if ik is None else f"{t[ik]:.1f} s")
    # pelista poistuminen: kivi liukuu taka-viivan yli (Y' = -183 - 14,55 = -197,6 cm) nopeudella 100 cm/s
    tt = np.arange(0.0, 8.0, 1.0 / 25.0)
    Pu = np.column_stack([np.full(len(tt), 20.0), 300.0 - 100.0 * tt])
    Fu = np.round(tt * fps)
    fu = ns.poistumisruutu(Fu, Pu, fps)
    t_tosi = (300.0 - ns.PELI_TAKA_Y_CM) / 100.0
    tarkista("poistuminen taka-viivan yli (+-0,1 s)", fu is not None and abs(fu / fps - t_tosi) <= 0.1, "" if fu is None else f"{fu / fps:.2f} s vs {t_tosi:.2f} s")
    tarkista("pelissa pysyva kivi: ei poistumista", ns.poistumisruutu(Fu[:80], Pu[:80], fps) is None)
    # T-viivan ylitys: kivi kiihtyy hackista (Y = -290 cm) tasaisesti 1,0 m/s2 (nopeus T-viivalla ~ 2,2 m/s), kohina 2 cm
    rng = np.random.default_rng(5)
    ta = np.arange(0.0, 4.0, 1.0 / 25.0)
    Ya = -290.0 + 0.5 * 100.0 * 1.0 * np.maximum(ta - 0.3, 0.0) ** 2
    Fa = np.round(ta * fps)
    pts = [(f, y + rng.normal(0, 2.0), True) for f, y in zip(Fa, Ya)]
    t_tosi = 0.3 + np.sqrt(2.0 * (ns.KELLO_TVIIVA_Y_CM + 290.0) / 100.0)
    ft = ns.tviiva_ruutu(pts)
    tarkista("T-viivan ylitys (+-0,05 s)", ft is not None and abs(ft / fps - t_tosi) <= 0.05, "" if ft is None else f"{ft / fps:.3f} s vs {t_tosi:.3f} s")
    pts_a = [(f, y + rng.normal(0, 2.0) + (40.0 if i % 9 == 0 else 0.0), False) for i, (f, y) in enumerate(zip(Fa, Ya))]       # vain A-paikkoja, osa karkeita
    fa = ns.tviiva_ruutu(pts_a)
    tarkista("T-viivan ylitys A-paikoista karkeista huolimatta (+-0,1 s)", fa is not None and abs(fa / fps - t_tosi) <= 0.1, "" if fa is None else f"{fa / fps:.3f} s")
    tarkista("T-viivan ylitys: ei ylitysta -> None", ns.tviiva_ruutu([p for p in pts if p[1] < -150.0]) is None and ns.tviiva_ruutu(pts[:3]) is None)
    Ps = np.column_stack([-100.0 + 80.0 * tt, 100.0 - 5.0 * tt])               # sivuviivan yli (|X'| > 252 cm)
    fs = ns.poistumisruutu(Fu, Ps, fps)
    tarkista("poistuminen sivuviivan yli", fs is not None and abs(fs / fps - (ns.PELI_SIVU_X_CM + 100.0) / 80.0) <= 0.2)


class _H:
    """Heitto-korvike kellotestiin. tviiva = ruutu, jolla kiven etureuna osuu heittopaan T-viivaan (oletus: lahtoruutu); None = ei viela selvilla (heitto kesken)."""
    def __init__(self, tunnus, vari, puoli, f_alku, f_pys, tormays=None, tila="pysahtyi", f_ulos=None, tviiva=-1):
        self.tunnus, self.vari, self.puoli, self.f_alku, self.kivi_nro = tunnus, vari, puoli, f_alku, 1
        self._tviiva = f_alku if tviiva == -1 else tviiva
        self.tila, self.lopullinen = "valmis", True
        self.kauko = dict(tila=tila, f_pys=f_pys, tormays=tormays, f_ulos=f_ulos) if f_pys is not None else None
        self.viivat = None
        self.hog1_f = None
        self.hog2_f = None
        self.kierre = None

    def tviiva_f(self):
        return self._tviiva


class _N:
    """Kaukopaan seurannan naytteen korvike: ruutu, B-paikka (kivi() = True)."""
    def __init__(self, f, xy):
        self.f, self._xy = f, xy

    def kivi(self):
        return True

    def paikka(self):
        return self._xy


class _KS:
    """Kaukopaan seurannan korvike (Analyysi.kaukoseurannat): heitto h ja sen naytteet."""
    def __init__(self, h, naytteet):
        self.h = h
        self.heitto = type("KH", (), {})()
        self.heitto.naytteet = naytteet


def testaa_kello():
    print("joukkueiden kello (Analyysi.kello / kello_nyt)")
    fps = 30.0

    class An(ns.Analyysi):
        def __init__(self):                                                  # ei kameroita eika prosesseja
            self.fps = fps
            self.heitot = []
    an = An()
    # paa 1 (vasen): K1 lahtee 10 s, pysahtyy 30 s; P1 lahtee 55 s (miettimisaika 25 s), pysahtyy 75 s (tormays 72 s -> 76 s); K2 lahtee 80 s (4 s); paa 2 (oikea): P1 lahtee 200 s
    an.heitot = [_H(1, "keltainen", "vasen", 10 * fps, 30 * fps), _H(2, "punainen", "vasen", 55 * fps, 75 * fps, tormays=dict(f=72 * fps)),
                 _H(3, "keltainen", "vasen", 80 * fps, 100 * fps), _H(4, "punainen", "oikea", 200 * fps, 215 * fps)]
    k = an.kello()
    tarkista("paan ensimmaisella heitolla ei aikaa", k[1]["aika_s"] is None)
    tarkista("miettimisaika 25 s", abs(k[2]["aika_s"] - 25.0) < 1e-6, str(k[2]["aika_s"]))
    tarkista("tormays: pysahtyminen viimeistaan 4 s tormayksen jalkeen -> 80 - 76 = 4 s", abs(k[3]["aika_s"] - 4.0) < 1e-6, str(k[3]["aika_s"]))
    tarkista("uusi paa: ei aikaa (kello ei kay paiden valilla)", k[4]["aika_s"] is None and k[4]["paa"] == 2)
    tarkista("joukkueen aika yhteensa", abs(k[3]["joukkue_yht_s"] - 4.0) < 1e-6 and abs(k[4]["joukkue_yht_s"] - 25.0) < 1e-6, f"{k[3]['joukkue_yht_s']} / {k[4]['joukkue_yht_s']}")
    n = an.kello_nyt(60 * fps)                                               # P1 on lahtenyt, kello pysahtynyt (P1 liikkuu)
    tarkista("kello_nyt: heitto kaynnissa -> kello seis", n["kay"] is None and abs(n["yht"]["punainen"] - 25.0) < 1e-6)
    n = an.kello_nyt(78 * fps)                                               # P1:n pysahtyminen 76 s, K2 ei ole lahtenyt: keltaisen kello kay 2 s
    tarkista("kello_nyt: edellinen pysahtynyt -> vastavari kay", n["kay"] == "keltainen" and abs(n["juokseva_s"] - 2.0) < 1e-6, str(n["juokseva_s"]))
    n = an.kello_nyt(150 * fps)                                              # K2 pysahtyi 100 s, paa ei viela loppunut (3 heittoa): punainen kay
    tarkista("kello_nyt: kuluva aika kasvaa", n["kay"] == "punainen" and abs(n["juokseva_s"] - 50.0) < 1e-6)
    n = an.kello_nyt(210 * fps)
    tarkista("kello_nyt: uuden paan heitto kaynnissa: kello seis", n["kay"] is None)
    an.heitot = [_H(1, "keltainen", "vasen", 10 * fps, 40 * fps, f_ulos=30 * fps), _H(2, "punainen", "vasen", 60 * fps, 80 * fps)]
    k = an.kello()
    tarkista("pelista poistunut kivi: kello kay poistumishetkesta (60 - 30 = 30 s, ei 60 - 40 = 20 s)", abs(k[2]["aika_s"] - 30.0) < 1e-6, str(k[2]["aika_s"]))
    # kello pysahtyy vasta T-viivalla: K1 pysahtyy 30 s; P1 lahtee hackista 55 s, kivi osuu T-viivaan 58 s -> miettimisaika 28 s (ei 25 s)
    an.heitot = [_H(1, "keltainen", "vasen", 10 * fps, 30 * fps, tviiva=13 * fps), _H(2, "punainen", "vasen", 55 * fps, 75 * fps, tviiva=58 * fps),
                 _H(3, "keltainen", "vasen", 80 * fps, 100 * fps, tviiva=None)]
    an.heitot[2].tila, an.heitot[2].lopullinen = "liikkuu", False
    k = an.kello()
    tarkista("kello pysahtyy T-viivalla: 58 - 30 = 28 s", abs(k[2]["aika_s"] - 28.0) < 1e-6 and abs(k[2]["f_stop"] / fps - 58.0) < 1e-6, str(k[2]["aika_s"]))
    tarkista("kesken oleva heitto (T-viivaa ei vielae ylitetty): ei aikaa viela", k[3]["aika_s"] is None and k[3]["f_stop"] is None)
    n = an.kello_nyt(56.5 * fps)                                             # P1 on lahtenyt hackista (55 s), mutta ei ole viela T-viivalla: kello kay viela
    tarkista("kello_nyt: kivi lahtenyt hackista, T-viivalle matkaa: kello kay viela", n["kay"] == "punainen" and abs(n["juokseva_s"] - 26.5) < 1e-6, str(n["juokseva_s"]))
    n = an.kello_nyt(58.5 * fps)
    tarkista("kello_nyt: T-viiva ylitetty: kello seis, heiton aika 28 s", n["kay"] is None and abs(n["viim_aika_s"] - 28.0) < 1e-6 and abs(n["yht"]["punainen"] - 28.0) < 1e-6, str(n["viim_aika_s"]))
    an.heitot[1].tila = an.heitot[1].tila
    h_ei = _H(9, "punainen", "oikea", 300 * fps, 330 * fps, tviiva=None)
    an.heitot = [h_ei]
    an.heitot[0].tila, an.heitot[0].lopullinen = "valmis", True
    tarkista("T-viivaa ei mitattu, heitto valmis: lahto + oletusviive", abs(an.kello_ruutu(h_ei) / fps - (300 + ns.KELLO_TVIIVA_VIIVE_S)) < 1e-6)
    # mallipohjainen pysahtymisarvio (ei kaukopaan seurannan tulosta): P1 hog-viivan nopeus 1,9 m/s, ylittaa lahipaan hog-viivan 20 s
    p1 = _H(1, "punainen", "vasen", 10 * fps, None, tviiva=13 * fps)
    p1.viivat, p1.hog1_f = dict(nopeus_hog1=1.9, nopeus_jalkeen=2.0, irr_Y=300.0, vapaa_hidastuvuus=0.065, vapaa_matka_cm=300.0), 20 * fps
    k2 = _H(2, "keltainen", "vasen", 80 * fps, 100 * fps, tviiva=83 * fps)
    an.heitot = [p1, k2]
    v1, a1 = 1.9, ns.HIDASTUVUUS_TYYPILLINEN
    v2 = (v1 ** 2 - 2 * a1 * (ns.ETAISYYS_CM - 2 * ns.HOG_KESKI_CM) / 100.0) ** 0.5
    f_malli = 20 * fps + fps * (v1 - v2) / a1 + fps * min(v2 / ns.KAUKO_PYS_HIDASTUVUUS, ns.KELLO_ARVIO_MAX_S)
    tarkista("malli: pysahtymisruutu hog-nopeudesta (loppulaskenta, ei viim_f)", abs(an.pysahtyi_f(p1) - f_malli) < 1e-6, f"{an.pysahtyi_f(p1) / fps:.1f} s vs {f_malli / fps:.1f} s")
    tarkista("malli: miettimisaika = T-viiva - mallin pysahtyminen", abs(an.kello()[2]["aika_s"] - (83 * fps - f_malli) / fps) < 1e-6)
    an.viim_f = f_malli + 4.0 * fps
    tarkista("malli: alle 5 s mallin pysahtymisesta -> kello ei kay viela", an.pysahtyi_f(p1) is None and an.kello_nyt(f_malli + 1)["kay"] is None)
    an.viim_f = f_malli + 5.5 * fps
    tarkista("malli: yli 5 s mallin pysahtymisesta eika kivea nahty -> pysahtynyt mallin hetkella", abs(an.pysahtyi_f(p1) - f_malli) < 1e-6)
    n = an.kello_nyt(f_malli + 2 * fps)
    tarkista("kello_nyt: kello lahtee kayntiin mallin pysahtymishetkesta", n["kay"] == "keltainen" and abs(n["juokseva_s"] - 2.0) < 1e-6, str(n["juokseva_s"]))
    an.kaukoseurannat = [_KS(p1, [_N(an.viim_f - 40 + 4 * i, (20.0, 300.0 - 6.0 * i)) for i in range(10)])]            # kivi liikkuu (6 cm / 4 ruutua), viimeinen B-paikka alle 2 s sitten
    tarkista("malli: kivi nahty liikkeessa -> ei oleteta pysahtyneeksi", an.pysahtyi_f(p1) is None)
    an.kaukoseurannat = [_KS(p1, [_N(an.viim_f - 40 + 4 * i, (20.0 + (i % 2), 300.0 + (i % 3))) for i in range(10)])]    # kivi levossa (kohina)
    tarkista("malli: kivi levossa (B-kohina) -> pysahtynyt mallin hetkella", abs(an.pysahtyi_f(p1) - f_malli) < 1e-6)
    an.kaukoseurannat = []
    an.viim_f = 120 * fps
    p1.hog2_f = 40 * fps                                                                                                  # mitattu kaukopaan hog-ylitys antaa pysahtymisen ankkurin
    tarkista("malli: mitattu hog-ylitys kayttoon", abs(an.pysahtyi_f(p1) - (40 * fps + fps * min(v2 / ns.KAUKO_PYS_HIDASTUVUUS, ns.KELLO_ARVIO_MAX_S))) < 1e-6)
    p1.hog2_f = None
    p1.viivat["nopeus_hog1"] = 0.9                                                                                        # hidas kivi ei yllä kaukopaan hog-viivalle: pysahtyy matkalla (v / a)
    tarkista("malli: kivi ei yllä kaukopaan hog-viivalle -> pysahtyy v / a hog-ylityksesta", abs(an.pysahtyi_f(p1) - (20 * fps + fps * 0.9 / a1)) < 1e-6)
    p1.viivat = None
    tarkista("malli: ei viivaestimaattia -> heiton lahto + KELLO_ALKU_PYS_S", abs(an.pysahtyi_f(p1) - (p1.f_alku + fps * ns.KELLO_ALKU_PYS_S)) < 1e-6)
    an.viim_f = p1.f_alku + fps * (ns.KELLO_ALKU_PYS_S + 2.0)
    tarkista("malli: varaarvio ei ala ennen odotusaikaa", an.pysahtyi_f(p1) is None)
    an.viim_f = 120 * fps
    del an.viim_f


def _synteettinen_heitto(y_irr_alku, v_irr, rng, push=True):
    """Syntettinen heittopaan rata (25 r/s): tyonto levosta hackista, liuku (hidastuvuus 0,11 m/s2), myohainen tyonto (kasi kiihdyttaa kiven nopeuteen v_irr 0,5 s:ssa) ja vapaa lento (0,065 m/s2).
    X(Y): suora (suunta -3,4 astetta) + pieni kaarto. Palauttaa (t, X, Y, tosi irroituksen Y, tosi nopeus irroituksessa m/s)."""
    dt = 1.0 / 25.0
    t, y, v, ph = [0.0], [-330.0], [0.0], "tyonto"
    t_vaihe = 0.0
    while y[-1] < 750.0:
        tt, vv = t[-1], v[-1]
        if ph == "tyonto":
            a = 2.2
            if vv >= 1.75:
                ph = "liuku"
        elif ph == "liuku":
            a = -0.11
            if y[-1] >= y_irr_alku:
                ph, t_vaihe = ("tyonto2" if push else "vapaa"), tt
                v_a = vv
        if ph == "tyonto2":
            a = (v_irr - v_a) / 0.5
            if tt - t_vaihe >= 0.5:
                ph = "vapaa"
                y_irr, v_irr_tosi = y[-1], vv
        if ph == "vapaa":
            a = -0.065
        vv = max(vv + a * dt, 0.0)
        v.append(vv)
        y.append(y[-1] + 100.0 * 0.5 * (v[-1] + v[-2]) * dt)
        t.append(tt + dt)
    if not push:
        y_irr, v_irr_tosi = y_irr_alku, float(np.interp(y_irr_alku, y, v))
    t, y = np.array(t), np.array(y)
    X = -60.0 + np.tan(np.radians(-3.4)) * (y + 330.0) + 0.5 * 1e-5 * y ** 2
    return t, X + rng.normal(0, 0.12, len(t)), y + rng.normal(0, 0.5, len(t)), y_irr, v_irr_tosi


def testaa_irroitus():
    print("irroituksen tunnistus (liuku_irroitus.analysoi; vapaan lennon hanta vs kinkkihaku)")
    rng = np.random.default_rng(11)
    asetus = dict(ns.ESTIMAATTI)
    kk = asetus.pop("kohinakatto")
    t, X, Y, y_tosi, v_tosi = _synteettinen_heitto(440.0, 2.0, rng, push=True)
    r_h = li.analysoi(dict(t=t, X=X, Y=Y), kohinakatto=kk, menetelma="hanta", **asetus)
    r_k = li.analysoi(dict(t=t, X=X, Y=Y), kohinakatto=kk, menetelma="kinkki", esitieto=False, **{a: b for a, b in asetus.items() if a not in ("Y_r_max", "esitieto")})
    ti_h, ti_k = r_h["tila"], r_k["tila"]
    print(f"      (myohainen tyonto: tosi irroitus Y = {y_tosi:.0f} cm, nopeus {v_tosi:.2f} m/s; hanta: {ti_h['Y_cm']:.0f} cm, {ti_h['nopeus_m_s']:.2f} m/s, hid. {-ti_h['hidastuvuus_m_s2']:+.3f}; kinkki (ei esitietoa): {ti_k['Y_cm']:.0f} cm, {ti_k['nopeus_m_s']:.2f} m/s, hid. {-ti_k['hidastuvuus_m_s2']:+.3f})")
    tarkista("myohainen tyonto: irroitus tunnistetaan tyonnon loppuun (+-80 cm)", abs(ti_h["Y_cm"] - y_tosi) <= 80.0, f"{ti_h['Y_cm']:.0f} vs {y_tosi:.0f}")
    tarkista("myohainen tyonto: nopeus irroituksen jalkeen oikein (+-0,07 m/s)", abs(ti_h["nopeus_m_s"] - v_tosi) <= 0.07, f"{ti_h['nopeus_m_s']:.2f} vs {v_tosi:.2f}")
    tarkista("myohainen tyonto: vapaan lennon hidastuvuus ei ole kiihtyvyytta", -ti_h["hidastuvuus_m_s2"] >= 0.0, f"{-ti_h['hidastuvuus_m_s2']:+.3f}")
    tarkista("(vertailu) kinkkihaku ilman esitietoa tunnistaa irroituksen liian aikaisin ja aliarvioi nopeuden", ti_k["Y_cm"] < y_tosi - 80.0 and ti_k["nopeus_m_s"] < v_tosi - 0.07, f"{ti_k['Y_cm']:.0f} cm, {ti_k['nopeus_m_s']:.2f} m/s")
    t, X, Y, y_tosi, v_tosi = _synteettinen_heitto(430.0, 2.0, rng, push=False)               # sileä: irroitus ei nay radassa; nopeus silti oikein
    r = li.analysoi(dict(t=t, X=X, Y=Y), kohinakatto=kk, menetelma="hanta", **asetus)
    tarkista("sileä rata (ei tyontoa irroituksen alla): nopeus oikein (+-0,07 m/s)", abs(r["tila"]["nopeus_m_s"] - float(np.interp(r["tila"]["Y_cm"], Y, np.gradient(Y, t) / 100.0))) <= 0.07, f"{r['tila']['nopeus_m_s']:.2f}")
    tarkista("sileä rata: suunta oikein (+-0,4 astetta, tosi -3,4 + kaarto)", abs(r["tila"]["suunta_deg"] - (-3.4 + np.degrees(1e-5 * r["tila"]["Y_cm"]))) <= 0.4, f"{r['tila']['suunta_deg']:+.2f}")


def _heitto_tyonnolla(y_tyonto, kesto_s, a_tyonto, rng, ohjaus=0.0, kohouma=0.0, v_liuku=1.8, y_loppu=750.0):
    """Synteettinen heittopaan rata (25 r/s) tunnetulla irroituksella: tyonto levosta, tasainen liuku (nopeus v_liuku, hidastuvuus 0,10 m/s2), loppuun tyonto (kiihtyvyys a_tyonto m/s2, kesto kesto_s,
    alkaa kun Y = y_tyonto; a_tyonto = 0: ei tyontoa) ja irroituksen jalkeen vapaa lento (0,07 m/s2). Sivusuunta: suora (-3,4 astetta) + kasi ohjaa irroitukseen asti (kaarevuus `ohjaus` 1/cm),
    vapaassa lennossa kaarevuus 0,5e-5 1/cm. kohouma: hog-viivan harha kuten B-sovituksessa (netti_seuranta.HOG_HARHA_CM kerrottuna taman luvulla; Y:ssa nakyva). Palauttaa (t, X, Y, tosi irroituksen Y; None, jos kasi
    ei ole irronnut radan loppuun mennessa)."""
    dt = 1.0 / 25.0
    t, y, v, ph, t_ph = [0.0], [-330.0], [0.0], "tyonto0", 0.0
    y_irr = None
    while y[-1] < y_loppu:
        tt, vv = t[-1], v[-1]
        if ph == "tyonto0":
            a = 2.2
            if vv >= v_liuku:
                ph = "liuku"
        elif ph == "liuku":
            a = -0.10
            if y[-1] >= y_tyonto:
                ph, t_ph = ("tyonto", tt) if a_tyonto != 0.0 else ("vapaa", tt)
                if ph == "vapaa":
                    y_irr = y[-1]
        if ph == "tyonto":
            a = a_tyonto
            if tt - t_ph >= kesto_s:
                ph, y_irr = "vapaa", y[-1]
        if ph == "vapaa":
            a = -0.07
        vv = max(vv + a * dt, 0.0)
        v.append(vv)
        y.append(y[-1] + 100.0 * 0.5 * (v[-1] + v[-2]) * dt)
        t.append(tt + dt)
    t, y = np.array(t), np.array(y)
    d = y + 330.0
    c = np.where(y < (np.inf if y_irr is None else y_irr), ohjaus, 0.5e-5)                      # kaarevuus (1/cm); suunta jatkuva irroituksessa
    th = np.tan(np.radians(-3.4)) + np.concatenate([[0.0], np.cumsum(0.5 * (c[1:] + c[:-1]) * np.diff(d))])
    X = -60.0 + np.concatenate([[0.0], np.cumsum(0.5 * (th[1:] + th[:-1]) * np.diff(d))])
    Yh = y + (kohouma * np.interp(y, *np.array(ns.HOG_HARHA_CM, float).T, left=0.0, right=0.0) if kohouma else 0.0)
    return t, X + rng.normal(0, 0.12, len(t)), Yh + rng.normal(0, 0.5, len(t)), y_irr


def testaa_irroitus_muutos():
    print("irroituksen tunnistus: viimeinen merkitseva muutos (liuku_irroitus.irroitus_muutos)")
    rng = np.random.default_rng(5)
    for nimi, y_tyonto, kesto, a, ohjaus, raja in (("tyonnon loppu (+0,4 m/s2, 0,7 s)", 380.0, 0.7, 0.4, 0.0, 70.0), ("myohainen voimakas tyonto (+0,6 m/s2, 0,5 s)", 540.0, 0.5, 0.6, 0.0, 70.0),
                                                   ("loiva pitka tyonto (+0,25 m/s2, 1,2 s)", 330.0, 1.2, 0.25, 0.0, 90.0), ("sivusuunnan ohjaus loppuu (ei tyontoa)", 400.0, 0.0, 0.0, 6e-5, 70.0)):
        t, X, Y, y_tosi = _heitto_tyonnolla(y_tyonto, kesto, a, rng, ohjaus)
        if a == 0.0 and ohjaus != 0.0:
            y_tosi = y_tyonto                                                                    # ohjaus kestaa tyonnon alun paikkaan asti (a = 0: vapaa lento alkaa heti)
        ir = li.irroitus_muutos(t, X, Y, Y_r_max=ns.ESTIMAATTI["Y_r_max"], min_jalkeen=70.0)
        tarkista(f"{nimi}: irroitus oikeassa kohdassa (+-{raja:.0f} cm) ja merkitseva", ir is not None and abs(ir["Y_r"] - y_tosi) <= raja and ir["merkitseva"], f"{ir and round(ir['Y_r'])} vs {y_tosi:.0f}")
    t, X, Y, y_tosi = _heitto_tyonnolla(380.0, 0.0, 0.0, rng)                                    # ei tyontoa eika ohjausta: rata sileä, irroitus ei nay
    ir = li.irroitus_muutos(t, X, Y, Y_r_max=ns.ESTIMAATTI["Y_r_max"], min_jalkeen=70.0)
    tarkista("sileä rata: ei merkitsevaa irroitusta", ir is None or not ir["merkitseva"], f"{ir and (round(ir['Y_r']), round(ir['voimakkuus'], 2))}")
    t, X, Y, y_tosi = _heitto_tyonnolla(380.0, 0.7, 0.4, rng)
    ir = li.irroitus_muutos(t, X, Y, Y_r_max=ns.ESTIMAATTI["Y_r_max"], min_jalkeen=70.0)
    mp = ir["muutos_profiili"]
    tarkista("voimakkuusprofiili (kuvaa varten): skaaloittain, huippu irroituksen kohdalla", len(mp["S"]) == len(li.MUUTOS_SKAALAT_CM) and len(mp["S"][0]) == len(mp["Y"]) and abs(mp["Y"][int(np.argmax(np.max(mp["S"], axis=0)))] - ir["Y_r"]) <= 150.0,
             f"{len(mp['S'])} skaalaa x {len(mp['Y'])} kohtaa")
    # hog-viivan harha: B-sovituksen +1 cm kohouma (Y ~ 640) korjataan ennen tunnistusta: irroitus oikein, ja kohouman jalkeen nopeus ei heilahda
    t, X, Y, y_tosi = _heitto_tyonnolla(380.0, 0.7, 0.4, rng, kohouma=1.0)
    Yk = ns.korjaa_hog_harha(Y)
    ir_kork = li.irroitus_muutos(t, X, Yk, Y_r_max=ns.ESTIMAATTI["Y_r_max"], min_jalkeen=70.0)
    tarkista("hog-viivan harha korjattuna: irroitus oikein (+-70 cm)", ir_kork is not None and abs(ir_kork["Y_r"] - y_tosi) <= 70.0, f"{ir_kork and round(ir_kork['Y_r'])} vs {y_tosi:.0f}")
    def hog_poikkeama(y):                                                                      # nopeus hog-viivalla (suora mittaus) miinus irroituksen tilan ennuste samalle hetkelle
        ti = li.analysoi(dict(t=t, X=X, Y=y), kohinakatto=(0.8, 0.15), **{k: v for k, v in ns.ESTIMAATTI.items() if k != "kohinakatto"})["tila"]
        return ns.hog_ikkuna(t, X, y)["v_m_s"] - (ti["nopeus_m_s"] + ti["hidastuvuus_m_s2"] * (float(np.interp(646.0, y, t)) - ti["t_r"]))
    p_kork = hog_poikkeama(Yk)
    tarkista("hog-viivan harha korjattuna: hog-viivan nopeus sopii irroituksen jalkeiseen vapaaseen lentoon (< 0,02 m/s)", abs(p_kork) < 0.02, f"{p_kork:+.3f}")
    # osittainen rata: tyonto jatkuu viela radan lopussa -> irroitus ei ole viela tapahtunut (ehdokasalueen ylareuna)
    t, X, Y, y_tosi = _heitto_tyonnolla(380.0, 3.0, 0.45, rng)
    m = Y < 560.0
    ir = li.irroitus_muutos(t[m], X[m], Y[m], Y_r_max=ns.ESTIMAATTI["Y_r_max"], min_jalkeen=70.0)
    tarkista("tyonto jatkuu radan lopussa: irroitus = ehdokasalueen ylareuna, ei merkitseva", ir is not None and ir["tyonto_jatkuu"] and not ir["merkitseva"] and ir["Y_r"] >= Y[m].max() - 80.0, f"{ir and round(ir['Y_r'])} (rata {Y[m].max():.0f})")
    tarkista("harhakorjaus: nolla taulukon ulkopuolella, kohouma enintaan 1,5 cm", float(ns.korjaa_hog_harha(np.array([300.0, 450.0, 750.0])).tolist() == [300.0, 450.0, 750.0]) and 0.5 <= float(np.max(np.array([590.0, 640.0, 700.0]) - ns.korjaa_hog_harha(np.array([590.0, 640.0, 700.0])))) <= 1.5)


def testaa_vakaa():
    print("estimaatin 'vakaa'-lippu (Analyysi._aseta_viivat): rata kattaa koko irroituksen hakualueen")
    import types
    kattava_y = ns.ESTIMAATTI["Y_r_max"] + ns.ESTIMAATTI["min_jalkeen"]

    def estimaatit(y_max, irr=(300.0, 305.0, 310.0), merkitseva=True, lopullinen=False):
        h = types.SimpleNamespace(viivat_hist=[], viivat_loki=[])
        out = []
        for y in irr:
            r = dict(irr_Y=y, merkitseva=merkitseva, Y_max=y_max, vapaa_matka_cm=y_max - y, irr_virhe_deg=0.1, irr_suunta_deg=1.0, irr_X=0.0, liuku_a=0.0, liuku_b=0.0)
            ns.Analyysi._aseta_viivat(h, r, 100, lopullinen)
            out.append(r["vakaa"])
        return out
    tarkista("lyhyt rata (ei kata hakualuetta): ei vakaa, vaikka estimaatit pysyvat paikallaan ja vapaata lentoa on > 250 cm", estimaatit(kattava_y - 20.0) == [False, False, False], str(estimaatit(kattava_y - 20.0)))
    tarkista("kattava rata: vakaa, kun kaksi peräkkäistä estimaattia eroaa < 30 cm", estimaatit(kattava_y + 20.0) == [False, True, True], str(estimaatit(kattava_y + 20.0)))
    tarkista("kattava rata, irroitus hyppaa > 30 cm: ei vakaa", estimaatit(kattava_y + 20.0, irr=(300.0, 400.0)) == [False, False], str(estimaatit(kattava_y + 20.0, irr=(300.0, 400.0))))
    tarkista("ei merkitseva: ei vakaa (kattavallakaan radalla)", estimaatit(kattava_y + 20.0, merkitseva=False) == [False, False, False])
    tarkista("lopullinen estimaatti: vakaa, kun merkitseva (rata keskeytyi ennen hakualueen kattamista)", estimaatit(kattava_y - 60.0, lopullinen=True) == [True, True, True])


def _aikaperusta_rata(R, rng, kesto=5.0, v0=2.2, a=-0.07, aukot=((12, 15), (45, 52))):
    """Synteettinen heittopaan rata (Y cm, ruutunumero 30 r/s -videossa) tunnetulla liikkeella Y(tau) = -330 + 100 (v0 tau + a tau^2 / 2) (tau = todellinen aika, s), kun kuvan lahderuudut tulevat
    R = 25 r/s (kopioruutu joka kuudes: ruudun sisalto = lahderuudun viimeisin) tai R = 30 r/s (kivi liikkuu 30 askelta / s, joka kuudes ruutu vanha). B-aukkoja (kivea ei loydy) kohdissa aukot."""
    f, Y, tau = [], [], []
    for m in range(int(kesto * 30)):
        if m % 6 == 5:                                   # kopioruutu: sisalto = edellinen, tracker ohittaa
            continue
        t_lahde = (m * 25 // 30) / 25.0 if R == 25 else m / 30.0
        f.append(5000 + m); tau.append(t_lahde); Y.append(-330 + 100 * (v0 * t_lahde + 0.5 * a * t_lahde ** 2) + rng.normal(0, 0.4))
    f, Y, tau = np.array(f, float), np.array(Y), np.array(tau)
    keep = Y > 0
    f, Y, tau = f[keep], Y[keep], tau[keep]
    ok = np.ones(len(f), bool)
    for a_, b_ in aukot:
        ok[a_:b_] = False
    return f[ok], Y[ok], tau[ok]


def testaa_aikaperusta():
    print("aikaperusta: lahderuutujen taajuus R radan omasta liikkeesta (25 r/s ja 30 r/s -kadenssi), aukot radassa")
    import aikaperusta as ap
    rng = np.random.default_rng(11)
    for R in (25, 30):
        f, Y, tau = _aikaperusta_rata(R, rng)
        aj = ap.Aikajana(f, Y)
        t = aj.aika(f)
        c = np.polyfit(t - t.mean(), Y, 2)
        v = (c[1] - (-0.07 * 100) * 0) / 100.0                       # nopeus keskella (m/s)
        v_tosi = (2.2 - 0.07 * (t.mean() - t[0] + (tau[0] if False else 0))) if False else None
        c_tosi = np.polyfit(tau - tau.mean(), Y, 2)
        tarkista(f"R = {R}: taajuus tunnistetaan", aj.R == R, f"arvio {aj.R}")
        tarkista(f"R = {R}: nopeus (Y(t):n sovituksesta) +-2 % oikeasta", abs(c[1] / c_tosi[1] - 1.0) < 0.02, f"{c[1] / 100:.3f} vs {c_tosi[1] / 100:.3f} m/s")
        tarkista(f"R = {R}: hidastuvuus +-0,01 m/s2", abs(2 * c[2] - 2 * c_tosi[2]) / 100.0 < 0.01, f"{-2 * c[2] / 100:.3f} vs {-2 * c_tosi[2] / 100:.3f} m/s2")
        d = aj.j - aj.R * aj.f / 30.0
        tarkista(f"R = {R}: lahdeindeksin ajautuma seinakelloon nahden rajoissa (vaihtelu <= 4)", float(np.ptp(d - np.median(d))) <= 4.0, f"{np.ptp(d - np.median(d)):.1f}")


def testaa_aikaperusta_kopioton():
    """Turun 60 r/s -video 50 r/s -kamerasta, joka toinen ruutu analyysiin (valit 40, 40, 20 ms, ei kopioruutuja): seinakello (kello=True) antaa oikean nopeuden;
    vanha lahdeindeksi venytti aikaa (nopeus 15-25 % liian pieni). Kopiollinen virta (Hyvinkaa, 25 r/s) kuten ennen."""
    print("aikaperusta: kopioton virta (Turku 60 r/s, 50 r/s -kamera) seinakellolla; kopiollinen kuten ennen")
    import aikaperusta as ap
    import netti_seuranta as ns
    rng = np.random.default_rng(4)
    f = np.arange(0, 330, dtype=float)                                   # analyysiruudut (30 r/s)
    tau = np.floor((2 * f + 1 + 3) * 5 / 6) / 50.0                       # konttiruutu 2f+1 -> 50 r/s -lahderuutu
    t0 = 2.0
    liike = np.clip(tau - t0, 0, None)
    Y = -300 + 200.0 * liike - 0.5 * 7.0 * liike ** 2 + rng.normal(0, 0.8, len(f))          # 2,00 m/s, hidastuvuus 0,07 m/s2
    X = rng.normal(0, 0.8, len(f))
    aj = ap.Aikajana(f, Y, kello=True)
    tarkista("kello: aika = ruutunumero / 30, ei kaksoiskappaleita", bool(np.allclose(aj.aika(f), f / 30.0)) and not aj.kopio and aj.R == 30.0)
    tarkista("kopioton(): 30 r/s erillisia ruutuja -> kello, 25 r/s (Hyvinkaa) -> lahdeindeksi", ns.kopioton(30.0, 30.0) and not ns.kopioton(25.0, 30.0))
    v_tosi = 2.0 - 0.07 * 3.0                                            # nopeus 3 s liikkeelle lahdon jalkeen
    for nimi, fl in (("kello (kopioton virta)", 30.0), ("lahdeindeksi (vanha)", 25.0)):
        t, _, Yk, _ = ns.valmistele_rata(f, X, Y, fl, 30.0, korjaa=False)
        m = (t > t0 + 1.0) & (t < t0 + 5.0)
        v = np.polyfit(t[m] - (t0 + 3.0), Yk[m], 2)[1] / 100.0
        if fl == 30.0:
            tarkista(f"{nimi}: nopeus +-2 % oikeasta", abs(v / v_tosi - 1.0) < 0.02, f"{v:.3f} vs {v_tosi:.3f} m/s")
        else:
            print(f"  ({nimi}: {v:.3f} vs {v_tosi:.3f} m/s)")


def testaa_kalibroinnin_tarkistus():
    print("tarkista_kalibrointi: kuvan siirtyma kansion moodikuvaan nahden (synteettinen video, tunnetut siirrot)")
    import shutil
    import tempfile
    import cv2
    import tarkista_kalibrointi as tk
    rng = np.random.default_rng(5)
    kuva = cv2.GaussianBlur(rng.normal(128, 60, (1080, 1920)).astype(np.float32), (0, 0), 3.0)         # staattinen tekstuuri: kaikissa ikkunoissa gradienttia
    kuva = np.clip(kuva + 40 * np.sin(np.arange(1920) / 37.0)[None, :], 0, 255).astype(np.uint8)
    tmp = tempfile.mkdtemp()
    try:
        for puoli in ("vasen", "oikea"):
            x, y, w, h = tk.kn.PUOLET[puoli]
            cv2.imwrite(os.path.join(tmp, f"moodikuva_{puoli}.png"), cv2.rotate(cv2.cvtColor(kuva[y:y + h, x:x + w], cv2.COLOR_GRAY2BGR), cv2.ROTATE_90_COUNTERCLOCKWISE))
        for nimi, (sx, sy) in (("sama", (0.0, 0.0)), ("siirretty", (6.0, -4.0))):
            siirretty = cv2.warpAffine(kuva, np.float32([[1, 0, sx], [0, 1, sy]]), (1920, 1080), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            polku = os.path.join(tmp, f"{nimi}.avi")
            kirj = cv2.VideoWriter(polku, cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (1920, 1080))
            for _ in range(30):
                kirj.write(cv2.cvtColor(siirretty, cv2.COLOR_GRAY2BGR))
            kirj.release()
            t = tk.siirtymat(polku, tmp, n=8, alku_s=0.0)
            for puoli in ("vasen", "oikea"):
                sopii, _ = tk.arvioi(t[puoli])
                if nimi == "sama":
                    tarkista(f"{puoli}: sama kuva sopii", sopii is True and abs(t[puoli]["dx"]) < 0.3 and abs(t[puoli]["dy"]) < 0.3, f"dx {t[puoli].get('dx')}")
                else:
                    tarkista(f"{puoli}: siirto (6, -4) px mitataan ja kalibrointi hylataan", sopii is False and abs(t[puoli]["dx"] - sx) < 0.5 and abs(t[puoli]["dy"] - sy) < 0.5, f"dx {t[puoli].get('dx'):.2f} dy {t[puoli].get('dy'):.2f}")
            # --ref-ulos / --ref: vertailukuvat luetaan videosta kerran (uusi_kalibrointi.py lukee ne taustalla kalibroinnin aikana), vertailu tehdaan myohemmin lukematta videota
            import contextlib
            import io
            ref = tk.kh.referenssi(polku, n=8, alku_s=0.0)
            npz = os.path.join(tmp, f"{nimi}_ref.npz")
            vanha_ref, vanha_argv = tk.kh.referenssi, sys.argv
            try:
                tk.kh.referenssi = lambda video, n=96, alku_s=30.0: ref
                sys.argv = ["tarkista_kalibrointi.py", polku, "--ref-ulos", npz]
                r1 = tk.main()
                tk.kh.referenssi = lambda *a, **k: (_ for _ in ()).throw(AssertionError("video luettiin uudelleen"))
                sys.argv = ["tarkista_kalibrointi.py", polku, "--kansio", tmp, "--ref", npz]
                ulos = io.StringIO()
                with contextlib.redirect_stdout(ulos):
                    r2 = tk.main()
            finally:
                tk.kh.referenssi, sys.argv = vanha_ref, vanha_argv
            samat = all(tk.arvioi(t[puoli])[1] in ulos.getvalue() for puoli in ("vasen", "oikea"))
            tarkista(f"{nimi}: --ref-ulos tallentaa mediaanikuvat ja --ref vertaa niihin lukematta videota; tulos ja paluukoodi kuten suoraan", r1 == 0 and r2 == (0 if nimi == "sama" else 1) and samat, f"{r1} {r2} {ulos.getvalue()!r}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def testaa_videon_luku():
    print("videon_luku: ruudut usealla lukijalla rinnakkain = yhdella lukijalla; kalibrointi_netti.moodikuvat lukee kaikki puoliskot yhdella videon luvulla ja antaa saman kuin ennen")
    import contextlib
    import io
    import shutil
    import tempfile
    import cv2
    import kalibrointi_netti as kn
    import videon_luku as vl
    rng = np.random.default_rng(3)
    pohja = np.clip(cv2.GaussianBlur(rng.normal(80, 25, (1080, 1920, 3)).astype(np.float32), (0, 0), 3.0), 30, 130)
    tmp = tempfile.mkdtemp()
    try:
        polku = os.path.join(tmp, "v.avi")
        kirj = cv2.VideoWriter(polku, cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (1920, 1080))
        for i in range(20):                                                                        # ruutu i: vasen puolisko kirkastuu 5 / ruutu, oikea tummenee 2 / ruutu (jarjestys- ja puoliskovirheet nakyvat)
            kuva = pohja.copy()
            kuva[:, :960] += 5 * i
            kuva[:, 960:] -= 2 * i
            kirj.write(np.clip(kuva, 0, 255).astype(np.uint8))
        kirj.release()
        fps, n = vl.tiedot(polku)
        tarkista("tiedot: ruutunopeus ja ruutujen maara", abs(fps - 30.0) < 1e-6 and n == 20, f"{fps} {n}")
        paikat = [0, 7, 3, 19, 12, 5]
        yksi = vl.lue_ruudut(polku, paikat, lambda k: k.copy(), saikeita=1)
        monta = vl.lue_ruudut(polku, paikat, lambda k: k.copy(), saikeita=4)
        tarkista("lue_ruudut: usea lukija antaa tarkalleen samat ruudut kuin yksi, pyydetyssa jarjestyksessa", len(monta) == len(paikat) and all(a is not None and b is not None and np.array_equal(a, b) for a, b in zip(yksi, monta)))
        vasen = [float(k[:, :960].mean()) for k in monta]
        tarkista("lue_ruudut: oikea ruutu oikeassa kohdassa (vasen puolisko kirkastuu 5 / ruutu)", all(abs((vasen[j] - vasen[0]) - 5.0 * (paikat[j] - paikat[0])) < 2.0 for j in range(len(paikat))), str([round(v, 1) for v in vasen]))
        osa = vl.lue_ruudut(polku, [2, 40, 5, 99], lambda k: int(k.mean()), saikeita=3)
        tarkista("lue_ruudut: videon ulkopuolinen paikka -> None, muut ruudut luetaan", osa[0] is not None and osa[1] is None and osa[2] is not None and osa[3] is None, str(osa))
        tarkista("lue_ruudut: ei paikkoja -> tyhja lista", vl.lue_ruudut(polku, []) == [])
        tarkista("lue_ruudut: lukijoita ei ole enempaa kuin paikkoja (1 paikka, 8 saietta)", len(vl.lue_ruudut(polku, [4], saikeita=8)) == 1)

        def vanha_moodikuva(puoli, vali_s, max_s):                                                 # kalibrointi_netti.moodikuva ennen: yksi lukija, yksi puolisko kerrallaan, haku jokaiselle ruudulle
            x, y, w, h = kn.PUOLET[puoli]
            cap = cv2.VideoCapture(polku)
            ruudut = []
            for k in [int(t * 30.0) for t in np.arange(0.0, max_s, vali_s) if int(t * 30.0) < 20]:
                cap.set(cv2.CAP_PROP_POS_FRAMES, k)
                ok, fr = cap.read()
                if not ok:
                    break
                ruudut.append(fr[y:y + h, x:x + w])
            cap.release()
            return cv2.rotate(np.median(np.stack(ruudut, axis=0), axis=0).astype(np.uint8), cv2.ROTATE_90_COUNTERCLOCKWISE), len(ruudut)
        kutsut = []
        alkup = vl.lue_ruudut
        vl.lue_ruudut = lambda *a, **k: (kutsut.append(len(a[1])), alkup(*a, **k))[1]
        try:
            m = kn.moodikuvat(polku, ("vasen", "oikea"), vali_s=0.1, max_s=0.6)
            kutsut_kaksi = list(kutsut)
            yksin = kn.moodikuva(polku, "oikea", vali_s=0.1, max_s=0.6)
        finally:
            vl.lue_ruudut = alkup
        tarkista("moodikuvat: molemmat puoliskot yhdella videon luvulla (yksi lue_ruudut-kutsu, 6 ruutua)", kutsut_kaksi == [6] and set(m) == {"vasen", "oikea"}, str(kutsut_kaksi))
        for puoli in ("vasen", "oikea"):
            v_kuva, v_n = vanha_moodikuva(puoli, 0.1, 0.6)
            tarkista(f"moodikuvat: {puoli} tarkalleen sama moodikuva ja ruutumaara kuin ennen", m[puoli][1] == v_n == 6 and m[puoli][0].shape == v_kuva.shape and bool(np.array_equal(m[puoli][0], v_kuva)), f"{m[puoli][1]} {v_n}")
        tarkista("moodikuva (yksi puolisko) antaa saman kuin moodikuvat", yksin[1] == m["oikea"][1] and bool(np.array_equal(yksin[0], m["oikea"][0])))
        tarkista("moodikuvat: puoliskot eroavat toisistaan (vasen kirkkaampi kuin oikea)", float(m["vasen"][0].mean()) > float(m["oikea"][0].mean()) + 5.0, f"{m['vasen'][0].mean():.1f} vs {m['oikea'][0].mean():.1f}")
        # ruutu, jota ei saada luetuksi (verkkovirhe): jaa pois, muut ruudut kelpaavat; ei yhtaan ruutua -> selva virhe
        cap = cv2.VideoCapture(polku)
        ok, kuva0 = cap.read()
        cap.release()
        vl.lue_ruudut = lambda video, paikat, kasittele=None, saikeita=4: [None if i == 1 else kasittele(kuva0) for i in range(len(paikat))]
        try:
            m2 = kn.moodikuvat(polku, ("vasen",), vali_s=0.1, max_s=0.6)
            vl.lue_ruudut = lambda video, paikat, kasittele=None, saikeita=4: [None] * len(paikat)
            try:
                kn.moodikuvat(polku, ("vasen",), vali_s=0.1, max_s=0.6)
                virhe = None
            except RuntimeError as e:
                virhe = str(e)
        finally:
            vl.lue_ruudut = alkup
        tarkista("moodikuvat: lukematon ruutu jaa pois, muut kelpaavat (5 / 6)", m2["vasen"][1] == 5, str(m2["vasen"][1]))
        tarkista("moodikuvat: yhtaan ruutua ei saatu luetuksi -> RuntimeError", virhe is not None and "ruutua" in virhe, str(virhe))
        # kalibroi_puoli kayttaa valmista moodikuvaa eika lue videota uudelleen
        vanha_mk = kn.moodikuva
        kn.moodikuva = lambda *a, **k: (_ for _ in ()).throw(AssertionError("moodikuva luettiin uudelleen"))
        try:
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    kn.kalibroi_puoli(polku, "vasen", tmp, moodi=(np.zeros((890, 960, 3), np.uint8), 5))
                tulos = "ei virhetta"
            except RuntimeError as e:                                                              # tyhjasta kuvasta ei loydy rengasta: kalibrointi eteni valmiilla moodikuvalla renkaiden hakuun asti
                tulos = str(e)
            except AssertionError as e:
                tulos = f"LUETTIIN: {e}"
        finally:
            kn.moodikuva = vanha_mk
        tarkista("kalibroi_puoli(moodi=...): valmista moodikuvaa kaytetaan, videota ei lueta uudelleen", "rengasta" in tulos, tulos)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def testaa_kalibroinnin_uskottavuus():
    """Renkaan rako (moodikuvassa renkaan paalla seisova pelaaja / kivi) suljetaan isommallakin sulkemisella, ja epauskottava kalibrointi hylataan (Seniorien SM 12/2026:
    alun moodikuvasta ei loytynyt rengasta, ja varakalibrointi koko videon yli antoi k1 -1,1: peli jai ilman heittoja)."""
    print("\n== kalibroinnin uskottavuus ja renkaan rako ==")
    import contextlib
    import io
    import tempfile
    import cv2
    import kalibrointi_netti as kn

    def kuva(rako):
        im = np.full((960, 890, 3), 230, np.uint8)
        for (w, h), vari in (((180, 630), (200, 120, 30)), ((126, 420), (230, 230, 230)), ((58, 208), (40, 40, 200)), ((18, 54), (230, 230, 230))):
            cv2.ellipse(im, ((300, 480), (w, h), 0), vari, -1)
        if rako:
            cv2.rectangle(im, (195, 480 - rako // 2), (250, 480 + rako // 2), (230, 230, 230), -1)
        return im

    def loytyy(rako, sulkemiset):
        alk = kn.RENGAS_SULKEMISET_PX
        kn.RENGAS_SULKEMISET_PX = sulkemiset
        try:
            e = kn.etsi_renkaat(kuva(rako))
            return abs(e["sin_ulko"][1][0] - 180) < 5 and abs(e["sin_ulko"][1][1] - 630) < 8
        except RuntimeError:
            return False
        finally:
            kn.RENGAS_SULKEMISET_PX = alk
    tarkista("ehja rengas loytyy", loytyy(0, kn.RENGAS_SULKEMISET_PX))
    import kalibrointi_perus as kp

    def sisa_sulkemisella(rako, k):
        m = cv2.morphologyEx(kp.create_blue_mask(kuva(rako)), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        return kp.find_house_pair(m, kp.NEAR_BLUE_MIN_AREA, kp.NEAR_BLUE_MIN_RATIO, kp.NEAR_BLUE_MIN_SIZE_RATIO)[1] is not None
    tarkista("35 px:n rako sinisessa renkaassa: sulkeutuu nykyisilla sulkemisilla (vanhat 9-25 px eivat riittaneet), loytyy",
             loytyy(35, kn.RENGAS_SULKEMISET_PX) and sisa_sulkemisella(35, kn.RENGAS_SULKEMISET_PX[-1]) and not sisa_sulkemisella(35, 25))
    # yli 51 px rako (kulunut kohta, jossa sininen nakyy harmaana: Sauna Open 2026, Kalpamaa-Kauste vasen): sulkeminen ei riita, rengas haetaan saateittain
    m60 = kp.create_blue_mask(kuva(60))
    _o, sisa_suljettu = kp.find_house_pair(cv2.morphologyEx(m60, cv2.MORPH_CLOSE, np.ones((51, 51), np.uint8)), kp.NEAR_BLUE_MIN_AREA, kp.NEAR_BLUE_MIN_RATIO, kp.NEAR_BLUE_MIN_SIZE_RATIO)
    tarkista("lahtotilanne: 60 px:n rako ei sulkeudu 51 px:n sulkemisella", sisa_suljettu is None)
    tarkista("60 px:n rako: loytyy saateittain", loytyy(60, kn.RENGAS_SULKEMISET_PX))
    ulko, sisa, syy = kn.sininen_sateittain(m60)
    tarkista("sininen_sateittain: ulko- ja sisaellipsi oikein (180 x 630, 126 x 420 px, keskipiste 300, 480)",
             ulko is not None and sisa is not None and abs(ulko[1][0] - 180) < 3 and abs(ulko[1][1] - 630) < 4 and abs(sisa[1][0] - 126) < 3
             and abs(sisa[1][1] - 420) < 4 and np.hypot(ulko[0][0] - 300, ulko[0][1] - 480) < 1.5 and np.hypot(sisa[0][0] - 300, sisa[0][1] - 480) < 1.5,
             f"{ulko} / {sisa} ({syy})")
    puoli = kuva(0)
    cv2.rectangle(puoli, (0, 0), (300, 959), (230, 230, 230), -1)
    tarkista("sininen_sateittain: puolet renkaasta puuttuu -> ei loydy (varakalibrointiin)", kn.sininen_sateittain(kp.create_blue_mask(puoli))[0] is None)
    hyva = {"sin_ulko": (0.51, 0.04, 180), "pun_ulko": (0.30, 0.02, 180)}
    tarkista("hyva kalibrointi (Kiiskinen-Vahala: k1 +0,003, sinisen ulkoreuna 0,51 cm) kelpaa", kn.epauskottava_kalibrointi(0.0031, hyva) is None)
    tarkista("vanhat kalibroinnit (k1 -0,015) kelpaavat", kn.epauskottava_kalibrointi(-0.0147, {"sin_ulko": (0.37, 0.0, 180)}) is None)
    syy = kn.epauskottava_kalibrointi(-1.0909, {"sin_ulko": (3.76, -0.33, 67)})
    tarkista("Kalpamaa-Kauste (k1 -1,09, sinisen ulkoreuna 3,76 cm) hylataan, syyna molemmat", syy is not None and "k1" in syy and "sovitusvirhe" in syy, syy)
    tarkista("pelkka iso reunavirhe hylataan", kn.epauskottava_kalibrointi(0.0, {"sin_ulko": (3.0, 0.0, 100)}) is not None)
    with tempfile.TemporaryDirectory() as tmp:
        alk = (kn.sovita_reunoilla, kn.residuaalit_reunat)
        try:
            malli = kn.Malli(np.eye(3), -1.1, (480.0, 445.0))
            kn.sovita_reunoilla = lambda frame, m, k1_vapaa=True: (malli, None)
            kn.residuaalit_reunat = lambda m, d: {"sin_ulko": (3.8, -0.5, 66)}
            alkuh, sov, res = kn.alkuhomografia, kn.sovita, kn.residuaalit
            kn.alkuhomografia = lambda frame, e: np.eye(3)
            kn.sovita = lambda frame, e, H0, pp, k1_vapaa=True: (malli, [], [])
            kn.residuaalit = lambda m, r, v: {}
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    kn.kalibroi_puoli(None, "vasen", tmp, moodi=(kuva(0), 5))
                virhe = None
            except RuntimeError as e:
                virhe = str(e)
            finally:
                kn.alkuhomografia, kn.sovita, kn.residuaalit = alkuh, sov, res
        finally:
            kn.sovita_reunoilla, kn.residuaalit_reunat = alk
        tarkista("kalibroi_puoli: epauskottava malli -> poikkeus, kalibrointi_vasen.json jaa kirjoittamatta",
                 virhe is not None and "ei ole uskottava" in virhe and not os.path.exists(os.path.join(tmp, "kalibrointi_vasen.json")), virhe)


def testaa_viivat_napin_kautta():
    """T-viiva ja keskiviiva valitaan vain napin kautta kulkevista segmenteista (Seniorien SM 12/2026: vanha valinta otti haaleasta moodikuvasta
    pystyviivan 30-50 px napin ohi, ja kalibrointi epaonnistui tai hylattiin)."""
    print("\n== T-viiva ja keskiviiva napin kautta ==")
    import kalibrointi_netti as kn
    import kalibrointi_perus as kp

    def seg(x1, y1, x2, y2):
        p1, p2 = np.array([x1, y1], float), np.array([x2, y2], float)
        return {"p1": p1, "p2": p2, "length": float(np.hypot(*(p2 - p1))), "angle": kp.line_angle_deg(p1, p2), "mid": (p1 + p2) / 2.0}

    el = {"sin_ulko": ((306.0, 484.0), (180.0, 630.0), 0.0), "pun_sisa": ((296.0, 483.0), (18.0, 54.0), 0.0)}
    keskiviiva = [seg(10, 483, 200, 483), seg(400, 483, 880, 483)]
    oikea_t = [seg(296, 20, 296, 200), seg(300, 760, 300, 940)]       # T-viivan puoliskot 4 px eri kohdissa (haalea viiva)
    vaara = [seg(320, 30, 320, 210), seg(320, 750, 320, 930)]         # suora pystyviiva 24 px napin ohi
    segs = keskiviiva + oikea_t + vaara
    _tp, _cp, t_vanha, _c, _k = kp.select_t_and_centerline(segs, el["sin_ulko"])
    tarkista("lahtotilanne: vanha valinta ottaa vaaran viivan", kp.point_line_distance(np.array([296.0, 483.0]), t_vanha) > 20)
    t, c = kn.valitse_t_ja_keskiviiva(segs, el)
    dt = kp.point_line_distance(np.array([296.0, 483.0]), t)
    dc = kp.point_line_distance(np.array([296.0, 483.0]), c)
    tarkista("valitse_t_ja_keskiviiva: T-viiva ja keskiviiva napin kautta", dt < 1.0 and dc < 1.0, f"{dt:.1f} / {dc:.1f} px")
    t2, _c2 = kn.valitse_t_ja_keskiviiva(keskiviiva + vaara, el)
    tarkista("ei napin kautta kulkevaa T-viivaa: vanha valinta (ei poikkeusta)", abs(kp.point_line_distance(np.array([296.0, 483.0]), t2) - 24.0) < 1.0)

    # Mainokset katkaisevat keskiviivan (Nilhamn-Kuosmanen - Isoniemi 12/2026: Houghin hakualueelle jai mainoksen ja alueen
    # reunan valiin vain 85 px keskiviivaa, keskiviivaa ei loytynyt). viiva_napin_kautta kayttaa viivaa koko pituudelta.
    import math
    import cv2
    rng = np.random.default_rng(5)
    kuva = np.clip(np.array([224.0, 221.0, 219.0]) + rng.normal(0.0, 2.0, (960, 890, 1)), 0, 255).astype(np.uint8)
    cv2.line(kuva, (0, 483), (889, 483), (199, 196, 194), 3)                  # keskiviiva napin kautta
    cv2.line(kuva, (296, 0), (296, 959), (199, 196, 194), 3)                  # T-viiva napin kautta
    cv2.line(kuva, (336, 0), (336, 959), (184, 181, 179), 5)                  # tummempi pystyviiva 40 px napin ohi
    cv2.line(kuva, (0, 440), (889, 440), (204, 201, 199), 3)                  # haalea vaakaviiva (saumat) napin ohi
    cv2.ellipse(kuva, el["sin_ulko"], (190, 110, 40), -1)                     # renkaat viivojen paalle: viivat vain talon ulkopuolella
    cv2.ellipse(kuva, ((306.0, 484.0), (128.0, 430.0), 0.0), (224, 221, 219), -1)
    cv2.ellipse(kuva, ((298.0, 483.0), (60.0, 210.0), 0.0), (60, 60, 200), -1)
    cv2.ellipse(kuva, el["pun_sisa"], (224, 221, 219), -1)
    for x0, x1 in ((120, 160), (450, 480), (600, 640)):                       # mainokset keskiviivan paalla
        cv2.rectangle(kuva, (x0, 380), (x1, 590), (200, 80, 20), -1)
    nappi = np.array([296.0, 483.0])
    for suunta, oikea_kulma in (("vaaka", 0.0), ("pysty", 90.0)):
        l = kn.viiva_napin_kautta(kuva, el, suunta)
        ok = l is not None
        d = kp.point_line_distance(nappi, l) if ok else float("nan")
        k = math.degrees(math.atan2(-l[0], l[1])) % 180.0 if ok else float("nan")
        kerr = min(abs(k - oikea_kulma), 180.0 - abs(k - oikea_kulma)) if ok else float("nan")
        tarkista(f"viiva_napin_kautta ({suunta}): viiva napin kautta mainosten yli, ei napin ohi kulkevaa", ok and d < 0.5 and kerr < 0.2, f"{d:.2f} px, {kerr:.2f} astetta")
    t3, c3 = kn.valitse_t_ja_keskiviiva(kp.detect_line_segments(kuva, el["sin_ulko"], faint=True), el, kuva)
    tarkista("valitse_t_ja_keskiviiva(frame): molemmat viivat napin kautta", kp.point_line_distance(nappi, t3) < 0.5 and kp.point_line_distance(nappi, c3) < 0.5)
    tyhja = np.full_like(kuva, 223)
    tarkista("viiva_napin_kautta: ilman viivaa ei viivaa (None)", kn.viiva_napin_kautta(tyhja, el, "vaaka") is None)

    # Turku N6_-KcwwhIg oikea: T-viivaa ei nay (pesa maalattu yhtenaiseksi), ja haku napin kautta loysi 30 astetta vinon suoran (jaan uurre / laita): kalibrointi meni pieleen (k1 -8,8)
    # ja varakansioksi valittiin Hyvinkaan kalibrointi. Muussa kuin oletusasettelussa yli T_AKSELI_MAX_DEG:n vino T-viiva hylataan ja alkuarvo otetaan renkaan akselista.
    import contextlib
    import io
    vino = np.clip(np.array([224.0, 221.0, 219.0]) + rng.normal(0.0, 2.0, (960, 890, 1)), 0, 255).astype(np.uint8)
    cv2.line(vino, (0, 483), (889, 483), (199, 196, 194), 3)
    d = np.array([math.sin(math.radians(28.0)), math.cos(math.radians(28.0))])
    cv2.line(vino, tuple(int(v) for v in nappi - 900 * d), tuple(int(v) for v in nappi + 900 * d), (184, 181, 179), 5)     # 28 astetta vino tumma suora napin kautta
    cv2.ellipse(vino, el["sin_ulko"], (190, 110, 40), -1)
    cv2.ellipse(vino, ((306.0, 484.0), (128.0, 430.0), 0.0), (224, 221, 219), -1)
    cv2.ellipse(vino, ((298.0, 483.0), (60.0, 210.0), 0.0), (60, 60, 200), -1)
    cv2.ellipse(vino, el["pun_sisa"], (224, 221, 219), -1)
    segs_v = kp.detect_line_segments(vino, el["sin_ulko"], faint=True)
    tarkista("lahtotilanne: viiva_napin_kautta loytaa vinon suoran T-viivaksi", kn._suorien_kulma(kn.viiva_napin_kautta(vino, el, "pysty"), kn.t_akselilta(el)) > 20.0)
    alk_nimi = kn.ASETTELU.get("nimi", "oletus")
    try:
        kn.ASETTELU["nimi"] = "oletus"
        with contextlib.redirect_stdout(io.StringIO()):
            t_o, _ = kn.valitse_t_ja_keskiviiva(segs_v, el, vino)
        kn.ASETTELU["nimi"] = "alakartat"
        with contextlib.redirect_stdout(io.StringIO()) as ulos:
            t_a, c_a = kn.valitse_t_ja_keskiviiva(segs_v, el, vino)
    finally:
        kn.ASETTELU["nimi"] = alk_nimi
    tarkista("oletusasettelu (Hyvinkaa): T-viivan valinta ennallaan (vino suora)", kn._suorien_kulma(t_o, kn.t_akselilta(el)) > 20.0)
    tarkista("alakartat (Turku): vino T-viiva hylataan, alkuarvo renkaan akselista; keskiviiva napin kautta",
             kn._suorien_kulma(t_a, kn.t_akselilta(el)) < 0.1 and kp.point_line_distance(nappi, c_a) < 0.5 and "vinossa" in ulos.getvalue(), ulos.getvalue().strip())


def testaa_asettelu_pesista():
    """Asettelu ilman pesakarttoja pesien paikasta (Turku Ahrenberg-lahetys: ei karttoja, oletusasettelu ja Hyvinkaan kiviprofiili -> ei heittoja). Ylakulmien kartat = Hyvinkaa (oletus
    ennallaan), alakulmien = Turku (alakartat ennallaan); laventelipesa -> Turun kiviprofiili."""
    print("\n== asettelu pesista ==")
    import cv2
    import kalibrointi_netti as kn
    import netti_piirto as npi
    rng = np.random.default_rng(3)

    def vari(h, s_, v):
        return tuple(int(c) for c in cv2.cvtColor(np.uint8([[[h, s_, v]]]), cv2.COLOR_HSV2BGR)[0, 0])

    def ruutu(sininen=(120, 75, 175), keskus_y=300, ylakartat=False, alakartat=False, oikea_pesa=True):
        r = np.clip(np.array([225.0, 222.0, 220.0]) + rng.normal(0.0, 2.0, (1080, 1920, 1)), 0, 255).astype(np.uint8)
        jaa = (225, 222, 220)
        for cx in (480, 1440) if oikea_pesa else (480,):
            for (aw, ah), c in (((420, 110), vari(*sininen)), ((280, 73), jaa), ((140, 37), (40, 40, 200)), ((36, 10), jaa)):
                cv2.ellipse(r, ((cx, keskus_y), (aw, ah), 0.0), c, -1)
        for kyll, (y0, y1) in ((ylakartat, (0, 150)), (alakartat, (780, 1080))):
            if kyll:
                for x0 in (0, 1920 - 205):
                    cv2.rectangle(r, (x0, y0), (x0 + 205, y1), (200, 120, 30), -1)
        return r

    def tunnista(*a, lisa=None, **k):
        return kn.tunnista_asettelu([ruutu(*a, **k) for _ in range(3)], lisaruudut=lisa)

    t = tunnista()
    tarkista("laventelipesat ilman karttoja -> pesat, puoliskot koko korkeudelta saumasta (960), Turun kiviprofiili",
             t["nimi"] == "pesat" and t["puolet"] == {"vasen": (0, 0, 960, 1080), "oikea": (960, 0, 960, 1080)} and t.get("profiili") == "turku" and not any(t["peitteet"].values()), t)
    t = tunnista(sininen=(108, 130, 160))
    tarkista("Hyvinkaan sininen pesa ilman karttoja -> pesat ilman kiviprofiilia", t["nimi"] == "pesat" and t.get("profiili") is None, t)
    tarkista("ylakulmien pesakartat (Hyvinkaa) -> oletus ennallaan", tunnista(ylakartat=True)["puolet"] == kn.OLETUS_PUOLET and tunnista(ylakartat=True)["nimi"] == "oletus")
    tarkista("alakulmien pesakartat (Turku) -> alakartat ennallaan", tunnista(alakartat=True)["nimi"] == "alakartat")
    tarkista("pesa ruudun alaosassa (kierto olettaa pesan ylhaalla) -> oletus", tunnista(keskus_y=820)["nimi"] == "oletus")
    kutsut = []

    def lisa():
        kutsut.append(1)
        return [ruutu() for _ in range(2)]
    t = tunnista(oikea_pesa=False, lisa=lisa)
    tarkista("toisen puoliskon pesa puuttuu alusta: lisaruudut luetaan ja pesat loytyy niista", t["nimi"] == "pesat" and kutsut == [1], t)
    tarkista("ilman pesaa ja lisaruutuja -> oletus", tunnista(oikea_pesa=False)["nimi"] == "oletus")
    tarkista("ylakartat: lisaruutuja ei lueta (Hyvinkaan kalibrointi ei hidastu)", tunnista(ylakartat=True, oikea_pesa=False, lisa=lisa)["nimi"] == "oletus" and kutsut == [1])

    alk = (dict(kn.PUOLET), dict(kn.PERIAPISTEET), {p: list(v) for p, v in kn.PEITTEET.items()}, dict(kn.ASETTELU))
    try:
        t = tunnista()
        kn.aseta_asettelu(t["nimi"], t["puolet"], t["periapisteet"], t["peitteet"], t.get("profiili"))
        j = kn.asettelu_jsoniin("vasen")
        tarkista("pesat + laventeli: kalibrointiin Turun kiviasetukset ja profiilin nimi", j.get("kivi") == kn.ASETTELU_KIVI["turku"] and j.get("profiili") == "turku" and j["asettelu"] == "pesat", j)
        tarkista("pesat: paneeli ja kello keskella puoliskojen valissa (kuten Turun alakartat)", npi.Piirtaja._keskella())
        kn.aseta_asettelu("alakartat", {"vasen": (0, 0, 995, 1080)})
        j = kn.asettelu_jsoniin("vasen")
        tarkista("alakartat (vanhat kalibroinnit ilman profiilia): Turun kiviasetukset kuten ennen", j.get("kivi") == kn.ASETTELU_KIVI["turku"])
        kn.asettelu_jsonista({"puoli": "vasen", "rajaus_xywh": [0, 0, 939, 1080], "asettelu": "pesat", "profiili": "turku"})
        tarkista("asettelu_jsonista: profiili palautuu", kn.kiviprofiilin_nimi() == "turku")
        kn.aseta_asettelu("oletus", dict(kn.OLETUS_PUOLET))
        j = kn.asettelu_jsoniin("vasen")
        tarkista("oletus (Hyvinkaa): ei kiviasetuksia eika profiilia, paneeli vasemmalla", "kivi" not in j and "profiili" not in j and not npi.Piirtaja._keskella(), j)
    finally:
        kn.PUOLET.update(alk[0])
        kn.PERIAPISTEET.update(alk[1])
        kn.PEITTEET.update(alk[2])
        kn.ASETTELU.clear()
        kn.ASETTELU.update(alk[3])


def testaa_hackin_tausta():
    print("kalibrointi_netti: moodikuva ruuduista, joissa kaikki hackit tyhjia (tarkistus 1 s valein, ruudut jaksojen keskelta 5 s valein), live-virran luku")
    import contextlib
    import io
    import json
    import shutil
    import tempfile
    import time
    import cv2
    import kalibrointi_netti as kn
    projekti = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    rng = np.random.default_rng(11)
    JAA = np.array([212, 208, 205], np.float32)
    # laatikon kuvaus: hack_leike_ruudusta = kierretyn puoliskon pala, laatikko kuvan sisalla ja hackin kohdalla
    kal = {p: json.load(open(os.path.join(projekti, "tulokset", f"kalibrointi_{p}.json"))) for p in ("vasen", "oikea")}
    ruutu = rng.integers(0, 256, (1080, 1920, 3), dtype=np.uint8)
    for p in ("vasen", "oikea"):
        box = kn.hack_laatikko(kal[p])
        x, y, w, h = kn.PUOLET[p]
        kierretty = cv2.rotate(ruutu[y:y + h, x:x + w], cv2.ROTATE_90_COUNTERCLOCKWISE)
        x0, y0, x1, y1 = box
        tarkista(f"hack_leike_ruudusta ({p}) = kierretyn puoliskon pala {box}", 0 <= x0 < x1 <= kierretty.shape[1] and 0 <= y0 < y1 <= kierretty.shape[0]
                 and bool(np.array_equal(kn.hack_leike_ruudusta(ruutu, p, box), kierretty[y0:y1, x0:x1])))
        s_px = kn.hack_skaala(kal[p])
        ala = (x1 - x0) * (y1 - y0) / s_px ** 2
        tarkista(f"hack_laatikko ({p}): ala {ala:.0f} cm2 noin X- ja Y-valin tulo (vahintaan, korkeus ja marginaali lisaavat)",
                 1.0 <= ala / ((kn.HACK_TAUSTA_X_CM[1] - kn.HACK_TAUSTA_X_CM[0]) * (kn.HACK_TAUSTA_Y_CM[1] - kn.HACK_TAUSTA_Y_CM[0])) <= 3.0, f"skaala {s_px:.2f} px/cm")

    # tyhjat jaksot ja ruutujen valinta jaksojen keskelta (Julkunen 0-10 min: molemmat hackit tyhjia 132-135, 171, 179, 250-264 s)
    jul = [132.0, 133.0, 134.0, 135.0, 171.0, 179.0] + [float(t) for t in range(250, 265)]
    tarkista("tyhjat_jaksot: perakkaiset sekunnit jaksoiksi", kn.tyhjat_jaksot(jul) == [(132.0, 135.0), (171.0, 171.0), (179.0, 179.0), (250.0, 264.0)], str(kn.tyhjat_jaksot(jul)))
    tarkista("tyhjat_jaksot: puuttuva tarkistus katkaisee jakson", kn.tyhjat_jaksot([1.0, 2.0, 4.0, 5.0]) == [(1.0, 2.0), (4.0, 5.0)])
    v = kn.valitse_keskelta(kn.tyhjat_jaksot(jul))
    tarkista("valitse_keskelta: jaksosta niin monta kuin 5 s valein mahtuu, keskelta (Julkunen: 133, 171, 179, 252, 257, 262)", v == [133.0, 171.0, 179.0, 252.0, 257.0, 262.0], str(v))
    v = kn.valitse_keskelta([(0.0, 2.0), (4.0, 12.0)])
    tarkista("valitse_keskelta: lahekkaiset jaksot -> ruutujen vali silti vahintaan 5 s (1, 6, 11)", v == [1.0, 6.0, 11.0], str(v))
    tarkista("valitse_keskelta: 5 s:n jakso -> 2 ruutua sen paista, 4 s:n jakso -> 1 keskelta", kn.valitse_keskelta([(10.0, 15.0)]) == [10.0, 15.0] and kn.valitse_keskelta([(10.0, 14.0)]) == [12.0])

    # synteettinen video: oikean paan hackissa kivi (ja kahva) t < 95 s, vasemman paan hackissa heittaja, kun t mod 20 < 8 s, vasemman pesassa seisoo ihminen t < 70 s
    laatikot = {p: kn.hack_laatikko(kal[p]) for p in ("vasen", "oikea")}
    pohja = np.clip(JAA + rng.normal(0, 3, (1080, 1920, 3)), 0, 255).astype(np.float32)
    kohinat = [rng.normal(0, 2, pohja.shape).astype(np.float32) for _ in range(5)]
    PESA = (560, 480)                                                       # vasemman puoliskon kierretyssa kuvassa: pesan keskusta (laatikon oikealla puolella)

    def ruutu_ajassa(t, kivi_s=95.0, heittaja=lambda t: t % 20 < 8, ihminen_s=70.0, oikea_heittaja=lambda t: False):
        r = np.clip(pohja + kohinat[int(t) % len(kohinat)], 0, 255).astype(np.uint8)
        for p in ("vasen", "oikea"):
            x, y, w, h = kn.PUOLET[p]
            kierretty = cv2.rotate(r[y:y + h, x:x + w], cv2.ROTATE_90_COUNTERCLOCKWISE)
            x0, y0, x1, y1 = laatikot[p]
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            cv2.rectangle(kierretty, (x0 + 5, cy - 30), (x0 + 15, cy - 20), (20, 20, 20), -1)          # hackin kumit: paikallaan, ei jaata
            cv2.rectangle(kierretty, (x0 + 5, cy + 20), (x0 + 15, cy + 30), (20, 20, 20), -1)
            if p == "oikea" and t < kivi_s:
                cv2.circle(kierretty, (cx, cy), 14, (95, 95, 100), -1)
                cv2.rectangle(kierretty, (cx - 4, cy - 9), (cx + 4, cy + 9), (0, 200, 235), -1)
            if (p == "vasen" and heittaja(t)) or (p == "oikea" and oikea_heittaja(t)):
                cv2.ellipse(kierretty, (cx, cy), (40, 22), 0, 0, 360, (60, 40, 30), -1)                 # heittaja hackissa
            if p == "vasen" and t < ihminen_s:
                cv2.ellipse(kierretty, PESA, (30, 20), 0, 0, 360, (40, 40, 120), -1)                     # ihminen pesassa
            r[y:y + h, x:x + w] = cv2.rotate(kierretty, cv2.ROTATE_90_CLOCKWISE)
        return r

    class Lukija:
        haettava = False

        def __init__(self, **video):
            self.kutsut, self.video = [], video

        def lue_ajoin(self, t0, t1, kasittele, vali_s=kn.TAUSTA_VALI_S):
            self.kutsut.append((t0, t1))
            return [(t, kasittele(t, ruutu_ajassa(t, **self.video))) for t in kn._aikasarja(t0, t1, vali_s)]

        def lue(self, t0, t1, kasittele, vali_s=kn.TAUSTA_VALI_S):          # asettelun tunnistus (kalibroi): ei kirjata kutsuihin
            return [kasittele(ruutu_ajassa(t, **self.video)) for t in kn._aikasarja(t0, t1, vali_s)]

    def alkuun(**video):
        """Kuten kalibroi: alun ruudut 1 s valein JPEG-pakattuina, moodikuvat 5 s:n ruuduista (kalibroinnin moodikuva)."""
        alku, kierretyt = [], {p: [] for p in ("vasen", "oikea")}
        for t in kn._aikasarja(0.0, kn.TAUSTA_MIN_S, kn.HACK_TARKISTUS_S):
            r = ruutu_ajassa(t, **video)
            osat = [r[y:y + h, x:x + w] for x, y, w, h in (kn.PUOLET[p] for p in ("vasen", "oikea"))]
            alku.append((t, [kn._jpeg(o) for o in osat]))
            if kn._ruudukossa(t):
                for p, o in zip(("vasen", "oikea"), osat):
                    kierretyt[p].append(cv2.rotate(o, cv2.ROTATE_90_COUNTERCLOCKWISE))
        out = {}
        for p in ("vasen", "oikea"):
            out[p] = np.median(np.stack(kierretyt[p], axis=0), axis=0).astype(np.uint8)
            cv2.imwrite(os.path.join(tmp, f"moodikuva_{p}.png"), out[p])
        return alku, out

    def ero(kuva, xy):
        return float(np.abs(kuva[xy[1], xy[0]].astype(np.float32) - JAA).max())
    tmp = tempfile.mkdtemp()
    try:
        for p in ("vasen", "oikea"):
            shutil.copy2(os.path.join(projekti, "tulokset", f"kalibrointi_{p}.json"), tmp)
        xo0, yo0, xo1, yo1 = laatikot["oikea"]
        ko = ((xo0 + xo1) // 2, (yo0 + yo1) // 2)
        xv0, yv0, xv1, yv1 = laatikot["vasen"]
        kv_ = ((xv0 + xv1) // 2, (yv0 + yv1) // 2)
        tarkista("(testin oletus) pesan ihminen ei ole vasemman hackin laatikossa", not (xv0 - 40 <= PESA[0] <= xv1 + 40 and yv0 - 30 <= PESA[1] <= yv1 + 30), f"{laatikot['vasen']}")
        alku, mood = alkuun()
        tarkista("(testin oletus) 2 minuutin moodikuvassa kivi oikean paan hackissa ja ihminen vasemman pesassa", ero(mood["oikea"], ko) > 60 and ero(mood["vasen"], PESA) > 60)
        # molemmat tyhjia 95-99, 108-119 (0-120 s: 97, 108, 113, 118 = 4 ruutua) -> luetaan 30 s lisaa: 128-139 (128, 133, 138) ja 148-149 (148) -> 8 ruutua
        luk = Lukija()
        rivit = []
        tulos = kn.puhdista_tausta(luk, ("vasen", "oikea"), tmp, alku, kn.TAUSTA_MIN_S, tulosta=rivit.append)
        uusi_o = cv2.imread(os.path.join(tmp, "moodikuva_oikea.png"))
        uusi_v = cv2.imread(os.path.join(tmp, "moodikuva_vasen.png"))
        tarkista("puhdista_tausta: 0-120 s 4 ruutua (97, 108, 113, 118) -> 30 s lisaa -> 8 ruutua (128, 133, 138, 148), valmis",
                 tulos["tila"]["ok"] and luk.kutsut == [(120.0, 150.0)] and tulos["tila"]["ajat"] == [97.0, 108.0, 113.0, 118.0, 128.0, 133.0, 138.0, 148.0],
                 f"{luk.kutsut} {tulos['tila']['ajat']}")
        tarkista("puhdista_tausta: koko moodikuva valituista ruuduista: oikean hackin kivi ja vasemman pesan ihminen pois, kumit ja vasemman hack sailyvat",
                 tulos["kirjoitettu"] == {"vasen": "moodikuva", "oikea": "moodikuva"} and ero(uusi_o, ko) < 15 and ero(uusi_v, PESA) < 15 and ero(uusi_v, kv_) < 15
                 and int(uusi_o[ko[1] - 25, xo0 + 10].max()) < 60, f"{tulos['kirjoitettu']} {ero(uusi_o, ko):.0f} {ero(uusi_v, PESA):.0f}")
        tarkista("puhdista_tausta: loki kertoo tyhjat jaksot, mediaanin ruudut ja kirjoituksen, ei varoitusta",
                 any("mediaanin ruudut 97, 108, 113, 118, 128, 133, 138, 148 s" in r for r in rivit) and any("moodikuva kirjoitettu 8 ruudun mediaanista" in r for r in rivit)
                 and not any("VAROITUS" in r for r in rivit), " | ".join(rivit[:3]))
        tarkista("puhdista_tausta: JPEG-ruutuja sailytetaan vain, kun kaikki hackit tyhjia", set(tulos["keruu"].kuvat) == {t for t in tulos["keruu"].ala
                 if all(tulos["keruu"].tyhja(p, t) for p in ("vasen", "oikea"))} and 0 < len(tulos["keruu"].kuvat) < 60, str(len(tulos["keruu"].kuvat)))
        # painotettu moodikuva: hackien ei tarvitse olla yhta aikaa tyhjia. Hackin alue nahty tyhjana (peitto) -> ei lueta mitaan, moodikuva sellaisenaan
        alku, mood = alkuun()
        luk = Lukija()
        rivit = []
        taysi = np.full((960, 890), 50.0, np.float32)
        tulos = kn.puhdista_tausta(luk, ("vasen", "oikea"), tmp, alku, kn.TAUSTA_MIN_S, tulosta=rivit.append, painotetut={"vasen": taysi, "oikea": taysi})
        tarkista("puhdista_tausta (painotettu, hackit nahty tyhjina): moodikuvat sellaisenaan, ei ruutujen lukua eika varoitusta",
                 tulos["kirjoitettu"] == {"vasen": "painotettu", "oikea": "painotettu"} and luk.kutsut == [] and tulos["keruu"] is None
                 and all(bool(np.array_equal(cv2.imread(os.path.join(tmp, f"moodikuva_{p}.png")), mood[p])) for p in ("vasen", "oikea"))
                 and sum("lisaruutuja ei tarvita" in r for r in rivit) == 2 and not any("VAROITUS" in r for r in rivit), " | ".join(rivit))
        # oikean hackin aluetta ei nahty tyhjana (kivi koko ajan): vain oikean hackin alue ruuduista, joissa oikea hack tyhja (vasemman tyhjyydella ei valia)
        kivi = taysi.copy()
        kivi[yo0:yo1, xo0:xo1] = 0.0
        luk = Lukija()
        rivit = []
        tulos = kn.puhdista_tausta(luk, ("vasen", "oikea"), tmp, alku, kn.TAUSTA_MIN_S, tulosta=rivit.append, painotetut={"vasen": taysi, "oikea": kivi})
        uusi_o = cv2.imread(os.path.join(tmp, "moodikuva_oikea.png"))
        tarkista("puhdista_tausta (painotettu, oikean hackia ei nahty tyhjana): oikean hackin alue sen omista tyhjista ruuduista (kivi pois), muu ennallaan, vasen sellaisenaan",
                 tulos["kirjoitettu"] == {"vasen": "painotettu", "oikea": "painotettu_hack"} and ero(uusi_o, ko) < 15
                 and bool(np.array_equal(uusi_o[:, xo1 + 15:], mood["oikea"][:, xo1 + 15:])) and bool(np.array_equal(cv2.imread(os.path.join(tmp, "moodikuva_vasen.png")), mood["vasen"]))
                 and any("ei nahty tyhjana painotetussa" in r for r in rivit) and any("joissa taman puolen hack tyhja" in r for r in rivit) and not any("VAROITUS" in r for r in rivit),
                 f"{tulos['kirjoitettu']} {ero(uusi_o, ko):.0f} {luk.kutsut} | " + " | ".join(rivit[-3:]))
        # peitto puuttuu (painotetut joukkona): kuten edella molemmille, yhteisia tyhjia hetkia ei tarvita
        alku, mood = alkuun()
        rivit = []
        tulos = kn.puhdista_tausta(Lukija(), ("vasen", "oikea"), tmp, alku, kn.TAUSTA_MIN_S, tulosta=rivit.append, painotetut={"vasen", "oikea"})
        uusi_o = cv2.imread(os.path.join(tmp, "moodikuva_oikea.png"))
        uusi_v = cv2.imread(os.path.join(tmp, "moodikuva_vasen.png"))
        tarkista("puhdista_tausta (painotettu, ei peittoa): hackien alueet omista tyhjista ruuduista, muu moodikuva ennallaan",
                 tulos["kirjoitettu"] == {"vasen": "painotettu_hack", "oikea": "painotettu_hack"} and ero(uusi_o, ko) < 15 and ero(uusi_v, kv_) < 15
                 and bool(np.array_equal(uusi_v[:, xv1 + 15:], mood["vasen"][:, xv1 + 15:])) and not any("VAROITUS" in r for r in rivit), f"{tulos['kirjoitettu']} | " + " | ".join(rivit[-3:]))
        # aikaraja: lisaruutuja ei lueta; 4 ruutua riittaa moodikuvaan (vahintaan HACK_TYHJA_MIN_N), varoitus
        alku, mood = alkuun()
        luk = Lukija()
        rivit = []
        tulos = kn.puhdista_tausta(luk, ("vasen", "oikea"), tmp, alku, kn.TAUSTA_MIN_S, tulosta=rivit.append, takaraja=time.monotonic() - 1.0)
        uusi_o = cv2.imread(os.path.join(tmp, "moodikuva_oikea.png"))
        tarkista("puhdista_tausta: aikaraja ylittynyt -> ei lisaruutuja; 4 ruudun mediaani kirjoitetaan (kivi pois), VAROITUS", luk.kutsut == [] and not tulos["tila"]["ok"]
                 and tulos["kirjoitettu"]["oikea"] == "moodikuva" and ero(uusi_o, ko) < 15 and any("VAROITUS: tausta (oikea)" in r and "vain 4 ruutua" in r for r in rivit),
                 " | ".join(rivit[-2:]))
        # harvoin tyhjia (vasemmassa heittaja paitsi t mod 60 = 8...12 s): 10, 70, 130, 190 -> 210 s:ssa 4 ruutua ei viela riita, 240 s:ssa riittaa (HACK_MYOH_N), ei varoitusta
        video = dict(kivi_s=0.0, heittaja=lambda t: not 8 <= t % 60 <= 12, ihminen_s=0.0)
        alku_h, _ = alkuun(**video)
        luk = Lukija(**video)
        rivit = []
        tulos = kn.puhdista_tausta(luk, ("vasen", "oikea"), tmp, alku_h, kn.TAUSTA_MIN_S, tulosta=rivit.append)
        tarkista(f"puhdista_tausta: {kn.HACK_TYHJA_N} ruutua tai {kn.HACK_MYOH_S:.0f} s:n jalkeen {kn.HACK_MYOH_N}: 210 s:ssa 4 ruutua -> jatketaan, 240 s:ssa valmis, ei varoitusta",
                 tulos["tila"]["ok"] and luk.kutsut == [(120.0, 150.0), (150.0, 180.0), (180.0, 210.0), (210.0, 240.0)] and tulos["tila"]["ajat"] == [10.0, 70.0, 130.0, 190.0]
                 and tulos["kirjoitettu"] == {"vasen": "moodikuva", "oikea": "moodikuva"} and not any("VAROITUS" in r for r in rivit), f"{luk.kutsut} {tulos['tila']['ajat']}")
        # kivi oikeassa hackissa koko ajan (jokainen ruutu 'tyhja', mediaanissa kahva): oikea moodikuva ennallaan (myos sen omien tyhjien mediaanissa kahva), vasen kirjoitetaan
        alku_k, mood_k = alkuun(kivi_s=1e9)
        rivit = []
        tulos = kn.puhdista_tausta(Lukija(kivi_s=1e9), ("vasen", "oikea"), tmp, alku_k, kn.TAUSTA_MIN_S, tulosta=rivit.append, takaraja=time.monotonic() - 1.0)
        tarkista("puhdista_tausta: kivi koko ajan oikeassa hackissa -> kahva mediaanissa, oikea moodikuva ennallaan, VAROITUS; vasen kirjoitetaan", tulos["tila"]["kahvat"]["oikea"]
                 and tulos["kirjoitettu"] == {"vasen": "moodikuva", "oikea": None} and bool(np.array_equal(cv2.imread(os.path.join(tmp, "moodikuva_oikea.png")), mood_k["oikea"]))
                 and any("VAROITUS: tausta (oikea)" in r and "jai ennalleen" in r for r in rivit) and not any("VAROITUS: tausta (vasen)" in r for r in rivit), " | ".join(rivit[-2:]))
        # hackit eivat ole koskaan yhta aikaa tyhjia (vasemmassa heittaja t mod 20 < 8, oikeassa muulloin): kummankin puolen hackin alue sen omista tyhjista ruuduista
        video = dict(kivi_s=0.0, oikea_heittaja=lambda t: t % 20 >= 8)
        alku_v, mood_v = alkuun(**video)
        rivit = []
        tulos = kn.puhdista_tausta(Lukija(**video), ("vasen", "oikea"), tmp, alku_v, kn.TAUSTA_MIN_S, tulosta=rivit.append, takaraja=time.monotonic() - 1.0)
        uusi_v = cv2.imread(os.path.join(tmp, "moodikuva_vasen.png"))
        tarkista("puhdista_tausta: hackit eivat koskaan yhta aikaa tyhjia -> vain hackin alue puolen omista tyhjista ruuduista, muu moodikuva ennallaan, VAROITUS",
                 tulos["tila"]["ajat"] == [] and tulos["kirjoitettu"] == {"vasen": "hack", "oikea": "hack"} and ero(uusi_v, kv_) < 15
                 and bool(np.array_equal(uusi_v[:, xv1 + 15:], mood_v["vasen"][:, xv1 + 15:])) and any("VAROITUS: tausta (vasen)" in r and "vain hackin alue" in r for r in rivit),
                 " | ".join(rivit[-3:]))

        # kalibroi: alun ruudut 1 s valein (puhdista_tausta), kalibroinnin moodikuva 5 s:n ruuduista
        alkup = kn.kalibroi_puoli
        kutsut = []

        def kalibroi_puoli(video, p, ulos, k1_vapaa=True, koko_video=0, moodi=None):
            kutsut.append((p, moodi[1]))
            cv2.imwrite(os.path.join(ulos, f"moodikuva_{p}.png"), moodi[0])
        kn.kalibroi_puoli = kalibroi_puoli
        try:
            rivit = []
            tulos = kn.kalibroi(Lukija(), tmp, tulosta=rivit.append, takaraja=time.monotonic() - 1.0)
        finally:
            kn.kalibroi_puoli = alkup
        tarkista("kalibroi: kalibroinnin moodikuva 24 ruudusta (5 s valein), hackien tyhjyys 120 ruudusta (1 s valein), moodikuva valituista ruuduista",
                 kutsut == [("vasen", 24), ("oikea", 24)] and len(tulos["keruu"].ala) == 120 and tulos["tila"]["ajat"] == [97.0, 108.0, 113.0, 118.0]
                 and tulos["kirjoitettu"]["oikea"] == "moodikuva", f"{kutsut} {len(tulos['keruu'].ala)} {tulos['tila']['ajat']}")
        tarkista("kalibroi: ilman kalibrointia (malli puuttuu) painotettu ohitetaan, tavallinen moodikuva jaa", any("painotettu moodikuva (vasen): ei kalibrointia" in r for r in rivit),
                 " | ".join(r for r in rivit if "painotettu" in r))

        # kalibroi: painotettu onnistuu -> kalibrointi uudelleen painotetusta 120 ruudun kuvasta; painotetun kalibrointi kaatuu -> tavallinen kirjoitetaan uudelleen
        kutsut = []
        kaada = {"oikea"}

        def kalibroi_puoli2(video, p, ulos, k1_vapaa=True, koko_video=0, moodi=None):
            kutsut.append((p, moodi[1]))
            if moodi[1] == 120 and p in kaada:
                raise RuntimeError("testi: kalibrointi kaatui")
            cv2.imwrite(os.path.join(ulos, f"moodikuva_{p}.png"), moodi[0])
            return "malli", moodi[0], None
        alkup_pm = kn.moodi_painotettu.painotettu_moodikuva
        kn.kalibroi_puoli = kalibroi_puoli2
        kn.moodi_painotettu.painotettu_moodikuva = lambda kuvat, p, malli, xywh, tulosta=print: (
            (cv2.rotate(np.median(kuvat[::6], axis=0).astype(np.uint8), cv2.ROTATE_90_COUNTERCLOCKWISE), {"ruutuja": len(kuvat), "peitto1": np.full((960, 890), 50.0, np.float32)}) if malli == "malli" and kuvat.shape == (120, 890, 960, 3) else None)
        try:
            rivit = []
            tulos = kn.kalibroi(Lukija(), tmp, tulosta=rivit.append, takaraja=time.monotonic() - 1.0)
        finally:
            kn.kalibroi_puoli = alkup
            kn.moodi_painotettu.painotettu_moodikuva = alkup_pm
        tarkista("kalibroi (painotettu): vasen kalibroidaan uudelleen painotetusta (120 ruutua), oikean kaatuessa tavallinen uudelleen; puhdista_tausta tietaa painotetun puolen",
                 kutsut == [("vasen", 24), ("vasen", 120), ("oikea", 24), ("oikea", 120), ("oikea", 24)] and tulos["kirjoitettu"]["vasen"] == "painotettu"
                 and tulos["kirjoitettu"]["oikea"] == "moodikuva" and any("kalibrointi siita epaonnistui" in r for r in rivit), f"{kutsut} {tulos['kirjoitettu']}")

        # kalibroi_puoli poistaa vanhan netti_tausta.py:n korjauksen (_puhdas), koska se kuului edelliseen moodikuvaan
        cv2.imwrite(os.path.join(tmp, "moodikuva_vasen_puhdas.png"), mood["vasen"])
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                kn.kalibroi_puoli(None, "vasen", tmp, moodi=(np.zeros((960, 890, 3), np.uint8), 5))
        except RuntimeError:
            pass
        tarkista("kalibroi_puoli: vanha moodikuva_<puoli>_puhdas.png poistetaan", not os.path.exists(os.path.join(tmp, "moodikuva_vasen_puhdas.png")))

        # VirtaLukija (live: eteenpain) antaa samat ruudut kuin HakuLukija (haku); videon loppu
        polku = os.path.join(tmp, "v.avi")
        kirj = cv2.VideoWriter(polku, cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (1920, 1080))
        for i in range(40):
            kirj.write(np.full((1080, 1920, 3), 3 * i, np.uint8))
        kirj.release()
        cap = cv2.VideoCapture(polku)
        jarjestys = [int(cap.read()[1].mean()) for _ in range(40)]                           # ruudut perakkain luettuina (MJPG muuttaa harmaasavya hieman)
        cap.release()
        haku, virta = kn.HakuLukija(polku), kn.VirtaLukija(polku)
        try:
            a = haku.lue_ajoin(0.0, 0.6, lambda t, k: int(k.mean()), vali_s=0.1)
            b = virta.lue_ajoin(0.0, 0.6, lambda t, k: int(k.mean()), vali_s=0.1)
            c = virta.lue(0.6, 2.0, lambda k: int(k.mean()), vali_s=0.2)
        finally:
            virta.sulje()
        odotus = [(round(0.1 * i, 6), jarjestys[3 * i]) for i in range(6)]
        tarkista("VirtaLukija: samat ruudut ja ajat kuin HakuLukija (0, 3, 6, ... 15)", a == b == odotus, f"{a} {b}")
        tarkista("VirtaLukija: jatkaa eteenpain ja pysahtyy videon loppuun (ruudut 18, 24, 30, 36; tiedostoa ei avata uudelleen alusta)",
                 c == [jarjestys[i] for i in (18, 24, 30, 36)] and virta.loppu, str(c))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def testaa_painotettu_moodikuva():
    print("moodi_painotettu: painotettu mediaani, yleisen vertailukuvan karkea kohdistus kalibroinnista, kohteet pois moodikuvasta")
    import cv2
    import kalibrointi_netti as kn
    import moodi_painotettu as mp
    a = np.array([[10], [20], [30], [40]], np.uint8).reshape(4, 1, 1, 1).repeat(3, axis=3)
    tarkista("painotettu_mediaani: tasapainot = alempi mediaani, painot siirtavat (0, 0, 1, 1 -> 30), yksi ruutu painolla", int(mp.painotettu_mediaani(a, np.ones((4, 1, 1)))[0, 0, 0]) == 20
             and int(mp.painotettu_mediaani(a, np.array([0, 0, 1, 1.0]).reshape(4, 1, 1))[0, 0, 0]) == 30
             and int(mp.painotettu_mediaani(a, np.array([0, 0, 0, 0.2]).reshape(4, 1, 1))[0, 0, 0]) == 40)
    vert = mp.lue_vertailu()
    tarkista("lue_vertailu: yleinen vertailukuva ja molempien puoliskojen kalibrointi ohjelman mukana", vert is not None and vert[0].shape == (1080, 1920, 3)
             and set(vert[1]) == {"vasen", "oikea"})
    if vert is None:
        return
    kuva, mallit = vert
    p = "vasen"
    x, y, w, h = kn.PUOLET[p]
    ref = kuva[y:y + h, x:x + w]
    # toinen kamera-asento: kierretty kuva siirtyy d:n verran -> Malli(H T(-d), k1, keskipiste + d)
    d = np.array([24.0, -14.0])
    m = mallit[p]
    T = np.array([[1, 0, -d[0]], [0, 1, -d[1]], [0, 0, 1.0]])
    m_siirto = kn.Malli(m.H @ T, m.k1, m.centre + d)
    kierretty = cv2.rotate(ref, cv2.ROTATE_90_COUNTERCLOCKWISE)
    siirretty = cv2.rotate(cv2.warpAffine(kierretty, np.float32([[1, 0, d[0]], [0, 1, d[1]]]), (kierretty.shape[1], kierretty.shape[0]), borderMode=cv2.BORDER_REPLICATE),
                           cv2.ROTATE_90_CLOCKWISE)
    karkea = mp.karkea_kohdistus(ref, m, m_siirto)
    sisa = (slice(150, h - 40), slice(60, w - 60))
    e = np.abs(karkea[sisa].astype(np.int16) - siirretty[sisa].astype(np.int16)).max(axis=2)
    tarkista("karkea_kohdistus: vertailukuva toisen kamera-asennon geometriaan kalibroinnin kautta (siirto 24, -14 px)", float(np.median(e)) < 3 and float((e > 25).mean()) < 0.01,
             f"mediaani {np.median(e):.1f}, >25: {(e > 25).mean() * 100:.2f} %")
    # video: siirretty kuva + valotus, kohina ja kohteet; ihminen seisoo pesassa 80 % ruuduista (tavallinen mediaani ei poista), kivet ja harjaajat liikkuvat
    rng = np.random.default_rng(3)
    K = 30
    pohja = np.clip(siirretty.astype(np.float32) * 0.95 + 6, 0, 255)
    pesa = (430, 600)                                                       # kiertamaton puolisko: (x, y) pesan lahella
    ruudut = []
    for k in range(K):
        r = np.clip(pohja + rng.normal(0, 2, pohja.shape), 0, 255).astype(np.uint8)
        if k < 0.8 * K:
            cv2.ellipse(r, pesa, (22, 40), 0, 0, 360, (40, 40, 120), -1)
        for _ in range(3):
            cv2.circle(r, (int(rng.uniform(80, w - 80)), int(rng.uniform(200, h - 60))), 22, (60, 60, 200), -1)
        ruudut.append(r)
    ruudut = np.stack(ruudut)
    rivit = []
    tulos = mp.painotettu_moodikuva(ruudut, p, m_siirto, kn.PUOLET[p], tulosta=rivit.append, vertailu=vert)
    tarkista("painotettu_moodikuva: vertailukuva sovittuu (ECC > 0.95, loki)", tulos is not None and tulos[1]["ecc"] > 0.95 and any("painotettu moodikuva (vasen)" in r for r in rivit),
             " | ".join(rivit))
    if tulos is not None:
        pm = cv2.rotate(tulos[0], cv2.ROTATE_90_CLOCKWISE)
        tav = np.median(ruudut, axis=0)
        y0, y1, x0, x1 = pesa[1] - 40, pesa[1] + 41, pesa[0] - 22, pesa[0] + 23
        e_p = float(np.abs(pm[y0:y1, x0:x1].astype(np.float32) - pohja[y0:y1, x0:x1]).max(axis=2).mean())
        e_t = float(np.abs(tav[y0:y1, x0:x1] - pohja[y0:y1, x0:x1]).max(axis=2).mean())
        e_k = np.abs(pm[sisa].astype(np.float32) - pohja[sisa]).max(axis=2)
        tarkista("painotettu_moodikuva: 80 % ajasta pesassa seissyt ihminen pois (tavallisessa mediaanissa jaa), muu kuva = video", e_p < 8 and e_t > 40
                 and float(np.median(e_k)) < 4 and float((e_k > 25).mean()) < 0.005, f"ihminen {e_p:.1f} (tavallinen {e_t:.1f}), muu: mediaani {np.median(e_k):.1f}, "
                 f">25 {(e_k > 25).mean() * 100:.2f} %")
    # vertailukuva ei sovi (toinen halli: kohinaa) -> None ja syy
    rivit = []
    vaara = (np.full_like(kuva, 128) + rng.integers(0, 60, kuva.shape, dtype=np.uint8), mallit)
    tarkista("painotettu_moodikuva: vertailukuva ei sovi videoon -> None (tavallinen mediaani), syy lokiin",
             mp.painotettu_moodikuva(ruudut, p, m_siirto, kn.PUOLET[p], tulosta=rivit.append, vertailu=vaara) is None and any("ei sovi videoon" in r for r in rivit), " | ".join(rivit))


def _heitto_hog_kohoumalla(rng, kohouma_cm=3.5, tyonto_loppu=None, v0=2.1, ruutuja_pois=0.17):
    """Synteettinen heittopaan rata (t, X, Y): nopeus v0 - 0,065 t (m/s), vapaa lento; hog-viivalla (Y = 635, puolileveys 40 cm) mitattuun Y:hyn lisataan kolmionmuotoinen kohouma kohouma_cm
    (B-sovituksen Y-harha: nopeus nousee ja laskee takaisin, mika nayttaa tyonnon loppuna; paikka palaa ennalleen). tyonto_loppu: kivea tyonnetaan (+0,6 m/s2) tahan Y:hyn asti, ei kohoumaa
    (aito myohainen irroitus: nopeus kasvaa pysyvasti)."""
    dt = 1.0 / 30.0
    t, Y, v = [0.0], [200.0], 100.0 * v0
    while Y[-1] < 740.0:
        y, tt = Y[-1], t[-1]
        v -= 100.0 * 0.065 * dt
        if tyonto_loppu is not None and tyonto_loppu - 100.0 <= y < tyonto_loppu:
            v += 100.0 * 0.6 * dt                                                         # tyonto: nopeus kasvaa pysyvasti
        Y.append(y + v * dt)
        t.append(tt + dt)
    t, Y = np.array(t), np.array(Y)
    X = 0.05 * (Y - 200.0) + rng.normal(0.0, 0.12, len(Y))
    if tyonto_loppu is None:
        Y = Y + kohouma_cm * np.maximum(0.0, 1.0 - np.abs(Y - 635.0) / 40.0)
    keep = rng.random(len(t)) > ruutuja_pois
    return t[keep], X[keep], Y[keep] + rng.normal(0.0, 0.4, int(keep.sum()))


def testaa_hog_alue():
    print("hog-viivan hairioalueen tasoitus (netti_seuranta.tasoita_hog_alue) ja irroitus: nopeuden kohouma hog-viivalla ei ole tyontoa")
    rng = np.random.default_rng(7)
    for kohouma in (2.0, 3.5, 5.0):
        paikalla, ennen = [], []
        for _ in range(6):
            t, X, Y = _heitto_hog_kohoumalla(rng, kohouma)
            Xt, Yt, ok = ns.tasoita_hog_alue(t, X, Y)
            r_ennen = li.analysoi(dict(t=t, X=X, Y=Y), **ns.ESTIMAATTI)
            r = li.analysoi(dict(t=t, X=Xt, Y=Yt), **ns.ESTIMAATTI)
            ennen.append(r_ennen["irroitus"]["Y_max"] if r_ennen.get("irroitus") else None)
            paikalla.append(ok and (r.get("irroitus") is None or not r["irroitus"]["merkitseva"] or r["tila"]["Y_cm"] < ns.HOG_ALUE_CM[0]))
        tarkista(f"kohouma {kohouma} cm: tasoitettu, ja irroitus ei lukitu hog-viivalle (Y < {ns.HOG_ALUE_CM[0]:.0f} cm tai ei merkitseva)", all(paikalla), f"{sum(paikalla)} / 6")
    t, X, Y = _heitto_hog_kohoumalla(rng, 3.5, ruutuja_pois=0.0)
    Xt, Yt, ok = ns.tasoita_hog_alue(t, X, Y)
    a = (Y >= ns.HOG_ALUE_CM[0]) & (Y <= ns.HOG_ALUE_CM[1])
    d = np.concatenate([[np.nan], np.diff(Yt) / np.diff(t) / 100.0])
    tarkista("tasoitettu rata: nopeus alueella tasainen (vaihtelu < 0,05 m/s)", ok and float(np.ptp(d[a][2:-2])) < 0.05, f"{np.ptp(d[a][2:-2]):.3f} m/s")
    tarkista("alueen ulkopuoliset naytteet ennallaan", bool(np.array_equal(Yt[~a], Y[~a])))
    # aito myohainen tyonto hog-viivalle asti: reunat eivat sovi yhteen -> ennallaan, irroitus loytyy viivan lahelta
    ennallaan, lahella = [], []
    for _ in range(6):
        t, X, Y = _heitto_hog_kohoumalla(rng, tyonto_loppu=615.0)
        Xt, Yt, ok = ns.tasoita_hog_alue(t, X, Y)
        r = li.analysoi(dict(t=t, X=Xt, Y=Yt), **ns.ESTIMAATTI)
        ennallaan.append((not ok) and bool(np.array_equal(Yt, Y)))
        lahella.append(r.get("irroitus") is not None and r["tila"]["Y_cm"] >= 570.0)
    tarkista("aito tyonto alueelle asti: rataa ei tasoiteta eika irroitus siirry alueen ylapuolelle (>= 570 cm)", all(ennallaan) and sum(lahella) >= 5, f"ennallaan {sum(ennallaan)} / 6, irroitus >= 570: {sum(lahella)} / 6")
    t, X, Y = _heitto_hog_kohoumalla(rng, 3.5)
    m = Y < 640.0                                                                                 # rata ei yllä alueen yli: ei reunaa jalkeen -> ennallaan
    Xt, Yt, ok = ns.tasoita_hog_alue(t[m], X[m], Y[m])
    tarkista("rata paattyy alueen sisaan (ei jalkeista reunaa): ennallaan", (not ok) and bool(np.array_equal(Yt, Y[m])))


def testaa_harva_rata():
    print("liuku_irroitus.analysoi: harva tai liikkeesta alkava rata ei kaada estimaattia (toisen nettivideon heitoilla LinAlgError / TypeError -> ei estimaattia)")
    rng = np.random.default_rng(11)
    t, X, Y = _heitto_hog_kohoumalla(rng, tyonto_loppu=520.0)                                      # rata alkaa jo nopeasta liikkeesta (Y = 200 cm)
    try:
        r = li.analysoi(dict(t=t, X=X, Y=Y), **ns.ESTIMAATTI)
        tarkista("rata alkaa liikkeesta: estimaatti saadaan", r.get("irroitus") is not None and np.isfinite(r["tila"]["Y_cm"]), f"{r.get('tila') and round(r['tila']['Y_cm'])}")
    except Exception as e:                                                                         # noqa: BLE001
        tarkista("rata alkaa liikkeesta: estimaatti saadaan", False, repr(e))
    for nimi, (a, b) in (("aukko irroituksen kohdalla (Y 470-560)", (470.0, 560.0)), ("aukko heti irroituksen jalkeen (Y 520-600)", (520.0, 600.0))):
        m = ~((Y >= a) & (Y <= b))
        try:
            r = li.analysoi(dict(t=t[m], X=X[m], Y=Y[m]), **ns.ESTIMAATTI)
            ok = r.get("irroitus") is None or all(np.isfinite(r["tila"]["Y_cm"]) for _ in (0,))
            tarkista(f"{nimi}: ei poikkeusta", ok)
        except Exception as e:                                                                     # noqa: BLE001
            tarkista(f"{nimi}: ei poikkeusta", False, repr(e))


def kalibrointivaroitus_tekstissa(selitys):
    """netti_live.kalibrointivaroitus antaa VAROITUS-rivin tasta selityksesta (sama ehto; netti_live tuodaan raskaasti, joten ehto toistetaan)."""
    return "ei sovi" in selitys or ("epaonnistui" in selitys and "sopii videoon" not in selitys)


def testaa_kalibroinnin_valinta():
    print("kalibrointi_valinta: videoon sopiva kalibrointikansio valitaan automaattisesti (synteettinen video ja kansiot)")
    import shutil
    import re
    import tempfile
    import cv2
    import kalibrointi_valinta as kv
    import tarkista_kalibrointi as tk
    rng = np.random.default_rng(9)
    pohja = cv2.GaussianBlur(rng.normal(128, 60, (1080, 1920)).astype(np.float32), (0, 0), 3.0)
    pohja = np.clip(pohja + 40 * np.sin(np.arange(1920) / 37.0)[None, :], 0, 255).astype(np.uint8)

    def kansio(polku, kuva):
        os.makedirs(polku, exist_ok=True)
        for puoli in ("vasen", "oikea"):
            x, y, w, h = tk.kn.PUOLET[puoli]
            cv2.imwrite(os.path.join(polku, f"moodikuva_{puoli}.png"), cv2.rotate(cv2.cvtColor(kuva[y:y + h, x:x + w], cv2.COLOR_GRAY2BGR), cv2.ROTATE_90_COUNTERCLOCKWISE))
            open(os.path.join(polku, f"kalibrointi_{puoli}.json"), "w").write("{}")

    def video(polku, kuva):
        kirj = cv2.VideoWriter(polku, cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (1920, 1080))
        for _ in range(1860):                                                                      # referenssi() ohittaa 30 s alusta ja lopusta
            kirj.write(cv2.cvtColor(kuva, cv2.COLOR_GRAY2BGR))
        kirj.release()

    tmp = tempfile.mkdtemp()
    try:
        siirretty = cv2.warpAffine(pohja, np.float32([[1, 0, 7.0], [0, 1, -5.0]]), (1920, 1080), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        kansio(os.path.join(tmp, "tulokset"), pohja)
        kansio(os.path.join(tmp, "tulokset_toinen"), siirretty)
        video(os.path.join(tmp, "a.avi"), pohja)
        video(os.path.join(tmp, "b.avi"), siirretty)
        k, sel = kv.valitse(os.path.join(tmp, "a.avi"), projekti=tmp, luo=False)
        tarkista("video a: kansio tulokset", os.path.basename(k) == "tulokset", sel[:80])
        k, sel = kv.valitse(os.path.join(tmp, "b.avi"), projekti=tmp, luo=False)
        tarkista("video b (kamera siirtynyt 7, -5 px): kansio tulokset_toinen", os.path.basename(k) == "tulokset_toinen", sel[:80])
        shutil.rmtree(os.path.join(tmp, "tulokset_toinen"))
        k, sel = kv.valitse(os.path.join(tmp, "b.avi"), projekti=tmp, luo=False)
        tarkista("ei sopivaa kansiota (luo = False): tulokset ja selitys", os.path.basename(k) == "tulokset" and "ei sovi" in sel, sel[:80])
        tarkista("osat jakavat automaattisen kansion", kv.automaattinen_nimi("x/Matarmaa_osa_05.mp4") == kv.automaattinen_nimi("Matarmaa_osa_12.mp4") == "tulokset_auto_Matarmaa", kv.automaattinen_nimi("x/Matarmaa_osa_05.mp4"))
        tarkista("'ei sovi' -viesti kertoo lahimmat kansiot ja niiden siirtyman (p90 px vasen/oikea) sekä rajan", re.search(r"raja 1\.5; lahimmat: tulokset \d+\.\d/\d+\.\d", sel) is not None, sel)

        # virta (YouTube-VOD): kansion nimi tunnuksesta, ei osoitteen lopusta; ellei kansio sovi, kalibroidaan virrasta (kalibrointi ja ruutujen haku korvattu)
        tarkista("virran_nimi: YouTube-tunnus kaikissa osoitemuodoissa", {kv.virran_nimi(x) for x in ("tLmKqOT8TzA", "https://www.youtube.com/watch?v=tLmKqOT8TzA&t=5s", "https://youtu.be/tLmKqOT8TzA",
                 "https://www.youtube.com/live/tLmKqOT8TzA")} == {"yt_tLmKqOT8TzA"})
        n1, n2 = kv.virran_nimi("https://a.example/x/index.m3u8"), kv.virran_nimi("https://b.example/y/index.m3u8")
        tarkista("virran_nimi: muu virta -> osoitteen tiiviste (sama loppuosa index.m3u8 ei yhdista eri virtoja), pysyva", n1 != n2 and re.fullmatch(r"virta_[0-9a-f]{8}", n1) and n1 == kv.virran_nimi("https://a.example/x/index.m3u8"), f"{n1} {n2}")
        tarkista("on_virta: osoite kylla, tiedostopolku ei", kv.on_virta("https://a.example/x.m3u8") and kv.on_virta("rtsp://kamera/x") and not kv.on_virta("/data/video/a.mp4") and not kv.on_virta("C:\\video\\a.mp4") and not kv.on_virta("a.avi"))
        v = {"/x/a": dict(vasen=dict(p90=0.4), oikea=dict(p90=1.9)), "/x/b": dict(vasen=dict(p90=11.6), oikea=dict(p90=9.5)), "/x/c": dict(vasen={}, oikea={}), "/x/d": dict(vasen=dict(p90=0.3), oikea={}), "/x/e": dict(vasen=None, oikea=None)}
        tarkista("lahimmat: ensin kansiot, joiden molemmat puoliskot voitiin mitata (huonoimman puoliskon mukaan), sitten ne joilta toinen puuttuu ('?'), tyhjat viimeisina", kv.lahimmat(v) == "a 0.4/1.9; b 11.6/9.5; d 0.3/?", kv.lahimmat(v))

        import tarkista_kalibrointi as tk2
        import kameran_heilunta as kh2
        import uusi_kalibrointi as uk
        vanhat = (kh2.referenssi, tk2.siirtymat, uk.kalibroi_video, os.environ.pop("NETTI_KALIBROINNIT", None))
        kutsut = []

        def esi_kalibroi(tulos):
            def kalibroi(video, ulos, pohja=None, koko_video=0, tulosta=print, aikaraja_s=None):
                kutsut.append((video, os.path.basename(ulos), os.path.basename(pohja), aikaraja_s))
                if tulos == 0:
                    for t in kv.TARVITTAVAT:
                        os.makedirs(ulos, exist_ok=True)
                        open(os.path.join(ulos, t), "w").close()
                return tulos
            return kalibroi
        try:
            kh2.referenssi = lambda video, n=96, alku_s=30.0: {}
            tk2.siirtymat = lambda video, kansio, n=24, alku_s=30.0, ref_video=None: dict(vasen=dict(ikkunat=[], dx=3.0, dy=2.0, suurin=9.0, p90=8.0, n=10), oikea=dict(ikkunat=[], dx=3.0, dy=2.0, suurin=9.0, p90=7.0, n=10))
            virta = "https://manifest.example/hls/index.m3u8"
            uk.kalibroi_video = esi_kalibroi(0)
            k, sel = kv.valitse(virta, projekti=tmp, luo=True, nimi="yt_tLmKqOT8TzA", aikaraja_s=77, tulosta=lambda *a: None)
            tarkista("virta, ei sopivaa kansiota (luo = True): uusi kalibrointi virrasta, kansio tulokset_auto_<nimi>, aikaraja valitetaan",
                     kutsut == [(virta, "tulokset_auto_yt_tLmKqOT8TzA", "tulokset", 77)] and os.path.basename(k) == "tulokset_auto_yt_tLmKqOT8TzA" and "kalibroitu automaattisesti" in sel, f"{kutsut} {sel}")
            kutsut.clear()
            k, sel = kv.valitse(virta, projekti=tmp, luo=True, tulosta=lambda *a: None)
            tarkista("virta ilman nimea: kansion nimi virran tiivisteesta (ei 'index')", os.path.basename(k) == "tulokset_auto_" + kv.virran_nimi(virta) and "index" not in k, k)
            kutsut.clear()
            kk, sel = kv.valitse(virta, projekti=tmp, luo=False)
            tarkista("virta, luo = False (muu virta kuin YouTube): ei kalibroida, tulokset ja 'ei sovi'", os.path.basename(kk) == "tulokset" and "ei sovi" in sel and kutsut == [], f"{kutsut} {sel}")
            uk.kalibroi_video = esi_kalibroi(1)
            k, sel = kv.valitse(virta, projekti=tmp, luo=True, nimi="yt_eiOnnistu1", tulosta=lambda *a: None)
            tarkista("kalibrointi epaonnistuu: kaytetaan kansiota tulokset ja varoitetaan ('epaonnistui', renkaita tai viivoja ei loytynyt)", os.path.basename(k) == "tulokset" and "epaonnistui" in sel and "renkaita" in sel, sel)
            uk.kalibroi_video = esi_kalibroi(uk.AIKARAJA_KOODI)
            k, sel = kv.valitse(virta, projekti=tmp, luo=True, nimi="yt_eiOnnistu2", aikaraja_s=5, tulosta=lambda *a: None)
            tarkista("kalibrointi keskeytyy aikarajaan: tulokset ja syy 'aikaraja'", os.path.basename(k) == "tulokset" and "epaonnistui" in sel and "aikaraja" in sel, sel)

            # uusi = True: vanhoja kalibrointeja ei kayteta (sopivuustarkistusta ei edes ajeta), video kalibroidaan aina uudelleen
            mittaukset = []

            def mittaa_vain_varalla(video, kansio, n=24, alku_s=30.0, ref_video=None):
                mittaukset.append(os.path.basename(kansio))
                arvo = {"tulokset": (9.0, 8.0), "tulokset_auto_yt_tLmKqOT8TzA": (2.4, 1.8), "tulokset_auto_virta_" + kv.virran_nimi(virta)[6:]: (7.0, 7.0)}.get(os.path.basename(kansio), (11.0, 10.0))
                return dict(vasen=dict(ikkunat=[], dx=0.0, dy=0.0, suurin=arvo[0], p90=arvo[0], n=10), oikea=dict(ikkunat=[], dx=0.0, dy=0.0, suurin=arvo[1], p90=arvo[1], n=10))
            tk2.siirtymat = mittaa_vain_varalla
            kutsut.clear()
            uk.kalibroi_video = esi_kalibroi(0)
            k, sel = kv.valitse(virta, projekti=tmp, luo=False, nimi="yt_uusi1", uusi=True, aikaraja_s=33, tulosta=lambda *a: None)
            tarkista("uusi = True: kalibroidaan aina uudelleen (luo = False ei estä), sopivuustarkistusta ei ajeta, aikaraja valitetaan",
                     mittaukset == [] and kutsut == [(virta, "tulokset_auto_yt_uusi1", "tulokset", 33)] and os.path.basename(k) == "tulokset_auto_yt_uusi1" and "kalibroitu automaattisesti" in sel, f"{mittaukset} {kutsut} {sel}")
            # vanhan kalibroinnin jaannokset: tiedostot poistetaan ennen uutta kalibrointia, joten epaonnistunut kalibrointi ei kayta vanhoja tiedostoja
            vanha_kansio = os.path.join(tmp, "tulokset_auto_yt_vanha")
            os.makedirs(vanha_kansio, exist_ok=True)
            for t_ in kv.TARVITTAVAT:
                open(os.path.join(vanha_kansio, t_), "w").close()
            uk.kalibroi_video = esi_kalibroi(1)                                                     # epaonnistuu eika luo tiedostoja
            k, sel = kv.valitse(virta, projekti=tmp, luo=True, nimi="yt_vanha", uusi=True, tulosta=lambda *a: None)
            tarkista("uusi kalibrointi epaonnistuu: edellisen ajon tiedostoja samassa kansiossa ei kayteta (ne poistettiin ennen kalibrointia)",
                     os.path.basename(k) != "tulokset_auto_yt_vanha" and not any(os.path.exists(os.path.join(vanha_kansio, t_)) for t_ in kv.TARVITTAVAT), f"{k} {sel}")
            tarkista("epaonnistuminen -> lahin vanha kansio (poikkeama kerrotaan), ei sokeasti tulokset", "lahinta vanhaa kansiota" in sel and "epaonnistui" in sel and re.search(r"vasen/oikea \d+\.\d/\d+\.\d", sel) is not None
                     and os.path.basename(k) == "tulokset_auto_yt_tLmKqOT8TzA", f"{os.path.basename(k)} {sel}")
            tarkista("netti_live.kalibrointivaroitus: varoitus, kun kaytetaan lahinta (ei sopivaa) kansiota", __import__("netti_live").kalibrointivaroitus(sel, virta=True) is not None)
            # epaonnistuessa sopiva vanha kansio edelle
            tk2.siirtymat = lambda video, kansio, n=24, alku_s=30.0, ref_video=None: dict(vasen=dict(ikkunat=[], dx=0.0, dy=0.0, suurin=0.4, p90=0.4, n=10), oikea=dict(ikkunat=[], dx=0.0, dy=0.0, suurin=0.9, p90=0.9, n=10)) \
                if os.path.basename(kansio) == "tulokset" else dict(vasen=dict(ikkunat=[], dx=0.0, dy=0.0, suurin=5.0, p90=5.0, n=10), oikea=dict(ikkunat=[], dx=0.0, dy=0.0, suurin=5.0, p90=5.0, n=10))
            k, sel = kv.valitse(virta, projekti=tmp, luo=True, nimi="yt_vanha", uusi=True, tulosta=lambda *a: None)
            tarkista("epaonnistuessa videoon sopiva vanha kansio kay lahinta paremmin, eika varoitusta tule", os.path.basename(k) == "tulokset" and "sopii videoon" in sel and __import__("netti_live").kalibrointivaroitus(sel, virta=True) is None, f"{os.path.basename(k)} {sel}")
            tk2.siirtymat = lambda video, kansio, n=24, alku_s=30.0, ref_video=None: dict(vasen=None, oikea=None)
            k, sel = kv.valitse(virta, projekti=tmp, luo=True, nimi="yt_vanha", uusi=True, tulosta=lambda *a: None)
            tarkista("ei mitattavaa (kaikki '?'): tulokset ja varoitus", os.path.basename(k) == "tulokset" and "epaonnistui" in sel and __import__("netti_live").kalibrointivaroitus(sel) is not None, sel)
            kh2.referenssi = lambda video, n=96, alku_s=30.0: (_ for _ in ()).throw(OSError("virta ei aukea"))
            k, sel = kv.valitse(virta, projekti=tmp, luo=True, nimi="yt_vanha", uusi=True, tulosta=lambda *a: None)
            tarkista("vanhojen kansioiden vertailu epaonnistuu (virta ei aukea): tulokset ja selitys, ei poikkeusta", os.path.basename(k) == "tulokset" and "vertailu epaonnistui" in sel, sel)

            # live-virta: kalibroidaan aina uudelleen eteenpain luetuista ruuduista; vanhoja kansioita ei mitata (virrasta ei voi hakea), epaonnistuessa tulokset
            elavat = []

            def live_kalibroi(tulos):
                def kalibroi(video, ulos, pohja=None, koko_video=0, tulosta=print, aikaraja_s=None, live=False):
                    elavat.append((os.path.basename(ulos), aikaraja_s, live))
                    if tulos == 0:
                        os.makedirs(ulos, exist_ok=True)
                        for t in kv.TARVITTAVAT:
                            open(os.path.join(ulos, t), "w").close()
                    return tulos
                return kalibroi
            ei_mittausta = (lambda *a, **k: (_ for _ in ()).throw(AssertionError("live-virtaa mitattiin")))
            kh2.referenssi, tk2.siirtymat = ei_mittausta, ei_mittausta
            uk.kalibroi_video = live_kalibroi(0)
            tulosteet = []
            k, sel = kv.valitse(virta, projekti=tmp, luo=True, nimi="yt_live1", aikaraja_s=900, live=True, tulosta=tulosteet.append)
            tarkista("live: uusi kalibrointi virrasta (live = True, aikaraja), kansio tulokset_auto_<nimi>, vanhoja ei mitata",
                     elavat == [("tulokset_auto_yt_live1", 900, True)] and os.path.basename(k) == "tulokset_auto_yt_live1" and "kalibroitu automaattisesti" in sel
                     and any("live-virrasta: 2-10 min" in x for x in tulosteet), f"{elavat} {sel} {tulosteet}")
            uk.kalibroi_video = live_kalibroi(1)
            k, sel = kv.valitse(virta, projekti=tmp, luo=True, nimi="yt_live2", aikaraja_s=900, live=True, tulosta=lambda *a: None)
            tarkista("live: kalibrointi epaonnistuu -> kansio tulokset ja selitys (ei vanhojen kansioiden mittausta)", os.path.basename(k) == "tulokset" and "live-virrasta epaonnistui" in sel
                     and kalibrointivaroitus_tekstissa(sel), sel)
            uk.kalibroi_video = esi_kalibroi(0)                                                     # vanha moduuli: ei live-parametria
            k, sel = kv.valitse(virta, projekti=tmp, luo=True, nimi="yt_live3", aikaraja_s=900, live=True, tulosta=lambda *a: None)
            tarkista("live, vanha uusi_kalibrointi (ei live-parametria): tulokset ja neuvo, ei kalibrointia ilman live-tilaa", os.path.basename(k) == "tulokset" and "vanha versio" in sel
                     and not any(c[1] == "tulokset_auto_yt_live3" for c in kutsut), sel)
            kh2.referenssi = lambda video, n=96, alku_s=30.0: {}

            # vanha tools/uusi_kalibrointi.py (ohjelmakansio paivitetty osittain): ei aikaraja_s-parametria eika AIKARAJA_KOODIa -> kalibroidaan ilman aikarajaa ja kerrotaan vanha tiedosto, ei TypeErroria
            tulosteet = []
            vanhat_kutsut = []

            def vanha_kalibroi_video(video, ulos, pohja=None, koko_video=0, tulosta=print):
                vanhat_kutsut.append((video, os.path.basename(ulos)))
                if vanhat_kutsut_tulos[0] == 0:
                    for t_ in kv.TARVITTAVAT:
                        os.makedirs(ulos, exist_ok=True)
                        open(os.path.join(ulos, t_), "w").close()
                return vanhat_kutsut_tulos[0]
            vanhat_kutsut_tulos = [0]
            ak = uk.AIKARAJA_KOODI
            try:
                del uk.AIKARAJA_KOODI
                uk.kalibroi_video = vanha_kalibroi_video
                k, sel = kv.valitse(virta, projekti=tmp, luo=True, nimi="yt_vanhaModuuli", uusi=True, aikaraja_s=60, tulosta=tulosteet.append)
                tarkista("vanha uusi_kalibrointi (ei aikaraja_s): kalibroidaan silti (ilman aikarajaa), ei TypeErroria",
                         vanhat_kutsut == [(virta, "tulokset_auto_yt_vanhaModuuli")] and os.path.basename(k) == "tulokset_auto_yt_vanhaModuuli" and "kalibroitu automaattisesti" in sel and "TypeError" not in sel, f"{vanhat_kutsut} {sel}")
                tarkista("vanha moduuli: lokiin Huom kertoo tiedoston ja neuvon (kopioi koko ohjelmakansio, myos tools/)", any("on vanha versio" in x and "uusi_kalibrointi" in x and "tools/" in x for x in tulosteet), str(tulosteet)[:200])
                vanhat_kutsut_tulos[0] = 1
                k, sel = kv.valitse(virta, projekti=tmp, luo=True, nimi="yt_vanhaModuuli2", uusi=True, aikaraja_s=60, tulosta=lambda *a: None)
                tarkista("vanha moduuli, kalibrointi epaonnistuu: ei AttributeErrorta (AIKARAJA_KOODI puuttuu), vara kayttoon", "epaonnistui" in sel and "renkaita" in sel, sel)
            finally:
                uk.AIKARAJA_KOODI = ak
        finally:
            kh2.referenssi, tk2.siirtymat, uk.kalibroi_video = vanhat[:3]
            if vanhat[3] is not None:
                os.environ["NETTI_KALIBROINNIT"] = vanhat[3]

        # uusi_kalibrointi.kalibroi_video: aikaraja, varakalibrointi koko videon yli, ei varakalibrointia aikarajan jalkeen
        import subprocess
        import types
        ajot = []

        def esi_run(paluut):
            def run(komento, cwd=None, timeout=None):
                ajot.append((os.path.basename(komento[1]), "--koko-video" in komento, timeout))
                x = paluut.pop(0)
                if x == "aikaraja":
                    raise subprocess.TimeoutExpired(komento, timeout)
                return types.SimpleNamespace(returncode=x)
            return run
        komennot = []                                                                              # run-kutsujen koko komennot (ajot-rivit ovat lyhennettyja)

        class EsiPopen:                                                                            # tarkistuksen vertailukuvien luku taustalla (--ref-ulos): 0 = valmis, 2 = epaonnistui, "kesken" = ei valmistu
            luodut = []
            paluut = []

            def __init__(self, komento, cwd=None):
                self.komento, self.paluu, self.tapettu = list(komento), (EsiPopen.paluut.pop(0) if EsiPopen.paluut else 0), False
                EsiPopen.luodut.append(self)
                if self.paluu == 0:
                    with open(self.komento[self.komento.index("--ref-ulos") + 1], "wb") as f:
                        f.write(b"x")

            def wait(self, timeout=None):
                if self.paluu == "kesken" and not self.tapettu:
                    raise subprocess.TimeoutExpired(self.komento, timeout)
                return 0 if self.tapettu else self.paluu

            def poll(self):
                return None if self.paluu == "kesken" and not self.tapettu else (0 if self.tapettu else self.paluu)

            def kill(self):
                self.tapettu = True

        def esi_run2(paluut):
            run = esi_run(paluut)

            def kirjaava(komento, cwd=None, timeout=None):
                komennot.append(list(komento))
                return run(komento, cwd=cwd, timeout=timeout)
            return kirjaava

        def ref_polku(popen):
            return popen.komento[popen.komento.index("--ref-ulos") + 1]
        vanha_run, vanha_popen = subprocess.run, subprocess.Popen
        subprocess.Popen = EsiPopen
        try:
            pohja_k = os.path.join(tmp, "pohja")
            os.makedirs(pohja_k, exist_ok=True)
            subprocess.run = esi_run2([1, 0, 0])
            EsiPopen.paluut[:] = [0]
            r = uk.kalibroi_video("v.mp4", os.path.join(tmp, "uusi1"), pohja_k, tulosta=lambda *a: None, aikaraja_s=60)
            tarkista("kalibroi_video: epaonnistunut moodikuva -> varakalibrointi koko videon yli -> tarkistus; aikaraja jokaiselle vaiheelle", r == 0 and ajot == [("kalibrointi_netti.py", False, 60), ("kalibrointi_netti.py", True, 60), ("tarkista_kalibrointi.py", False, 60)], str(ajot))
            p = EsiPopen.luodut[-1]
            tarkista("kalibroi_video: tarkistuksen vertailukuvat luetaan taustalla jo ennen kalibrointia (yksi taustaprosessi, tarkista_kalibrointi.py --ref-ulos)", len(EsiPopen.luodut) == 1 and os.path.basename(p.komento[1]) == "tarkista_kalibrointi.py" and "--ref-ulos" in p.komento, str(p.komento))
            tarkista("kalibroi_video: tarkistus kayttaa valmiita vertailukuvia (--ref), eika lue videota uudelleen", komennot[-1][-2:] == ["--ref", ref_polku(p)] and "--kansio" in komennot[-1], str(komennot[-1]))
            tarkista("kalibroi_video: vertailukuvien valiaikaiskansio siivotaan", not os.path.exists(os.path.dirname(ref_polku(p))))
            ajot.clear()
            komennot.clear()
            EsiPopen.luodut.clear()
            subprocess.run = esi_run2(["aikaraja"])
            EsiPopen.paluut[:] = ["kesken"]
            r = uk.kalibroi_video("v.mp4", os.path.join(tmp, "uusi2"), pohja_k, tulosta=lambda *a: None, aikaraja_s=60)
            tarkista("kalibroi_video: aikarajan ylitys -> paluukoodi 124, ei varakalibrointia (virta ei parane 40 haulla)", r == uk.AIKARAJA_KOODI and len(ajot) == 1, f"{r} {ajot}")
            tarkista("kalibroi_video: kalibrointi epaonnistui -> kesken oleva vertailukuvien luku lopetetaan, tarkistusta ei ajeta", EsiPopen.luodut[-1].tapettu and not any("tarkista_kalibrointi.py" in k[1] for k in komennot), str(komennot))
            ajot.clear()
            komennot.clear()
            EsiPopen.luodut.clear()
            subprocess.run = esi_run2([0, 0])
            EsiPopen.paluut[:] = [0]
            uk.kalibroi_video("v.mp4", os.path.join(tmp, "uusi3"), pohja_k, tulosta=lambda *a: None)
            tarkista("kalibroi_video: tiedostolle ei aikarajaa (kuten ennen)", [a[2] for a in ajot] == [None, None], str(ajot))
            ajot.clear()
            komennot.clear()
            EsiPopen.luodut.clear()
            subprocess.run = esi_run2([0, 0])
            EsiPopen.paluut[:] = [2]
            uk.kalibroi_video("v.mp4", os.path.join(tmp, "uusi4"), pohja_k, tulosta=lambda *a: None, aikaraja_s=60)
            tarkista("kalibroi_video: vertailukuvien luku epaonnistui -> tarkistus lukee videon itse (ei --ref)", "--ref" not in komennot[-1] and "--kansio" in komennot[-1], str(komennot[-1]))
            ajot.clear()
            komennot.clear()
            EsiPopen.luodut.clear()
            subprocess.run = esi_run2([0, 0])
            EsiPopen.paluut[:] = ["kesken"]
            viestit = []
            uk.kalibroi_video("v.mp4", os.path.join(tmp, "uusi5"), pohja_k, tulosta=viestit.append, aikaraja_s=60)
            tarkista("kalibroi_video: vertailukuvien luku jumittaa -> aikaraja, taustaprosessi tapetaan ja tarkistus lukee videon itse", EsiPopen.luodut[-1].tapettu and "--ref" not in komennot[-1] and any("vertailukuvien luku" in v for v in viestit), str(viestit))
            # live: vain kalibrointi_netti.py --live (ei vertailukuvia, varakalibrointia eika tarkistusta); hackin taustan lisaruuduille 75 % aikarajasta
            ajot.clear()
            komennot.clear()
            EsiPopen.luodut.clear()
            subprocess.run = esi_run2([0])
            r = uk.kalibroi_video("https://manifest.example/live.m3u8", os.path.join(tmp, "uusi6"), pohja_k, tulosta=lambda *a: None, aikaraja_s=900, live=True)
            tarkista("kalibroi_video(live): yksi vaihe kalibrointi_netti.py --live --aikaraja 675, ei taustaprosessia eika tarkistusta",
                     r == 0 and ajot == [("kalibrointi_netti.py", False, 900)] and "--live" in komennot[0] and komennot[0][komennot[0].index("--aikaraja") + 1] == "675"
                     and not EsiPopen.luodut, f"{ajot} {komennot}")
            ajot.clear()
            komennot.clear()
            subprocess.run = esi_run2([1])
            r = uk.kalibroi_video("https://manifest.example/live.m3u8", os.path.join(tmp, "uusi7"), pohja_k, tulosta=lambda *a: None, aikaraja_s=900, live=True)
            tarkista("kalibroi_video(live): epaonnistuu -> paluukoodi, ei varakalibrointia koko videon yli", r == 1 and len(ajot) == 1, str(ajot))
            ajot.clear()
            komennot.clear()
            subprocess.run = esi_run2([0, 0])
            EsiPopen.paluut[:] = [0]
            uk.kalibroi_video("v.mp4", os.path.join(tmp, "uusi8"), pohja_k, tulosta=lambda *a: None)
            tarkista("kalibroi_video: tiedostolle ilman aikarajaa ei --aikaraja-valitsinta", "--aikaraja" not in komennot[0] and "--live" not in komennot[0], str(komennot[0]))
        finally:
            subprocess.run, subprocess.Popen = vanha_run, vanha_popen
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def testaa_tarkista_kivet():
    print("tarkista_kivet: puuttuva heitto havaitaan (ei totuusaineistoa)")
    import tarkista_kivet as tkv

    def rivit(jono, paa=1, alku=100.0, valit=None):
        out = []
        for i, c in enumerate(jono):
            out.append(dict(paa=str(paa), vari="keltainen" if c == "k" else "punainen", kivi_nro="1", alku_s=str(alku + (valit[i] if valit else 50.0 * i))))
        return out
    hyva = rivit("kp" * 8) + rivit("pk" * 8, paa=2, alku=2000.0)
    ong, _ = tkv.tarkista(hyva)
    tarkista("32 heittoa, vuorottelu kunnossa: ei ongelmia", ong == [], str(ong))
    ong, _ = tkv.tarkista(rivit("kp" * 8) + rivit("pk" * 8, paa=2, alku=2000.0) + rivit("kpkpkpkpkpkpkp", paa=3, alku=4000.0))
    tarkista("viimeinen pää kesken (video loppuu): ei virhe", ong == [], str(ong))
    ong, _ = tkv.tarkista(rivit("kp" * 8) + rivit("pkpkpkpkpkpkpk", paa=2, alku=2000.0) + rivit("kp" * 8, paa=3, alku=4000.0))
    tarkista("keskimmäisen pään viimeinen heitto puuttuu: havaitaan", any("pää 2: 14 heittoa" in o for o in ong), str(ong))
    ong, _ = tkv.tarkista(rivit("kpkpkkpkpkpkpkpk"))
    tarkista("heitto puuttuu keskeltä (kaksi samaa väriä peräkkäin): havaitaan", any("eivät vuorottele" in o for o in ong), str(ong))


def testaa_kahva_ala_mittakaava():
    print("kahvan alaraja hack-alueella on maatason cm2 (px / skaala^2): videon 3 kamerassa (0,60 px/cm) punainen kahva on vain ~46-57 px, kiintea 50 px virittaa kiven vain sattumalta")
    raja = {}
    for kansio in ("tulokset", "tulokset_nettivideo2", "tulokset_nettivideo3"):
        an = ns.Analyysi(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", kansio), fps=30.0, saikeet=0, tarkka=False, synkroninen=True, fps_lahde=None, kierre=False)
        for puoli, hp in an.paat.items():
            raja[(kansio, puoli)] = ns.KAHVA_ALA_CM2[0] * hp.hack_skaala2
    for (kansio, puoli), px in raja.items():
        if kansio == "tulokset_nettivideo3":
            tarkista(f"{kansio} {puoli}: videon 3 punaisen kahvan 46 px kelpaa, 25 px (kasi peittaa) ei", px <= 46.0 and px > 25.0, f"alaraja {px:.1f} px")
        else:
            tarkista(f"{kansio} {puoli}: alaraja ennallaan (~50 px)", abs(px - 50.0) < 1.5, f"alaraja {px:.1f} px")


def testaa_tausta_maskit():
    print("taustan luotettavuus (kivi_tarkka.tausta_maskit) ja graniitin vari (kivi_netti.graniitti_vari): kameran jaan mukaan, jatkuva virhemalli kiintean reunalaajennuksen sijaan")
    import types
    import cv2
    import kivi_netti as kv
    import kivi_tarkka as kt

    def kamera(jaa_bgr, punainen_bgr):
        h, w = 160, 160
        mode = np.zeros((h, w, 3), np.uint8)
        mode[:] = jaa_bgr
        cv2.circle(mode, (80, 80), 40, punainen_bgr, -1)                              # terava, korkeakontrastinen reuna
        cv2.line(mode, (10, 20), (150, 20), tuple(int(c) - 22 for c in jaa_bgr), 1)  # ohut, matalakontrastinen viiva (esim. tekstin pehmea reuna)
        mode = cv2.GaussianBlur(mode, (0, 0), 0.8)
        return types.SimpleNamespace(mode=mode, lane=np.ones((h, w), np.uint8))

    k1 = kamera((236, 229, 227), (117, 93, 180))                                       # video 1: punainen on RGB-etaisyydella 56 graniitista (aiempi raja 60 hylkasi)
    k3 = kamera((213, 209, 207), (81, 81, 222))
    g1, g3 = kv.graniitti_vari(k1), kv.graniitti_vari(k3)
    tarkista("graniitin vari seuraa kameran jaata (video 1 ~ 128, video 3 ~ 115 kanavalla B)", abs(g1[0] - 128.0) < 3.0 and abs(g3[0] - 115.7) < 3.0 and g3[0] < g1[0] - 8.0, f"{g1.round(0)} / {g3.round(0)}")
    for nimi, k in (("video 1", k1), ("video 3", k3)):
        jaa, vari = kt.tausta_maskit(k)
        tarkista(f"{nimi}: punaisen ympyran sisus on luotettavaa varillista taustaa", float(vari[70:90, 70:90].mean()) > 0.95, f"{vari[70:90, 70:90].mean():.2f}")
        tarkista(f"{nimi}: jaa luotettavaa jaata (kaukana reunoista)", float(jaa[100:150, 5:40].mean()) > 0.95, f"{jaa[100:150, 5:40].mean():.2f}")
        tarkista(f"{nimi}: terava punainen reuna on epaluotettava (alfan virhe liian suuri)", float((jaa | vari)[78:83, 39:42].mean()) < 0.5, f"{(jaa | vari)[78:83, 39:42].mean():.2f}")
        tarkista(f"{nimi}: ohut matalakontrastinen viiva ei hylkaa ymparistoaan (aiempi 7 x 7 -laajennus hylkasi)", float(jaa[17:24, 20:140].mean()) > 0.9, f"{jaa[17:24, 20:140].mean():.2f}")


def testaa_vaihto_todennettu():
    print("levossa olevan kiven viritys: tuore todiste ja kiven keskipiste ratkaisevat, mika kahva on kiven kahva (viereinen kenkapohja ei saa jaada virityksen kohteeksi)")
    kansio = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tulokset")
    an = ns.Analyysi(kansio, fps=30.0, saikeet=0, tarkka=False, synkroninen=True, fps_lahde=None, kierre=False)
    hp = an.paat["vasen"]

    def nayte(f, kahva, B=None, Bk=None, poik=None):
        n = ns.Naytteet(f, kahva, 200.0)
        n.lepo = True
        n.B, n.Bk = B, Bk
        if B is not None or Bk is not None:
            n.peitto, n.rms, n.kelv, n.poik = 0.8, 0.15, 0.5, poik
        return n

    def asetelma(kahva, naytteet, ehdokas, validoitu):
        h = ns.Heitto(1, "vasen", "punainen", 0, kahva)
        h.lepo = np.array(kahva, float)
        h.naytteet = naytteet
        h.validoitu = validoitu
        hp.heitto, hp.vari = h, "punainen"
        vaihdot = []
        hp._vakaa_kandidaatti = lambda f, ruutu, pois=None: ("keltainen", [], ehdokas)
        hp._virita_kandidaatista = lambda f, ruutu, vari, ikk, XY: vaihdot.append((vari, XY))
        return h, vaihdot

    # video 1, 3105 s: punainen kenkapohja (0, -343) virittyi, kun kivea kannettiin sen ohi (B <= 12 cm kahvasta); kivi asettui (-13, -325):n tienoille, keltainen kahva (-15, -321)
    vanhat = [nayte(100, (0.0, -343.0), B=(-6.0, -338.0), poik=7.0), nayte(108, (0.0, -343.0), B=(-5.0, -336.0), poik=8.0)]
    uudet = [nayte(200 + 8 * i, (0.0, -340.0), Bk=bk, poik=18.0) for i, bk in enumerate([(-10.0, -327.0), (-12.0, -326.0), (-13.0, -325.0)])]
    h, v = asetelma((0.0, -340.0), vanhat + uudet, (-15.0, -321.0), True)
    tarkista("vanha todiste ei pidata kenkapohjaa todennettuna, kun tuoreet sovitukset osoittavat kiven muualle", not hp._validoitu(h, 222))
    tarkista("kiven keskipiste tuoreista sovituksista", np.allclose(hp._kiven_keskipiste(h, 222), (-12.0, -326.0)))
    tarkista("kenkapohja virittyneena, keltainen kahva kiven keskella: vaihto", hp._vaihda_kandidaatti(222, None) and len(v) == 1)

    uudet = [nayte(200 + 8 * i, (-10.0, -325.0), B=b, poik=3.0) for i, b in enumerate([(-12.0, -327.0), (-12.0, -328.0), (-11.0, -327.0)])]
    h, v = asetelma((-10.0, -325.0), uudet, (-15.0, -321.0), False)
    tarkista("kahvan kohdalla olevat sovitukset todentavat kahvan", hp._validoitu(h, 222))
    tarkista("oikea kahva kiven keskella: ei vaihtoa", not hp._vaihda_kandidaatti(222, None) and not v)
    h, v = asetelma((0.0, -340.0), vanhat + [nayte(200 + 8 * i, (0.0, -340.0), Bk=bk, poik=18.0) for i, bk in enumerate([(-10.0, -327.0), (-12.0, -326.0), (-13.0, -325.0)])], (-50.0, -281.0), True)
    tarkista("toinen kandidaatti kaukana kivesta: ei vaihtoa", not hp._vaihda_kandidaatti(222, None) and not v)

    liikkuva = [nayte(200 + 8 * i, (0.0, -340.0), Bk=bk, poik=18.0) for i, bk in enumerate([(-10.0, -327.0), (-25.0, -344.0), (-4.0, -354.0)])]
    h, v = asetelma((0.0, -340.0), vanhat[:1] + liikkuva, (-15.0, -321.0), True)
    tarkista("kivi ei lepaa (sovitukset hajallaan): ei keskipistetta", hp._kiven_keskipiste(h, 222) is None)
    tarkista("todettu kivi, joka ei nay levossa: viritys pysyy", not hp._vaihda_kandidaatti(222, None) and not v)

    h, v = asetelma((0.0, -340.0), [nayte(200, (0.0, -340.0))], (-15.0, -321.0), False)
    tarkista("vaihtoa ei tehda ennen VAIHTO_S:aa viritysta", not hp._vaihda_kandidaatti(222, None) and not v)
    tarkista("kahvan luona ei kivea eika todisteita: vaihto vakaaseen kandidaattiin", hp._vaihda_kandidaatti(240, None) and len(v) == 1)


def testaa_kandidaatti_kivi():
    print("kahvakandidaatti viriteaan vain, jos sen kohdalla on kivi (harjan paa ei saa estaa viereisen kiven viritysta)")
    kansio = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tulokset_nettivideo3")
    an = ns.Analyysi(kansio, fps=30.0, saikeet=0, tarkka=False, synkroninen=True, fps_lahde=None, kierre=False)
    an.tarkka = True                                                                  # B-sovitus kaytossa (sovitus korvataan alla)
    hp = an.paat["oikea"]

    def blobi(X, Y, ala=70.0):
        u, v = hp.m.maa_oikaistuun(X, Y)
        return (float(u[0]), float(v[0]), ala, (int(u[0]) - 5, int(v[0]) - 5, 10, 11))

    def aja(kahvat, kivet):
        """kahvat: vari -> (X, Y); kivet: kohdat (X, Y), joissa on kivi (sovitus loytaa kiven siita, enintaan 3 cm kahvasta); muualla ei kivea (peitto 0,2)."""
        hp.kandidaatit, hp._kivi_muisti = {}, {}
        hp.m.valmistele = lambda ruutu, X0, Y0: ("roi", 0, 0)
        def sovita(roi, x0, y0, X0, Y0):
            for (X, Y) in kivet:
                if np.hypot(X - X0, Y - Y0) <= 20.0:
                    return dict(X=X + 2.0, Y=Y, rms=0.1, peitto=0.8, kelvolliset=0.5)
            return dict(X=X0 + 20.0, Y=Y0 - 20.0, rms=0.13, peitto=0.2, kelvolliset=0.5)
        hp.m.sovita_leike = sovita
        hp.m.kahva = lambda ruutu, alue, vari, ennuste, min_ala=0, taustaero=False: [blobi(*kahvat[vari])] if vari in kahvat else []
        r = None
        for f in range(0, 60, 3):
            r = hp._vakaa_kandidaatti(f, None) or r
            if r:
                break
        return r

    r = aja({"punainen": (-11.0, -316.0)}, [(-11.0, -316.0)])
    tarkista("kahva kiven paalla: kandidaatti", r is not None and r[0] == "punainen")
    r = aja({"keltainen": (-43.0, -286.0)}, [])
    tarkista("harjan paa (ei kivea): ei kandidaattia", r is None)
    r = aja({"keltainen": (-43.0, -286.0), "punainen": (-11.0, -316.0)}, [(-11.0, -316.0)])
    tarkista("keltainen haamu ja punainen kivi: punainen virittyy (keltainen ei ole ensin vain varin takia)", r is not None and r[0] == "punainen")


def testaa_graniittihaku():
    print("graniittihaku (kivi_haku): kiven runko loytyy ilman kahvan varia; ihmisen vaatteet ja kahvan muovi eivat ole graniittia")
    import kivi_haku as kh
    import kivi_netti as kvn
    import kivi_tarkka as ktt
    kansio = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tulokset_nettivideo3")
    m = ns.Mittari(kansio, "oikea")
    h = kh.GraniittiHaku(m, deci=3)
    d, cam = h.deci, m.cam
    g = kvn.graniitti_vari(cam)

    def kuva(X, Y, kivi=True, vaate=None):
        """Harvennettu ROI: tausta + graniittirunko (nakyva osa) kohdassa (X, Y) + valinnainen vaatekappale (BGR) kiven vierella."""
        roi = h.tausta.astype(np.float32).copy()
        win = (h.x0, h.y0, roi.shape[1] * d, roi.shape[0] * d)
        if kivi:
            c, wt = ktt.malli_kuva(cam, m.runko, win, X, Y)
            a = (c * wt)[::d, ::d][:roi.shape[0], :roi.shape[1]]
            roi = roi * (1 - a[..., None]) + g[None, None, :] * a[..., None]
        if vaate is not None:
            u, v = (np.asarray(q)[0] for q in m.maa_oikaistuun(X + 70.0, Y, 0.0))
            i, j = int((v - h.y0) / d), int((u - h.x0) / d)
            roi[max(i - 8, 0):i + 8, max(j - 6, 0):j + 6] = vaate
        return np.clip(roi, 0, 255).astype(np.uint8)

    X0, Y0 = 20.0, 560.0
    c = [x for x in h.blobit(kuva(X0, Y0)) if kh.ALA_RAJAT[0] <= x["suhde"] <= kh.ALA_RAJAT[1]]
    paras = min(c, key=lambda x: np.hypot(x["X"] - X0, x["Y"] - Y0)) if c else None
    tarkista("kivi loytyy rungosta (keskipiste <= 8 cm akselista)", paras is not None and np.hypot(paras["X"] - X0, paras["Y"] - Y0) <= 8.0)
    tarkista("alan suhde odotettuun jarkeva (0,35-1,9)", paras is not None and kh.ALA_RAJAT[0] <= paras["suhde"] <= kh.ALA_RAJAT[1])
    for nimi, vari in (("sininen takki", (170, 60, 20)), ("musta housu", (15, 15, 15)), ("punainen harja", (40, 40, 200)), ("keltainen harja", (40, 190, 230))):
        c = [x for x in h.blobit(kuva(X0, Y0, kivi=False, vaate=vari)) if kh.ALA_RAJAT[0] <= x["suhde"] <= kh.ALA_RAJAT[1]]
        tarkista(f"{nimi} ei ole graniittia", not c)


def testaa_saapuminen_graniitti():
    print("kaukopaan saapuminen graniittikanavalla: kulkeva, B:lla todettu rata, jonka keskella on kiven varinen kahva, hyvaksytaan; paikallaan oleva kivi, B-tonta ja kahvaton (sweeperin paita) rata eivat")
    kansio = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tulokset_nettivideo3")

    def aja(ehdokkaat, b_ok, kahva=True):
        an = ns.Analyysi(kansio, fps=30.0, saikeet=0, tarkka=False, synkroninen=True, fps_lahde=None, kierre=False)
        an.tarkka = True
        h = ns.Heitto(7, "vasen", "punainen", 0, (0.0, -330.0))
        h.f_loppu, h.ala_med = 0, 30.0
        sa = ns.Saapuminen(an, h)
        sa._blobit = lambda r: []
        sa._kartoita = lambda f, r: None
        sa._kahva_lahella = lambda ruutu, X, Y: kahva
        sa.f_alku = 0
        sa.haku = type("H", (), {"ehdokkaat": lambda self, r: ehdokkaat(self.f)})()
        pyynnot = []

        def b(hp, heitto, naytteet, ruutu, X0, Y0, ennuste=None):
            pyynnot.append(naytteet.f)
            if b_ok:
                naytteet.B = (X0, Y0)
        an.pyyda_b = b
        for f in range(0, 90):
            sa.haku.f = f
            if not sa.kasittele(f, None):
                break
        return h.saapuminen, len(an.kaukoseurannat), pyynnot

    liikkuva = lambda f: [dict(X=40.0, Y=720.0 - 5.0 * f, ala=900, suhde=1.0)]                    # 5 cm / ruutu = 150 cm/s kohti pesaa
    paikallaan = lambda f: [dict(X=110.0, Y=600.0, ala=900, suhde=1.0)]
    tila, n, _ = aja(liikkuva, True)
    tarkista("kulkeva graniittirata B-todistein hyvaksytaan", tila == "loytyi" and n == 1)
    tila, n, _ = aja(liikkuva, False)
    tarkista("kulkeva rata ilman B-todisteita ei kelpaa (ihmisen varuste)", tila != "loytyi" and n == 0)
    tila, n, pyynnot = aja(liikkuva, True, kahva=False)
    tarkista("kulkeva B:lla todettu rata ilman kiven varista kahvaa ei kelpaa (sweeperin kuviollinen paita on graniitin nakoinen)", tila != "loytyi" and n == 0 and pyynnot)
    tila, n, pyynnot = aja(paikallaan, True)
    tarkista("paikallaan oleva kivi ei ole saapuva kivi eika sille pyydeta B:ta", tila != "loytyi" and n == 0 and not pyynnot)


def testaa_viritys_rungosta():
    print("viritys kiven rungosta: vakaa graniittiblobi + B todentaa kiven + kahva kiven keskella maaraa varin; ilman kahvaa ei viritysta")
    kansio = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tulokset")
    an = ns.Analyysi(kansio, fps=30.0, saikeet=0, tarkka=False, synkroninen=True, fps_lahde=None, kierre=False)
    an.tarkka = True
    hp = an.paat["vasen"]
    ala_kahva = 1.2 * ns.KAHVA_ALA_CM2[0] * hp.hack_skaala2

    def blobi(X, Y, ala):
        u, v = hp.m.maa_oikaistuun(X, Y)
        return (float(u[0]), float(v[0]), ala, (int(u[0]) - 5, int(v[0]) - 5, 10, 11))

    def aja(runko, kahvat, b_ok=True, liike=0.0):
        """runko: (X, Y) graniittiblobin keskipiste; kahvat: vari -> [(X, Y, ala)]; liike: blobin siirtyma cm / kutsu."""
        hp.kandidaatit_g, hp._runko_muisti = [], {}
        haku = type("H", (), {"ehdokkaat": lambda self, r: [dict(X=runko[0] + liike * self.n, Y=runko[1], ala=900, suhde=1.0)], "n": 0})()
        an.graniittihaku_hack = lambda puoli: haku
        hp._runko_b = lambda f, ruutu, X, Y: ((X + 1.0, Y - 1.0) if b_ok else None)
        hp.m.kahva = lambda ruutu, alue, vari, ennuste, min_ala=0, taustaero=False: [blobi(*q) for q in kahvat.get(vari, [])]
        r = None
        for i, f in enumerate(range(0, 60, 3)):
            haku.n = i
            r = hp._vakaa_runko(f, None)
            if r:
                break
        return r

    r = aja((-5.0, -325.0), {"keltainen": [(-4.0, -327.0, ala_kahva)]})
    tarkista("vakaa runko + kahva kiven keskella: viritys keltaisena", r is not None and r[0] == "keltainen" and abs(r[2][0] + 4.0) < 1.5)
    r = aja((-5.0, -325.0), {"keltainen": [(-4.0, -327.0, ala_kahva)], "punainen": [(30.0, -330.0, ala_kahva)]})
    tarkista("toinen vari kauempana (kenkapohja 35 cm): vari kiven keskelta", r is not None and r[0] == "keltainen")
    r = aja((-5.0, -325.0), {"keltainen": [(-4.0, -327.0, ala_kahva)], "punainen": [(-2.0, -338.0, ala_kahva)]})
    tarkista("molemmat varit kiven lahella: lahin keskipisteeseen (keltainen 2 cm, punainen 13 cm -> keltainen)", r is not None and r[0] == "keltainen")
    r = aja((-5.0, -325.0), {"punainen": [(40.0, -300.0, ala_kahva)]})
    tarkista("kahva yli 12 cm keskipisteesta (kenka, harjan paa): ei viritysta", r is None)
    r = aja((-5.0, -325.0), {"keltainen": [(-4.0, -327.0, ala_kahva)]}, b_ok=False)
    tarkista("B ei toteaa kivea: ei viritysta", r is None)
    r = aja((-5.0, -325.0), {"keltainen": [(-4.0, -327.0, ala_kahva)]}, liike=3.0)
    tarkista("blobi liikkuu (kantaminen): ei viritysta", r is None)
    r = aja((-5.0, -325.0), {"keltainen": [(-4.0, -327.0, 0.6 * ns.KAHVA_ALA_CM2[0] * hp.hack_skaala2)]})
    tarkista("osittain peitetty kahva (0,6 x alaraja) riittaa varin maaraamiseen", r is not None)
    r = aja((-5.0, -325.0), {"keltainen": [(-4.0, -327.0, 0.3 * ns.KAHVA_ALA_CM2[0] * hp.hack_skaala2)]})
    tarkista("liian pieni kahvan sirpale (0,3 x alaraja): ei viritysta", r is None)


def testaa_ulottuma_vahvistettu():
    print("B hyvaksytaan ulottuman perusteella myos vahvistetulla heitolla (siemen jaa nopean kiven jalkeen), mutta ei pitkan aukon jalkeen eika kaukopaassa")
    kansio = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tulokset")
    an = ns.Analyysi(kansio, fps=30.0, saikeet=0, tarkka=False, synkroninen=True, fps_lahde=None, kierre=False)

    def heitto(luokka=ns.Heitto, tila="vahvistettu", f_b=100):
        h = luokka(1, "vasen", "punainen", 0, (0.0, -330.0)) if luokka is ns.Heitto else luokka(1, "vasen", "punainen")
        h.tila = tila
        n = ns.Naytteet(f_b)
        n.B = (10.0, 100.0)
        h.naytteet.append(n)
        return h

    def tulos(h, f, Y, seed_Y, peitto=0.7):
        n = ns.Naytteet(f)
        h.naytteet.append(n)
        an._liita_b(h, n, dict(X=10.0, Y=Y, rms=0.1, kelvolliset=0.5, peitto=peitto), (10.0, seed_Y))
        return n.B is not None

    tarkista("siemen 24 cm jaljessa, sovitus 9 cm edellisesta B:sta (1 ruutu): hyvaksytaan", tulos(heitto(), 101, 109.0, 85.0))
    tarkista("sama liikkuvalla (ei vahvistetulla) heitolla", tulos(heitto(tila="liikkuu"), 101, 109.0, 85.0))
    tarkista("heikko peitto (0,3): ei ulottumahyvaksyntaa", not tulos(heitto(), 101, 109.0, 85.0, peitto=0.3))
    tarkista("liian kaukana edellisesta B:sta (15 + 8 cm / ruutu: 40 cm 1 ruudussa): ei hyvaksyta", not tulos(heitto(), 101, 140.0, 85.0))
    tarkista("vahvistetulla heitolla yli 12 ruudun aukko: ei ulottumahyvaksyntaa", not tulos(heitto(f_b=80), 101, 109.0, 85.0))
    tarkista("kaukopaan seuranta (KaukoHeitto) ei kayta ulottumaa", not tulos(heitto(ns.KaukoHeitto), 101, 109.0, 85.0))


def testaa_lepo_haku():
    """Lepopaikan palautus (lepo_haku.LepoHaku): paikallaanolo ajan mukaan, vanhat kivet, kivi ei peruuta, valinta, odotus ennen valintaa, tyhjentyneet vanhat kivet."""
    class Kartta:
        def __init__(self, blobit):
            self.blobit = blobit

        def kahvat(self, ruutu, vari, ala_med):
            return list(self.blobit)

    class Haku(lh.LepoHaku):
        def _b(self, ruutu, X, Y):
            return (X, Y)                                            # B-todennus korvattu: kaikki paikallaan pysyvat ovat kivia

    def uusi(blobit, ennen=(), viim=(0, 0.0, 100.0, 0.0, 0.0)):
        return Haku(None, Kartta(blobit), "punainen", None, ennen, viim, 0, 30.0)

    def aja(h, kesto_s, vali=lh.LEPO_VALI, f0=100):
        f = f0
        while f - f0 <= kesto_s * 30.0 and h.kasittele(f, None):
            f += vali
        return f

    h = uusi([(50.0, 60.0, 400)])
    f = aja(h, 12.0)
    tarkista("paikallaan pysyva kahva (7 katselua / 3 s) loytyy odotuksen jalkeen", h.tulos is not None and "X" in h.tulos and abs(h.tulos["X"] - 50.0) < 1e-6, str(h.tulos))
    tarkista("valinta odottaa LEPO_ODOTUS_S ensimmaisen vahvistuksen jalkeen", h.tulos is not None and h.tulos["f_vahv"] - h.f_vahv1 >= lh.LEPO_ODOTUS_S * 30.0, str(h.tulos))
    h = uusi([(50.0, 60.0, 400)])
    aja(h, 1.5)
    tarkista("1,5 s ei riita paikallaanoloksi", h.tulos is None and all(h._paikallaan(c) is None for c in h.ehdokkaat))
    h = uusi([])
    for k in range(14):
        h.kartta.blobit = [(50.0 + 2.0 * k, 60.0, 400)]                          # hiipiva kivi / kuljetettava esine: 2 cm per katselu (liittyy samaan ehdokkaaseen, mutta ei pysy paikallaan)
        h.kasittele(100 + k * lh.LEPO_VALI, None)
    tarkista("hiipiva blobi (2 cm / 0,5 s) ei ole paikallaanoloa", h.tulos is None and len(h.ehdokkaat) == 1 and all(h._paikallaan(c) is None for c in h.ehdokkaat))
    h = uusi([(50.0, 60.0, 400)], ennen=[(51.0, 61.0)])
    aja(h, 12.0)
    tarkista("ennen heittoa paikallaan ollut kivi (kartta) ei ole ehdokas", not h.ehdokkaat)
    h = uusi([(50.0, 160.0, 400)], viim=(0, 0.0, 100.0, 0.0, 0.0))
    aja(h, 12.0)
    tarkista("kivi ei peruuta: ehdokas yli 30 cm viimeisen paikan takana hylataan", not h.ehdokkaat)
    h = uusi([(50.0, 60.0, 400), (-120.0, 20.0, 400)], viim=(0, 40.0, 110.0, 0.0, -0.5))
    aja(h, 14.0)
    tarkista("kaksi ehdokasta, toinen selvasti lahempana kuvitellulle pysahtymispisteelle: valitaan lahempi", h.tulos is not None and "X" in h.tulos and abs(h.tulos["X"] - 50.0) < 1e-6 and h.tulos["ehdokkaita"] == 2, str(h.tulos))
    h = uusi([(40.0, 60.0, 400), (-40.0, 60.0, 400)], viim=(0, 0.0, 110.0, 0.0, -0.5))
    aja(h, 14.0)
    tarkista("kaksi yhta kaukana olevaa ehdokasta: epaselva, ei paikkaa", h.tulos is not None and h.tulos.get("epaselva") and "X" not in h.tulos, str(h.tulos))
    h = uusi([(50.0, 60.0, 400)], ennen=[(-100.0, 0.0), (100.0, 0.0)])
    aja(h, 12.0)
    tarkista("molemmat vanhat kivet nakymattomia 3 katselun ajan: tyhjentyneita 2 tuloksessa", h.tulos is not None and h.tulos["tyhjentyneita"] == 2, str(h.tulos))
    h = uusi([(50.0, 60.0, 400)])
    aja(h, lh.LEPO_AIKARAJA_S + 5.0, f0=100)
    tarkista("aikaraja: tulos on aina (loytyi tai ei_loytynyt)", h.tulos is not None)
    import types
    nk_ = types.SimpleNamespace(karttat=[(0, [(10.0, 10.0), (50.0, 60.0)]), (60, [(10.5, 10.2)]), (120, [(10.2, 9.9), (-80.0, 20.0)]), (400, [(10.0, 10.0), (99.0, 99.0)])])
    kk_ = ns.Saapuminen.kartta_ennen(nk_, 200)
    tarkista("kartta ennen: ennen rataa otettujen karttojen yhdiste (kiven pudottanut kartta ei jata sita pois), duplikaatit 3 cm:n sisalla yhdistetty, rataa myohemmin otettu kartta pois",
             len(kk_) == 3 and any(abs(q[0] - 50.0) < 1e-6 for q in kk_) and any(abs(q[0] + 80.0) < 1e-6 for q in kk_) and not any(abs(q[0] - 99.0) < 1e-6 for q in kk_), str(kk_))
    h = uusi([(50.0, 60.0, 400)])
    aja(h, 4.0)
    h.paata_kesken(10 ** 6)
    tarkista("videon loppu kesken odotuksen: jo vahvistettu ehdokas ratkaistaan", h.tulos is not None and "X" in h.tulos, str(h.tulos))


def testaa_esilataus_viive():
    """netti_live.Esilataus (pitka puskuri pakattuna) ja Piirtaja: 'Viive:' kellon ylapuolella."""
    import time
    import cv2
    import netti_live as nl
    import netti_piirto as npi
    rng = np.random.default_rng(5)

    def ruudut(n, viive_s=0.0):
        for f in range(n):
            if viive_s:
                time.sleep(viive_s)
            fr = np.full((64, 96, 3), 120, np.uint8)
            fr[10:30, 20:60] = (f % 200, 60, 200 - f % 200)                         # tasainen vari: YUV 4:2:0 -pakkaus ei vaikuta lahes lainkaan
            yield f, fr

    ulos = list(nl.Esilataus(ruudut(20), 4, 2.0, 10.0))
    tarkista("esilataus: jarjestys ja maara sailyvat (pakattu puskuri)", [f for f, _ in ulos] == list(range(20)), str([f for f, _ in ulos]))
    f0, fr0 = ulos[3]
    tarkista("esilataus: pakkauksen kautta kulkenut ruutu on lahes sama (tasainen kuva, virhe <= 2)", fr0.shape == (64, 96, 3) and int(np.abs(fr0[10:30, 20:60].astype(int) - np.array([f0 % 200, 60, 200 - f0 % 200])).max()) <= 2 and int(np.abs(fr0[40:60, 70:90].astype(int) - 120).max()) <= 2)
    ulos = list(nl.Esilataus(ruudut(5), 4, 0.0, 10.0))
    tarkista("esilataus: ilman pitkaa puskuria ruutu on raaka (tarkalleen sama)", np.array_equal(ulos[1][1][40:60, 70:90], np.full((20, 20, 3), 120, np.uint8)))
    ulos = list(nl.Esilataus(ruudut(5), 0, 0.0, 10.0))
    tarkista("esilataus: n = 0 -> ei erillista saiettta, kaikki ruudut", len(ulos) == 5)
    e = nl.Esilataus(ruudut(40), 2, 3.0, 10.0)                                        # kapasiteetti 30 ruutua
    time.sleep(0.5)
    tarkista("esilataus: puskuri tayttyy lukijan edelle (kapasiteetti 3 s = 30 ruutua)", 2.5 <= e.pituus_s <= 3.0 + 1e-9, f"{e.pituus_s:.1f} s")
    f, _ = next(e)
    tarkista("esilataus: ruutu 0 ensin, lukuhetki kirjattu", f == 0 and e.t_luettu <= time.time())
    e.sulje()

    def rikkoutuva():
        yield from ruudut(3)
        raise RuntimeError("verkko katkesi")
    sain = []
    try:
        for f, _ in nl.Esilataus(rikkoutuva(), 2, 1.0, 10.0):
            sain.append(f)
        virhe = False
    except RuntimeError:
        virhe = True
    tarkista("esilataus: luvun poikkeus annetaan kuluttajalle ruutujen jalkeen", sain == [0, 1, 2] and virhe, str(sain))

    class An:
        heitot = []
    for v, vari_pitaisi in ((0.3, "valkoinen"), (2.0, "keltainen"), (5.0, "punainen")):
        p = npi.Piirtaja(None, fps=30.0)
        p.viive_nyt, p.puskuri_s = v, 28.0
        kuva = np.zeros((1080, 1920, 3), np.uint8)
        p.piirra(kuva, 0, An())
        y0 = npi.KELLO_Y - 4 - 33
        alue = kuva[max(0, y0 - 10):npi.KELLO_Y, :]
        tekstia = alue[:, (1920 - 270) // 2: (1920 + 270) // 2].reshape(-1, 3)
        kirkkaat = tekstia[tekstia.max(axis=1) > 150]
        tarkista(f"Piirtaja: 'Viive' piirtyy kellon ylapuolelle ({v:.1f} s: {vari_pitaisi})", len(kirkkaat) > 50, f"{len(kirkkaat)} kirkasta pikselia")
        if len(kirkkaat) > 50:
            kesk = kirkkaat.mean(axis=0)                       # BGR
            ok = {"valkoinen": kesk.min() > 150, "keltainen": kesk[2] > 150 and kesk[0] < 100, "punainen": kesk[2] > 150 and kesk[1] < 120 and kesk[0] < 120}[vari_pitaisi]
            tarkista(f"Piirtaja: 'Viive'-rivin vari ({vari_pitaisi})", bool(ok), f"BGR {kesk.astype(int).tolist()}")
    p = npi.Piirtaja(None, fps=30.0)
    kuva = np.zeros((1080, 1920, 3), np.uint8)
    p.piirra(kuva, 0, An())
    tarkista("Piirtaja: ilman viive_nyt (toistotilat) ei piirreta Viive-riviä", int(kuva.max()) == 0)


def testaa_merkki():
    print("maalimerkki (merkki.py): harjanpaa (oikaistussa kuvassa vaakasuuntainen) loytyy, kiven kahva (pystysuuntainen), puulattia ja tyhja kuva eivat ole maali; harjanpaa + varsi, varjossa oleva harjanpaa, usea harja")
    import types
    import cv2
    import merkki as mk
    kansio = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tulokset_nettivideo3")
    m = ns.Mittari(kansio, "oikea")
    kuvain = m.kuvain
    mitta = types.SimpleNamespace(cam=m.cam, oikaistu_maahan=m.oikaistu_maahan, maa_oikaistuun=m.maa_oikaistuun, skaala=m.skaala,                      # oikaistu kuva suoraan (ei uudelleenkartoitusta lahdekuvasta)
                                  kuvain=types.SimpleNamespace(leike=lambda r, x0, y0, x1, y1: (r[max(y0, 0):y1, max(x0, 0):x1], max(x0, 0), max(y0, 0)), puolisko=kuvain.puolisko, mx=kuvain.mx, my=kuvain.my))

    def bgr(h, s_, v):
        return tuple(int(c) for c in cv2.cvtColor(np.array([[[h, s_, v]]], np.uint8), cv2.COLOR_HSV2BGR)[0, 0])

    def suorakulmio(kuva, X, Y, z, leveys_px, korkeus_px, vari, siirto_u=0.0, siirto_v=0.0):
        """Oikaistun kuvan suorakulmio maatason pisteen (X, Y, z) kohdalla (kuva on oikaistussa avaruudessa): leveys vaakasuunnassa (kentan suunta, jyrkasti lyhentynyt), korkeus pystysuunnassa."""
        u, v = (float(q[0]) for q in m.maa_oikaistuun([X], [Y], z))
        u += siirto_u
        v += siirto_v
        cv2.rectangle(kuva, (int(round(u - leveys_px / 2)), int(round(v - korkeus_px / 2))), (int(round(u + leveys_px / 2)), int(round(v + korkeus_px / 2))), vari, -1)

    def tausta():
        return np.full((kuvain.h, kuvain.w, 3), 232, np.uint8)

    def etsi(kuva):
        return mk.etsi(mitta, cv2.GaussianBlur(kuva, (0, 0), 0.8))

    oranssi = bgr(14, 165, 190)
    X0, Y0 = -150.0, -30.0
    kuva = tausta()
    suorakulmio(kuva, X0, Y0, 3.0, 26, 12, oranssi)
    maali, ehd = etsi(kuva)
    tarkista("harjanpaa loytyy (<= 6 cm akselista)", maali is not None and np.hypot(maali["X"] - X0, maali["Y"] - Y0) <= 6.0,
             "ei maalia" if maali is None else f"({maali['X']:.0f}, {maali['Y']:.0f})")
    tarkista("harjanpaan pitka akseli on vaakasuuntainen (kulma <= 35 astetta)", maali is not None and maali["kulma"] <= mk.MERKKI_KULMA_MAX, "" if maali is None else f"{maali['kulma']:.0f} deg")
    u0, v0 = (float(q[0]) for q in m.maa_oikaistuun([X0], [Y0], 3.0))
    suunta = 1.0 if float(m.maa_oikaistuun([X0], [Y0 + 10.0], 3.0)[0][0]) > u0 else -1.0                     # Y':n kasvusuunta (heittajaa kohti) oikaistussa kuvassa
    ua, va = (float(q[0]) for q in m.maa_oikaistuun([maali["alin_X"]], [maali["alin_Y"]], mk.Z_ALIN_CM))
    tarkista("alin kohta: heittajaa lahin paa (suorakulmion alareuna +- 2,5 px, leveyden keskella) ja Y' suurempi kuin keskipisteella",
             maali is not None and abs(ua - (u0 + suunta * 13.0)) <= 2.5 and abs(va - v0) <= 4.0 and maali["alin_Y"] > maali["Y"], "" if maali is None else f"du {ua - u0:+.1f}, dv {va - v0:+.1f}, dY {maali['alin_Y'] - maali['Y']:+.1f}")
    r = mk._reuna(mitta)
    tarkista("kuvan reunavyohyke: kuvan reunat mukana, keskusta ei", bool(r[0, :].all() and r[:, -1].all() and r[r.shape[0] // 2, r.shape[1] // 2] == 0))
    tarkista("harjanpaa keskella kuvaa ei ole kuvan reunalla", maali is not None and maali["reunalla"] is False)
    mitta._merkki_reuna = np.ones((kuvain.h, kuvain.w), np.uint8)                                              # koko kuva reunavyohykkeena: harjanpaa koskettaa reunaa
    maali_r, _ = etsi(kuva)
    del mitta._merkki_reuna
    tarkista("reunavyohykkeeseen osuva harjanpaa on merkitty reunalla-lipulla", maali_r is not None and maali_r["reunalla"] is True)
    kuva = tausta()
    suorakulmio(kuva, 20.0, 30.0, 12.0, 12, 26, oranssi)                                                       # kiven kahva: sama savy, pystysuuntainen
    maali, ehd = etsi(kuva)
    tarkista("kiven kahva (pystysuuntainen, sama savy) ei ole maali", maali is None and any(e["syy"] == "suunta" for e in ehd), str([(round(e["X"]), round(e["Y"]), e["syy"]) for e in ehd]))
    kuva = tausta()
    u, v = (float(q[0]) for q in m.maa_oikaistuun([0.0], [0.0], 3.0))
    v_lattia = float(m.maa_oikaistuun([262.0], [0.0], 3.0)[1][0])
    kuva[int(v_lattia):, :] = oranssi                                                                           # puulattia jaan reunan takana (|X'| > 245)
    maali, ehd = etsi(kuva)
    tarkista("puulattia (jaan ulkopuolella) ei ole maali", maali is None, "" if maali is None else f"({maali['X']:.0f}, {maali['Y']:.0f})")
    maali, ehd = etsi(tausta())
    tarkista("tyhja kuva: ei maalia, ei ehdokkaita", maali is None and not ehd)
    kuva = tausta()
    suorakulmio(kuva, X0, Y0, 3.0, 26, 12, oranssi)
    suorakulmio(kuva, X0, Y0, 3.0, 70, 5, oranssi, siirto_u=-48.0)                                              # puuvarsi harjanpaan vieressa (sama savy, kapea)
    maali, ehd = etsi(kuva)
    tarkista("harjanpaa + varsi: varsi irrotetaan, maali harjanpaan kohdalla (<= 10 cm)", maali is not None and np.hypot(maali["X"] - X0, maali["Y"] - Y0) <= 10.0,
             "ei maalia" if maali is None else f"({maali['X']:.0f}, {maali['Y']:.0f}) ala {maali['ala_cm2']:.0f}")
    kuva = tausta()
    suorakulmio(kuva, X0, Y0, 3.0, 26, 12, bgr(10, 130, 135))                                                   # varjossa oleva ruskea harjanpaa
    maali, ehd = etsi(kuva)
    tarkista("varjossa oleva, ruskeampi harjanpaa loytyy", maali is not None and np.hypot(maali["X"] - X0, maali["Y"] - Y0) <= 6.0)
    # tumman keltainen harjanpaa (Saarelainen 128: sinapinkeltainen, H ~ 12-19, S ~ 118, V ~ 126): savy yli H_MAX:n, joten H 4-17 -maski leikkasi siita puolet pois
    for h_, s_, v_ in ((17, 118, 126), (19, 125, 125), (22, 140, 130), (26, 150, 140), (30, 130, 120)):
        kuva = tausta()
        suorakulmio(kuva, X0, Y0, 3.0, 26, 12, bgr(h_, s_, v_))
        maali, ehd = etsi(kuva)
        tarkista(f"tumman keltainen harjanpaa (H {h_}, S {s_}, V {v_}) loytyy ja on harjanpaan kokoinen", maali is not None and np.hypot(maali["X"] - X0, maali["Y"] - Y0) <= 6.0 and 200.0 <= maali["ala_cm2"] <= 700.0,
                 "ei maalia: " + str([(round(e["X"]), round(e["Y"]), round(e["ala_cm2"]), e["syy"]) for e in ehd]) if maali is None else f"({maali['X']:.0f}, {maali['Y']:.0f}) ala {maali['ala_cm2']:.0f}")
    kuva = tausta()
    suorakulmio(kuva, X0, Y0, 3.0, 13, 12, bgr(14, 150, 130), siirto_u=-6.5)                                    # harjanpaan sävy vaihtelee: toinen puoli H 14, toinen H 20 (yksi alue, ei kahta puolikasta)
    suorakulmio(kuva, X0, Y0, 3.0, 13, 12, bgr(20, 130, 125), siirto_u=6.5)
    maali, ehd = etsi(kuva)
    tarkista("harjanpaa, jonka sävy ylittaa H_MAX:n vain toisessa paassa, on yksi alue (ala ~ koko harjanpaa)", maali is not None and np.hypot(maali["X"] - X0, maali["Y"] - Y0) <= 6.0 and maali["ala_cm2"] >= 200.0,
             "ei maalia" if maali is None else f"({maali['X']:.0f}, {maali['Y']:.0f}) ala {maali['ala_cm2']:.0f}")
    kirkas = bgr(21, 150, 205)                                                                                  # kirkkaan keltainen kiven kahva (V ~ 200, H ~ 21): sama sävy kuin keltainen harjanpaa, mutta kirkkaampi kuin tumma keltainen
    for nimi, osat in (("kiinni paassa", ((22, 10, 0.0, 0.0), (16, 34, 19.0, 0.0))), ("kyljessa", ((24, 10, 0.0, 0.0), (18, 40, 0.0, -24.0))), ("molemmissa paissa", ((24, 10, 0.0, 0.0), (14, 30, -19.0, 0.0), (14, 30, 19.0, 0.0)))):
        kuva = tausta()
        for lp, kp, du, dv in osat:
            suorakulmio(kuva, X0, Y0, 3.0, lp, kp, oranssi if (lp, kp) in ((22, 10), (24, 10)) else kirkas, siirto_u=du, siirto_v=dv)
        maali, ehd = etsi(kuva)
        tarkista(f"harjanpaa + iso kirkkaan keltainen kahva {nimi}: kahva ei liity harjanpaahan (ilman V-rajaa alue olisi 1400-2100 cm2 ja maali katoaisi)", maali is not None and np.hypot(maali["X"] - X0, maali["Y"] - Y0) <= 6.0 and maali["ala_cm2"] <= 700.0,
                 "ei maalia: " + str([(round(e["X"]), round(e["Y"]), round(e["ala_cm2"]), e["syy"]) for e in ehd]) if maali is None else f"({maali['X']:.0f}, {maali['Y']:.0f}) ala {maali['ala_cm2']:.0f}")
    kuva = tausta()
    suorakulmio(kuva, 20.0, 30.0, 12.0, 12, 26, bgr(21, 140, 130))                                              # tumma keltainen, pystysuuntainen (kahva varjossa): suunta hylkaa, vari ei saa tehda siita maalia
    maali, ehd = etsi(kuva)
    tarkista("tumman keltainen pystysuuntainen kahva ei ole maali", maali is None and any(e["syy"] == "suunta" for e in ehd), str([(round(e["X"]), round(e["Y"]), e["syy"]) for e in ehd]))
    kuva = tausta()
    suorakulmio(kuva, X0, Y0, 3.0, 26, 12, bgr(34, 150, 130))                                                   # yli H_TUMMA_MAX:n (keltavihrea): ei harjanpaa
    maali, ehd = etsi(kuva)
    tarkista("keltavihrea (H 34) ei ole harjanpaa", maali is None and not ehd)
    kuva = tausta()
    suorakulmio(kuva, 60.0, -30.0, 3.0, 22, 10, oranssi)                                                        # pesassa (pienempi) ja pesan takana lojuva harja (suurempi)
    suorakulmio(kuva, -40.0, -260.0, 3.0, 26, 12, oranssi)
    maali, ehd = etsi(kuva)
    tarkista("pesan takana (Y' < TAKA_Y_MIN_CM) oleva harja ei ole maali, vaikka on suurempi", maali is not None and abs(maali["X"] - 60.0) <= 6.0 and maali["Y"] > mk.TAKA_Y_MIN_CM,
             "ei maalia" if maali is None else f"({maali['X']:.0f}, {maali['Y']:.0f})")
    kuva = tausta()
    suorakulmio(kuva, -40.0, 330.0, 3.0, 26, 12, oranssi)
    maali, ehd = etsi(kuva)
    tarkista("pesan edessa (vartijakivi-maali): kelpaa", maali is not None and abs(maali["Y"] - 330.0) <= 8.0, "ei maalia" if maali is None else f"({maali['X']:.0f}, {maali['Y']:.0f})")


def testaa_merkki_turku():
    """Turun kiviprofiili (merkki_vari, merkki_etuala): kirkkaan keltainen harjanpaa pesan punaisen renkaan paalla loytyy; punainen rengas (tausta) ja keltainen kahva (poikittain) eivat ole maali.
    Ilman profiilia (Hyvinkaa) keltainen harjanpaa ei ole ehdokas kuten ennenkaan."""
    print("maalimerkki, Turun profiili: kirkkaan keltainen harjanpaa etualasta (pesan punainen rengas taustaa)")
    import copy
    import types
    import cv2
    import kalibrointi_netti as kn
    import merkki as mk
    kansio = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tulokset_nettivideo3")
    m = ns.Mittari(kansio, "oikea")
    kuvain = m.kuvain

    def mitta(profiili, tausta_kuva):
        cam = copy.copy(m.cam)
        cam.kivi = dict(profiili)
        cam.mode = tausta_kuva
        return types.SimpleNamespace(cam=cam, oikaistu_maahan=m.oikaistu_maahan, maa_oikaistuun=m.maa_oikaistuun, skaala=m.skaala,
                                     kuvain=types.SimpleNamespace(leike=lambda r, x0, y0, x1, y1: (r[max(y0, 0):y1, max(x0, 0):x1], max(x0, 0), max(y0, 0)), puolisko=kuvain.puolisko, mx=kuvain.mx, my=kuvain.my))

    def bgr(h, s_, v):
        return tuple(int(c) for c in cv2.cvtColor(np.array([[[h, s_, v]]], np.uint8), cv2.COLOR_HSV2BGR)[0, 0])

    def suorakulmio(kuva, X, Y, z, leveys_px, korkeus_px, vari):
        u, v = (float(q[0]) for q in m.maa_oikaistuun([X], [Y], z))
        cv2.rectangle(kuva, (int(round(u - leveys_px / 2)), int(round(v - korkeus_px / 2))), (int(round(u + leveys_px / 2)), int(round(v + korkeus_px / 2))), vari, -1)

    X0, Y0 = -40.0, 20.0
    tausta = np.full((kuvain.h, kuvain.w, 3), 232, np.uint8)
    suorakulmio(tausta, X0, Y0, 0.0, 60, 40, bgr(7, 110, 200))                       # pesan punainen rengas (taustakuvassa; alle merkki.LATTIA_MIN_PX, ei puulattiaksi)
    keltainen, kahva = bgr(25, 210, 200), bgr(31, 125, 230)
    turku = kn.ASETTELU_KIVI["turku"]
    kuva = tausta.copy()
    suorakulmio(kuva, X0, Y0, 3.0, 26, 12, keltainen)                                 # harjanpaa renkaan paalla
    kuva = cv2.GaussianBlur(kuva, (0, 0), 0.8)
    maali, ehd = mk.etsi(mitta(turku, tausta), kuva)
    tarkista("Turku: keltainen harjanpaa punaisen renkaan paalla loytyy (<= 6 cm)", maali is not None and np.hypot(maali["X"] - X0, maali["Y"] - Y0) <= 6.0,
             str([(round(e["X"]), round(e["Y"]), round(e["ala_cm2"]), e["syy"]) for e in ehd]))
    maali, ehd = mk.etsi(mitta({}, tausta), kuva)
    tarkista("ilman profiilia (Hyvinkaa): keltainen harjanpaa ei ole maali (vain punainen rengas ehdokkaana, liian iso)", maali is None,
             "" if maali is None else f"({maali['X']:.0f}, {maali['Y']:.0f})")
    maali, ehd = mk.etsi(mitta(turku, tausta), cv2.GaussianBlur(tausta, (0, 0), 0.8))
    tarkista("Turku: pelkka punainen rengas (tausta) ei ole ehdokas", maali is None and not ehd, str([(round(e["X"]), round(e["Y"]), e["syy"]) for e in ehd]))
    kuva = tausta.copy()
    suorakulmio(kuva, 60.0, 40.0, 12.0, 12, 26, kahva)                                # keltainen kahva poikittain
    maali, ehd = mk.etsi(mitta(turku, tausta), cv2.GaussianBlur(kuva, (0, 0), 0.8))
    tarkista("Turku: keltainen kiven kahva ei ole maali", maali is None, "" if maali is None else f"({maali['X']:.0f}, {maali['Y']:.0f})")


def testaa_merkki_konsensus():
    print("maalimerkki, moniruutuhaku (merkki.konsensus, MerkkiSeuranta, Analyysi.merkki_alku / merkki_valmiit): epavakaa, myohemmin tuotu, lojuva ja pieni (kahva) harja")
    import merkki as mk

    def harja(X, Y, ala=330.0, pit=33.0, kulma=0.0, reunalla=False):
        return dict(X=X, Y=Y, alin_X=X, alin_Y=Y + 20.0, ala_cm2=ala, pituus_cm=pit, kulma=kulma, reunalla=reunalla, kelvollinen=True)         # alin kohta 20 cm keskipisteen takana (heittajaa kohti)

    ajat = [-10.0 + 0.5 * i for i in range(45)]                                    # -10 ... +12 s
    def sarja(f):
        return [(t, f(t)) for t in ajat]

    k = mk.konsensus(sarja(lambda t: [harja(100.0, -30.0)]))
    tarkista("vakaa harja: loytyy, esiintyma 1, yksiselitteinen", k is not None and abs(k["X"] - 100.0) < 1 and k["esiintyma"] == 1.0 and k["ehdokkaita"] == 1, str(k and (k["X"], k["esiintyma"], k["ehdokkaita"])))
    k = mk.konsensus(sarja(lambda t: [harja(100.0 + 0.2 * (hash(t) % 3), -30.0)] if int(t * 2) % 5 in (0, 1) else []))                 # nakyy vain 40 % ruuduista (epavakaa havainto)
    tarkista("epavakaa havainto (40 % ruuduista) loytyy", k is not None and abs(k["X"] - 100.0) < 1 and 0.3 <= k["esiintyma"] <= 0.6, str(k and k["esiintyma"]))
    k = mk.konsensus(sarja(lambda t: [harja(60.0, -20.0)] if t >= 2.0 else []))
    tarkista("heiton alkua myohemmin (+2 s) paikalle tuotu harja loytyy (yhden ruudun haku heiton alussa ei loytaisi)", k is not None and abs(k["X"] - 60.0) < 1 and k["esiintyma"] < 0.6, str(k and k["esiintyma"]))
    k = mk.konsensus(sarja(lambda t: [harja(100.0, -30.0)] if t <= -3.0 else []))
    tarkista("harja poistunut ennen tavoiteikkunaa: ei maalia", k is None)
    k = mk.konsensus(sarja(lambda t: []))
    tarkista("ei havaintoja: ei maalia", k is None)
    k = mk.konsensus(sarja(lambda t: [harja(100.0, -30.0)] if 0.0 <= t <= 1.0 else []))
    tarkista("liian lyhyt esiintyma (alle MIN_ESIINTYMA): ei maalia", k is None)
    k = mk.konsensus(sarja(lambda t: [harja(40.0, -260.0, ala=420.0)] + ([harja(120.0, -25.0, ala=300.0)] if t <= 4.5 else [])))
    tarkista("pesan takana lojuva (suurempi, pysyva) harja ei voita pesan harjaa", k is not None and abs(k["X"] - 120.0) < 1 and k["Y"] > mk.TAKA_Y_MIN_CM, str(k and (k["X"], k["Y"])))
    k = mk.konsensus(sarja(lambda t: [harja(-170.0, -30.0, ala=330.0), harja(20.0, 10.0, ala=90.0, pit=13.0)]))
    tarkista("pysyva pieni (kiven kahvan kokoinen) ehdokas ei voita harjanpaata", k is not None and abs(k["X"] + 170.0) < 1, str(k and k["X"]))
    k = mk.konsensus(sarja(lambda t: [harja(-170.0, -30.0), harja(180.0, -30.0)]))
    tarkista("kaksi yhta hyvaa harjaa: ehdokkaita 2", k is not None and k["ehdokkaita"] == 2, str(k and k["ehdokkaita"]))
    k = mk.konsensus(sarja(lambda t: [harja(-50.0, 10.0, ala=400.0, pit=39.0), harja(-46.0, 138.0, ala=330.0, pit=38.0)]))
    tarkista("harjanpaa + samalla linjalla yhtaikaa nakyva isompi varsi/kahvaosa (Video2 492): harjanpaa on heittajan puoleisin, yksiselitteinen",
             k is not None and abs(k["keski_Y"] - 138.0) < 1 and abs(k["X"] + 46.0) < 1 and k["ehdokkaita"] == 1, str(k and (k["X"], k["keski_Y"], k["ehdokkaita"])))
    k = mk.konsensus(sarja(lambda t: [harja(138.0, -30.0)] if t < 2.5 else [harja(136.0, 11.0)]))
    tarkista("sama harjanpaa siirtyy toiseen paikkaan (ei yhtaikaa nakyvia): ei vaihdeta heittajan puoleisempaan, yksiselitteinen",
             k is not None and abs(k["keski_Y"] + 30.0) < 1 and k["ehdokkaita"] == 1, str(k and (k["keski_Y"], k["ehdokkaita"])))
    k = mk.konsensus(sarja(lambda t: [harja(-50.0, 10.0, ala=400.0), harja(-50.0, 300.0, ala=330.0)]))
    tarkista("saman linjan osat yli LINJA_DY_CM:n paassa toisistaan ovat eri harjoja (ehdokkaita 2, isompi voittaa)", k is not None and k["ehdokkaita"] == 2 and abs(k["keski_Y"] - 10.0) < 1, str(k and (k["keski_Y"], k["ehdokkaita"])))
    k = mk.konsensus(sarja(lambda t: [harja(100.0, -30.0)] if t < 0 else [harja(100.0, -30.0)]))
    tarkista("tulos on aikaikkunan mediaani (ei ensimmaista havaintoa)", k is not None and abs(k["keski_Y"] + 30.0) < 1e-6)
    tarkista("maali on harjanpaan alin kohta (heittajaa lahin paa), keskipiste erikseen", k is not None and abs(k["Y"] + 10.0) < 1e-6 and abs(k["X"] - 100.0) < 1e-6 and abs(k["keski_Y"] + 30.0) < 1e-6,
             str(k and (k["X"], k["Y"], k["keski_Y"])))
    # kuvan reunan katkaisema harja: nakyy vain hetken (esim. kippari seisoo laidalla, harjanpaa on suurimman osan ajasta kuvan ulkopuolella)
    k = mk.konsensus(sarja(lambda t: [harja(-239.0, 259.0, ala=94.0, reunalla=True)] if t == 5.5 else []))
    tarkista("kuvan reunan katkaisema harja (yksi havainto, tavoiteikkunan ulkopuolella): loytyy, reunalla, esiintyma koko ikkunasta",
             k is not None and k["reunalla"] and abs(k["X"] + 239.0) < 1 and 0.0 < k["esiintyma"] < 0.1, str(k and (k["X"], k["esiintyma"], k["reunalla"])))
    k = mk.konsensus(sarja(lambda t: [harja(-239.0, 259.0, ala=94.0)] if t == 5.5 else []))
    tarkista("sama hetkellinen havainto ilman reunalla-lippua: ei maalia", k is None)
    k = mk.konsensus(sarja(lambda t: ([harja(-239.0, 259.0, ala=94.0, reunalla=True)] if t == 5.5 else []) + [harja(100.0, -30.0)]))
    tarkista("tavallinen harja voittaa reunan katkaiseman (reunaharja vain, jos tavallista ei ole)", k is not None and abs(k["X"] - 100.0) < 1 and not k["reunalla"])
    k = mk.konsensus(sarja(lambda t: [harja(-239.0, -250.0, ala=94.0, reunalla=True)] if t == 5.5 else []))
    tarkista("reunalla oleva mutta pesan takana oleva havainto: ei maalia", k is None)
    k = mk.konsensus(sarja(lambda t: [harja(-239.0, 259.0, ala=94.0, reunalla=True)] if t >= -2.0 else []))
    tarkista("reunalla oleva harja, joka nakyy koko ajan: tavallinen maali, reunalla-lippu paalla", k is not None and k["esiintyma"] == 1.0 and k["reunalla"], str(k and (k["esiintyma"], k["reunalla"])))

    # T-viivapaikka: suora viiva hackista maalin kautta kaukopaan T-viivalle
    L = 3474.7
    tarkista("t_viivalle: maali T-viivalla keskella -> 0", abs(mk.t_viivalle(0.0, 0.0, 0.0, -366.0, L)) < 1e-9)
    tarkista("t_viivalle: maali T-viivan kohdalla (Y' = 0) on samassa X:ssa riippumatta hackista (X' on peilikuva)", abs(mk.t_viivalle(-50.0, 0.0, 14.0, -366.0, L) - 50.0) < 1e-9)
    X_T = mk.t_viivalle(-50.0, 100.0, 0.0, -366.0, L)
    tarkista("t_viivalle: maali 100 cm ennen T-viivaa: viiva jatkuu T-viivalle ja X kasvaa suhteessa etaisyyteen", abs(X_T - 50.0 * (L + 366.0) / (L - 100.0 + 366.0)) < 1e-9 and X_T > 50.0, f"{X_T:.3f}")
    tarkista("t_viivalle: maali 100 cm T-viivan takana: X pienenee", mk.t_viivalle(-50.0, -100.0, 0.0, -366.0, L) < 50.0)
    hx, hy, Xm, Ym = 14.0, -366.0, 80.0, L - 40.0
    X_T = mk.t_viivalle(-80.0, 40.0, hx, hy, L)
    tarkista("t_viivalle: hack, maali ja T-viivan piste ovat samalla suoralla", abs((X_T - hx) / (L - hy) - (Xm - hx) / (Ym - hy)) < 1e-12)

    # skannaus: molempien puoliskojen sarjat, vali, puskurin rajaus
    kutsut = []

    def feikki(m, ruutu):
        kutsut.append(m)
        f = ruutu
        return [dict(harja(100.0, -30.0), kelvollinen=True)] if m == "A" else ([dict(harja(-50.0, 10.0), kelvollinen=True)] if f >= 60 else [])
    vanha = mk.ehdokkaat
    mk.ehdokkaat = feikki
    try:
        ms = mk.MerkkiSeuranta({"vasen": "A", "oikea": "B"}, 30.0)
        n = sum(ms.syota(f, f) for f in range(0, 1200))
        tarkista("skannaus 0,5 s valein (30 r/s: 15 ruudun valein)", n == 80, str(n))
        tarkista("molemmat puoliskot skannataan joka kerta", len(kutsut) == 160 and kutsut.count("A") == 80)
        tarkista("puskuri rajautuu (ei kasva rajatta)", len(ms.sarjat["vasen"]) < 80 and ms.sarjat["vasen"][0][0] >= 1185 - ms.puskuri - 15)
        k = ms.konsensus("vasen", 1000)
        tarkista("MerkkiSeuranta.konsensus: heiton ymparilta (lahto ruudussa 1000)", k is not None and abs(k["X"] - 100.0) < 1)
        k = ms.konsensus("oikea", 1000)
        tarkista("MerkkiSeuranta.konsensus: toinen puolisko omilla havainnoillaan", k is not None and abs(k["X"] + 50.0) < 1)
        tarkista("f_asti rajaa havainnot (ennen puskurin alkua ei mitaan)", ms.konsensus("vasen", 1000, f_asti=700) is None)
    finally:
        mk.ehdokkaat = vanha

    # Analyysi: alustava merkki heiton lahdossa, lopullinen konsensusikkunan lopussa
    kansio = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tulokset_nettivideo3")
    an = ns.Analyysi(kansio, fps=30.0, saikeet=0, tarkka=False, synkroninen=True, fps_lahde=None, kierre=False)
    mk.ehdokkaat = lambda m, ruutu: ([harja(80.0, -30.0)] if ruutu >= 100 else [])
    try:
        h = ns.Heitto(1, "vasen", "punainen", 0, (0.0, 0.0))
        h.f_alku = 300
        for f in range(0, 361, 3):                                             # (analyysin syotto: skannaus vain 15 ruudun valein)
            an.merkit.syota(f, f)
        an.merkki_alku(h, 360)
        tarkista("heiton lahdossa alustava merkki skannauksista tahan asti", h.merkki is not None and "X" in h.merkki and abs(h.merkki["X"] - 80.0) < 1, str(h.merkki))
        n_odottaa = len(an._merkki_odottavat)
        an.merkki_valmiit(400)
        tarkista("lopullista ei viela ole ennen konsensusikkunan loppua", len(an._merkki_odottavat) == n_odottaa == 1)
        for f in range(363, 700, 3):
            an.merkit.syota(f, f)
        an.merkki_valmiit(300 + int(mk.KONSENSUS_LOPPU_S * 30) + 1)
        tarkista("konsensusikkunan lopussa merkki viimeistellaan (kaikki ruudut mukana)", len(an._merkki_odottavat) == 0 and h.merkki["esiintyma"] == 1.0, str(h.merkki))
        Lr = ns.ETAISYYS_CM
        tarkista("merkin T-viivapaikka (h.lepo = hack (0, 0)): alin kohta (X' 80, Y' -10) -> -80 * L / (L + 10)", abs(h.merkki["T_cm"] + 80.0 * Lr / (Lr + 10.0)) < 1e-6, str(h.merkki.get("T_cm")))
        h4 = ns.Heitto(4, "vasen", "punainen", 0, (12.0, -366.0)); h4.f_alku = 300
        an.merkki_alku(h4, 700)
        tarkista("merkin T-viivapaikka kayttaa heiton hackia (h.lepo = (12, -366))", abs(h4.merkki["T_cm"] - mk.t_viivalle(80.0, -10.0, 12.0, -366.0, Lr)) < 1e-9 and abs(h4.merkki["T_cm"] - h.merkki["T_cm"]) > 1e-3, str(h4.merkki.get("T_cm")))
        h2 = ns.Heitto(2, "oikea", "keltainen", 0, (0.0, 0.0))
        h2.f_alku = 500
        an.merkki_alku(h2, 505)                                                # kaukopaa = vasen: ruudut >= 100 nakevat harjan; oikean heiton kaukopaa on vasen
        an.merkki_valmiit(None, kaikki=True)
        tarkista("videon loppu viimeistelee kesken olevat", len(an._merkki_odottavat) == 0 and h2.merkki is not None)
        an2 = ns.Analyysi(kansio, fps=30.0, saikeet=0, tarkka=False, synkroninen=True, fps_lahde=None, kierre=False)
        h3 = ns.Heitto(3, "vasen", "punainen", 0, (0.0, 0.0)); h3.f_alku = 100
        an2.merkki_alku(h3, 110)
        tarkista("ei skannauksia: merkki on dict(ehdokkaita=0), ei None eika poikkeus", h3.merkki == dict(ehdokkaita=0), str(h3.merkki))
    finally:
        mk.ehdokkaat = vanha


def testaa_paneeli_merkista():
    print("paneeli: Merkki-rivi (T-viivapaikka); Liuku ja Heitto merkista (+ = kierteesta ulospain; myotapaivaan -> vasemmalle), ilman merkkia keskiviivasta, ? kunnes kierron suunta tiedetaan; Irroitus = Heitto - Liuku")
    import types
    import netti_piirto as npi

    def heitto(merkki, omega):
        viivat = dict(liuku_a=10.0, liuku_b=0.0, irr_X=0.0, irr_Y=400.0, irr_suunta_deg=0.0, irr_virhe_deg=0.1, nopeus_ennen=2.0, nopeus_jalkeen=2.0, vapaa_hidastuvuus=0.05,
                      vapaa_matka_cm=300.0, vakaa=True)                                    # liuku osuu T-viivalle kohtaan +10 cm, irroitussuora kohtaan 0 cm
        kierto = None if omega is None else dict(omega_deg_s=omega, varma=True)
        return types.SimpleNamespace(viivat=viivat, merkki=merkki, kierto=kierto, kauko_kierto=None, kierre=None, kauko=None, vakiot=None, vari="punainen", kivi_nro=3, tunnus=1,
                                     kierto_tila="valmis", saapuminen=None, kauko_kierto_tila=None, hog1_f=None, hog2_f=None)

    def rivit(h):
        s = ns.heiton_suureet(h)
        d = {}
        for t, _, lisa in npi.paneelin_rivit(h, s):
            d.setdefault(t.split(":")[0], (t, lisa))                                   # (kaksi 'Irroitus'-riviä: ensimmäinen on heitto - liuku)
        return s, d

    s, r = rivit(heitto(dict(X=0.0, Y=0.0, ehdokkaita=1, T_cm=-15.0), +50.0))                 # vastapaivaan (kaartaa vasemmalle), merkki T-viivalla -15 cm: suorat ovat merkin oikealla puolella = ulkopuolella
    tarkista("vastapaivaan, merkki -15 cm: liuku +25 cm, heitto +15 cm merkista (+ = ulos, tassa oikealle)", abs(s["liuku_merkista_cm"] - 25.0) < 1e-9 and abs(s["heitto_merkista_cm"] - 15.0) < 1e-9, str((s["liuku_merkista_cm"], s["heitto_merkista_cm"])))
    tarkista("paneeli: 'Liuku: +25cm' ja viite 'merkistä, + ulos', 'Heitto: +15cm'", r["Liuku"] == ("Liuku: +25cm", "merkistä, + ulos") and r["Heitto"][0] == "Heitto: +15cm", str(r["Liuku"] + r["Heitto"]))
    tarkista("Irroitus = Heitto - Liuku samalla etumerkilla (-10 cm)", r["Irroitus"][0] == "Irroitus: -10cm" and abs(s["irroitus_cm"] - (s["heitto_merkista_cm"] - s["liuku_merkista_cm"])) < 1e-9, r["Irroitus"][0])
    s, r = rivit(heitto(dict(X=0.0, Y=0.0, ehdokkaita=1, T_cm=35.0), -50.0))                  # myotapaivaan (kaartaa oikealle), merkki +35 cm: suorat ovat merkin vasemmalla puolella = ulkopuolella
    tarkista("myotapaivaan, merkki +35 cm: suorat merkin vasemmalla (ulkopuolella) -> liuku +25 cm, heitto +35 cm", abs(s["liuku_merkista_cm"] - 25.0) < 1e-9 and abs(s["heitto_merkista_cm"] - 35.0) < 1e-9, str((s["liuku_merkista_cm"], s["heitto_merkista_cm"])))
    s, r = rivit(heitto(dict(X=0.0, Y=0.0, ehdokkaita=1, T_cm=-15.0), -50.0))                 # myotapaivaan (kaartaa oikealle), suorat merkin oikealla = kaarron suuntaan = sisapuolella
    tarkista("myotapaivaan, suorat merkin oikealla (kaarron suuntaan): negatiivinen (-25, -15)", abs(s["liuku_merkista_cm"] + 25.0) < 1e-9 and abs(s["heitto_merkista_cm"] + 15.0) < 1e-9, str((s["liuku_merkista_cm"], s["heitto_merkista_cm"])))
    s, r = rivit(heitto(dict(X=0.0, Y=0.0, ehdokkaita=1, T_cm=-15.0), None))
    tarkista("merkki mutta kierron suunta tuntematon: ? (ei arvattua etumerkkia)", s["liuku_merkista_cm"] is None and r["Liuku"][0] == "Liuku: ?" and r["Heitto"][0] == "Heitto: ?" and s["merkki_T_cm"] == -15.0, str(r["Liuku"] + r["Heitto"]))
    h = heitto(dict(X=0.0, Y=0.0, ehdokkaita=1, T_cm=-15.0), +50.0)
    s, r = rivit(h)
    nimet = [t.split(":")[0] for t, _, _ in npi.paneelin_rivit(h, s)]
    tarkista("paneeli: Merkki-rivi (T-viivapaikka keskiviivasta) heti Kivi-rivin jalkeen, ennen Liukua", r["Merkki"] == ("Merkki: -15cm", "keskiviivasta") and nimet[:3] == ["Kivi", "Merkki", "Liuku"], str(r["Merkki"]) + str(nimet[:3]))
    tarkista("paneeli: jarjestys Liuku, Irroitus, Heitto", nimet[2:5] == ["Liuku", "Irroitus", "Heitto"], str(nimet))
    p = npi.Piirtaja(None, fps=30.0)
    p._x = None
    kuva, maski = p._paneeli_kuva([(t, v, l) for t, v, l in npi.paneelin_rivit(h, s)], vlk="_x")
    p._y = None
    kuva_v, maski_v = p._paneeli_kuva([("Liuku: +25cm", npi.VARI_LIUKU, "")], vlk="_y", arvot_valkoisina=True)
    w_otsikko = npi.teksti_fi(np.zeros_like(kuva_v), "Liuku: ", (8, round(25 * npi.TEKSTI_SKAALA)), npi.PANEELI_OTSIKKO_KOKO, 255, 2)
    otsikko, arvo = kuva_v[:, :8 + w_otsikko][maski_v[:, :8 + w_otsikko]], kuva_v[:, 8 + w_otsikko:][maski_v[:, 8 + w_otsikko:]]
    tarkista("paneeli: otsikko rivin varilla, arvo valkoisella", len(otsikko) and len(arvo) and np.all(np.median(arvo, axis=0) >= 200)
             and np.abs(np.median(otsikko, axis=0) - np.array(npi.VARI_LIUKU)).max() <= 60, f"otsikko {np.median(otsikko, axis=0)}, arvo {np.median(arvo, axis=0)}")
    tarkista("paneeli: yhdeksan riviä mahtuu laatikkoon (viimeinen rivi ei leikkaudu)", kuva.shape[0] >= npi.REUNA_PX + npi.RIVI_PX * 9 and bool(maski[-24:].any()) and kuva.shape[0] <= npi.PANEELI_KORKEUS_MAX, f"korkeus {kuva.shape[0]}")
    s, r = rivit(heitto(dict(X=0.0, Y=0.0, ehdokkaita=1, T_cm=257.6, reunalla=True), +50.0))
    tarkista("Merkki-rivi: kuvan reunan katkaisema harja -> 'reunalla'", r["Merkki"] == ("Merkki: +258cm", "reunalla"), str(r["Merkki"]))
    s, r = rivit(heitto(dict(X=0.0, Y=0.0, ehdokkaita=2, T_cm=-15.0), +50.0))
    tarkista("Merkki-rivi: kaksi kilpailevaa harjaa -> '2 harjaa'", r["Merkki"] == ("Merkki: -15cm", "2 harjaa"), str(r["Merkki"]))
    s, r = rivit(heitto(dict(ehdokkaita=0), +50.0))
    tarkista("Merkki-rivi: merkkia ei loytynyt -> 'Merkki: ei', Liuku keskiviivasta", r["Merkki"][0] == "Merkki: ei" and r["Liuku"][1] == "keskiviivasta", str(r["Merkki"] + r["Liuku"]))
    s, r = rivit(heitto(None, +50.0))
    tarkista("ei Merkki-riviä, kun merkin hakua ei ole (h.merkki None): paneeli kuten ennen", "Merkki" not in r and r["Liuku"][1] == "keskiviivasta", str(list(r)))
    h = heitto(None, +50.0)                                                                  # nopeus 2,0 m/s irroituksessa (Y 400, 2,4 m ennen hogia -> 1,92 m/s hogilla): hog-hog-aika vakiohidastuvuudella
    s, r = rivit(h)
    T = ns.hog_hog_aika_malli(h.viivat)
    tarkista("Hog-hog-rivi (ei Hidastuvuus-riviä): arvio nopeudesta ennen kaukopaan mittausta (1,92 m/s hogilla -> 15-17 s)", "Hidastuvuus" not in r and r["Hog-hog"] == (f"Hog-hog: {T:.1f} s".replace(".", ","), "arvio")
             and 15.0 <= T <= 17.0, str(r.get("Hog-hog")))
    h.kierre = dict(N=2.5, T=14.62, lahde="mitattu")
    s, r = rivit(h)
    tarkista("Hog-hog-rivi: kaukopaan hog-ylityksesta mitattu aika korvaa arvion", r["Hog-hog"] == ("Hog-hog: 14,6 s", "mitattu"), str(r["Hog-hog"]))
    h.kierre = dict(N=2.5, T=13.9, lahde="malli")
    s, r = rivit(h)
    tarkista("Hog-hog-rivi: kierteen malliaika (ei mitattu) -> arvio", r["Hog-hog"] == (f"Hog-hog: {T:.1f} s".replace(".", ","), "arvio"), str(r["Hog-hog"]))
    h.hog1_f, h.hog2_f = 300, 300 + 437                                                     # kaukopaan hog-ylitys loytyi (14,57 s 30 fps:lla), kierteen laskenta ei viela valmis
    tarkista("Hog-hog-rivi: paneeli (fps annettu) nayttaa hog-ylityksesta mitatun ajan heti", npi.paneelin_rivit(h, ns.heiton_suureet(h, 30.0))[-1][:3:2] == ("Hog-hog: 14,6 s", "mitattu"),
             str(npi.paneelin_rivit(h, ns.heiton_suureet(h, 30.0))[-1]))
    h.hog2_f = 300 + 60
    tarkista("Hog-hog-rivi: epauskottava ylitys (2 s) ei kelpaa -> arvio", npi.paneelin_rivit(h, ns.heiton_suureet(h, 30.0))[-1][2] == "arvio", str(npi.paneelin_rivit(h, ns.heiton_suureet(h, 30.0))[-1]))
    h = heitto(None, +50.0)
    h.viivat.update(nopeus_jalkeen=1.2, nopeus_ennen=1.2)
    s, r = rivit(h)
    tarkista("Hog-hog-rivi: liian hidas kivi ei ylla kaukopaan hog-viivalle -> '?', 'ei yllä'", r["Hog-hog"] == ("Hog-hog: ?", "ei yllä"), str(r["Hog-hog"]))
    for merkki in (None, dict(ehdokkaita=0), dict(X=0.0, Y=0.0, ehdokkaita=1, T_cm=None)):
        s, r = rivit(heitto(merkki, +50.0))
        tarkista(f"ei merkkia ({merkki}): luvut keskiviivasta (+10, +0 cm, + = heittajan oikealle), viite 'keskiviivasta'",
                 s["merkki_T_cm"] is None and r["Liuku"] == ("Liuku: +10cm", "keskiviivasta") and r["Heitto"][0] == "Heitto: +0cm" and abs(s["liuku_cm"] - 10.0) < 1e-9, str(r["Liuku"] + r["Heitto"]))


def testaa_viivat_ilman_tekstia():
    print("piirto: liuku- ja irroituslinjoilla ei ole tekstia (luvut ovat tietopaneelissa), T-viivan leikkauspisteet ja viivat piirretaan")
    import types
    import netti_piirto as npi

    p = npi.Piirtaja({"vasen": object(), "oikea": object()}, fps=30.0)
    p._viivat_data = lambda h, kauko: dict(pts=np.array([[1100.0, 300.0], [1120.0, 700.0]]), pts2=np.array([[1160.0, 300.0], [1180.0, 700.0]]), XT_liuku=10.0, XT_irr=-5.0, alustava=False,
                                           uv_liuku=(1140.0, 420.0), uv_irr=(1300.0, 450.0))
    h = types.SimpleNamespace(viivat=dict(x=1), puoli="vasen")                          # kaukopaa = oikea puolisko
    kutsut = []
    vanha = npi._teksti
    npi._teksti = lambda *a, **k: kutsut.append(a) or (0, 0)
    try:
        img = np.zeros((1080, 1920, 3), np.uint8)
        p._viivat(img, h)
    finally:
        npi._teksti = vanha
    tarkista("viivoilla ei tekstia (ei LIUKU- eika IRROITUS-nimikkeita)", not kutsut, str(kutsut))
    tarkista("T-viivan leikkauspisteet piirretaan (liuku oranssi, irroitus magenta)", tuple(img[420, 1140]) == npi.VARI_LIUKU and tuple(img[450, 1300]) == npi.VARI_IRROITUS, f"{img[420, 1140].tolist()} {img[450, 1300].tolist()}")
    tarkista("viivat piirretaan", int((img[500, 1090:1150] != 0).any(axis=1).sum()) > 0 and int((img[500, 1150:1210] != 0).any(axis=1).sum()) > 0)


def testaa_nopea_tahti():
    """Nopea tahti (Analyysi._nopea_tahti): seuraavan kiven haku hackista vahvistetun heiton aikana; molempia seurataan (edellista ei katkaista); paattyneen heiton tilalle
    viritetty tai liikkeella oleva odottaja ilman taukoa; tyhja odottaja poistetaan."""
    print("nopea tahti: seuraava kivi hackista edellisen seurannan aikana (odottaja), edellinen seurataan loppuun")
    import types
    luodut = []

    class Paa:
        def __init__(self, an, puoli):
            self.an, self.puoli, self.tila, self.heitto, self.syy, self.ohjelma = an, puoli, "IDLE", None, None, {}
            luodut.append(self)

        def kasittele(self, f, ruutu, kopio=False):
            if f in self.ohjelma:
                self.tila, self.heitto = self.ohjelma[f]

        def _valmis(self, f, syy=""):
            self.syy, self.heitto.tila, self.tila, self.heitto = syy, "valmis", "IDLE", None

    def heitto(tunnus, tila):
        return types.SimpleNamespace(tunnus=tunnus, tila=tila, kivi_nro=None)

    def analyysi():
        an = types.SimpleNamespace(odottajat={}, heitot=[], tapahtumat=[])
        an._numeroi = lambda h: setattr(h, "kivi_nro", len(an.heitot) + 1)
        p = Paa(an, "oikea")
        p.tila, p.heitto = "LIIKKUU", heitto(1, "vahvistettu")
        an.heitot.append(p.heitto)
        an.paat = {"oikea": p}
        return an, p
    vanha = ns.Heittopaa
    ns.Heittopaa = Paa
    try:
        luodut.clear()
        an, p = analyysi()
        ns.Analyysi._nopea_tahti(an, 1, None)
        od = luodut[-1]
        tarkista("vahvistetun heiton aikana luodaan odottaja (sama puoli)", od is not p and an.odottajat.get("oikea") is od and od.puoli == "oikea")
        h2 = heitto(2, "liikkuu")
        od.ohjelma = {2: ("ARMED", h2), 3: ("LIIKKUU", h2)}
        for f in (2, 3):
            ns.Analyysi._nopea_tahti(an, f, None)
        tarkista("odottajan lahto ei vaikuta edelliseen", p.syy is None and an.paat["oikea"] is p)
        h2.tila = "vahvistettu"
        h1 = p.heitto
        for f in (4, 5, 6):
            ns.Analyysi._nopea_tahti(an, f, None)
        tarkista("uusi heitto vahvistettu: edellista ei katkaista (molempia seurataan); uusi heitto numeroidaan kerran ja tulee piirtoon", p.syy is None and h1.tila == "vahvistettu"
                 and an.paat["oikea"] is p and an.odottajat.get("oikea") is od and an.heitot == [h1, h2] and h2.kivi_nro == 2, str((p.syy, [h.tunnus for h in an.heitot])))
        p.tila, p.heitto, h1.tila = "IDLE", None, "valmis"                          # edellinen paattyi itse (kuvan reuna)
        ns.Analyysi._nopea_tahti(an, 7, None)
        tarkista("edellinen paattyi kuvan reunaan: liikkeella oleva odottaja jatkaa paan seuraajana", an.paat["oikea"] is od and not an.odottajat and an.heitot == [h1, h2]
                 and any(t[0] == "nopea_tahti" for t in an.tapahtumat), str((an.paat["oikea"] is od, an.odottajat)))
        ns.Analyysi._nopea_tahti(an, 8, None)
        tarkista("uuden seuraajan vahvistetun heiton aikana luodaan uusi odottaja (kolmas kivi)", an.odottajat.get("oikea") is luodut[-1] and luodut[-1] not in (p, od))
        luodut.clear()
        an, p = analyysi()
        ns.Analyysi._nopea_tahti(an, 1, None)
        od = luodut[-1]
        od.ohjelma = {2: ("ARMED", heitto(3, "liikkuu"))}
        p.tila, p.heitto = "IDLE", None                                           # edellinen paattyi itse (kuvan reuna)
        ns.Analyysi._nopea_tahti(an, 2, None)
        tarkista("edellinen paattyi itse, odottaja viritetty: odottaja jatkaa paan seuraajana (ei 2 s taukoa)", an.paat["oikea"] is od and not an.odottajat)
        luodut.clear()
        an, p = analyysi()
        ns.Analyysi._nopea_tahti(an, 1, None)
        p.tila, p.heitto = "IDLE", None
        ns.Analyysi._nopea_tahti(an, 2, None)
        tarkista("edellinen paattyi itse, odottaja tyhja (IDLE): odottaja poistetaan, paa jatkaa kuten ennen", an.paat["oikea"] is p and not an.odottajat)
        ns.Analyysi._nopea_tahti(an, 3, None)
        tarkista("IDLE-paa ilman vahvistettua heittoa: ei uutta odottajaa", not an.odottajat and len(luodut) == 2)
    finally:
        ns.Heittopaa = vanha


def testaa_lepo_px():
    """Hallin kiviprofiili lepo_px: hackin vakausrajan (viritys) Y-poikkeama skaalataan (kaukainen hack, jyrkka lyhentyminen); ilman profiilia ennallaan. Kalibroinnin
    kiviasetuksista puuttuvat profiilin avaimet tulevat nykyisesta profiilista (kalibroinnin arvot voittavat)."""
    print("hackin vakausraja pikseleina (kiviprofiili lepo_px) ja kalibroinnista puuttuvat profiilin avaimet")
    import copy
    import json
    import tempfile
    import types
    import kalibrointi_netti as kn
    import kivi_netti as kv_
    kansio = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tulokset_nettivideo3")
    m = ns.Mittari(kansio, "oikea", runko=False)
    an = types.SimpleNamespace(M={"oikea": m})
    m.cam.kivi = {}
    hp = ns.Heittopaa(an, "oikea")
    tarkista("ilman lepo_px:aa Y-kerroin 1 (Hyvinkaa ennallaan)", hp._lepo_ky == 1.0 and abs(hp._lepo_d(3.0, 4.0) - 5.0) < 1e-9, str(hp._lepo_ky))
    m.cam.kivi = {"lepo_px": 4.0}
    hp = ns.Heittopaa(an, "oikea")
    u0, v0 = m.maa_oikaistuun([0.0], [-297.5], m.kahva_z)
    u1, v1 = m.maa_oikaistuun([0.0], [-287.5], m.kahva_z)
    px_cm = float(np.hypot(u1[0] - u0[0], v1[0] - v0[0])) / 10.0
    tarkista("lepo_px 4: Y-kerroin = px/cm * LEPO_CM / 4 (alle 1), X ennallaan", abs(hp._lepo_ky - min(1.0, px_cm * ns.LEPO_CM / 4.0)) < 1e-9 and hp._lepo_ky < 1.0
             and abs(hp._lepo_d(5.0, 0.0) - 5.0) < 1e-9 and abs(hp._lepo_d(0.0, 10.0) - 10.0 * hp._lepo_ky) < 1e-9, f"{hp._lepo_ky:.3f} ({px_cm:.2f} px/cm)")
    tarkista("lepo_px 4: Y-raja = 4 px (LEPO_CM vastaa 4 pikselia)", abs(ns.LEPO_CM / hp._lepo_ky * px_cm - 4.0) < 1e-6)
    tila = copy.deepcopy((kn.ASETTELU, kn.PUOLET, kn.PERIAPISTEET, kn.PEITTEET))
    try:
        d = json.load(open(os.path.join(kansio, "kalibrointi_oikea.json")))
        with tempfile.TemporaryDirectory() as tmp:
            polku = os.path.join(tmp, "k.json")
            json.dump(d, open(polku, "w"))
            cam = kv_.Kamera("oikea", polku, os.path.join(kansio, "moodikuva_oikea.png"))
            tarkista("kalibrointi ilman profiilia (Hyvinkaa): kiviasetukset tyhjat", cam.kivi == {}, str(cam.kivi))
            d2 = dict(d, profiili="turku", kivi={"g_vmin": 99})
            json.dump(d2, open(polku, "w"))
            cam = kv_.Kamera("oikea", polku, os.path.join(kansio, "moodikuva_oikea.png"))
            tarkista("Turun kalibrointi: kalibroinnin arvo voittaa (g_vmin 99), puuttuvat avaimet profiilista (lepo_px, merkki_vari)", cam.kivi.get("g_vmin") == 99
                     and cam.kivi.get("lepo_px") == kn.ASETTELU_KIVI["turku"]["lepo_px"] and cam.kivi.get("merkki_vari") == kn.ASETTELU_KIVI["turku"]["merkki_vari"], str(cam.kivi))
    finally:
        kn.ASETTELU.clear()
        kn.ASETTELU.update(tila[0])
        for kohde, arvo in zip((kn.PUOLET, kn.PERIAPISTEET, kn.PEITTEET), tila[1:]):
            kohde.clear()
            kohde.update(arvo)


def testaa_paneeli_pysyy():
    """Tietoikkuna (heiton paneeli) ei sulkeudu itsestaan: viimeisimman heiton paneeli pysyy viivojen vanhettua (viivat_s) seuraavaan heittoon asti; viivat vanhenevat kuten ennen."""
    print("piirto: tietoikkuna pysyy seuraavaan heittoon asti, viivat vanhenevat viivat_s:n kuluttua")
    import types
    import netti_piirto as npi
    p = npi.Piirtaja({}, fps=30.0, viivat_s=60.0, kello=False)
    kutsut = []
    p._paneeli = lambda img, h, *a: kutsut.append(("paneeli", h.tunnus))
    p._viivat = lambda img, h: kutsut.append(("viivat", h.tunnus))
    p._pisteet = lambda img, h, f: None
    h1 = types.SimpleNamespace(tunnus=1, f_alku=100, f_loppu=400)
    h2 = types.SimpleNamespace(tunnus=2, f_alku=100 + 30 * 200, f_loppu=100 + 30 * 205)
    an = types.SimpleNamespace(heitot=[h1, h2])
    img = np.zeros((10, 10, 3), np.uint8)

    def piirra(f):
        kutsut.clear()
        p.piirra(img, f, an)
        return list(kutsut)
    tarkista("heiton aikana viivat ja paneeli", piirra(200) == [("viivat", 1), ("paneeli", 1)], str(piirra(200)))
    tarkista("viivojen vanhettua (60 s) paneeli pysyy", piirra(100 + 30 * 100) == [("paneeli", 1)], str(piirra(100 + 30 * 100)))
    tarkista("seuraava heitto korvaa paneelin", piirra(100 + 30 * 201) == [("viivat", 2), ("paneeli", 2)], str(piirra(100 + 30 * 201)))


def testaa_piirto_liuku():
    print("piirto: koko mitattu pistejono (liuku + irroituksen jalkeinen lento) kaikki kerralla heti kun heiton alku on tulosteessa, irroituksen kohdalla musta ympyra (kun viivaestimaatti on valmis)")
    import types
    import cv2
    import netti_piirto as npi

    class Geom:
        @staticmethod
        def maa_kuvaan(X, Y, z):
            return np.column_stack([np.asarray(X, float) + 100.0, np.asarray(Y, float) * 0.5 + 50.0])
    h = types.SimpleNamespace(tunnus=1, puoli="vasen", vari="punainen", kivi_nro=1, f_alku=100, f_loppu=400, naytteet=[], b_laskuri=0, viivat=None,
                              pisteet=lambda: [(100 + i, 0.0, 10.0 * i) for i in range(40)])             # piste i: kuvassa (100, 50 + 5 i)
    p = npi.Piirtaja({"vasen": Geom(), "oikea": Geom()}, fps=30.0)

    def kuva(f_out):
        img = np.full((300, 400, 3), 255, np.uint8)
        p._pisteet(img, h, f_out)
        return img

    def vihrea(img, i):
        return bool(np.abs(img[50 + 5 * i - 1: 50 + 5 * i + 2, 98:103].astype(int).reshape(-1, 3) - np.array(npi.VARI_PISTE)).sum(axis=1).min() <= 40)       # (reunapisteet on mediaanisilotettu: kayta sisapisteita)

    def keltainen_rengas(img, i):
        alue = img[50 + 5 * i - 1: 50 + 5 * i + 2, 100 + 5: 100 + 10].astype(int).reshape(-1, 3)
        return bool(np.abs(alue - np.array(npi.VARI_NYKYINEN)).sum(axis=1).min() <= 90)

    sisapisteet = (2, 3, 10, 15, 19, 20, 25, 30, 36)
    img = kuva(105)                                                            # kivi on pisteessa 5
    tarkista("ilman estimaattia: koko pistejono kerralla (myos kivea edella olevat pisteet)", all(vihrea(img, i) for i in sisapisteet))
    tarkista("ilman estimaattia: ei mustaa ympyraa", int((img.sum(axis=2) <= 30).sum()) == 0)
    tarkista("kivi (piste 5) on rengas nykyisessa paikassa, ei jonon lopussa", keltainen_rengas(img, 5) and not keltainen_rengas(img, 36))
    h.viivat = dict(irr_X=0.0, irr_Y=200.0)                                    # irroitus pisteen 20 kohdalla (v = 150)
    img = kuva(105)
    tarkista("estimaatti valmis: koko pistejono kerralla, myos irroituksen jalkeiset pisteet (25, 30, 36) eivat lopu irroitukseen", all(vihrea(img, i) for i in sisapisteet))
    rengas = img[150, 100 + npi.IRROITUSPISTE_R - 1: 100 + npi.IRROITUSPISTE_R + 2]
    tarkista("irroituksen kohdalla musta ympyra (sade IRROITUSPISTE_R)", int(rengas.sum(axis=1).min()) <= 60, str(rengas.tolist()))
    tarkista("ympyran ulkopuolella (sade + 5 px) jaa valkoista", bool((img[150, 100 + npi.IRROITUSPISTE_R + 5] == 255).all()))
    tarkista("kivi (piste 5) on edelleen rengas nykyisessa paikassa, ei irroituksessa", keltainen_rengas(img, 5) and not keltainen_rengas(img, 20))
    img = kuva(135)                                                            # kivi on pisteessa 35, jonon loppuvaiheessa
    tarkista("kivi seuraa jonoa: rengas pisteessa 35, aiemmat ja myohemmat pisteet edelleen nakyvissa", keltainen_rengas(img, 35) and all(vihrea(img, i) for i in (2, 10, 20, 30)))
    img = kuva(99)
    tarkista("ennen lahtoa (f_out < f_alku) ei piirreta mitaan", bool((img == 255).all()))
    h.viivat = dict(virhe="x")
    img = kuva(105)
    tarkista("viivaestimaatin virhetulos (ei irr_X) ei riko piirtoa: pistejono ilman ympyraa", all(vihrea(img, i) for i in sisapisteet) and int((img.sum(axis=2) <= 30).sum()) == 0)
    h.viivat = dict(irr_X=0.0, irr_Y=200.0)
    h.pisteet = lambda: [(100 + i, 0.0, 10.0 * i) for i in range(25)]          # analyysi on tulosteen perassa: vain 25 pistetta tiedossa
    h.b_laskuri = 1                                                            # (pistejonon valimuistin avain muuttuu, kun aineisto muuttuu)
    img = kuva(105)
    tarkista("analyysi jaljessa: tiedossa olevat pisteet kerralla, tuntemattomia (>= 25) ei piirreta", all(vihrea(img, i) for i in (2, 10, 20)) and not vihrea(img, 30))


def testaa_kopioruutu():
    print("kopioruututesti (Analyysi._kopio): kaistoittainen varhainen lopetus antaa saman paatoksen kuin koko kuvan harmaasavyvertailu")
    import cv2
    import kivi_netti as kv
    kansio = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tulokset_nettivideo3")
    an = ns.Analyysi(kansio, fps=30.0, saikeet=0, tarkka=False, synkroninen=True, fps_lahde=None, kierre=False)
    y0, h = kv.kn.PUOLET["vasen"][1], kv.kn.PUOLET["vasen"][3]

    class Vanha:
        edellinen = None

        def paatos(self, ruutu):
            g = cv2.cvtColor(ruutu[y0:y0 + h], cv2.COLOR_BGR2GRAY)
            kopio = False
            if self.edellinen is not None:
                d = cv2.absdiff(g, self.edellinen)
                puoli = d.shape[1] // 2
                raja = 0.001 * d.shape[0] * puoli
                kopio = bool(np.count_nonzero(d[:, :puoli] > ns.KOPIO_KYNNYS) < raja and np.count_nonzero(d[:, puoli:] > ns.KOPIO_KYNNYS) < raja)
            self.edellinen = g
            return kopio
    v = Vanha()
    rng = np.random.default_rng(11)
    kuva = rng.integers(0, 256, (1080, 1920, 3), dtype=np.uint8)
    erot, kopioita, n = [], 0, 0

    def vertaa(nimi, ruutu):
        nonlocal kopioita, n
        a, b = an._kopio(ruutu), v.paatos(ruutu)
        n += 1
        kopioita += b
        if a != b:
            erot.append(nimi)
        return a
    tarkista("ensimmainen ruutu: ei kopio", vertaa("eka", kuva) is False)
    tarkista("tarkka kopio: kopio", vertaa("kopio", kuva.copy()) is True)
    kohina = np.clip(kuva.astype(np.int16) + rng.integers(-3, 4, kuva.shape), 0, 255).astype(np.uint8)
    tarkista("pieni kohina (< KOPIO_KYNNYS): kopio", vertaa("kohina", kohina) is True)
    ed = kohina.copy()
    ed[900:1000, 100:400] = 255 - ed[900:1000, 100:400]                                         # 30 000 px vasemmassa puoliskossa, alhaalla
    tarkista("suuri muutos (alhaalla vasemmalla): ei kopio", vertaa("alas", ed) is False)
    tarkista("sama ruutu uudelleen: kopio", vertaa("alas-kopio", ed.copy()) is True)
    ed2 = ed.copy()
    ed2[300:380, 1200:1400] = 255 - ed2[300:380, 1200:1400]                                   # ylhaalla oikealla (eri kaista kuin edellinen ero)
    tarkista("muutos toisessa kaistassa ja puoliskossa: ei kopio", vertaa("ylos", ed2) is False)
    # useita satunnaisia muutoksia: pienia (alle raja), isoja, kaistojen rajoilla, kummassakin puoliskossa
    nykyinen = ed2
    for i in range(60):
        uusi = nykyinen.copy()
        for _ in range(int(rng.integers(0, 3))):
            ph, pw = int(rng.integers(1, 40)) * (1 if rng.random() < 0.5 else 8), int(rng.integers(1, 60)) * (1 if rng.random() < 0.5 else 8)
            ry = int(rng.integers(y0 - 20, 1080 - ph)) if rng.random() < 0.3 else int(rng.integers(y0, y0 + h - ph))
            rx = int(rng.integers(0, 1920 - pw))
            uusi[max(ry, 0):ry + ph, rx:rx + pw] = rng.integers(0, 256, (uusi[max(ry, 0):ry + ph, rx:rx + pw].shape), dtype=np.uint8)
        vertaa(f"satunnainen {i}", uusi)
        nykyinen = uusi if rng.random() < 0.7 else nykyinen
    tarkista(f"satunnaiset muutokset: sama paatos kuin vanhalla vertailulla ({n} ruutua, {kopioita} kopiota)", not erot and 5 < kopioita < n - 5, str(erot[:5]))
    an.ohita()
    tarkista("ohita(): seuraavaa ruutua ei verrata vanhaan (ei kopio, vaikka identtinen)", an._kopio(nykyinen) is False)
    tarkista("ohituksen jalkeen vertailu jatkuu normaalisti", an._kopio(nykyinen.copy()) is True)


def testaa_kahva_maski():
    print("kahvan varimaski (kivi_netti.kahva_maski): inRange-toteutus antaa saman maskin kuin alkuperainen numpy-lauseke")
    import cv2
    import kivi_netti as kv

    def vanha(frame, vari):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        if vari == "keltainen":
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.int16)
            m = ((lab[..., 2] - 128) >= 16) & ((lab[..., 1] - 128) <= 10)
        else:
            m = ((hsv[..., 0] <= kv.PUNAINEN_H[0]) | (hsv[..., 0] >= kv.PUNAINEN_H[1])) & (hsv[..., 1] >= kv.PUNAINEN_SMIN) & (hsv[..., 2] >= kv.PUNAINEN_VMIN) & (hsv[..., 2] <= kv.PUNAINEN_VMAX)
        return m.astype(np.uint8)
    rng = np.random.default_rng(2)
    erot = 0
    for _ in range(120):
        kuva = rng.integers(0, 256, (int(rng.integers(8, 70)), int(rng.integers(8, 90)), 3), dtype=np.uint8)
        for vari in ("keltainen", "punainen"):
            a, b = kv.kahva_maski(kuva, vari), vanha(kuva, vari)
            erot += int(a.dtype != b.dtype or a.shape != b.shape or not np.array_equal(a, b))
    tarkista("satunnaiskuvat, molemmat varit: maskit identtiset (uint8 0/1)", erot == 0, f"{erot} erilaista")
    kuva = np.zeros((20, 20, 3), np.uint8)
    kuva[5:15, 5:15] = (0, 220, 235)                                                         # keltainen (BGR)
    tarkista("keltainen alue: maskissa", int(kv.kahva_maski(kuva, "keltainen").sum()) > 50 and int(kv.kahva_maski(kuva, "punainen").sum()) == 0)


def testaa_jaettu_leike():
    print("A-tason haku: kahvan molemmat varit samasta leikkeesta (Mittari.jaettu_leike): yksi remap, sama tulos")
    kansio = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tulokset_nettivideo3")
    m = ns.Mittari(kansio, "vasen", runko=False)
    kutsut = []
    alkuperainen = m.kuvain.leike
    m.kuvain.leike = lambda ruutu, *alue: kutsut.append(alue) or alkuperainen(ruutu, *alue)
    ruutu = np.zeros((1080, 1920, 3), np.uint8)
    ruutu[600:640, 300:340] = (0, 220, 235)
    alue = (200, 450, 500, 700)
    a = [m.kahva(ruutu, alue, v, None, min_ala=4) for v in ("keltainen", "punainen")]
    tarkista("ilman jaettua leikett: remap kummallekin varille", len(kutsut) == 2, str(len(kutsut)))
    kutsut.clear()
    with m.jaettu_leike(ruutu, alue):
        b = [m.kahva(ruutu, alue, v, None, min_ala=4) for v in ("keltainen", "punainen")]
        m.kahva(ruutu, (200, 450, 480, 700), "keltainen", None, min_ala=4)                       # toinen alue: oma remap
    tarkista("jaetulla leikkeella yksi remap kahdelle varille (+ yksi toiselle alueelle)", len(kutsut) == 2, str(len(kutsut)))
    tarkista("tulos sama kuin ilman jakoa", a == b and len(a[0]) == 1, f"{a} {b}")
    kutsut.clear()
    m.kahva(ruutu, alue, "keltainen", None, min_ala=4)
    tarkista("with-lohkon jalkeen muisti on tyhja (uusi remap)", len(kutsut) == 1 and m._jaettu is None)
    ruutu2 = ruutu.copy()
    with m.jaettu_leike(ruutu, alue):
        m.kahva(ruutu, alue, "keltainen", None, min_ala=4)
        kutsut.clear()
        m.kahva(ruutu2, alue, "keltainen", None, min_ala=4)                                       # eri ruutu: ei kayteta muistia
    tarkista("eri ruutu samassa lohkossa: oma remap", len(kutsut) == 1)


def testaa_merkki_taustaskannaus():
    print("maalimerkin taustaskannaus (MerkkiSeuranta pool + tyo): tulos sama kuin suoraan skannattaessa, vaikka tulokset valmistuvat eri jarjestyksessa; konsensus odottaa; epaonnistunut tyo tutkitaan paikan paalla")
    import concurrent.futures
    import threading
    import time
    import merkki as mk

    def harja(X, Y, ala=330.0):
        return dict(X=X, Y=Y, alin_X=X, alin_Y=Y + 20.0, ala_cm2=ala, pituus_cm=33.0, kulma=0.0, reunalla=False, kelvollinen=True)

    def ehd(m, f):
        return [harja(100.0, -30.0)] if m == "A" else ([harja(-50.0, 10.0)] if f >= 60 else []) + ([dict(harja(0.0, 0.0), kelvollinen=False)] if f % 7 == 0 else [])
    vanha = (mk.ehdokkaat, mk.leike, mk.ehdokkaat_leikkeesta)
    mk.ehdokkaat = lambda m, ruutu: ehd(m, ruutu)
    mk.leike = lambda m, ruutu: (ruutu, 0, 0)
    mk.ehdokkaat_leikkeesta = lambda m, roi, x0, y0: ehd(m, roi)
    mittarit = {"vasen": "A", "oikea": "B"}

    def tyo(args):
        puoli, roi, x0, y0 = args
        return [e for e in mk.ehdokkaat_leikkeesta(mittarit[puoli], roi, x0, y0) if e["kelvollinen"]]

    class Pooli:
        """submit palauttaa Future-olion, jonka tuloksen testi asettaa itse (mielivaltaisessa jarjestyksessa)."""
        def __init__(self):
            self.tyot = []

        def submit(self, fn, arg):
            fut = concurrent.futures.Future()
            self.tyot.append((fut, fn, arg))
            return fut

        def valmista(self, jarjestys, virheet=()):
            for i in jarjestys:
                fut, fn, arg = self.tyot[i]
                if i in virheet:
                    fut.set_exception(RuntimeError("tyoprosessi kaatui"))
                else:
                    fut.set_result(fn(arg))
    try:
        suora = mk.MerkkiSeuranta(mittarit, 30.0)
        for f in range(0, 1200):
            suora.syota(f, f)
        pooli = Pooli()
        ms = mk.MerkkiSeuranta(mittarit, 30.0, pool=pooli, tyo=tyo)
        ms.ODOTTAVIA_MAX = 10 ** 6                                                      # (tama testi pitaa kaikki skannaukset kesken)
        for f in range(0, 1200):
            ms.syota(f, f)
        tarkista("taustalla: skannaukset jonossa, sarjoihin ei viela mitaan (tyot kesken)", len(ms._odottavat) == 160 and not ms.sarjat["vasen"], f"{len(ms._odottavat)} jonossa")
        jarj = list(range(len(pooli.tyot)))
        np.random.default_rng(4).shuffle(jarj)
        sailiot = threading.Timer(0.3, lambda: pooli.valmista(jarj))                    # tulokset valmistuvat myohemmin ja sekajarjestyksessa
        sailiot.start()
        t0 = time.time()
        k = ms.konsensus("vasen", 1000)
        odotus = time.time() - t0
        k0 = suora.konsensus("vasen", 1000)
        tarkista("konsensus odottaa kesken olevat skannaukset ja antaa saman tuloksen kuin suora skannaus", odotus >= 0.2 and k is not None and k == k0, f"odotus {odotus:.2f} s")
        tarkista("oikea puolisko ja f_asti samoin", ms.konsensus("oikea", 1000) == suora.konsensus("oikea", 1000) and ms.konsensus("vasen", 1000, f_asti=700) == suora.konsensus("vasen", 1000, f_asti=700))
        tarkista("sarjat sisaltavat saman kuin suorassa skannauksessa (ruudut ja ehdokkaat, puskurin rajaus)", all(list(ms.sarjat[p]) == list(suora.sarjat[p]) for p in mittarit) or all(list(ms.sarjat[p]) == list(suora.sarjat[p])[-len(ms.sarjat[p]):] for p in mittarit))
        # epaonnistunut tyo: tulos tutkitaan paikan paalla (ei havioa)
        pooli2 = Pooli()
        ms2 = mk.MerkkiSeuranta(mittarit, 30.0, pool=pooli2, tyo=tyo)
        ms2.ODOTTAVIA_MAX = 10 ** 6
        for f in range(0, 1200):
            ms2.syota(f, f)
        pooli2.valmista(range(len(pooli2.tyot)), virheet=set(range(0, len(pooli2.tyot), 3)))
        tarkista("tyoprosessin virhe: leike tutkitaan paikan paalla, tulos sama", ms2.konsensus("vasen", 1000) == k0 and ms2.konsensus("oikea", 1000) == suora.konsensus("oikea", 1000))
        # ei pooleja (pool = None) ja ruutu ilman leiketta
        mk.leike = lambda m, ruutu: (None, 0, 0)
        pooli3 = Pooli()
        ms3 = mk.MerkkiSeuranta(mittarit, 30.0, pool=pooli3, tyo=tyo)
        for f in range(0, 90):
            ms3.syota(f, f)
        ms3.konsensus("vasen", 30)
        tarkista("ruutu ilman leiketta (kuvan ulkopuolella): ei tyota, tyhja sarja", not pooli3.tyot and all(e == [] for _, e in ms3.sarjat["vasen"]))
        # odottavien enimmaismaara: liian jaljessa oleva tyoprosessi ei kasvata muistia rajatta (syotto odottaa vanhimman, kun jono on taynna)
        mk.leike = lambda m, ruutu: (ruutu, 0, 0)
        pooli4 = Pooli()
        ms4 = mk.MerkkiSeuranta(mittarit, 30.0, pool=pooli4, tyo=tyo)
        ms4.ODOTTAVIA_MAX = 6
        seis = threading.Event()

        def valmista_jatkuvasti():                                                      # hidas tyoprosessi: yksi tulos 10 ms:n valein
            i = 0
            while not seis.is_set():
                if i < len(pooli4.tyot):
                    pooli4.valmista([i])
                    i += 1
                    time.sleep(0.01)
                else:
                    time.sleep(0.002)
        ajastin = threading.Thread(target=valmista_jatkuvasti, daemon=True)
        ajastin.start()
        suurin = 0
        for f in range(0, 15 * 12):
            ms4.syota(f, f)
            suurin = max(suurin, len(ms4._odottavat))
        seis.set()
        ajastin.join()
        tarkista("odottavien maara on rajattu (ODOTTAVIA_MAX), eika syotto jumiudu", suurin <= ms4.ODOTTAVIA_MAX and len(pooli4.tyot) == 24, f"suurin {suurin}, tyota {len(pooli4.tyot)}")
    finally:
        mk.ehdokkaat, mk.leike, mk.ehdokkaat_leikkeesta = vanha


def testaa_netti_fit_nopeutukset():
    print("netti_fit (C++): nopeutetut laskennat antavat saman tuloksen kuin yleinen reitti (kupera peite = cv::convexHull, reunakaista = dilate - erode)")
    if ns._netti_fit is None:
        print("  (netti_fit ei ole kaytossa: ohitetaan)")
        return
    rng = np.random.default_rng(3)
    juuri = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    n_kupera = n_kaista = n_nopea = 0
    erot = []
    for kansio in ("tulokset", "tulokset_nettivideo2", "tulokset_nettivideo3"):
        for puoli in ("vasen", "oikea"):
            if not os.path.exists(os.path.join(juuri, kansio, f"kalibrointi_{puoli}.json")):
                continue
            m = ns.Mittari(os.path.join(juuri, kansio), puoli)
            b = m._cpp
            if b is None or not hasattr(b, "tarkista_kupera"):
                print("  (vanha netti_fit ilman testikoukkuja: ohitetaan)")
                return
            for X, Y in zip(rng.uniform(-260, 260, 250), rng.uniform(-420, 780, 250)):
                n_kupera += 1
                if not b.tarkista_kupera(float(X), float(Y)):
                    erot.append(f"kupera {kansio} {puoli} ({X:.0f}, {Y:.0f})")
                for kaista in (5, 6, 8):
                    kaytossa, sama, _ = b.tarkista_kaista(float(X), float(Y), kaista)
                    n_kaista += 1
                    n_nopea += bool(kaytossa)
                    if not sama:
                        erot.append(f"kaista {kansio} {puoli} ({X:.0f}, {Y:.0f}) {kaista}")
    tarkista(f"kupera peite: pisteiden karsinta antaa samat kulmat kuin cv::convexHull ({n_kupera} paikkaa, kaikki tasot ja kulmatasot)", n_kupera > 0 and not [e for e in erot if e.startswith("kupera")], str(erot[:3]))
    tarkista(f"reunakaista: rivivalien laskenta = dilate - erode ({n_kaista} paikkaa, nopea reitti {n_nopea} kertaa)", n_kaista > 0 and not [e for e in erot if e.startswith("kaista")] and n_nopea > 0.9 * n_kaista, str(erot[:3]))


def testaa_esilataus_purkusaie():
    print("esilataus: pakattu puskuri puretaan omassa saikeessa (analyysisaie ei pura)")
    import threading
    import time
    import netti_live as nl

    def ruudut(n):
        for f in range(n):
            fr = np.full((64, 96, 3), 90, np.uint8)
            fr[10:30, 20:60] = (f % 200, 60, 200 - f % 200)
            yield f, fr

    e = nl.Esilataus(ruudut(60), 4, 3.0, 10.0)
    nimet = [t.name for t in threading.enumerate()]
    tarkista("pakatussa tilassa purkusaie kaynnissa", "esilataus-purku" in nimet and "esilataus" in nimet, str(nimet))
    time.sleep(0.3)
    tarkista("purettuja ruutuja valmiina etukateen (lyhyt jono tayttyy)", e._purettu.qsize() == e._purettu.maxsize, f"{e._purettu.qsize()} / {e._purettu.maxsize}")
    f, fr = next(e)
    tarkista("annettu ruutu on BGR (3 kanavaa) ja oikea", f == 0 and fr.shape == (64, 96, 3) and int(np.abs(fr[10:30, 20:60].astype(int) - np.array([0, 60, 200])).max()) <= 2)
    sain = [f] + [x for x, _ in e]
    tarkista("jarjestys ja maara sailyvat hitaallekin kuluttajalle", sain == list(range(60)), str(sain[:8]))
    ennen = set(threading.enumerate())
    e2 = nl.Esilataus(ruudut(40), 4, 3.0, 10.0)
    omat = [t for t in threading.enumerate() if t not in ennen]
    next(e2)
    e2.sulje()
    time.sleep(0.8)
    tarkista("sulje(): lukija- ja purkusaie loppuvat", len(omat) == 2 and not any(t.is_alive() for t in omat), str([(t.name, t.is_alive()) for t in omat]))
    e3 = nl.Esilataus(ruudut(5), 4, 0.0, 10.0)
    tarkista("raakatilassa (ei pitkaa puskuria) ei purkusaietta", e3._purettu is None)
    list(e3)


def testaa_b_prioriteetti():
    print("B-tyoprosessit ja viivaestimaatin laskija: normaali prioriteetti toistettavassa ajossa; live-virrassa pudotetaan (ns.pudota_prioriteetti, Analyysi.matalaksi_taustaprosessit)")
    import subprocess
    import types
    if os.name == "nt":
        print("  (Windows: prioriteettiluokka asetetaan ctypesilla, ei testata tassa)")
        return
    lapsi = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        ennen = os.getpriority(os.PRIO_PROCESS, lapsi.pid)
        ns.pudota_prioriteetti(lapsi.pid)
        jalkeen = os.getpriority(os.PRIO_PROCESS, lapsi.pid)
        tarkista("pudota_prioriteetti: lapsiprosessin nice nousee (5)", jalkeen >= ennen + 5 or jalkeen >= 5, f"{ennen} -> {jalkeen}")
        lapsi2 = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            lapsi3 = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
            try:
                an = ns.Analyysi.__new__(ns.Analyysi)
                an.pool = types.SimpleNamespace(_processes={0: types.SimpleNamespace(pid=lapsi2.pid)})
                an.est_pool = types.SimpleNamespace(_processes={0: types.SimpleNamespace(pid=lapsi3.pid)})
                an.matalaksi_taustaprosessit()
                tarkista("Analyysi.matalaksi_taustaprosessit: B-poolin tyoprosessit alemmalle prioriteetille", os.getpriority(os.PRIO_PROCESS, lapsi2.pid) >= 5)
                tarkista("... ja viivaestimaatin laskija (kuva odottaa sita kirissa)", os.getpriority(os.PRIO_PROCESS, lapsi3.pid) >= 5)
                an.pool = an.est_pool = None
                an.matalaksi_taustaprosessit()
                an.pool = types.SimpleNamespace(_processes=None)                  # (suljettu pooli)
                an.est_pool = types.SimpleNamespace()
                an.matalaksi_taustaprosessit()
                tarkista("ilman poolia tai suljetulla poolilla ei tee mitaan (ei poikkeusta)", True)
            finally:
                lapsi3.kill()
        finally:
            lapsi2.kill()
    finally:
        lapsi.kill()
    import inspect
    tarkista("alusta_tyo ei laske B-tyoprosessin prioriteettia (prioriteettikaannos: analyysi odottaa B-tulokset)", "matala_prioriteetti()" not in inspect.getsource(ns.alusta_tyo).split('"""')[-1])
    lahde = inspect.getsource(ns.Analyysi.__init__)
    tarkista("viivaestimaatin laskija luodaan normaalilla prioriteetilla (prioriteettikaannos: kuva odottaa lopullista estimaattia kirissa)",
             "est_pool = tee_pool(1)" in lahde and "initializer=matala_prioriteetti" not in lahde.split("est_pool = tee_pool(1)")[1].split("\n")[0])


def testaa_puskuri_ja_viivevaroitus():
    print("viivepuskurin muodot (yuv / jpeg / bgr), ylivuotosuoja ja viivevaroituksen syy (analyysi vai piirto)")
    import types
    import netti_live as nl
    kuva = np.full((64, 96, 3), 100, np.uint8)
    kuva[10:30, 20:60] = (30, 140, 200)
    laji, data = nl.pakkaa_ruutu(kuva, "bgr")
    tarkista("bgr: pakkaus ei kopioi eika muunna (ruutu sellaisenaan)", laji == "bgr" and data is kuva)
    purettu = nl.pura_ruutu(laji, data)
    alkuperainen = kuva.copy()
    purettu[:] = 0                                                                # (piirto muokkaa purettua ruutua paikallaan)
    tarkista("bgr: purettu ruutu on kopio (piirto ei muuta ruutua, jonka analyysi voi viela lukea)", purettu is not kuva and not np.shares_memory(purettu, kuva) and np.array_equal(kuva, alkuperainen))
    tarkista("bgr: purku antaa saman sisallon", np.array_equal(nl.pura_ruutu(laji, data), kuva))
    for muoto in ("yuv", "jpeg"):
        laji, data = nl.pakkaa_ruutu(kuva, muoto)
        takaisin = nl.pura_ruutu(laji, data)
        sisa = (slice(14, 26), slice(28, 52))                                     # (terava vareja reuna sumenee JPEG:n ja YUV 4:2:0:n varikanavissa: verrataan tasaisia alueita)
        ero = max(int(np.abs(takaisin[sisa].astype(int) - kuva[sisa]).max()), int(np.abs(takaisin[40:60, 70:90].astype(int) - kuva[40:60, 70:90]).max()))
        tarkista(f"{muoto}: pakkaus ja purku antavat lahes saman ruudun (tasaiset alueet)", laji == muoto and takaisin.shape == kuva.shape and ero <= (3 if muoto == "yuv" else 14), f"max ero {ero}")
    tarkista("jpeg: laatu-argumentti vaikuttaa kokoon", len(nl.pakkaa_ruutu(kuva, "jpeg", 20)[1]) < len(nl.pakkaa_ruutu(kuva, "jpeg", 98)[1]))
    tarkista("muodon valinta: yuv oletuksena, jpeg pyydettaessa", nl.puskurin_muoto("yuv", 10, 360, 420) == "yuv" and nl.puskurin_muoto("jpeg", 10, 360, 420) == "jpeg")
    tarkista("--puskuri auto: aina yuv (puolet bgr:n muistista, muistin maarasta riippumatta); nimetty muoto sellaisenaan",
             nl.valitse_puskuri("auto", 32.0) == "yuv" and nl.valitse_puskuri("auto", 15.6) == "yuv" and nl.valitse_puskuri("auto", 14.0) == "yuv" and nl.valitse_puskuri("auto", 11.9) == "yuv"
             and nl.valitse_puskuri("auto", 7.8) == "yuv" and nl.valitse_puskuri("auto", None) == "yuv"
             and nl.valitse_puskuri("yuv", 64.0) == "yuv" and nl.valitse_puskuri("jpeg", 64.0) == "jpeg" and nl.valitse_puskuri("bgr", 4.0) == "bgr")
    gt = nl.fyysinen_muisti_gt()
    tarkista("fyysinen muisti: luku (Gt) tai None", gt is None or 0.5 < gt < 100000, str(gt))
    r16 = nl.puskuri_rajat(10.0, 30.0, 20.0)
    tarkista("puskurirajat: 20 Gt:n koneessa bgr-jono sallitaan 660 ruutuun (22 s) ja yuv-jono 1320 ruutuun ennen jpegia (jpeg kuormittaisi ruuhkaista konetta lisaa)", r16 == (660, 1320), str(r16))
    tarkista("puskurirajat: muisti ei tiedossa tai pieni -> vahintaan viive + 2 s / viive + 4 s",
             nl.puskuri_rajat(10.0, 30.0, None) == (360, 420) and nl.puskuri_rajat(10.0, 30.0, 4.0)[0] == 360 and nl.puskuri_rajat(10.0, 30.0, 4.0)[1] >= 420)
    ala, ylä = nl.puskuri_rajat(10.0, 30.0, 8.0)
    tarkista("puskurirajat: yuv-raja aina bgr-rajan ylapuolella ja kasvaa muistin mukana", ylä > ala and nl.puskuri_rajat(10.0, 30.0, 32.0)[1] > r16[1])
    tarkista("tallennusjono: 90 ruutua kun muistia on vahintaan 14 Gt, muuten 30", nl.kirjoitusjonon_koko(20.0) == 90 and nl.kirjoitusjonon_koko(14.0) == 90 and nl.kirjoitusjonon_koko(8.0) == 30 and nl.kirjoitusjonon_koko(None) == 30)
    tarkista("bgr: raskas muoto vain kun jono on lyhyt, sen jalkeen yuv, sen jalkeen jpeg (muistin suoja)",
             nl.puskurin_muoto("bgr", 100, 360, 420) == "bgr" and nl.puskurin_muoto("bgr", 361, 360, 420) == "yuv" and nl.puskurin_muoto("bgr", 421, 360, 420) == "jpeg" and nl.puskurin_muoto("yuv", 421, 360, 420) == "jpeg")

    class Sovitin:
        def __init__(self, nimi):
            self.sovitin = nimi
    an = types.SimpleNamespace(M={"vasen": Sovitin("C++ (netti_fit)")}, saikeet=3)
    t = nl.viive_varoitus(5.0, dict(analyysia_odotettu_s=4.0, syota_ms=[44.0] * 20), an, 30.0)
    tarkista("analyysia odotettu: varoitus nimeaa analyysin ja ruudun ajan", "analyysi ei ehdi" in t and "44 ms" in t and "alle 33 ms" in t and "Pythonilla" not in t, t[:120])
    an.M["vasen"] = Sovitin("Python (kivi_tarkka)")
    t = nl.viive_varoitus(5.0, dict(analyysia_odotettu_s=4.0, syota_ms=[44.0] * 20), an, 30.0)
    tarkista("Python-sovitus: varoitus neuvoo kaantamaan C++-moduulin", "Pythonilla" in t and "netti_fit" in t)
    t = nl.viive_varoitus(5.0, dict(analyysia_odotettu_s=0.2, syota_ms=[5.0] * 20), an, 30.0)
    tarkista("ei tunnettua pullonkaulaa: piirto / ikkuna -varoitus kertoo piirron ja purun ajat, analyysin ruudun ajan", "piirto / ikkuna" in t and "analyysi ei ehdi" not in t and "5 ms" in t and "tallennus ei ehdi" not in t, t[:160])
    tila = dict(analyysia_odotettu_s=0.2, kirjoitus_odotus_s=4.1, tallennus="ffmpeg (libx264, superfast)", syota_ms=[5.0] * 20)
    t = nl.viive_varoitus(5.0, tila, an, 30.0)
    tarkista("tallennusjonoa odotettu: varoitus nimeaa tallennuksen, kooderin ja neuvoo ultrafast / gpu / ilman --ulos",
             "tallennus ei ehdi" in t and "ffmpeg (libx264, superfast)" in t and "ultrafast" in t and "--koodekki gpu" in t and "analyysi ei ehdi" not in t, t[:160])
    t = nl.viive_varoitus(5.0, dict(tila, analyysia_odotettu_s=3.0), an, 30.0)
    tarkista("analyysin odotus ja tallennusjonon odotus: suurempi (yli puolet myohastymisesta) voittaa", "analyysi ei ehdi" in t)
    t = nl.viive_varoitus(5.0, dict(tila, tallennus="ffmpeg (h264_qsv)", kirj_s=9.0, kirj_cpu_s=3.0, kirj_n=300.0), an, 30.0)
    tarkista("laitteistokooderi (QSV): varoitus ei neuvo laitteistokooderiin vaan syottoon ja ruuhkaan, kertoo tallennussaikeen ajan",
             "tallennus ei ehdi" in t and "Laitteistokooderi on jo kaytossa" in t and "--koodekki gpu" not in t and "30 ms/ruutu" in t and "prosessoria 10 ms" in t and "h264_qsv" in t, t[:200])
    t = nl.viive_varoitus(5.0, dict(analyysia_odotettu_s=0.2, luku_s=4.5, luku_max=2.5, pysahdyksia=3, syota_ms=[5.0] * 20), an, 30.0)
    tarkista("lahde viipyy: varoitus nimeaa luvun (verkko / dekoodaus) ja pisimman katkon", "videon luku takkuaa" in t and "2.5 s" in t and "3 kertaa" in t and "analyysi ehtii" in t, t[:160])
    t = nl.viive_varoitus(5.0, dict(analyysia_odotettu_s=0.2, luku_s=4.5, luku_max=0.1, pysahdyksia=0, syota_ms=[5.0] * 20), an, 30.0)
    tarkista("luvun odotus ilman katkoja ei ole syy (analyysisaie odottaa luvun valissa tahdistuksen vuoksi)", "videon luku takkuaa" not in t)
    otos = nl.tilasto_otos(dict(analyysia_odotettu_s=1.0, kirjoitus_odotus_s=2.0, purku_odotus_s=0.5, piirto_s=3.0, luku_s=0.25, syota_s=6.0, analysoitu=1000, piirretty=500, syota_ms=[1.0], tallennus="x"))
    tarkista("tilasto_otos: vain kertyvat luvut (puuttuvat nollana)", set(otos) == {"analyysia_odotettu_s", "kirjoitus_odotus_s", "purku_odotus_s", "piirto_s", "piirto_cpu_s", "luku_s", "syota_s", "syota_cpu_s",
                                                                                   "analysoitu", "piirretty", "kirj_s", "kirj_cpu_s", "kirj_n"} and otos["piirretty"] == 500.0 and otos["kirj_n"] == 0.0)
    nyt = dict(analyysia_odotettu_s=1.5, kirjoitus_odotus_s=14.2, purku_odotus_s=0.5, piirto_s=3.0, piirto_cpu_s=1.2, luku_s=0.75, syota_s=8.0, syota_cpu_s=3.0, analysoitu=1500, piirretty=600,
               kirj_s=9.0, kirj_cpu_s=3.0, kirj_n=600)
    alku = dict(analyysia_odotettu_s=1.0, kirjoitus_odotus_s=2.0, purku_odotus_s=0.5, piirto_s=1.8, piirto_cpu_s=0.6, luku_s=0.25, syota_s=2.0, syota_cpu_s=1.0, analysoitu=1000, piirretty=400,
                kirj_s=3.0, kirj_cpu_s=1.0, kirj_n=400)
    rivi = nl.viive_tilarivi(95.0, 4.2, nyt, nl.tilasto_otos(alku), (30, 90), 28.0, "kone 97 % kaytossa (8 loogista ydinta), paaprosessi 2.4 ydinta")
    tarkista("tilarivi: ajon aika, myohastyminen ja erotus edelliseen otokseen (odotukset, jono, ruudun ajat seinakellolla ja CPU:lla, tallennussaie, koneen kuorma)",
             "[    95 s]" in rivi and "kuva 4.2 s myohassa" in rivi and "tallennusjonoa odotettu 12.2 s (jono 30/90)" in rivi and "analyysia odotettu 0.5 s" in rivi and "lahteen lukua odotettu 0.5 s (esilatauspuskuri 28 s)" in rivi
             and "piirto 6.0 ms (CPU 3.0)" in rivi and "analyysi 12.0 ms (CPU 4.0)" in rivi and "syotto kooderille 30.0 ms/ruutu (CPU 10.0)" in rivi and "kone 97 % kaytossa" in rivi, rivi)
    tarkista("tilarivi: ilman tallennusta ja esilatauspuskuria ei jonoa eika puskuria eika tallennussaiettta",
             "(jono" not in nl.viive_tilarivi(10.0, 1.5, nyt, nl.tilasto_otos(nyt)) and "esilatauspuskuri" not in nl.viive_tilarivi(10.0, 1.5, nyt, nl.tilasto_otos(nyt)) and "tallennussaie" not in nl.viive_tilarivi(10.0, 1.5, nyt, nl.tilasto_otos(nyt)))
    k = nl.KoneenKuorma()
    sum(i * i for i in range(2_000_000))                                           # (kuormaa, jotta mitattavaa on)
    teksti = k.erittely()
    tarkista("KoneenKuorma: koneen kuorma (jos saatavilla) ja paaprosessin ytimet", "paaprosessi" in teksti and ("kone " in teksti or nl.KoneenKuorma._lue_kone() is None), teksti)
    lue = nl.KoneenKuorma._lue_kone()
    tarkista("KoneenKuorma._lue_kone: (kuormitettu <= yhteensa) tai None", lue is None or (0 <= lue[0] <= lue[1] and lue[1] > 0), str(lue))


def testaa_piirto_nopeutukset():
    print("piirto: peittavan laatikon cv2.copyTo = np.copyto, kuvaan rajatut viivasegmentit valimuistissa (sama kuva kuin ennen, koon vaihtuessa lasketaan uudelleen)")
    import types
    import cv2
    import netti_piirto as npi
    rng = np.random.default_rng(5)
    pohja = rng.integers(0, 256, (400, 600, 3), dtype=np.uint8)
    kuva = rng.integers(0, 256, (40, 100, 3), dtype=np.uint8)
    maski = rng.random((40, 100)) > 0.7
    a = pohja.copy()
    npi.Piirtaja._laatikko(a, kuva, maski, (30, 20))
    b = pohja.copy()
    roi = b[20:60, 30:130]
    cv2.addWeighted(kuva, 0.72, roi, 0.28, 0, roi)
    np.copyto(roi, kuva, where=maski[:, :, None])
    tarkista("laatikko: sama kuva kuin np.copyto-toteutuksella", np.array_equal(a, b))
    c = pohja.copy()
    npi.Piirtaja._laatikko(c, kuva, maski, (560, 20))
    tarkista("laatikko kuvan ulkopuolella: kuva ei muutu", np.array_equal(c, pohja))
    pts = np.array([[-50.0, 10.0], [20.0, 30.0], [700.0, 40.0], [300.0, 500.0], [310.0, 520.0]])
    segs = npi._leikatut_segmentit(pts, 400, 600)
    tarkista("segmentit rajataan kuvaan (kaikki paat kuvassa), kokonaan ulkona oleva pois", len(segs) == 3 and all((0 <= q[:, 0]).all() and (q[:, 0] <= 599).all() and (0 <= q[:, 1]).all() and (q[:, 1] <= 399).all() for q in segs), str(len(segs)))
    tarkista("katkoviiva: joka toinen segmentti", len(npi._leikatut_segmentit(pts, 400, 600, katkoviiva=True)) == 2)
    x = pohja.copy()
    npi._viiva_kuvaan(x, pts, npi.VARI_LIUKU, 3)
    y = pohja.copy()
    npi._piirra_segmentit(y, segs, npi.VARI_LIUKU, 3)
    tarkista("_viiva_kuvaan = rajaus + piirto", np.array_equal(x, y) and not np.array_equal(x, pohja))

    p = npi.Piirtaja({"vasen": object(), "oikea": object()}, fps=30.0)
    laskuri = []
    data = dict(pts=np.array([[1100.0, 300.0], [1120.0, 700.0]]), pts2=np.array([[1160.0, 300.0], [1180.0, 700.0]]), XT_liuku=10.0, XT_irr=-5.0, alustava=True, uv_liuku=(1140.0, 420.0), uv_irr=(1300.0, 450.0))
    p._viivat_data = lambda h, kauko: data
    vanha = npi._leikatut_segmentit
    npi._leikatut_segmentit = lambda *a, **k: laskuri.append(a[1:3]) or vanha(*a, **k)
    try:
        h = types.SimpleNamespace(viivat=dict(x=1), puoli="vasen")
        kuvat = []
        for _ in range(3):
            img = np.zeros((1080, 1920, 3), np.uint8)
            p._viivat(img, h)
            kuvat.append(img)
        tarkista("rajatut segmentit lasketaan kerran (kaksi viivaa), ei joka ruudulle", len(laskuri) == 2, str(laskuri))
        tarkista("valimuistista piirretty kuva on sama joka ruudulla", np.array_equal(kuvat[0], kuvat[1]) and np.array_equal(kuvat[1], kuvat[2]) and int(kuvat[0].max()) > 0)
        img = np.zeros((900, 1600, 3), np.uint8)
        p._viivat(img, h)
        tarkista("kuvan koon vaihtuessa segmentit lasketaan uudelleen", len(laskuri) == 4 and laskuri[-1] == (900, 1600))
        data["alustava"] = False
        data["segmentit_koko"] = None
        img = np.zeros((1080, 1920, 3), np.uint8)
        p._viivat(img, h)
        tarkista("katkoviiva (alustava) ja yhtenainen viiva eroavat", int((img[500, 1150:1210] != 0).any(axis=1).sum()) >= int((kuvat[0][500, 1150:1210] != 0).any(axis=1).sum()))
    finally:
        npi._leikatut_segmentit = vanha


def testaa_kiri():
    print("kiri: analyysi etenee ilman tahdistusta, kuva 1x tasaisesti paitsi kun esilatauspuskurissa >= 10 s (jaljessa tai nauhoitus); kuva odottaa lopullisia viivoja")
    import types
    import netti_live as nl
    import netti_seuranta as ns
    fps = 30.0
    k = nl.KuvanAikataulu(fps, 10.0)
    tarkista("kiri_sallittu: puskuri >= raja tai lahde loppui", k.kiri_sallittu(10.0) and k.kiri_sallittu(25.0) and k.kiri_sallittu(0.0, loppu=True))
    tarkista("kiri_sallittu: ei kun puskuri alle rajan tai raja 0 (pois)", not k.kiri_sallittu(9.9) and not nl.KuvanAikataulu(fps, 0.0).kiri_sallittu(30.0))
    k.kiri = True
    tarkista("kiri_sallittu: hystereesi (kiri jatkuu 1 s rajan alle, ettei tila vaihtele rajalla)", k.kiri_sallittu(9.1) and not k.kiri_sallittu(8.9))

    k = nl.KuvanAikataulu(fps, 10.0)
    e0, kiri0 = k.aika(100, 50.0, 3.0, 60.0)
    e1, kiri1 = k.aika(130, 50.5, 3.0, 60.0)
    tarkista("aikataulu: puskuri alle rajan -> kuva 1x: ensimmaisen ruudun aika = annettu (jonoon tulo + viive), seuraavat 1/fps valein", e0 == 60.0 and abs(e1 - 61.0) < 1e-9 and not kiri0 and not kiri1)
    e, kiri = k.aika(131, 50.6, 12.0, 60.0)
    tarkista("aikataulu: puskuri >= raja -> kiri: ruutu nyt (ei aikataulua)", e == 50.6 and kiri)
    e, kiri = k.aika(160, 55.0, 12.0, 60.0)
    tarkista("aikataulu: kiri jatkuu niin kauan kuin puskuri riittaa", e == 55.0 and kiri)
    e, kiri = k.aika(200, 56.0, 8.0, 60.0)
    tarkista("aikataulu: kiri paattyy -> 1x jatkuu tasta: ruutu nyt, seuraava 1/fps myohemmin (ei odotusta aiemmasta ankkurista)", e == 56.0 and not kiri and abs(k.aika(201, 56.1, 8.0, 60.0)[0] - (56.0 + 1 / 30)) < 1e-9)
    e, kiri = k.aika(230, 100.0, 8.0, 60.0)
    tarkista("aikataulu: myohassa oleva kuva (aikataulu mennyt) -> aika menneisyydessa, naytetaan heti", e < 100.0 and not kiri)
    e, kiri = k.aika(231, 100.0, 0.0, 60.0, loppu=True)
    tarkista("aikataulu: lahde loppui -> kiri vaikka puskuri tyhja (nauhoitus ajetaan nopeasti loppuun)", e == 100.0 and kiri)

    # reaaliaika-este (selaimessa on lisaviive): kiri estetty, kuva 1x; kirin paattyessa 1x jatkuu tasta, eika aika hyppaa
    k = nl.KuvanAikataulu(fps, 10.0)
    e0, kiri0 = k.aika(100, 50.0, 3.0, 60.0)
    e, kiri = k.aika(130, 50.5, 12.0, 60.0, reaaliaika=True)
    tarkista("reaaliaika-este: puskuri >= raja, mutta kiri estetty -> kuva 1x ankkurista (ei heti)", not kiri and abs(e - (60.0 + 30 / 30)) < 1e-9, f"{e}, kiri {kiri}")
    e, kiri = k.aika(131, 50.6, 12.0, 60.0, loppu=True, reaaliaika=True)
    tarkista("reaaliaika-este: lahteen loppuminen ei vapauta kiria (loppu toistetaan 1x)", not kiri and abs(e - (60.0 + 31 / 30)) < 1e-9)
    e, kiri = k.aika(132, 50.7, 12.0, 60.0)
    tarkista("reaaliaika-este poistuu -> kiri sallittu taas (puskuri >= raja)", kiri and e == 50.7)
    e, kiri = k.aika(133, 50.8, 12.0, 60.0, reaaliaika=True)
    tarkista("kiri -> reaaliaika-este: 1x jatkuu tasta (ankkuri siirtyy, ruutu nyt, seuraava 1/fps myohemmin)", not kiri and e == 50.8 and abs(k.aika(134, 50.85, 12.0, 60.0, reaaliaika=True)[0] - (50.8 + 1 / 30)) < 1e-9)

    def simuloi(lukunopeus, analyysin_kustannus_s, kuvan_kustannus_s, kesto_s=240.0, raja=10.0, puskuri_max=30.0, etumatka_ruutua=300, reaaliaika=False):
        """Esilatauspuskurin, analyysin ja kuvan simulaatio (aika-askel 1 ms): lukija lisaa puskuriin lukunopeus x reaaliaika (enintaan puskuri_max s); analyysi ei ole tahdistettu, vaan ottaa ruudun puskurista
        heti kun dataa on, mutta ei ole kuvaa edella enempaa kuin D + etumatka_ruutua (vastapaine); kuva noudattaa KuvanAikataulua ja lahtoehtoa 'analyysi on edennyt D = 300 ruutua ruudun ohi'.
        Palauttaa (kuvan keskinopeus, kirissa naytettyjen ruutujen osuus, suurin etumatka, 1x-vaiheiden ruutuvalien suhteellinen vaihtelu)."""
        aikataulu = nl.KuvanAikataulu(fps, raja)
        puskuri, f_a, f_k, t_a, t_k, nyt = 0.0, 0, 0, 0.0, 0.0, 0.0
        kiri_ruutuja, max_etu, valit, viim = 0, 0, [], None
        dt = 0.001
        while nyt < kesto_s:
            puskuri = min(puskuri_max, puskuri + lukunopeus * dt)
            if t_a <= nyt and puskuri >= 1 / fps and f_a - f_k < 300 + etumatka_ruutua:
                puskuri -= 1 / fps
                f_a += 1
                t_a = nyt + analyysin_kustannus_s
            max_etu = max(max_etu, f_a - f_k)
            if t_k <= nyt and f_a >= f_k + 300 - 3 + 3:
                erapaiva, kiri = aikataulu.aika(f_k, nyt, puskuri, 10.0, reaaliaika=reaaliaika)
                if erapaiva <= nyt:
                    kiri_ruutuja += kiri
                    if not kiri and viim is not None:
                        valit.append(nyt - viim)
                    viim = None if kiri else nyt
                    f_k += 1
                    t_k = nyt + kuvan_kustannus_s
            nyt += dt
        vaihtelu = (max(valit) - min(valit)) / (sum(valit) / len(valit)) if valit else 0.0
        return f_k / fps / nyt, kiri_ruutuja / max(f_k, 1), max_etu, vaihtelu
    nopeus, osuus, etu, vaihtelu = simuloi(3.0, 0.004, 0.005)
    tarkista("kirisimulaatio: lukija 3x on pullonkaula (kone nopea) -> kuva etenee lukijan nopeudella (~3x), etumatka pysyy rajassa, kuva kiri ja 1x vuorotellen", 2.4 <= nopeus <= 3.1 and etu <= 600 and 0.0 < osuus < 1.0, f"{nopeus:.2f}x, kiria {100 * osuus:.0f} %, suurin etumatka {etu}")
    nopeus, osuus, etu, vaihtelu = simuloi(3.0, 0.020, 0.005)
    tarkista("kirisimulaatio: analyysi (1,67x) on pullonkaula -> puskuri tayttyy, kuva kiria jatkuvasti analyysin nopeudella", 1.4 <= nopeus <= 1.75 and osuus > 0.9 and etu <= 600, f"{nopeus:.2f}x, kiria {100 * osuus:.0f} %")
    nopeus, osuus, etu, vaihtelu = simuloi(1.0, 0.004, 0.005)
    tarkista("kirisimulaatio: lukija 1x -> kuva 1x tasaisesti (ei kiria), vaikka analyysi on nopea", 0.93 <= nopeus <= 1.03 and osuus < 0.05 and vaihtelu < 0.2, f"{nopeus:.2f}x, kiria {100 * osuus:.0f} %, vaihtelu {vaihtelu:.2f}")
    nopeus, osuus, etu, vaihtelu = simuloi(3.0, 0.004, 0.005, raja=0.0)
    tarkista("kirisimulaatio: --kiri 0 -> kuva aina 1x (analyysi saa silti olla kuvaa edella etumatkan verran)", 0.93 <= nopeus <= 1.03 and osuus == 0.0 and etu <= 600, f"{nopeus:.2f}x, suurin etumatka {etu}")
    nopeus, osuus, etu, vaihtelu = simuloi(3.0, 0.004, 0.005, raja=0.1)
    tarkista("kirisimulaatio: pieni raja (0,1 s) -> kuva kiria melkein aina (nauhoituksen nopea lapiajo)", nopeus > 2.4 and osuus > 0.7, f"{nopeus:.2f}x, kiria {100 * osuus:.0f} %")
    nopeus, osuus, etu, vaihtelu = simuloi(3.0, 0.004, 0.005, reaaliaika=True)
    tarkista("kirisimulaatio: selaimen lisaviive (reaaliaika-este) -> kuva 1x tasaisesti ja analyysi vastapaineessa kuvaa, vaikka lukija on 3x", 0.93 <= nopeus <= 1.03 and osuus == 0.0 and etu <= 600 and vaihtelu < 0.2, f"{nopeus:.2f}x, kiria {100 * osuus:.0f} %, etumatka {etu}, vaihtelu {vaihtelu:.2f}")
    nopeus, osuus, etu, vaihtelu = simuloi(3.0, 0.020, 0.005, reaaliaika=True)
    tarkista("kirisimulaatio: reaaliaika-este estaa kirin myos kun analyysi on pullonkaula (1,67x): kuva 1x", 0.93 <= nopeus <= 1.03 and osuus == 0.0, f"{nopeus:.2f}x, kiria {100 * osuus:.0f} %")

    import netti_piirto as npi

    class KelloAn:
        heitot = [types.SimpleNamespace(f_alku=900, f_loppu=None)]

        @staticmethod
        def kello_nyt(f):
            return dict(yht={}, kay=None, juokseva_s=None, viim=None, viim_aika_s=None)
    kutsut = []
    pz = npi.Piirtaja(None, fps=30.0)
    pz._kello = lambda ruutu, kt: kutsut.append(1)
    pz._viivat = pz._pisteet = pz._paneeli = lambda *a, **k: None
    kuva = np.zeros((1080, 1920, 3), np.uint8)
    pz.piirra(kuva, 100, KelloAn())
    tarkista("kellolaatikko piirtyy vasta kun ensimmainen heitto on alkanut kuvan ajassa (ei analyysin etenemisen mukaan: kuva sama kirissa ja 1x-ajossa)", not kutsut)
    pz.piirra(kuva, 900, KelloAn())
    tarkista("kellolaatikko piirtyy heiton lahdosta alkaen", len(kutsut) == 1)

    def heitto(f_alku, lopullinen, valmis):
        return types.SimpleNamespace(f_alku=f_alku, lopullinen=lopullinen, viivat_lopullinen=valmis)
    an = types.SimpleNamespace(heitot=[heitto(100, True, True), heitto(900, True, False)])
    tarkista("viivat_kesken: heiton lopullinen estimaatti pyydetty mutta ei valmis -> ruudut sen lahdosta alkaen odottavat", ns.Analyysi.viivat_kesken(an, 900) and ns.Analyysi.viivat_kesken(an, 1200))
    tarkista("viivat_kesken: aiemmat ruudut ja valmiit estimaatit eivat odota", not ns.Analyysi.viivat_kesken(an, 899) and not ns.Analyysi.viivat_kesken(an, 100))
    an = types.SimpleNamespace(heitot=[heitto(500, False, False), heitto(None, True, False)])
    tarkista("viivat_kesken: kesken oleva heitto (lopullista ei viela pyydetty) tai ilman lahtoruutua ei estä", not ns.Analyysi.viivat_kesken(an, 5000))


def testaa_saiekuorma():
    print("saiekohtainen prosessorinkaytto (SaieKuorma), OpenCV-rinnakkaisuuden raportti ja dekoodaussaikeet")
    import inspect
    import tempfile
    import threading
    import time
    import cv2
    import netti_live as nl
    S = nl.SaieKuorma
    tarkista("ryhma: paasaie, pooli-saikeet yhteen, Pythonin oletusnimi -> kohde, oma nimi sellaisenaan",
             [S.ryhma(n) for n in ("MainThread", "puskuri-pakkaus_0", "puskuri-pakkaus_1", "Thread-7 (_silmukka)", "analyysi", "esilataus-purku")]
             == ["paasaie", "puskuri-pakkaus", "puskuri-pakkaus", "_silmukka", "analyysi", "esilataus-purku"])
    vanha = {"analyysi": (10.0, 1), "natiivit": (4.0, 20)}
    nyt = {"analyysi": (20.0, 1), "piirto": (13.0, 1), "natiivit": (34.0, 23), "pieni": (0.2, 1)}
    teksti = S.teksti(nyt, vanha, 10.0)
    tarkista("teksti: ytimet suuruusjarjestyksessa (cpu-ero / seinakello), natiivien saiemaara, alle 0.05 pois",
             teksti == "natiivit 3.0 (23 saietta), piirto 1.3, analyysi 1.0", teksti)
    tarkista("natiivit_ydinta: natiivien ero / seinakello, 0 jos ei natiiveja tai ei kestoa", abs(S.natiivit_ydinta(nyt, vanha, 10.0) - 3.0) < 1e-9 and S.natiivit_ydinta({}, vanha, 10.0) == 0.0 and S.natiivit_ydinta(nyt, vanha, 0.0) == 0.0)
    tarkista("teksti: kesto 0 -> tyhja", S.teksti(nyt, vanha, 0.0) == "")
    kentat = [k for k, _ in S._saie_rakenne()._fields_]
    tarkista("Windowsin THREADENTRY32: kentat jarjestyksessa" + (" ja koko 28 tavua" if os.name == "nt" else " (koko tarkistetaan vain Windowsissa)"),
             kentat == ["dwSize", "cntUsage", "th32ThreadID", "th32OwnerProcessID", "tpBasePri", "tpDeltaPri", "dwFlags"] and (os.name != "nt" or __import__("ctypes").sizeof(S._saie_rakenne()) == 28), str(kentat))
    import struct

    def nt_prosessi(pid, saikeet, seuraava_ylim=None):
        """Synteettinen SYSTEM_PROCESS_INFORMATION (x64): 0x100 tavua + 0x50 tavua per saie."""
        koko = 0x100 + 0x50 * len(saikeet)
        b = bytearray(koko)
        struct.pack_into("<II", b, 0, koko if seuraava_ylim is None else seuraava_ylim, len(saikeet))
        struct.pack_into("<Q", b, 0x50, pid)
        for i, (tid, ydin_s, kayttaja_s) in enumerate(saikeet):
            o = 0x100 + 0x50 * i
            struct.pack_into("<qq", b, o, int(ydin_s * 1e7), int(kayttaja_s * 1e7))
            struct.pack_into("<QQ", b, o + 0x28, pid, tid)
        return b

    muu, oma = nt_prosessi(4321, [(11, 1.0, 1.0), (12, 0.5, 0.5)]), nt_prosessi(os.getpid(), [(21, 1.5, 0.5), (22, 0.25, 0.0), (23, 0.0, 0.0)], 0)
    nt = S._pura_nt(bytes(muu) + bytes(oma), os.getpid())
    tarkista("Windowsin NtQuerySystemInformation-puru (synteettinen puskuri): oman prosessin saikeet ja ajat (ydin + kayttaja, 100 ns)", nt == {21: 2.0, 22: 0.25, 23: 0.0}, str(nt))
    viimeinen = nt_prosessi(4321, [(11, 1.0, 1.0)], 0)
    virheet = 0
    for huono in (bytes(viimeinen), bytes(muu), bytes(muu) + bytes(nt_prosessi(os.getpid(), [(21, -1.0, 0.0)], 0)), bytes(muu) + bytes(nt_prosessi(os.getpid(), [], 0))):
        try:
            S._pura_nt(huono, os.getpid())
        except OSError:
            virheet += 1
    tarkista("NT-puru: puuttuva prosessi, katkennut puskuri, negatiivinen aika ja tyhja saielista -> OSError (lukijaa ei oteta kayttoon)", virheet == 4, str(virheet))
    sk = S(vali_s=0.2)
    try:
        if not sk.kaytossa:
            print("  (saiekohtaista mittausta ei ole tassa kayttojarjestelmassa: ohitetaan mittaustestit)")
        else:
            lopeta = threading.Event()

            def kuormitus():
                x = 0
                while not lopeta.is_set():
                    x += 1
            _, ennen = sk.otos(tuore=True)
            t0 = time.time()
            kuormittaja = threading.Thread(target=kuormitus, name="kuormittaja_3", daemon=True)
            kuormittaja.start()
            time.sleep(0.8)
            k = nl.KoneenKuorma(sk)
            time.sleep(0.4)
            raportti = k.erittely()
            for _ in range(15):                    # erittely lukee taustasaikeen viimeisimman otoksen: kuormitetussa testiajossa se paivittyy hitaammin, joten odotetaan uutta otosta (enintaan 3 s)
                if "kuormittaja" in raportti:
                    break
                time.sleep(0.2)
                raportti = k.erittely()
            _, kesken = sk.otos(tuore=True)
            tarkista("otos: oma saie nimellaan (pooli-numero pois) ja prosessoriaika kertyy", "kuormittaja" in kesken and kesken["kuormittaja"][0] - ennen.get("kuormittaja", (0.0, 0))[0] > 0.2 and kesken["kuormittaja"][1] == 1, str(kesken.get("kuormittaja")))
            tarkista("otos: paasaie ja natiivit saikeet mukana", "paasaie" in kesken and kesken["paasaie"][1] == 1, str(sorted(kesken)))
            tarkista("KoneenKuorma: paaprosessin ytimet saiejaotteluna", "paaprosessi" in raportti and "kuormittaja" in raportti and "(" in raportti, raportti)
            lopeta.set()
            kuormittaja.join()
            time.sleep(0.5)
            _, jalkeen = sk.otos(tuore=True)
            tarkista("lopetetun saikeen aika sailyy (viimeisin luku), saie ei ole enaa elossa", jalkeen["kuormittaja"][0] >= kesken["kuormittaja"][0] - 1e-9 and jalkeen["kuormittaja"][1] == 0, str(jalkeen.get("kuormittaja")))
            tarkista("taustasaie paivittaa mittausta itse", any(t.name == "saikeiden-mittaus" and t.is_alive() for t in threading.enumerate()))
            tarkista("yhteensa-aika on jarkeva: ryhmien summa ei ylita prosessin aikaa", sum(c for c, _ in jalkeen.values()) <= time.process_time() + 0.5, f"{sum(c for c, _ in jalkeen.values()):.2f} s vs {time.process_time():.2f} s")
    finally:
        sk.sulje()
    tarkista("sulje(): taustasaie loppuu", not any(t.name == "saikeiden-mittaus" and t.is_alive() for t in threading.enumerate()) or not sk.kaytossa)
    tarkista("KoneenKuorma ilman SaieKuormaa: ei saiejaottelua (vanha muoto)", "(" not in nl.KoneenKuorma().erittely().split("paaprosessi")[-1])
    import subprocess
    import types
    tarkista("prosessin_cpu_s: oma prosessi vastaa process_time():a (+-0.5 s)", abs((nl.prosessin_cpu_s(os.getpid()) or -9.0) - time.process_time()) < 0.5, f"{nl.prosessin_cpu_s(os.getpid())} vs {time.process_time():.2f}")
    tarkista("prosessin_cpu_s: olematon prosessi -> None", nl.prosessin_cpu_s(2 ** 22 + 12345) is None)
    lapsi = subprocess.Popen([sys.executable, "-c", "import time\nt = time.time()\nwhile time.time() - t < 30:\n    pass"])
    try:
        tk = nl.TyoprosessiKuorma([("B-sovitus", lapsi.pid), ("B-sovitus", lapsi.pid), ("kuollut", 2 ** 22 + 12345)])
        time.sleep(0.6)
        ydinta, yht = tk.ydinta()
        teksti = tk.teksti()
        tarkista("TyoprosessiKuorma: prosessin ytimet rooleittain luonnista (kuollut prosessi ohitetaan)", set(ydinta) == {"B-sovitus"} and ydinta["B-sovitus"][1] == 2 and 1.0 < yht < 3.0 and teksti.startswith("muut prosessit ") and "B-sovitus" in teksti and "(2 kpl)" in teksti and "kuollut" not in teksti, teksti)
        tarkista("TyoprosessiKuorma: ei prosesseja -> tyhja teksti", nl.TyoprosessiKuorma([]).teksti() == "")
    finally:
        lapsi.kill()
        lapsi.wait()
    an = ns.Analyysi.__new__(ns.Analyysi)
    an.pool, an.est_pool = types.SimpleNamespace(_processes={1: types.SimpleNamespace(pid=11), 2: types.SimpleNamespace(pid=12)}), types.SimpleNamespace(_processes={3: types.SimpleNamespace(pid=13)})
    an.kierto_pool, an.kauko_pool, an.merkki_pool = None, types.SimpleNamespace(_processes=None), types.SimpleNamespace()
    tarkista("Analyysi.tyoprosessit: (rooli, pid) elossa olevista tyoprosesseista, puuttuva / suljettu pooli ohitetaan",
             sorted(an.tyoprosessit()) == [("B-sovitus", 11), ("B-sovitus", 12), ("viivaestimaatti", 13)], str(an.tyoprosessit()))
    rinn = nl.opencv_rinnakkaisuus()
    tarkista("opencv_rinnakkaisuus: versio, toteutus ja saiemaara", rinn.startswith("OpenCV ") and "rinnakkaisuus " in rinn and rinn.rstrip().endswith("saietta paaprosessissa"), rinn)
    lahde = inspect.getsource(nl.main)
    tarkista("--cv-saikeet asettaa OpenCV:n saiemaaran paaprosessissa ja --dekoodaus-saikeet menee lahteelle",
             "--cv-saikeet" in lahde and "cv_saikeet_valinta(a.cv_saikeet" in lahde and "cv2.setNumThreads(cv_saikeet)" in lahde and "--dekoodaus-saikeet" in lahde and "dekoodaus_saikeet=a.dekoodaus_saikeet" in lahde)
    tarkista("--dekoodaus-saikeet: reaaliaikaajossa oletus DEKOODAUS_SAIKEET_REAALIAIKA (1: vahiten prosessoria), --nopea-ajossa FFmpegin oma, 0 = FFmpegin oma",
             nl.DEKOODAUS_SAIKEET_REAALIAIKA == 1 and "None if sim else DEKOODAUS_SAIKEET_REAALIAIKA" in lahde and "a.dekoodaus_saikeet <= 0" in lahde)
    cv = nl.cv_saikeet_valinta
    tarkista("cv_saikeet_valinta: reaaliaikaajossa oletus 1 (monta Python-saiettaa kutsuu OpenCV:ta rinnakkain), simulaatiossa OpenCV:n oma, pyydetty voittaa, negatiivinen = OpenCV:n oma",
             cv(None, False)[0] == nl.CV_SAIKEET_OLETUS == 1 and cv(None, True)[0] is None and cv(3, False)[0] == 3 and cv(0, True)[0] == 0 and cv(-1, False)[0] is None and cv(2, True)[0] == 2,
             str([cv(None, False), cv(None, True), cv(3, False), cv(-1, False)]))
    polku = os.path.join(tempfile.mkdtemp(), "dekoodaus.avi")
    kirj = cv2.VideoWriter(polku, cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
    for i in range(12):
        kirj.write(np.full((48, 64, 3), 30 + 5 * i, np.uint8))
    kirj.release()
    for n in (None, 1, 2):
        ls = nl.Lahde(tiedosto=polku, dekoodaus_saikeet=n)
        ok, kuva = ls.cap.read()
        tarkista(f"Lahde: dekoodaus_saikeet={n} -> video aukeaa ja ruutu luetaan (tarvittaessa oletuksilla)", ls.cap.isOpened() and ok and kuva.shape[:2] == (48, 64) and abs(ls.fps - 10.0) < 0.5, f"{ok}, fps {ls.fps}")
        ls.cap.release()


def testaa_mittaa_nopeus_lahde():
    print("tools/mittaa_nopeus.py: virran alkuun siirtyminen (haku tai ruutujen ohitus) ja lahteen valinta")
    import contextlib
    import io
    import tempfile
    import cv2
    import mittaa_nopeus as mn
    fps, n = 10.0, 100
    polku = os.path.join(tempfile.mkdtemp(), "koodattu.avi")
    kirj = cv2.VideoWriter(polku, cv2.VideoWriter_fourcc(*"MJPG"), fps, (64, 48))
    for i in range(n):
        kirj.write(np.full((48, 64, 3), 20 + 2 * i, np.uint8))                  # ruudun jarjestysnumero harmaasavynä
    kirj.release()
    cap = cv2.VideoCapture(polku)
    viestit = []
    kohta = mn.siirry(cap, 5.0, fps, tulosta=viestit.append)
    ok, kuva = cap.read()
    numero = (float(kuva.mean()) - 20.0) / 2.0 if ok else None
    tarkista("siirry: virta, jossa haku toimii -> luku jatkuu tavoitekohdasta, ei ohiteta lukemalla", abs(kohta - 50) <= fps and numero is not None and abs(numero - 50) <= 3 and not viestit, f"kohta {kohta}, ruutu {numero}")
    cap.release()

    class EiHakua:
        """Virta, joka ei salli hakua: set ei tee mitaan, grab lukee eteenpain."""
        def __init__(self, ruutuja):
            self.kohta, self.ruutuja = 0, ruutuja

        def set(self, *_):
            return False

        def get(self, *_):
            return float(self.kohta)

        def grab(self):
            if self.kohta >= self.ruutuja:
                return False
            self.kohta += 1
            return True

    class Ylihyppy(EiHakua):
        def set(self, tunnus, arvo):
            self.kohta = int(arvo) + 40
            return True

    c, viestit = EiHakua(100), []
    kohta = mn.siirry(c, 5.0, fps, tulosta=viestit.append)
    tarkista("siirry: virta ilman hakua -> ruudut luetaan ohi (50 ruutua) ja siita kerrotaan", kohta == 50 and c.kohta == 50 and any("ohitetaan" in v for v in viestit), f"kohta {kohta}")
    c = EiHakua(30)
    tarkista("siirry: virta loppuu ennen tavoitetta -> palautetaan ohitettujen maara", mn.siirry(c, 5.0, fps, tulosta=lambda *_: None) == 30 and c.kohta == 30 and mn.ohita_ruudut(EiHakua(7), 20) == 7)
    c, viestit = Ylihyppy(200), []
    kohta = mn.siirry(c, 5.0, fps, tulosta=viestit.append)
    tarkista("siirry: haku meni yli -> ei lueta taaksepain, ilmoitetaan", kohta == 90 and c.kohta == 90 and any("yli" in v for v in viestit), f"kohta {kohta}")
    c = EiHakua(10)
    tarkista("siirry: alku 0 -> ei hakua eika ohitusta", mn.siirry(c, 0.0, fps) == 0 and c.kohta == 0)

    vanha = sys.argv
    try:
        for argv in ([], ["a.mp4", "--url", "http://x"], ["--youtube", "abc", "--url", "http://x"], ["a.mp4", "--alku", "10", "--loppu", "5"]):
            sys.argv = ["mittaa_nopeus.py"] + argv
            try:
                with contextlib.redirect_stderr(io.StringIO()):
                    mn.main()
                koodi = None
            except SystemExit as e:
                koodi = e.code
            tarkista(f"lahteen ja jakson tarkistus: {' '.join(argv) or '(ei lahdetta)'} -> kayttovirhe", koodi == 2, f"poistumiskoodi {koodi}")
    finally:
        sys.argv = vanha


def testaa_kierre_leikkeet():
    print("kierteen opetusdata: topdown-leike, homografia ja valinta (tools/kierre_leikkeet.py)")
    import cv2
    import kierre_leikkeet as kl
    import netti_geom as ng
    G = ng.Geometria(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tulokset_nettivideo3"))

    def ero(a, b):
        return abs((a - b + 90.0) % 180.0 - 90.0)
    for puoli in ("vasen", "oikea"):
        P = G[puoli]
        X, Y = -60.0, 600.0
        sg = kl.suunta_merkit(P, X, Y, kl.BAR_Z_CM)
        tarkista(f"{puoli}: topdown-ruudukon suunta loytyy (kamera akselien suuntainen)", sg is not None and abs(sg[0]) == 1 and abs(sg[1]) == 1, str(sg))
        sx, sy = sg
        mx, my, A, N = kl.topdown_kartat(P, X, Y)
        c = (N - 1) / 2.0
        keski = np.array([mx[int(c), int(c)] + mx[int(c) + 1, int(c)] + mx[int(c), int(c) + 1] + mx[int(c) + 1, int(c) + 1],
                          my[int(c), int(c)] + my[int(c) + 1, int(c)] + my[int(c), int(c) + 1] + my[int(c) + 1, int(c) + 1]]) / 4.0
        tarkista(f"{puoli}: leikkeen keskipiste on palkin tason piste (X, Y, z)", np.hypot(*(keski - P.maa_kuvaan([X], [Y], kl.BAR_Z_CM)[0])) < 0.05, str(keski))
        h_, w_ = P.y0 + P.h, P.x0 + P.w
        puutteet = []
        uc, vc = P.maa_kuvaan([X], [Y], kl.BAR_Z_CM)[0]
        gx, gy = np.meshgrid(np.arange(int(uc) - 90, int(uc) + 90), np.arange(int(vc) - 90, int(vc) + 90))
        for th in (20.0, 75.0, 125.0):
            kate = np.zeros(gx.shape)                                            # palkki maan tasolla (12 x 1,6 cm), peitto 4 x 4 aliruudulla / pikseli
            for ox in (0.125, 0.375, 0.625, 0.875):
                for oy in (0.125, 0.375, 0.625, 0.875):
                    Xg, Yg = P.kuva_maahan((gx + ox - 0.5).ravel(), (gy + oy - 0.5).ravel(), kl.BAR_Z_CM)
                    dx, dy = Xg - X, Yg - Y
                    ct, st = np.cos(np.radians(th)), np.sin(np.radians(th))
                    kate += ((np.abs(dx * ct + dy * st) < 6.0) & (np.abs(-dx * st + dy * ct) < 0.8)).reshape(gx.shape) / 16.0
            fr = np.zeros((h_, w_, 3), np.uint8)
            fr[gy, gx] = (255 * kate)[..., None].astype(np.uint8)
            td, A = kl.topdown_leike(fr, P, X, Y)
            ys, xs = np.nonzero(td[..., 0] > 100)
            vx, vy, _, _ = cv2.fitLine(np.column_stack([xs, ys]).astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
            odotus = np.degrees(np.arctan2(-sy * np.sin(np.radians(th)), sx * np.cos(np.radians(th)))) % 180.0      # kulma kuvassa vastapaivaan (0 = oikealle)
            mitattu = np.degrees(np.arctan2(-vy, vx)) % 180.0
            puutteet.append(round(float(ero(mitattu, odotus)), 2))
        tarkista(f"{puoli}: maan tason palkki (20, 75, 125 astetta) nakyy topdown-leikkeessa samassa kulmassa (kuvassa vastapaivaan)", max(puutteet) < 1.5, f"virheet {puutteet} astetta")
        raa_x0, raa_y0 = 604, 742
        H, hv = kl.homografia_td_raaka(P, X, Y, raa_x0, raa_y0)
        pts = np.array([[30.0, 50.0], [80.0, 60.0], [55.0, 20.0]])
        suora = np.column_stack([(mx[pts[:, 1].astype(int), pts[:, 0].astype(int)] - raa_x0 + 0.5) * kl.RAW_SKAALA - 0.5, (my[pts[:, 1].astype(int), pts[:, 0].astype(int)] - raa_y0 + 0.5) * kl.RAW_SKAALA - 0.5])
        hom = cv2.perspectiveTransform(pts[None], H)[0]
        tarkista(f"{puoli}: homografia vie topdown-pikselin alkuperaisen leikkeen pikseliksi (virhe alle 0,1 px)", np.abs(hom - suora).max() < 0.1 and hv < 0.1, f"{np.abs(hom - suora).max():.3f} / {hv:.3f}")

    tarkista("tasavalein: ensimmainen ja viimeinen mukana, n kpl", kl.tasavalein(list(range(20)), 4) == [0, 6, 13, 19], str(kl.tasavalein(list(range(20)), 4)))
    tarkista("tasavalein: lyhyt lista sellaisenaan", kl.tasavalein([1, 2, 3], 4) == [1, 2, 3])

    # valinta: kerrokset, siemen
    rivit = [dict(omega_deg_s=str(om), kierre_varma=v) for om, v in zip([-150, -90, -40, 40, 90, 150] * 8, ["True", "False"] * 24)]
    heitot = [dict(vari="punainen" if i % 2 else "keltainen") for i in range(48)]
    a1, a2, a3 = kl.valitse_heitot(rivit, heitot, 8, 3), kl.valitse_heitot(rivit, heitot, 8, 3), kl.valitse_heitot(rivit, heitot, 8, 4)
    tarkista("valitse_heitot: n eri heittoa, sama siemen -> sama valinta, eri siemen -> eri valinta", len(set(a1)) == 8 and a1 == a2 and a1 != a3)
    tarkista("valitse_heitot: pieni n kattaa sekaisin eri kerroksia (molemmat varit, molemmat kiertosuunnat)",
             len({heitot[i]["vari"] for i in a1}) == 2 and {float(rivit[i]["omega_deg_s"]) > 0 for i in a1} == {True, False})

    # ehdokasruudut ja kasi-vapaa alku synteettisella kuvalla
    P = G["vasen"]
    h_, w_ = P.y0 + P.h, P.x0 + P.w
    syote = [(f, -60.0, 400.0 + 6.5 * f) for f in range(40)]
    h = dict(viivat=dict(irr_Y=300.0), viivat_syote=syote, vari="punainen", puoli="vasen", kivi_nro=3, kierto=dict(omega_sd_deg_s=20.0, p_suunta=0.9, varma=True))
    eh = kl.heiton_ehdokasruudut(h)
    tarkista("heiton_ehdokasruudut: vain irroituksen jalkeen (Y >= irr_Y + marginaali), kuvan reunaan (Y <= 700), yksilolliset, ajan mukaan", len(eh) > 20 and all(360.0 <= e[2] <= kl.Y_MAX_CM for e in eh)
             and [e[0] for e in eh] == sorted({e[0] for e in eh}) and all(b[3] > a[3] for a, b in zip(eh, eh[1:])), f"{len(eh)} ruutua")

    class KuvaVirta:
        def __init__(self):
            self.f = 0

        def set(self, prop, f):
            self.f = int(f)

        def read(self):
            fr = np.full((h_, w_, 3), 255, np.uint8)
            if self.f < 16:                                                   # kasi (musta) kahvan ylapuolella kunnes ruutu 16
                uc, vc = P.maa_kuvaan([-60.0], [400.0 + 6.5 * self.f], kl.LEVY_Z_CM)[0]
                fr[int(vc) - 30:int(vc) - 5, int(uc) - 30:int(uc) + 30] = 0
            return True, fr
    cap = KuvaVirta()
    vap = kl.kasi_vapaat_ruudut(cap, h, P)
    tarkista("kasi_vapaat_ruudut: ruudut alkavat ensimmaisesta kasi-vapaasta ruudusta (ruutu 16), kasi-mitta tallennetaan", vap and vap[0][0] == 16 and all(r[4] <= kl.KASI_ALKU_PX for r in vap[:1]), str(vap[:1]))
    luettelo, tds, raas = kl.tee_heitto(cap, "Testi", 4, h, dict(omega_deg_s="55.5", kierre_lahde="koe"), P, 4)
    tarkista("tee_heitto: 4 naytetta, id, indeksi ja kuvakoosteen tiedosto", len(luettelo) == 4 and luettelo[0]["id"] == "Testi_h5_f%d" % luettelo[0]["f"] and [n["k"] for n in luettelo] == [0, 1, 2, 3]
             and luettelo[0]["sprite"] == "s/Testi_h5.jpg" and luettelo[0]["n"] == 4, str(luettelo[0]["id"]))
    tarkista("tee_heitto: leikkeiden koot (topdown TD_N, alkuperainen RAW_N) ja homografian tarkkuus", tds[0].shape == (kl.TD_N, kl.TD_N, 3) and raas[0].shape == (kl.RAW_N, kl.RAW_N, 3) and max(n["H_virhe_px"] for n in luettelo) < 0.1)
    arkki = kl.kuvakooste(tds, raas)
    tarkista("kuvakooste: korkeus TD_N + RAW_N, leveys ruutuja * RAW_N, topdown ylarivilla ja alkuperainen alarivilla", arkki.shape == (kl.TD_N + kl.RAW_N, 4 * kl.RAW_N, 3) and np.array_equal(arkki[:kl.TD_N, kl.RAW_N:kl.RAW_N + kl.TD_N], tds[1])
             and np.array_equal(arkki[kl.TD_N:, 2 * kl.RAW_N:3 * kl.RAW_N], raas[2]))
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        pol = os.path.join(tmp, "a.jpg")
        koko = kl.kirjoita_jpeg(pol, arkki)
        lue = cv2.imread(pol)
        tarkista("kirjoita_jpeg: kuva luetaan takaisin samankokoisena", lue is not None and lue.shape == arkki.shape and koko == os.path.getsize(pol))
        tarkista("yhdista_luettelo: saman videon naytteet korvataan, muiden sailyvat", len(kl.yhdista_luettelo(os.path.join(tmp, "n.json"), [dict(nimi="A", id="1")])) == 1
                 and len(kl.yhdista_luettelo(os.path.join(tmp, "n.json"), [dict(nimi="B", id="2")])) == 2 and len(kl.yhdista_luettelo(os.path.join(tmp, "n.json"), [dict(nimi="A", id="3")])) == 2)


def testaa_kahvamerkitsin():
    print("kahvan kulman merkintasivu: heittojen poiminta, sekoitus ja sivun kokoaminen (tools/luo_kahvamerkitsin.py)")
    import json
    import shutil
    import subprocess
    import tempfile
    import cv2
    import kierre_leikkeet as kl
    import luo_kahvamerkitsin as lk
    naytteet = []
    for v, nimi in enumerate(("Video1", "Matarmaa", "Ahrenberg")):
        for hh in range(1, 6):
            for k in range(4):
                naytteet.append(dict(id=f"{nimi}_h{hh}_f{100 * hh + k}", nimi=nimi, heitto=hh, vari="punainen", puoli="vasen", kivi_nro=hh, f=100 * hh + k, t_s=1.0 + 0.1 * k, X=-50.0, Y=500.0 + 50 * k,
                                     kasi_px=0, A=[-1.0, 1.0], H=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], k=k, n=4, sprite=f"s/{nimi}_h{hh}.jpg", kone=dict(omega_deg_s="55.0")))
    a = lk.poimi_heitot(naytteet, 12, 50, siemen=2)
    heitot = {(n["nimi"], n["heitto"]) for n in a}
    tarkista("poimi_heitot: 12 heittoa, 48 kuvaa (enintaan 50), kaikki kolme videota mukana", len(heitot) == 12 and len(a) == 48 and {n["nimi"] for n in a} == {"Video1", "Matarmaa", "Ahrenberg"}, f"{len(heitot)} heittoa, {len(a)} kuvaa")
    tarkista("poimi_heitot: videoita vuorotellen (vahintaan 3 heittoa kustakin 12:sta, kun heittoja on 5 per video)", all(sum(1 for x in heitot if x[0] == nimi) >= 3 for nimi in ("Video1", "Matarmaa", "Ahrenberg")))
    tarkista("poimi_heitot: kuvia enintaan --kuvia (rajoitus voittaa heittomaaran)", len(lk.poimi_heitot(naytteet, 12, 30, siemen=2)) <= 30 and len(lk.poimi_heitot(naytteet, 12, 50, siemen=2)) == 48)
    tarkista("poimi_heitot: sama siemen sama valinta, eri siemen eri valinta", a == lk.poimi_heitot(naytteet, 12, 50, siemen=2) and a != lk.poimi_heitot(naytteet, 12, 50, siemen=3))
    j = lk.sekoita(a, 5)
    tarkista("sekoita: kaikki kuvat mukana, ei kahta saman heiton ruutua perakkain, sama siemen sama jarjestys, ei ajan mukaan jarjestyksessa",
             sorted(n["id"] for n in j) == sorted(n["id"] for n in a) and all((x["nimi"], x["heitto"]) != (y["nimi"], y["heitto"]) for x, y in zip(j, j[1:])) and j == lk.sekoita(a, 5) and j != a and j != lk.sekoita(a, 6))
    with tempfile.TemporaryDirectory() as tmp:
        lei, ulos = os.path.join(tmp, "lei"), os.path.join(tmp, "ulos")
        os.makedirs(os.path.join(lei, "s"))
        for sp in {n["sprite"] for n in naytteet}:
            cv2.imwrite(os.path.join(lei, sp), np.full((kl.TD_N + kl.RAW_N, 4 * kl.RAW_N, 3), 128, np.uint8))
        json.dump(naytteet, open(os.path.join(lei, "naytteet.json"), "w"))
        jarj, polku = lk.kirjoita_sivu(lei, ulos, 12, 50, 7)
        html = open(polku, encoding="utf-8").read()
        tarkista("kirjoita_sivu: paikkamerkit korvattu, kuvakoosteet data-osoitteina, otsikko Kahvan kulma", "/*__" not in html and html.count("data:image/jpeg;base64,") == 12 and "<title>Kahvan kulma</title>" in html)
        m = html.split("var SAMPLES = ", 1)[1].split(";\n", 1)[0]
        sivulla = json.loads(m)
        tarkista("kirjoita_sivu: sivun luettelossa kuvat valinnan jarjestyksessa, koneen arviota ei sivulla", [n["id"] for n in sivulla] == [n["id"] for n in jarj] and "omega" not in m and "kone" not in m and "kasi_px" not in m)
        valinta = json.load(open(os.path.join(ulos, "valinta.json")))
        tarkista("valinta.json: koneen arvio mukana merkintojen vertailuun, samassa jarjestyksessa", all("kone" in n for n in valinta) and [n["id"] for n in valinta] == [n["id"] for n in jarj])
        tarkista("kirjoita_sivu: sama siemen tuottaa saman sivun", lk.kirjoita_sivu(lei, os.path.join(tmp, "ulos2"), 12, 50, 7)[0] == jarj)
        solmu = shutil.which("node")
        if solmu:
            js = html.rsplit("<script>", 1)[1].split("</script>", 1)[0]
            pol = os.path.join(tmp, "sivu.js")
            open(pol, "w", encoding="utf-8").write(js)
            r = subprocess.run([solmu, "--check", pol], capture_output=True, text=True)
            tarkista("merkintasivun JavaScript on kelvollista (node --check)", r.returncode == 0, r.stderr[:200])


def testaa_kierre_etiketit():
    print("kahvan kulman merkintojen luku ja heittokohtainen omega (tools/kierre_etiketit.py)")
    import json
    import tempfile
    import kierre_etiketit as ke
    u, hyppy = ke.pura_kulmat([170.0, 175.0, 2.0, 8.0, 15.0])
    tarkista("pura_kulmat: kulma ylittaa 180 asteen rajan -> jatkuva kayra", np.allclose(u, [170, 175, 182, 188, 195]) and hyppy < 10, str(u))
    u, hyppy = ke.pura_kulmat([10.0, 3.0, 175.0, 168.0])
    tarkista("pura_kulmat: myotapaivaan kiertava ylittaa 0:n", np.allclose(u, [10, 3, -5, -12]), str(u))
    rng = np.random.default_rng(3)
    t = np.arange(5) * 0.18
    om, se, sd, h = ke.sovita_omega(t, (160.0 - 55.0 * t + rng.normal(0, 1.0, 5)) % 180.0)
    tarkista("sovita_omega: -55 aste/s palautuu 180 asteen rajan yli (kohina 1 aste), keskivirhe kohtuullinen", abs(om + 55.0) < 8.0 and se < 6.0, f"{om:.1f} +- {se:.1f}")
    valinta, merk = [], {}
    heitot = [("A", 1, -55.0, "-48.0", 160.0), ("A", 2, 90.0, "-20.0", 10.0), ("B", 3, 0.0, "30.0", 80.0)]
    for nimi, hh, omega, kone, a0 in heitot:
        for k in range(5):
            tt = 0.2 * k
            id_ = f"{nimi}_h{hh}_f{k}"
            valinta.append(dict(id=id_, nimi=nimi, heitto=hh, vari="punainen", puoli="vasen", t_s=tt, kasi_px=(300 if k == 0 else 10), kone=dict(omega_deg_s=kone)))
            if hh == 3:
                merk[id_] = dict(id=id_, tila="ei_nay" if k < 3 else "kasi")
            else:
                merk[id_] = dict(id=id_, tila="ok", kulma_deg=(a0 + omega * tt + rng.normal(0, 1.0)) % 180.0)
    merk["A_h1_f0"]["tila"] = "ei_nay"
    del merk["A_h1_f0"]["kulma_deg"]
    rivit, yht = ke.arvioi(valinta, merk)
    r = {(x["nimi"], x["heitto"]): x for x in rivit}
    tarkista("arvioi: heiton omega merkinnoista (vastapaivaan +)", abs(r[("A", 1)]["omega"] + 55.0) < 10.0 and abs(r[("A", 2)]["omega"] - 90.0) < 10.0, f"{r[('A', 1)]['omega']:.1f}, {r[('A', 2)]['omega']:.1f}")
    tarkista("arvioi: suunta sama / eri kuin koneella (heitto 1 sama, heitto 2 eri), ilman viivoja ei omegaa", r[("A", 1)]["suunta_sama"] is True and r[("A", 2)]["suunta_sama"] is False and "omega" not in r[("B", 3)])
    tarkista("arvioi: yhteenveto (suunta 1 / 2, tilat)", yht["suunta_vertailtu"] == 2 and yht["suunta_sama"] == 1 and yht["tilat"] == dict(ok=9, epavarma=0, ei_nay=4, kasi=2), str(yht["tilat"]))
    vs = yht["vanha_suodatin"]
    tarkista("arvioi: vanhan kasi-suodattimen vertailu (viivalliset 9, joista 1 hylattaisiin ilman viivaa; piilossa 6)", vs["viivallisia"] == 9 and vs["viiva_mutta_hylattaisiin"] == 1 and vs["ei_nakyvia"] == 6 and vs["ei_nay_mutta_hyvaksyttaisiin"] == 4, str(vs))
    with tempfile.TemporaryDirectory() as tmp:
        a, b = os.path.join(tmp, "a.json"), os.path.join(tmp, "b.json")
        json.dump(list(merk.values()), open(a, "w"))
        json.dump([dict(id=k, data=v, version=1) for k, v in merk.items()] + [dict(id="koe", data=dict(id="koe", tila="koe"))], open(b, "w"))
        tarkista("lue_merkinnat: asiakirjalista ja ArtifactData-listaus (data-kentta), tuntemattomat tilat pois", ke.lue_merkinnat(a) == merk and set(ke.lue_merkinnat(b)) == set(merk))
    rivit_ulos = []
    ke.tulosta_raportti(rivit, yht, rivit_ulos.append)
    tarkista("raportti tulostuu (otsikko, heitot, suunta, vanha suodatin)", len(rivit_ulos) == len(rivit) + 5 and "Suunta" in rivit_ulos[-3] and "Vanha kasi-suodatin" in rivit_ulos[-1], rivit_ulos[-1][:60])


def testaa_kierre_vertailu():
    print("kierteen mittauksen vertailu ihmisen merkitsemiin kulmiin (tools/kierre_vertailu.py)")
    import kierre_vertailu as kvl
    tarkista("ero180: jakso 180 (170 vs 10 = -20, 10 vs 170 = +20, 90 vs 0 = -90)", np.allclose(kvl.ero180([170.0, 10.0, 90.0], [10.0, 170.0, 0.0]), [-20.0, 20.0, -90.0]))
    tarkista("maa_kulma: leike ei ole peilattu: A = (-1, 1) antaa saman kulman, A = (1, -1) saman, A = (1, 1) peilaa", abs(kvl.maa_kulma(30.0, (-1.0, 1.0)) - 30.0) < 1e-9 and abs(kvl.maa_kulma(30.0, (1.0, -1.0)) - 30.0) < 1e-9
             and abs(kvl.maa_kulma(30.0, (1.0, 1.0)) - 150.0) < 1e-9)
    C = 5.0 + 0.02 * kvl.ero180(nk.KULMAT, 60.0) ** 2
    tarkista("kayran_minimit ja kustannus_kulmassa: minimi 60 asteessa, arvo 5; 63 asteessa 5 + 0,02 * 9", kvl.kayran_minimit(C)[0] == (60.0, 5.0) and abs(kvl.kustannus_kulmassa(C, 63.0) - 5.18) < 1e-9 and abs(kvl.kustannus_kulmassa(C, 241.5) - kvl.kustannus_kulmassa(C, 61.5)) < 1e-9)
    t = 0.04 * np.arange(10) + 100.0
    th = 40.0 + 100.0 * (t - 100.0)                                         # koneen kulma kasvaa 100 astetta / s
    kk = dict(t=t, f=np.arange(10) + 5000, Y=np.full(10, 600.0), Cz=np.array([5.0 + 0.02 * kvl.ero180(nk.KULMAT, a) ** 2 for a in th]), nkz=np.zeros(10, int), nvz=np.full(10, 400))
    valinta = [dict(id=f"X_h1_f{5000 + i}", nimi="X", heitto=1, vari="punainen", puoli="vasen", f=5000 + i, t_s=float(t[i]), A=[-1.0, 1.0], kasi_px=0) for i in (0, 3, 6, 9)]
    merk = {n["id"]: dict(id=n["id"], tila="ok", kulma_deg=float(40.0 + 100.0 * (n["t_s"] - 100.0) + 3.0)) for n in valinta}          # ihminen 3 astetta koneen ylapuolella
    merk[valinta[2]["id"]] = dict(id=valinta[2]["id"], tila="ei_nay")
    mitt = {("X", 1): dict(k=kk, tulos=dict(omega_deg_s=100.0, omega_sd_deg_s=10.0, p_suunta=1.0, varma=True, t_keski=100.2), t_irr=99.0)}
    rr = kvl.ruutuvertailu(valinta, merk, mitt)
    tarkista("ruutuvertailu: 3 viivallista ruutua (ei_nay pois), ero koneen ja ihmisen valilla -3 astetta (3 asteen ruudukko), puhdas", len(rr) == 3 and all(abs(x["ero"] + 3.0) <= 3.0 for x in rr) and all(x["puhdas"] for x in rr), str([x["ero"] for x in rr]))
    ry = kvl.ruutuyhteenveto(rr)
    tarkista("ruutuyhteenveto: kaikki / puhdas / punainen n = 3, ei-puhtaita ei ole", ry["kaikki"]["n"] == 3 and ry["puhdas"]["n"] == 3 and ry["punainen"]["n"] == 3 and ry["ei_puhdas"] is None and ry["keltainen"] is None)
    tarkista("ruutuvertailu: mallin kulma (heiton saranamallin posteriori) osuu ihmisen kulmaan -3 asteen sisalle (+- 3 astetta), R lahella 1", all(abs(x["ero_malli"] + 3.0) < 3.0 and x["R_malli"] > 0.9 for x in rr), str([round(x["ero_malli"], 1) for x in rr]))
    tarkista("ruutuyhteenveto: malli_kaikki n = 3, yli 30 asteen eroja ei, suurin ero alle 6 astetta", ry["malli_kaikki"]["n"] == 3 and ry["malli_kaikki"]["yli_30"] == 0 and ry["malli_kaikki"]["max_abs"] < 6.0)
    radat = {"X": [dict(kauko_kierto=dict(omega_deg_s=60.0, omega_sd_deg_s=1.0, varma=True, t_keski=116.2))]}
    hr = kvl.heittovertailu(valinta, merk, mitt, radat)
    r = hr[0]
    tarkista("heittovertailu: ihmisen omega ~ 100 aste/s (3 viivallista ruutua 0,36 s), suunta sama kuin koneella", len(hr) == 1 and abs(r["omega_ihminen"] - 100.0) < 3.0 and r["suunta_sama"], str(r.get("omega_ihminen")))
    tarkista("heittovertailu: kaukopaan odotus = omega_kauko exp(K dt) = 60 exp(0,021 * 16)", abs(r["omega_ennuste"] - 60.0 * np.exp(nk.K_KIERRE * 16.0)) < 1e-6, f"{r.get('omega_ennuste')}")
    tarkista("heittovertailu: koneen omega ihmisen ajanjaksolta (kaikki ruudut ikkunassa) ~ 100", "omega_paikallinen" in r and abs(r["omega_paikallinen"] - 100.0) < 15.0, str(r.get("omega_paikallinen")))
    hy = kvl.heittoyhteenveto(hr)
    tarkista("heittoyhteenveto: suunta 1 / 1, kaukopaa vertailtu 1 (suunta sama)", hy["suunta_sama"] == 1 and hy["ihmisen_omegalla"] == 1 and hy["kauko_vertailtu"] == 1 and hy["kauko_suunta_sama"] == 1)
    rivit = []
    kvl.tulosta_raportti(rr, hr, ry, hy, rivit.append)
    tarkista("raportti tulostuu", len(rivit) > 8 and "Suunta:" in rivit[-2], rivit[-1][:50])


def testaa_kierre_lahi_kauko():
    print("heittopaan ja kaukopaan kierteen yhdenmukaisuus (tools/kierre_lahi_kauko.py)")
    import kierre_lahi_kauko as klk

    def lahi(om, p=1.0, t=100.0):
        return dict(omega_deg_s=om, omega_sd_deg_s=5.0, p_suunta=p, varma=p >= nk.SUUNTA_VARMA, t_keski=t)

    def kauko(om, p=1.0, varma=True, t=116.0):
        return dict(omega_deg_s=om, omega_sd_deg_s=3.0, p_suunta=p, varma=varma, t_keski=t)
    ennuste = 60.0 * np.exp(nk.K_KIERRE * 16.0)
    radat = [dict(vari="punainen", kierto=lahi(ennuste), kauko_kierto=kauko(60.0)),                                  # sopii taydellisesti: ln r = 0, k = K_KIERRE
             dict(vari="keltainen", kierto=lahi(-50.0), kauko_kierto=kauko(40.0)),                                  # varma ristiriita
             dict(vari="punainen", kierto=lahi(80.0, p=0.7), kauko_kierto=kauko(-60.0)),                            # lahipaa epavarma: ei lasketa
             dict(vari="punainen", kierto=lahi(-90.0), kauko_kierto=kauko(70.0, p=0.995, varma=False)),             # kaukopaa suunta varma, suuruus ei: ristiriita
             dict(vari="punainen", kierto=lahi(90.0), kauko_kierto=kauko(-60.0, p=0.6, varma=False)),               # kaukopaa epavarma: ei todiste, ei ristiriitaa
             dict(vari="punainen", kierto=lahi(70.0), kauko_kierto=dict(virhe="liian vahan ruutuja")),              # kaukopaan mittaus puuttuu
             dict(vari="punainen", kierto=dict(virhe="liian vahan kelvollisia ruutuja (3)"))]                        # ei heittopaan mittausta
    rivit = klk.rivit_radoista(radat, "X")
    tarkista("rivit_radoista: heittopaan mittaus 6 heitolla, kaukopaa 5:lla (virhe-mittaus ei kelpaa)", len(rivit) == 6 and sum(r["kauko"] is not None for r in rivit) == 5 and rivit[0]["heitto"] == 1 and rivit[-1]["heitto"] == 6)
    tarkista("kauko_luokka: varma / suunta / epavarma", [klk.kauko_luokka(kauko(1.0)), klk.kauko_luokka(kauko(1.0, p=0.995, varma=False)), klk.kauko_luokka(kauko(1.0, p=0.6, varma=False))] == ["varma", "suunta", "epavarma"])
    y = klk.tilastot(rivit)
    tarkista("tilastot: heittopaan varmoja 5 / 6, suunta: kaukopaa varma 1 / 2, suunta-luokka 0 / 1, epavarma 0 / 1", y["lahi_varma"] == 5 and y["suunta"]["varma"] == [1, 2] and y["suunta"]["suunta"] == [0, 1] and y["suunta"]["epavarma"] == [0, 1], str(y["suunta"]))
    tarkista("tilastot: ristiriidat = varma ja suunta-luokan erimerkkiset (2), ei epavarman kaukopaan", [(r[1], r[2]) for r in y["ristiriidat"]] == [(2, -50.0), (4, -90.0)], str(y["ristiriidat"]))
    tarkista("tilastot: k = K_KIERRE ja ln r = 0 taydellisesti sopivalle parille (vain sama-etumerkkiset varmat parit)", len(y["k"]) == 1 and abs(y["k"][0] - nk.K_KIERRE) < 1e-9 and abs(y["lnr"][0]) < 1e-9, f"{y['k']} {y['lnr']}")
    rivit_ = []
    klk.tulosta(y, rivit_.append)
    tarkista("tulosta: otsikko, luokat, ristiriidat ja suuruus", len(rivit_) == 8 and "RISTIRIITA X heitto 2" in rivit_[5] and rivit_[-1].startswith("Suuruus"), str(len(rivit_)))


def testaa_kierron_merkki_ja_palkkimalli():
    print("kiertosuunta (ns.kierron_merkki) ja heittopaan palkkimalli (netti_kierre.PALKKI_MUOTO_LAHI)")
    import types

    def mit(om, varma):
        return dict(omega_deg_s=om, varma=varma)

    def heitto(lahi, kauko, c=None):
        return types.SimpleNamespace(viivat=(dict(kaarevuus_1_cm=c) if c is not None else None), kierto=lahi, kauko_kierto=kauko)
    km_ = ns.kierron_merkki
    tarkista("kierron_merkki: kaksi varmaa samaan suuntaan -> se suunta", km_(heitto(mit(80.0, True), mit(40.0, True))) == 1 and km_(heitto(mit(-80.0, True), mit(-40.0, True))) == -1)
    tarkista("kierron_merkki: kaksi varmaa eri suuntiin (ristiriita) -> tuntematon (0)", km_(heitto(mit(-62.0, True), mit(72.0, True))) == 0)
    tarkista("kierron_merkki: ristiriita, mutta selva kaarto (vasemmalle = vastapaivaan) ratkaisee", km_(heitto(mit(-62.0, True), mit(72.0, True), c=-6e-5)) == 1 and km_(heitto(mit(-62.0, True), mit(72.0, True), c=6e-5)) == -1)
    tarkista("kierron_merkki: yksi varma ratkaisee, vaikka toinen (epavarma) olisi eri mielta", km_(heitto(mit(-50.0, False), mit(70.0, True))) == 1 and km_(heitto(mit(90.0, True), mit(-30.0, False))) == 1)
    tarkista("kierron_merkki: ei varmoja -> ensimmainen mittaus (heittopaa); ei mittauksia -> 0", km_(heitto(mit(-50.0, False), mit(70.0, False))) == -1 and km_(heitto(None, None)) == 0)
    # kaukopaan kaarto ratkaisee suunnan (hidas kierre: kahvan kulmamittaus voi olla varmana vaarin; QF3 Rantamaki-Kauste heitto 60: omega +26 deg/s varma, kivi kaartoi 2,5 m oikealle)
    L = ns.ETAISYYS_CM

    def kaukoheitto(lahi, X_lepo, Y_lepo=12.0, suunta=-3.92, tormays=None, tila="pysahtyi"):
        viivat = dict(irr_X=0.0, irr_Y=286.0, irr_suunta_deg=suunta, kaarevuus_1_cm=None)
        kauko = dict(tila=tila, X_pys=-X_lepo, Y_pys=Y_lepo, tormays=tormays)            # kaukopaan X' on peilikuva heittajan X:sta
        return types.SimpleNamespace(viivat=viivat, kierto=lahi, kauko_kierto=None, kauko=kauko)
    X_suora = float(np.tan(np.radians(-3.92)) * (L - 12.0 - 286.0))                       # irroitussuora lepopaikan kohdalla (noin -216 cm)
    h60 = kaukoheitto(mit(26.0, True), X_suora + 200.0)
    kk = ns.kaukokaarto(h60)
    tarkista("kaukokaarto: lepopaikka 200 cm irroitussuorasta oikealle -> myotapaivaan (-1), sivuero +200 cm", kk[0] == -1 and abs(kk[1] - 200.0) < 0.5, str(kk))
    tarkista("kierron_merkki: selva kaukopaan kaarto voittaa varman vastakkaisen kuvamittauksen; kauko_kaarto=False antaa mittauksen suunnan", km_(h60) == -1 and km_(h60, kauko_kaarto=False) == 1)
    tarkista("kierron_merkki: kaarto vasemmalle -> vastapaivaan, vaikka varma mittaus myotapaivaan", km_(kaukoheitto(mit(-36.0, True), X_suora - 160.0)) == 1)
    tarkista("kierron_merkki: pieni kaarto (< KAARTO_KAUKO_CM), tormays tai kivi ei pysahtynyt -> kuvamittaus ratkaisee",
             km_(kaukoheitto(mit(26.0, True), X_suora + 0.8 * ns.KAARTO_KAUKO_CM)) == 1 and km_(kaukoheitto(mit(26.0, True), X_suora + 200.0, tormays=dict(f=1.0))) == 1
             and km_(kaukoheitto(mit(26.0, True), X_suora + 200.0, tila="hukassa")) == 1 and ns.kaukokaarto(kaukoheitto(mit(26.0, True), X_suora + 30.0))[0] == 0)
    tarkista("kierron_merkki: kaarto ja mittaus samaan suuntaan -> sama suunta", km_(kaukoheitto(mit(-26.0, True), X_suora + 200.0)) == -1)
    kutsut = []

    def valekayrat(cam, ast, vari, havainnot, t_irr, muoto, t0=0.0, y_max=nk.Y_MAX_UUSI, sigma=None):
        kutsut.append((tuple(muoto), sigma))
        return None
    vanha = nk.kulmakayrat
    nk.kulmakayrat = valekayrat
    try:
        r1 = nk.arvioi_posteriori(None, {}, "punainen", [], 0.0)
        r2 = nk.arvioi_posteriori(None, {}, "keltainen", [], 0.0, muoto=(6.0, 14.0, 5.0), sigma=2.5)
        r3 = nk.arvioi_posteriori_kauko(None, {}, "punainen", [], 0.0, (4.8, 11.9, 6.6))
    finally:
        nk.kulmakayrat = vanha
    tarkista("arvioi_posteriori (heittopaa): oletuksena PALKKI_MUOTO_LAHI ja SIGMA_PALKKI_LAHI", kutsut[0] == (tuple(nk.PALKKI_MUOTO_LAHI), nk.SIGMA_PALKKI_LAHI) and "virhe" in r1, str(kutsut[0]))
    tarkista("arvioi_posteriori: nimetty muoto ja sigma kaytetaan sellaisenaan", kutsut[1] == ((6.0, 14.0, 5.0), 2.5) and "virhe" in r2, str(kutsut[1]))
    tarkista("arvioi_posteriori_kauko: kalibrointikansion muoto ja kuvan oma sumeus (sigma None) sailyvat", kutsut[2] == ((4.8, 11.9, 6.6), None) and "virhe" in r3, str(kutsut[2]))


def testaa_alustava_kierre():
    print("alustava kierrosmaara heti: hog-hog-aika vakiohidastuvuudella (videoiden mediaani), omegan vaimeneminen K_KIERRE; konsoliin heti heittopaan kierron jalkeen, lopullinen vasta kaukopaan hog-ylityksen jalkeen")
    import types
    import netti_live as nl
    D = (ns.ETAISYYS_CM - 2.0 * ns.HOG_KESKI_CM) / 100.0
    a = ns.HIDASTUVUUS_TYYPILLINEN
    # --- hog-hog-aika: vakiohidastuvuus, nopeus hog-viivalla radasta (muuten irroituksen nopeudesta); ei kiven omaa mitattua hidastuvuutta
    v = dict(nopeus_hog1=2.0, nopeus_jalkeen=2.3, irr_Y=300.0, vapaa_hidastuvuus=0.05, vapaa_matka_cm=300.0)
    T1 = ns.hog_hog_aika_malli(v)
    tarkista("hog_hog_aika_malli: T = (v1 - v2) / a, v1 = nopeus hog-viivalla, v2^2 = v1^2 - 2 a D", T1 is not None and abs(T1 - (2.0 - np.sqrt(4.0 - 2.0 * a * D)) / a) < 1e-9, str(T1))
    v_toinen = dict(v, vapaa_hidastuvuus=0.14, vapaa_matka_cm=600.0)
    v_kolmas = dict(v, vapaa_hidastuvuus=-0.1, vapaa_matka_cm=0.0)
    tarkista("hog_hog_aika_malli: kiven oma mitattu vapaan lennon hidastuvuus ei vaikuta (vakio = mediaani)", ns.hog_hog_aika_malli(v_toinen) == T1 and ns.hog_hog_aika_malli(v_kolmas) == T1)
    v_irr = dict(nopeus_jalkeen=2.3, irr_Y=300.0)
    v1sq = 2.3 ** 2 - 2.0 * a * (ns.HOG_KESKI_CM - 300.0) / 100.0
    T2 = ns.hog_hog_aika_malli(v_irr)
    tarkista("hog_hog_aika_malli: ilman hog-nopeutta irroituksen nopeus vakiohidastuvuudella hog-viivalle", T2 is not None and abs(T2 - (np.sqrt(v1sq) - np.sqrt(v1sq - 2.0 * a * D)) / a) < 1e-9, str(T2))
    tarkista("hog_hog_aika_malli: hog-nopeus puuttuu (None) -> sama kuin avain puuttuisi", ns.hog_hog_aika_malli(dict(v_irr, nopeus_hog1=None)) == T2)
    T_a = [ns.hog_hog_aika_malli(v, a=x) for x in (0.06, 0.075)]
    tarkista("hog_hog_aika_malli: argumentti a (kiinteä nopeus hog-viivalla: suurempi hidastuvuus -> kivi hidastuu enemmän -> pidempi aika)", T_a[0] < T1 < T_a[1] and all(abs(t - (2.0 - np.sqrt(4.0 - 2.0 * x * D)) / x) < 1e-9 for t, x in zip(T_a, (0.06, 0.075))), str(T_a))
    tarkista("hog_hog_aika_malli: kivi ei yllä kaukopään hog-viivalle -> None", ns.hog_hog_aika_malli(dict(v, nopeus_hog1=1.0)) is None and ns.hog_hog_aika_malli(dict(nopeus_jalkeen=1.0, irr_Y=300.0)) is None)
    # --- alustava kierrosmaara: omega + T(malli) + vaimeneminen K_KIERRE (vain heittopaan mittaus), sama heti ja ilman kaukopaata
    fps = 30.0

    def heitto(tunnus, omega, kierto_tila="valmis"):
        viivat = dict(liuku_a=10.0, liuku_b=0.0, irr_X=0.0, irr_Y=400.0, irr_suunta_deg=0.0, irr_virhe_deg=0.1, nopeus_ennen=2.2, nopeus_jalkeen=2.3, nopeus_hog1=2.0, vapaa_hidastuvuus=0.05,
                      vapaa_matka_cm=300.0, vakaa=True, t_irr=10.0)
        kierto = dict(omega_deg_s=omega, omega_sd_deg_s=8.0, f_keski=fps * 12.0, varma=True, ruutuja=50, p_suunta=1.0)
        return types.SimpleNamespace(viivat=viivat, merkki=None, kierto=kierto, kauko_kierto=None, kierre=None, kauko=None, vakiot=None, vari="punainen", kivi_nro=3, tunnus=tunnus,
                                     kierto_tila=kierto_tila, saapuminen="haku", kauko_kierto_tila=None, hog1_f=fps * 15.0, hog2_f=None)
    an = types.SimpleNamespace(fps=fps, laske_kierre=True)
    h = heitto(1, -90.0)
    T_m = ns.hog_hog_aika_malli(h.viivat)
    vanha = os.environ.get("NETTI_KIERRE_VERKKO")
    try:
        os.environ["NETTI_KIERRE_VERKKO"] = "0"                                # sapluunamittaus: eksponentiaalinen vaimeneminen
        ns.Analyysi._paivita_kierre(an, h)
        N_odotus = nk.kierrokset(-90.0, 12.0, 15.0, 15.0 + T_m)
        tarkista("alustava kierre (vain heittopaan mittaus), verkko pois: lahde 'malli', T = hog_hog_aika_malli, N = omega-vaimeneminen K_KIERRE yli hog-hog-ajan", h.kierre is not None and h.kierre["lahde"] == "malli"
                 and abs(h.kierre["T"] - T_m) < 1e-9 and abs(h.kierre["N"] - N_odotus) < 1e-9 and abs(h.kierre["k"] - nk.K_KIERRE) < 1e-9, str(h.kierre))
        tarkista("NETTI_KIERRE_VERKKO=0: verkko ja siniset kivet pois", not ns.kierreverkko.kaytossa() and not ns.kierreverkko.kv.siniset_kaytossa())
        for arvo in (None, "", "1"):                                           # puuttuva tai tyhja asetus = oletus = neuroverkko
            os.environ.pop("NETTI_KIERRE_VERKKO", None)
            if arvo is not None:
                os.environ["NETTI_KIERRE_VERKKO"] = arvo
            tarkista(f"NETTI_KIERRE_VERKKO {arvo!r}: neuroverkko kaytossa", ns.kierreverkko.kaytossa())
        ns.Analyysi._paivita_kierre(an, h)
    finally:
        os.environ.pop("NETTI_KIERRE_VERKKO", None)
        if vanha is not None:
            os.environ["NETTI_KIERRE_VERKKO"] = vanha
    # hidastumislaki d|w|/dt = -(A + B|w|)/v^Q integroituna tassa numeerisesti: kierre -90 astetta/s hetkella 12 s, vauhti 2,0 m/s hog-viivalla (15 s) ja muuttuu tasaisesti
    kvk = ns.kierreverkko
    v2 = 2.0 * D / T_m - 2.0
    dt, w, N_laki = 1e-3, 90.0, 0.0
    for t in np.arange(12.0, 15.0 + T_m, dt):
        vt = 2.0 - (2.0 - v2) * (t - 15.0) / T_m
        if t >= 15.0:
            N_laki -= w * dt / 360.0
        w -= (kvk.HIDASTUMINEN_A + kvk.HIDASTUMINEN_B * w) / vt ** kvk.HIDASTUMINEN_Q * dt
    tarkista("alustava kierre (vain heittopaan mittaus), neuroverkko: lahde 'malli', T = hog_hog_aika_malli, N = hidastumislaki yli hog-hog-ajan", h.kierre is not None and h.kierre["lahde"] == "malli"
             and abs(h.kierre["T"] - T_m) < 1e-9 and abs(h.kierre["N"] - N_laki) < 0.01, f"{h.kierre} / {N_laki}")
    kj = nl.Kirjaaja(hiljaa=False, fps=fps)
    ulos = []
    kj._tulosta = ulos.append
    s = ns.heiton_suureet(h)
    r1 = kj._kierre_valmis(an, h, 3, False)
    tarkista("konsoli: alustava rivi tulostuu heti (kaukopaan hog-ylitysta ei ole), eika heitto ole viela 'hoidettu'", r1 is False and len(ulos) == 1 and "kierre (alustava)" in ulos[0], " | ".join(ulos))
    tarkista("konsoli: alustava rivi sisaltaa omegan, hog-hog-ajan, oletukset ja kierrokset merkilla", all(x in ulos[0] for x in ("omega -90", "myotapaivaan", f"hog-hog {T_m:.1f} s", "hidastuvuus 0,068 m/s2", f"vaimeneminen {nl._pilkku(100.0 * h.kierre['k'], 1)} %/s", nl._pilkku(s["kierre"], 1, True), "kierrosta")), ulos[0])
    r2 = kj._kierre_valmis(an, h, 3, False)
    tarkista("konsoli: alustava tulostuu vain kerran", r2 is False and len(ulos) == 1)
    h_kesken = heitto(2, 60.0, kierto_tila="kaynnissa")
    r3 = kj._kierre_valmis(an, h_kesken, 4, False)
    tarkista("konsoli: ei alustavaa, ennen kuin heittopaan kierto on mitattu", r3 is False and len(ulos) == 1)
    h.hog2_f = h.hog1_f + 14.5 * fps                                           # kivi ylittaa kaukopaan hog-viivan
    ns.Analyysi._paivita_kierre(an, h)
    r4 = kj._kierre_valmis(an, h, 3, False)
    tarkista("konsoli: lopullinen rivi tulee, kun kaukopaan hog-ylitys on mitattu (hog-hog 14,5 s), eika siina ole 'alustava'", r4 is True and len(ulos) == 2 and "alustava" not in ulos[1] and "mitattu videosta" in ulos[1] and "hog-hog 14.5 s" in ulos[1], ulos[-1])
    tarkista("lopullinen luku kayttaa mitattua aikaa: lahde 'mitattu'", h.kierre["lahde"] == "mitattu" and abs(h.kierre["T"] - 14.5) < 1e-6, str(h.kierre))


def testaa_kiri_kierre_odotus():
    print("kiri: kuva odottaa heittopaan kierron laskentaa rajatusti (muuten Kierre-rivi on `? mitataan` lahes koko heiton ajan, koska laskennan seinakelloviive venyy kirin nopeudella videosekunneiksi); kaatunut laskentaprosessi ei jata tilaan 'kaynnissa'")
    import types
    import netti_live as nl

    def heitto(f_alku, tila, vl=True):
        return types.SimpleNamespace(f_alku=f_alku, kierto_tila=tila, lopullinen=True, viivat_lopullinen=vl)
    an = types.SimpleNamespace(laske_kierre=True, heitot=[heitto(100, "valmis"), heitto(500, "kaynnissa")])
    kk = lambda f: ns.Analyysi.kierre_kesken(an, f)
    tarkista("kierre_kesken: edellisen heiton paneeli (uusi heitto ei ole alkanut) -> ei odoteta", kk(499) is False)
    tarkista("kierre_kesken: uuden heiton paneeli ilmestyisi laskennan ollessa kesken -> odotetaan", kk(500) is True and kk(900) is True)
    an.heitot[1].kierto_tila = "valmis"
    tarkista("kierre_kesken: laskenta valmis -> ei odoteta", kk(500) is False)
    an.heitot[0].kierto_tila, an.heitot[1].kierto_tila = "kaynnissa", "valmis"
    tarkista("kierre_kesken: vain viimeisin heitto (jonka paneeli nakyy) ratkaisee, vanhan heiton kesken oleva laskenta ei pysayta kuvaa", kk(600) is False)
    an.heitot[1].kierto_tila, an.heitot[1].viivat_lopullinen = None, False
    tarkista("kierre_kesken: laskenta alkaa vasta lopullisen estimaatin jalkeen (heitto kesken / estimaattia odotetaan) -> odotetaan", kk(600) is True)
    an.heitot[1].viivat_lopullinen = True
    tarkista("kierre_kesken: lopullinen estimaatti valmis mutta laskentaa ei kaynnistetty (ei estimaattia) -> tulosta ei ole tulossa, ei odoteta", kk(600) is False)
    an.heitot[1].kierto_tila = "kaynnissa"
    an.laske_kierre = False
    tarkista("kierre_kesken: kierteen laskenta pois paalta -> ei odoteta", kk(600) is False)
    # kiri_odotus_raja: viivaestimaatti ensin (3 s), sitten kierto (8 s), muuten ei odoteta
    stub = lambda v, k: types.SimpleNamespace(viivat_kesken=lambda f: v, kierre_kesken=lambda f: k)
    tarkista("kiri_odotus_raja: viimeisimman heiton kierto tulossa -> KIRI_KIERRE_ODOTUS_S (kattaa myos viivaestimaatin odotuksen; pidempi kuin viivojen odotus)", nl.kiri_odotus_raja(stub(True, True), 0) == nl.KIRI_KIERRE_ODOTUS_S and nl.kiri_odotus_raja(stub(False, True), 0) == nl.KIRI_KIERRE_ODOTUS_S and nl.KIRI_KIERRE_ODOTUS_S > nl.KIRI_VIIVAT_ODOTUS_S)
    tarkista("kiri_odotus_raja: vain jonkin (vanhemman) heiton viivaestimaatti kesken -> KIRI_VIIVAT_ODOTUS_S", nl.kiri_odotus_raja(stub(True, False), 0) == nl.KIRI_VIIVAT_ODOTUS_S)
    tarkista("kiri_odotus_raja: ei kesken -> None", nl.kiri_odotus_raja(stub(False, False), 0) is None)
    # keraa_taustatulokset: valmis kierron tulos kerataan ilman ruudun syottoa (kirin vastapaine: analyysisaie odottaa kuvaa, eika odota() kay), B-toita ei kosketa
    class Valmis:
        def done(self):
            return True

        def result(self):
            return dict(omega_deg_s=40.0, omega_sd_deg_s=5.0, f_keski=300.0, varma=True)
    h_k = types.SimpleNamespace(kierto_tila="kaynnissa", kierto=None, f_loppu=200, tunnus=9)
    kera = types.SimpleNamespace(est_tyot=[], kierto_tyot=[(Valmis(), h_k, False)], vakiot_tyot=[], valmiit=[], tyot=["b-tyo"], tapahtumat=[], toistettava=False, _paivita_kierre=lambda h: None, _vapauta_lykatty=lambda h: None)
    for nimi in ("_keraa_estimaatit", "_keraa_kierto", "_keraa_vakiot", "_aseta_kierto"):
        setattr(kera, nimi, types.MethodType(getattr(ns.Analyysi, nimi), kera))
    ns.Analyysi.keraa_taustatulokset(kera)
    tarkista("keraa_taustatulokset: valmis kierron tulos kerataan (kierto_tila 'valmis'), jono tyhjenee, B-tyot koskematta", h_k.kierto_tila == "valmis" and kera.kierto_tyot == [] and kera.tyot == ["b-tyo"], str((h_k.kierto_tila, kera.tyot)))
    # laskentaprosessin kaatuminen: submit nostaa poikkeuksen -> tila 'virhe' ja syy (paneelissa `ei saatu`), ei ikuista 'kaynnissa'-tilaa
    class KaatunutPooli:
        def submit(self, *a, **k):
            raise RuntimeError("A process in the process pool was terminated abruptly")
    pilke = types.SimpleNamespace(laske_kierre=True, kierto_pool=KaatunutPooli(), kierto_tyot=[], tapahtumat=[], toistettava=False, M={}, _paivita_kierre=lambda h: None, _vapauta_lykatty=lambda h: None)
    pilke._aseta_kierto = types.MethodType(ns.Analyysi._aseta_kierto, pilke)
    n_ = types.SimpleNamespace(B=(10.0, 400.0), Bs=None, f=100)
    h = types.SimpleNamespace(viivat=dict(t_lisa=[1.0, 1.1], t_irr=0.9), kierto_lisa=[(n_, None, 0, 0), (n_, None, 0, 0)], kierto_kehykset=[1], kierto_tila=None, kierto=None, puoli="vasen", vari="punainen", tunnus=7, f_loppu=200)
    ns.Analyysi._kierto_aloita(pilke, h)
    tarkista("kierto_aloitus: laskentaprosessi kaatunut -> tila 'virhe' ja syy, ei jonoon", h.kierto_tila == "virhe" and "laskentaprosessi ei vastaa" in h.kierto["virhe"] and pilke.kierto_tyot == [], str((h.kierto_tila, h.kierto)))


def testaa_kopiojono_lukko():
    print("kopioruutujono ei lukitse kuvaa ja analyysia (YouTube-ajo jumittui hiljaiseen taukoon: kuva odotti analyysia, analyysi vastapaineessa kuvaa); turvaverkko ja jumivahti")
    import collections
    import concurrent.futures
    import contextlib
    import io
    import threading
    import time
    import types
    import netti_live as nl

    # Analyysi.syota: kopioruutu paivittaa syotetty_f:n (analyysin eteneminen kuvalle) mutta ei viim_f:aa (seuranta ei muutu)
    yks = np.zeros((4, 4, 3), np.uint8)
    kop = yks.copy()
    kop[0, 0, 0] = 255
    s = types.SimpleNamespace(aika=collections.defaultdict(float), kopioita=0, yksilollisia=0, viim_f=None, syotetty_f=None, _fps_auto=False, merkit=None, paat={}, saapumiset=[], kaukoseurannat=[], lepohaut=[], heitot=[],
                              toistettava=False, synkroninen=False, viive_b=0, _kopio=lambda r: int(r[0, 0, 0]) == 255, merkki_valmiit=lambda f: None, odota=lambda f=None: None, paivita_viivat=lambda h, f: None,
                              _nopea_tahti=lambda f, r: None, odottajat={})
    ns.Analyysi.syota(s, 1, yks)
    ns.Analyysi.syota(s, 2, kop)
    ns.Analyysi.syota(s, 3, kop)
    tarkista("syota: kopioruutu paivittaa syotetty_f:n mutta ei viim_f:aa (seuranta ei muutu)", s.syotetty_f == 3 and s.viim_f == 1 and s.kopioita == 2 and s.yksilollisia == 1, str((s.syotetty_f, s.viim_f)))
    ns.Analyysi.syota(s, 4, yks)
    tarkista("syota: yksilollinen ruutu paivittaa molemmat", s.syotetty_f == 4 and s.viim_f == 4)
    tarkista("analyysin_etenema: syotetty_f (myos kopioruutu); puuttuessa viim_f; muuten 0",
             nl.analyysin_etenema(types.SimpleNamespace(syotetty_f=120, viim_f=100)) == 120 and nl.analyysin_etenema(types.SimpleNamespace(viim_f=100)) == 100
             and nl.analyysin_etenema(types.SimpleNamespace(syotetty_f=None, viim_f=None)) == 0)

    # oikea aja_reaaliaika kiri-tilassa (VOD-virta, toistettava ajo) pienilla ruuduilla: syota on oikea Analyysi.syota (kopioruudun kasittely), muu analyysi tyhja. Kopioruutu = vasen ylakulma 255.
    # Viive 1 s (30 ruutua), etumatka 1 s: analyysi on enintaan ~96 ruutua kuvan edella, mutta kuva odottaa analyysia ruutuun f0 + 27 asti -> 150 ruudun kopioruutujono lukitsee vanhalla ehdolla.
    def aja_putki(kopiojono=(100, 250), n=350, fps=30.0, vanha_ehto=False, odotus_max=None, jumi_s=4.0, reaaliaika=None, ajat=None):
        """-> (naytetyt ruudut, jumittuiko, stderr, kesto s). Jumi = kuvat eivat etene jumi_s sekuntiin: ajo keskeytetaan. reaaliaika: Naytto.reaaliaika_haluttu (selaimen lisaviive); ajat: (seinakello, kuvan aika videossa) kuvaa kohden."""
        class Lahde:
            live = False

            def __init__(self):
                self.fps = fps

            def ruudut(self):
                for f in range(n):
                    fr = np.zeros((48, 64, 3), np.uint8)
                    if kopiojono[0] <= f < kopiojono[1]:
                        fr[0, 0, 0] = 255
                    yield f, fr

        class An:
            toistettava = True
            M = {"x": types.SimpleNamespace(sovitin="C++")}
            saikeet = 1
            merkit, _fps_auto, synkroninen, viive_b = None, False, False, 0

            def __init__(self):
                self.aika, self.kopioita, self.yksilollisia, self.viim_f, self.syotetty_f = collections.defaultdict(float), 0, 0, None, None
                self.paat, self.saapumiset, self.kaukoseurannat, self.lepohaut, self.heitot = {}, [], [], [], []
                self.odottajat = {}

            def _kopio(self, ruutu):
                return int(ruutu[0, 0, 0]) == 255

            def _nopea_tahti(self, f, ruutu):
                pass

            def syota(self, f, ruutu):
                ns.Analyysi.syota(self, f, ruutu)

            def merkki_valmiit(self, f):
                pass

            def odota(self, f=None):
                pass

            def paivita_viivat(self, h, f):
                pass

            def tyoprosessit(self):
                return []

            def keraa_taustatulokset(self):
                pass

            def ohita(self):
                pass

            def viimeistele(self):
                pass

            def kierre_kesken(self, f):
                return False

            def viivat_kesken(self, f):
                return False

        class Naytto:
            def __init__(self):
                self.n_nayt, self.jumi = 0, False

            def anna(self, kuva, aika=None):                            # kuten oikea Naytto / WebNaytto: aika = kuvan aika videossa (selaimen syotteen aikaleima)
                self.n_nayt += 1
                if ajat is not None:
                    ajat.append((time.time(), aika))

            if reaaliaika is not None:
                def reaaliaika_haluttu(self):                           # kuten WebNaytto: selaimessa on lisaviive -> kiri tauolle
                    return reaaliaika()

            def paasilmukka(self, pysayta, valmis, ilmoitus):
                edell, t_edell = -1, time.time()
                while not valmis():
                    if self.n_nayt != edell:
                        edell, t_edell = self.n_nayt, time.time()
                    elif time.time() - t_edell > jumi_s:
                        self.jumi = True
                        pysayta.set()
                        break
                    time.sleep(0.01)

        a = types.SimpleNamespace(debug_viive=False, ei_tahdistusta=False, esilataus=24, etumatka=1.0, hiljaa=True, jpeg=92, kiri=0.5, lataus=2.0, max_myohassa=None, puskuri="auto", url="http://testi/video.mp4", viive=1.0, youtube=None)
        piirtaja = types.SimpleNamespace(viive_nyt=0.0, puskuri_s=None, piirra=lambda kuva, f, an: kuva)
        kirjaaja = types.SimpleNamespace(paivita=lambda an, lopuksi=False: None, loppuyhteenveto=lambda an: None)
        naytto = Naytto()
        vanha = (nl.analyysin_etenema, nl.ANALYYSI_ODOTUS_MAX_S)
        if vanha_ehto:
            nl.analyysin_etenema = lambda an: an.viim_f or 0                      # vanha ehto: analyysin eteneminen = viim_f (ei kopioruutuja)
        if odotus_max is not None:
            nl.ANALYYSI_ODOTUS_MAX_S = odotus_max
        virhe = io.StringIO()
        t0 = time.time()
        try:
            with contextlib.redirect_stderr(virhe):
                nl.aja_reaaliaika(a, Lahde(), An(), piirtaja, naytto, None, kirjaaja)
        finally:
            nl.analyysin_etenema, nl.ANALYYSI_ODOTUS_MAX_S = vanha
        return naytto.n_nayt, naytto.jumi, virhe.getvalue(), time.time() - t0

    n_nayt, jumi, err, kesto = aja_putki()
    tarkista("aja_reaaliaika (kiri, toistettava): 150 ruudun kopioruutujono ei lukitse kuvaa: kaikki 350 ruutua nakyvat, ei turvaverkon varoitusta", n_nayt == 350 and not jumi and "analyysi ei ole edennyt" not in err,
             f"{n_nayt} ruutua, jumi {jumi}, {kesto:.1f} s: {err[-200:]}")
    n_v, jumi_v, _, _ = aja_putki(vanha_ehto=True, odotus_max=1e9)
    tarkista("vanha ehto (analyysin eteneminen = viim_f) lukkiutuu samalla syotteella: testi toistaa vian (kuva odottaa analyysia, analyysi kuvaa)", jumi_v and n_v < 350, f"{n_v} ruutua, jumi {jumi_v}")
    n_t, jumi_t, err_t, kesto_t = aja_putki(vanha_ehto=True, odotus_max=1.0)
    tarkista("turvaverkko: vaikka analyysin eteneminen mitattaisiin vaarin (lukko), kuva jatkuu odottamatta ANALYYSI_ODOTUS_MAX_S jalkeen ja ilmoittaa siita kerran",
             n_t == 350 and not jumi_t and err_t.count("Huom: analyysi ei ole edennyt") == 1, f"{n_t} ruutua, {kesto_t:.1f} s, jumi {jumi_t}: {err_t[-200:]}")
    n_l, jumi_l, err_l, _ = aja_putki(kopiojono=(100, 130))
    tarkista("lyhyt kopioruutujono (alle etumatkan ja viiveen eron) ei viivasta kuvaa", n_l == 350 and not jumi_l and "analyysi ei ole edennyt" not in err_l)

    # selaimen lisaviive (WebNaytto.reaaliaika_haluttu): kiri tauolle, kuva etenee oikealla nopeudella (video-aika / seinakello); ilman sita kuva kiri (VOD: lukija ja analyysi nopeita)
    def kuvan_nopeus(ajat):
        return (ajat[-1][1] - ajat[0][1]) / max(ajat[-1][0] - ajat[0][0], 1e-9)
    ajat_k, ajat_r = [], []
    n_k, jumi_k, _, kesto_k = aja_putki(kopiojono=(0, 0), n=150, reaaliaika=lambda: False, ajat=ajat_k)
    n_r, jumi_r, err_r, kesto_r = aja_putki(kopiojono=(0, 0), n=150, reaaliaika=lambda: True, ajat=ajat_r)
    v_k, v_r = kuvan_nopeus(ajat_k), kuvan_nopeus(ajat_r)
    tarkista("aja_reaaliaika (kiri): ilman selaimen lisaviivetta kuva kiri (nopeus yli 1,8x)", n_k == 150 and not jumi_k and v_k > 1.8, f"{n_k} ruutua, {v_k:.2f}x, {kesto_k:.1f} s")
    tarkista("aja_reaaliaika (kiri): selaimen lisaviive (reaaliaika_haluttu) pysayttaa kirin: kaikki ruudut nakyvat, kuva etenee oikealla nopeudella (~1x)", n_r == 150 and not jumi_r and 0.85 <= v_r <= 1.15,
             f"{n_r} ruutua, {v_r:.2f}x, {kesto_r:.1f} s: {err_r[-150:]}")
    tarkista("aja_reaaliaika: kuvan aika videossa (f / fps) kulkee naytolle: 1. ruutu 0 s, peraperaiset 1/30 s valein", abs(ajat_r[0][1]) < 1e-9 and abs(ajat_r[1][1] - 1 / 30) < 1e-9 and abs(ajat_r[-1][1] - 149 / 30) < 1e-9)
    ajat_v = []
    t_alku = time.time()
    n_v2, jumi_v2, _, _ = aja_putki(kopiojono=(0, 0), n=450, reaaliaika=lambda: time.time() - t_alku < 3.0, ajat=ajat_v)          # ensin 3 s reaaliaikaa (viive 1 s: ~2 s kuvia), sitten kiri jatkuu
    eka = [x for x in ajat_v if x[0] - t_alku < 2.9]
    tarkista("aja_reaaliaika (kiri): lisaviive pois kesken ajon -> kuva 1x ensin ja kiri taas sen jalkeen (450 ruutua = 15 s videota nakyy alle 6 s:ssa)",
             n_v2 == 450 and not jumi_v2 and 40 <= len(eka) <= 66 and 0.85 <= kuvan_nopeus(eka) <= 1.15 and ajat_v[-1][0] - t_alku < 6.0,
             f"1x-vaiheessa {len(eka)} ruutua, {kuvan_nopeus(eka) if len(eka) > 1 else None}x, kesto {ajat_v[-1][0] - t_alku:.1f} s")

    # Jumivahti: raportti, kun ajo ei etene; uudelleen 5x / 15x / 60x ajan jalkeen; eteneminen (laskuri, lisalaskuri, vaihe) aloittaa alusta
    kello, laskuri, tulosteet = [1000.0], [0], []
    v = nl.Jumivahti(lambda: laskuri[0], 10.0, tulosta=tulosteet.append, kello=lambda: kello[0])
    v.kuvaus = lambda: "tilateksti"
    v.tarkista(1000.0)
    tarkista("jumivahti: ei raporttia ennen rajaa", v.tarkista(1009.0) is None and not tulosteet)
    r = v.tarkista(1010.0)
    tarkista("jumivahti: raportti rajan tayttyessa: aika, vaihe, tila ja saikeiden pinot", r is not None and "ei ole edennyt 10 s" in r and "vaihe: ajo" in r and "Tila: tilateksti" in r and "[MainThread]" in r and tulosteet == [r], (r or "")[:200])
    tarkista("jumivahti: samaa rajaa ei toisteta; uudet raportit 5x, 15x ja 60x ajan jalkeen, sen jalkeen ei enempaa",
             v.tarkista(1030.0) is None and v.tarkista(1050.0) is not None and v.tarkista(1149.0) is None and v.tarkista(1150.0) is not None and v.tarkista(1600.0) is not None and v.tarkista(5000.0) is None and v.raportteja == 4)
    laskuri[0] += 1
    tarkista("jumivahti: eteneminen (laskuri) aloittaa alusta", v.tarkista(1700.0) is None and v.tarkista(1709.0) is None and v.tarkista(1710.0) is not None)
    v.vaihe("tallenteen viimeistely")
    tarkista("jumivahti: vaiheen vaihtuminen on etenemista ja vaihe nakyy raportissa", v.tarkista(1800.0) is None and "vaihe: tallenteen viimeistely" in (v.tarkista(1810.0) or ""))
    piirretty = [0]
    v.lisalaskurit.append(lambda: piirretty[0])
    v.tarkista(2000.0)
    piirretty[0] += 5
    tarkista("jumivahti: lisalaskuri (piirretyt ruudut) on etenemista", v.tarkista(2009.0) is None and v.tarkista(2018.0) is None and v.tarkista(2020.0) is not None)
    v2 = nl.Jumivahti(lambda: 1 / 0, 10.0, tulosta=tulosteet.append, kello=lambda: kello[0])
    v2.tarkista(0.0)
    tarkista("jumivahti: tilaa ei voi lukea -> ei raportoida", v2.tarkista(100.0) is None and v2.tarkista(1000.0) is None)
    v3 = nl.Jumivahti(lambda: 0, 10.0, tulosta=lambda t: None, kello=lambda: 0.0)
    v3.kuvaus = lambda: 1 / 0
    v3.tarkista(0.0)
    tarkista("jumivahti: tilan lukuvirhe ei estaa raporttia (pinot tulevat silti)", "Tilan luku epaonnistui" in (v3.tarkista(10.0) or "") and "Saikeiden pinot" in v3.raportti(10.0))
    # saikeiden_pinot: odottava saie nakyy, joutilas laskentapoolin tyosaie ei
    seis = threading.Event()
    odottaja = threading.Thread(target=seis.wait, name="testi-odottaja", daemon=True)
    odottaja.start()
    pooli = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="testipooli")
    pooli.submit(lambda: 1).result()
    time.sleep(0.05)
    rivit = nl.saikeiden_pinot()
    tarkista("saikeiden_pinot: odottava saie ja paasaie nakyvat, joutilas poolisaie ei", any("[testi-odottaja]" in x and "wait" in x for x in rivit) and any("[MainThread]" in x for x in rivit) and not any("testipooli" in x for x in rivit), "\n".join(rivit)[:400])
    seis.set()
    pooli.shutdown()
    # jumivahti-saie: raportoi itse (eika raportoi omaa pinoaan)
    saie_tulosteet = []
    vs = nl.Jumivahti(lambda: 0, 0.3, tulosta=saie_tulosteet.append, vali_s=0.05).kaynnista()
    time.sleep(1.0)
    vs.sulje()
    tarkista("jumivahti-saie: raportoi, kun ajo ei etene, eika oma saie ole pinoissa", len(saie_tulosteet) >= 1 and "[jumivahti]" not in saie_tulosteet[0] and "vaihe: ajo" in saie_tulosteet[0], (saie_tulosteet or [""])[0][:200])
    tarkista("jumivahti 0 = pois: saietta ei kaynnisteta", nl.Jumivahti(lambda: 0, 0).kaynnista()._saie is None)


def testaa_pelaajatilasto():
    print("pelaajatilasto (tools/pelaajatilasto.py): pelaajakohtainen Mediaani ja STD: Myötä / Vasta (kierron suunta) x Liuku, Heitto, Tönäisy (= nopeus jalkeen - ennen) ja Hidastuvuus, heitto-CSV:sta")
    import contextlib
    import csv as csv_mod
    import io
    import shutil
    import statistics
    import tempfile
    import pelaajatilasto as pt

    def virhe_viesti(fn, *a, **k):
        try:
            fn(*a, **k)
        except ValueError as e:
            return str(e)
        return None
    # pelaajajako
    tarkista("jako: 4 pelaajaa = kivet 2+2+2+2, 3 = 3+3+2, 2 = 4+4, 1 = 8, 5 = 2+2+2+1+1; 2,3,3 sellaisenaan", [pt.jako(x) for x in ("4", "3", "2", "1", "5", "2,3,3")] == [[2, 2, 2, 2], [3, 3, 2], [4, 4], [8], [2, 2, 2, 1, 1], [2, 3, 3]])
    virheet = 0
    for x in ("0", "9", "a", "", "3,0,5", "2,-1"):
        try:
            pt.jako(x)
        except ValueError:
            virheet += 1
    tarkista("jako: virheelliset maarat hylataan (0, 9, teksti, tyhja, nolla tai negatiivinen kivimaara)", virheet == 6, str(virheet))
    # kierron suunta: Myötä = myotapaivaan (kierre +), Vasta = vastapaivaan (kierre -), kuten kuvan paneelissa
    tarkista("kierron suunta: kierre + = myotapaivaan (Myötä, -1), - = vastapaivaan (Vasta, +1); desimaalipilkku kelpaa", [pt.kierron_suunta({"kierre": x}) for x in ("2.5", "-0,5", "+3")] == [-1, 1, -1])
    tarkista("kierron suunta: kierre puuttuu -> paatellaan: irroitus_delta_cm = (heitto_T_cm - liuku_T_cm) * suunta", pt.kierron_suunta({"kierre": "", "irroitus_delta_cm": "12.0", "heitto_T_cm": "30.0", "liuku_T_cm": "18.0"}) == 1
             and pt.kierron_suunta({"kierre": "", "irroitus_delta_cm": "12.0", "heitto_T_cm": "18.0", "liuku_T_cm": "30.0"}) == -1 and pt.kierron_suunta({"irroitus_delta_cm": "-12", "heitto_T_cm": "18", "liuku_T_cm": "30"}) == 1)
    tarkista("kierron suunta: ei suuntaa tai epavarma (ei sarakkeita, kierre 0 ja tyhja delta, heiton ja liun ero alle 0,2 cm) -> 0", pt.kierron_suunta({}) == 0 and pt.kierron_suunta({"kierre": "0", "irroitus_delta_cm": ""}) == 0
             and pt.kierron_suunta({"irroitus_delta_cm": "0.1", "heitto_T_cm": "30.1", "liuku_T_cm": "30.0"}) == 0 and pt.kierron_suunta({"irroitus_delta_cm": "5", "heitto_T_cm": "30.0", "liuku_T_cm": "30.1"}) == 0)
    tarkista("kierron suunta: kierre ratkaisee ensin (ristiriitainen delta ei yliaja sita)", pt.kierron_suunta({"kierre": "-1.0", "irroitus_delta_cm": "12", "heitto_T_cm": "18", "liuku_T_cm": "30"}) == 1)
    # synteettinen peli: 3 paata, molemmat joukkueet 8 kivea / paa; kivi pariton = myotapaivaan (Myötä), parillinen = vastapaivaan (Vasta), joten jokaisella pelaajalla 3 + 3 heittoa; arvot riippuvat pelaajasta, paasta,
    # kivesta ja suunnasta (tunnetut mediaanit ja hajonnat, laskettu alla kaavoista erikseen)
    kentat = ["heitto", "vari", "kivi_nro", "puoli", "paa", "kierre", "irroitus_delta_cm", "liuku_T_cm", "heitto_T_cm", "merkki_T_cm", "liuku_merkista_cm", "heitto_merkista_cm",
              "nopeus_ennen_m_s", "nopeus_jalkeen_m_s", "liun_hidastuvuus_m_s2", "hidastuvuus_m_s2", "vakaa"]
    vanhat_kentat = [k for k in kentat if k not in ("merkki_T_cm", "liuku_merkista_cm", "heitto_merkista_cm")]                 # vanha CSV: ei merkista laskettuja sarakkeita

    def arvot(e, vari, k):
        p = (k + 1) // 2 + (4 if vari == "punainen" else 0)
        s = -1 if k % 2 else 1                                                                  # kierron suunta kuten kierron_merkki: +1 vastapaivaan, -1 myotapaivaan
        liuku_m = 2.0 * p + 0.5 * e + 0.1 * k + (3.0 if s < 0 else -3.0)
        heitto_m = liuku_m + 1.5 + 0.2 * e
        T = 5.0 + k                                                                             # maalimerkin paikka T-viivalla keskiviivasta
        ero_v = 0.002 * p + 0.001 * e + (0.004 if s < 0 else 0.0)
        return dict(p=p, s=s, liuku_m=liuku_m, heitto_m=heitto_m, T=T, liuku_T=T + liuku_m * s, heitto_T=T + heitto_m * s, delta=heitto_m - liuku_m, kierre=-s * (2.0 + 0.1 * k), ennen=2.0 + 0.01 * p, ero_v=ero_v,
                    tonaisy=ero_v, liu_hid=0.01 * p + 0.001 * e + 0.0001 * k, vap_hid=0.05 + 0.002 * p + 0.0005 * e)

    def peli(paita=3, pois=(), kierre_pois=(), suunta_pois=(), merkki_pois=(), vapaa_huono=(), epavakaa=()):
        """Heitto-CSV:n rivit (dict). pois: puuttuvat heitot (paa, vari, kivi); kierre_pois: kierre tyhja, mutta irroitus_delta_cm on (suunta paatellaan); suunta_pois: suunta tuntematon (kierre, delta ja merkista-sarakkeet
        tyhjia); merkki_pois: maalimerkki puuttuu (merkki_T_cm, liuku_merkista_cm, heitto_merkista_cm tyhjia); vapaa_huono: vapaan lennon hidastuvuus negatiivinen; epavakaa: vakaa = 0."""
        rivit, n = [], 0
        for e in range(1, paita + 1):
            for k in range(1, 9):
                for vari in ("keltainen", "punainen"):
                    n += 1
                    x = (e, vari, k)
                    if x in pois:
                        continue
                    a = arvot(e, vari, k)
                    tuntematon, ei_merkkia = x in suunta_pois, x in merkki_pois
                    rivit.append({"heitto": str(n), "vari": vari, "kivi_nro": str(k), "puoli": "vasen" if e % 2 else "oikea", "paa": str(e),
                                  "kierre": "" if (x in kierre_pois or tuntematon) else f"{a['kierre']:.1f}", "irroitus_delta_cm": "" if tuntematon else f"{a['delta']:.1f}", "liuku_T_cm": f"{a['liuku_T']:.1f}", "heitto_T_cm": f"{a['heitto_T']:.1f}",
                                  "merkki_T_cm": "" if ei_merkkia else f"{a['T']:.1f}", "liuku_merkista_cm": "" if (ei_merkkia or tuntematon) else f"{a['liuku_m']:.1f}", "heitto_merkista_cm": "" if (ei_merkkia or tuntematon) else f"{a['heitto_m']:.1f}",
                                  "nopeus_ennen_m_s": f"{a['ennen']:.2f}", "nopeus_jalkeen_m_s": f"{a['ennen'] + a['ero_v']:.3f}", "liun_hidastuvuus_m_s2": f"{a['liu_hid']:.4f}",
                                  "hidastuvuus_m_s2": f"{-0.02 if x in vapaa_huono else a['vap_hid']:.4f}", "vakaa": "0" if x in epavakaa else "1"})
        return rivit
    SUUNNAT = (-1, -1, -1, 1, 1, 1, None)                                                       # sarakkeiden jarjestys: Myötä Liuku, Heitto, Tönäisy; Vasta Liuku, Heitto, Tönäisy; Hidastuvuus
    LIUKU_M = ("liuku_m", "heitto_m", "tonaisy", "liuku_m", "heitto_m", "tonaisy", "liu_hid")
    LIUKU_T = ("liuku_T", "heitto_T", "tonaisy", "liuku_T", "heitto_T", "tonaisy", "liu_hid")
    VAPAA_M = ("liuku_m", "heitto_m", "tonaisy", "liuku_m", "heitto_m", "tonaisy", "vap_hid")

    def vertaa(t, vari, q, mittarit=LIUKU_M, pois=(), suunta_pois=(), merkki_pois=(), vapaa_pois=(), populaatio=False, paat=(1, 2, 3)):
        """Vertaa pelaajan (vari, q = 1-4: kivet 2q-1 ja 2q) tulosrivia generaattorin kaavoista erikseen laskettuihin Mediaaniin, STD:hen ja n:aan (kaikki 7 saraketta); palauttaa '' tai virheen kuvauksen."""
        for i in range(7):
            lukuja = []
            for e in paat:
                for k in (2 * q - 1, 2 * q):
                    x = (e, vari, k)
                    a = arvot(e, vari, k)
                    if x in pois or (SUUNNAT[i] is not None and (x in suunta_pois or a["s"] != SUUNNAT[i])) or (i in (0, 1, 3, 4) and x in merkki_pois) or (i == 6 and x in vapaa_pois):
                        continue
                    lukuja.append(a[mittarit[i]])
            med = statistics.median(lukuja) if lukuja else None
            std = (statistics.pstdev(lukuja) if lukuja else None) if populaatio else (statistics.stdev(lukuja) if len(lukuja) >= 2 else None)
            ok = t["n"][i] == len(lukuja) and (t["mediaani"][i] is None) == (med is None) and (t["std"][i] is None) == (std is None)
            ok = ok and (med is None or abs(t["mediaani"][i] - med) < 1e-9) and (std is None or abs(t["std"][i] - std) < 1e-9)
            if not ok:
                return f"{vari} {q} sarake {i}: n {t['n'][i]} / {len(lukuja)}, mediaani {t['mediaani'][i]} / {med}, STD {t['std'][i]} / {std}"
        return ""

    def vertaa_kaikki(tulokset, **k):
        return "; ".join(x for x in (vertaa(t, t["joukkue"], t["pelaaja"], **k) for t in tulokset) if x)
    jaot4 = {"keltainen": pt.jako("4"), "punainen": pt.jako("4")}
    a_liu, huom_liu = pt.mitta_asetukset(kentat)
    tarkista("mitta_asetukset: merkista laskettu Liuku ja Heitto, Hidastuvuus = liun_hidastuvuus_m_s2, ei huomautuksia", (a_liu["liuku"], a_liu["heitto"], a_liu["hid"], a_liu["vapaa"]) == ("liuku_merkista_cm", "heitto_merkista_cm", "liun_hidastuvuus_m_s2", False) and huom_liu == [], str(a_liu))
    a_vap, _ = pt.mitta_asetukset(kentat, "vapaa")
    r0 = {"kierre": "1.5", "liuku_merkista_cm": "4.0", "heitto_merkista_cm": "6,5", "nopeus_ennen_m_s": "2.000", "nopeus_jalkeen_m_s": "2.040", "liun_hidastuvuus_m_s2": "0,05", "hidastuvuus_m_s2": "0.07", "vakaa": "1"}
    m = pt.mitat(r0, a_liu)
    tarkista("mitat: suunta (kierre + = Myötä), Liuku ja Heitto merkista, Tönäisy = nopeus jalkeen - nopeus ennen, Hidastuvuus = liun_hidastuvuus_m_s2", m[0] == -1 and m[1][:2] == [4.0, 6.5] and abs(m[1][2] - 0.04) < 1e-12 and m[2] == 0.05, str(m))
    tarkista("mitat: vapaa -> Hidastuvuus = hidastuvuus_m_s2", pt.mitat(r0, a_vap)[2] == 0.07)
    tarkista("mitat: vapaa: epavakaa heitto, negatiivinen tai yli 0,25 -> ei lukua (kuten paneelin ?); liuku-tilassa liun hidastuvuus kelpaa silti", all(pt.mitat(dict(r0, **x), a_vap)[2] is None for x in ({"vakaa": "0"}, {"hidastuvuus_m_s2": "-0.01"}, {"hidastuvuus_m_s2": "0.26"}))
             and pt.mitat(dict(r0, hidastuvuus_m_s2="-0.01", vakaa="0"), a_liu)[2] == 0.05)
    tarkista("mitat: puuttuva nopeus -> Tönäisy tyhja; tyhja Liuku -> tyhja", pt.mitat(dict(r0, nopeus_jalkeen_m_s=""), a_liu)[1][2] is None and pt.mitat(dict(r0, liuku_merkista_cm=""), a_liu)[1][0] is None)
    tulokset, var = pt.laske(peli(), kentat, jaot4)
    tarkista("4 + 4 pelaajaa: kahdeksan riviä, 6 heittoa pelaajaa kohti (3 Myötä + 3 Vasta), n = 3 jokaisessa Myötä- ja Vasta-luvussa ja 6 Hidastuvuudessa, ei varoituksia",
             len(tulokset) == 8 and all((t["heittoja"], t["myota"], t["vasta"], t["n"]) == (6, 3, 3, (3, 3, 3, 3, 3, 3, 6)) for t in tulokset) and var == [], f"{[(t['heittoja'], t['myota'], t['vasta'], t['n']) for t in tulokset[:2]]} {var}")
    tarkista("kaikki 7 saraketta (Mediaani, STD, n) kaikille 8 pelaajalle samat kuin generaattorin kaavoista erikseen laskettuina (statistics: STD n - 1)", vertaa_kaikki(tulokset) == "", vertaa_kaikki(tulokset))
    t2 = tulokset[1]                                                                             # keltainen, pelaaja 2 (kivet 3-4)
    tarkista("pelaaja 2 (kivet 3-4): Myötä-Liuku = kivi 3 (pariton), Vasta-Liuku = kivi 4; Myötä- ja Vasta-lukujen erotus nakyy (mediaanit eri)", t2["kivet"] == "3-4" and t2["mediaani"][0] != t2["mediaani"][3] and abs(t2["mediaani"][0] - statistics.median([arvot(e, "keltainen", 3)["liuku_m"] for e in (1, 2, 3)])) < 1e-9
             and abs(t2["mediaani"][3] - statistics.median([arvot(e, "keltainen", 4)["liuku_m"] for e in (1, 2, 3)])) < 1e-9, str(t2["mediaani"]))
    tarkista("Tönäisy = nopeus irroituksen jalkeen - ennen (Myötä ja Vasta erikseen)", abs(t2["mediaani"][2] - statistics.median([arvot(e, "keltainen", 3)["tonaisy"] for e in (1, 2, 3)])) < 1e-9 and abs(t2["mediaani"][5] - statistics.median([arvot(e, "keltainen", 4)["tonaisy"] for e in (1, 2, 3)])) < 1e-9)
    tpop, _ = pt.laske(peli(), kentat, jaot4, populaatio=True)
    tarkista("STD populaationa (jakaja n): --std-populaatio, kaikki sarakkeet", vertaa_kaikki(tpop, populaatio=True) == "", vertaa_kaikki(tpop, populaatio=True))
    punainen_p1 = tulokset[4]
    tarkista("toinen joukkue lasketaan omana ryhmanaan (punainen pelaaja 1 = kivet 1-2)", punainen_p1["joukkue"] == "punainen" and punainen_p1["pelaaja"] == 1 and punainen_p1["kivet"] == "1-2")
    # eri pelaajamaarat joukkueittain: keltaisessa 4, punaisessa 3 (kivet 1-3, 4-6, 7-8)
    t43, _ = pt.laske(peli(), kentat, {"keltainen": pt.jako("4"), "punainen": pt.jako("3")})
    pun = [t for t in t43 if t["joukkue"] == "punainen"]
    tarkista("keltaisessa 4 ja punaisessa 3 pelaajaa: punaisen kivet 1-3, 4-6, 7-8 ja heittoja 9, 9, 6", len(t43) == 7 and [t["kivet"] for t in pun] == ["1-3", "4-6", "7-8"] and [t["heittoja"] for t in pun] == [9, 9, 6], str([(t["kivet"], t["heittoja"]) for t in pun]))
    tarkista("kolmen pelaajan jaossa Myötä + Vasta = kaikki heitot (kivet 1-3: pariton-parillinen-pariton = 6 Myötä + 3 Vasta)", [(t["myota"], t["vasta"]) for t in pun] == [(6, 3), (3, 6), (3, 3)], str([(t["myota"], t["vasta"]) for t in pun]))
    t_oma, _ = pt.laske(peli(), kentat, {"keltainen": pt.jako("4"), "punainen": pt.jako("2,3,3")})
    tarkista("oma kivijako 2,3,3: kivet 1-2, 3-5, 6-8", [t["kivet"] for t in t_oma if t["joukkue"] == "punainen"] == ["1-2", "3-5", "6-8"])
    # puutteellinen paa: varoitus ja --ohita-puutteelliset
    huono = peli(pois={(2, "punainen", 5)})
    tv, var = pt.laske(huono, kentat, jaot4)
    tarkista("puutteellinen paa (punaiselta puuttuu heitto paassa 2): varoitus nimeaa paan ja joukkueen", len(var) == 1 and "paa 2" in var[0] and "punainen 7 / 8" in var[0], str(var))
    tarkista("puutteellisen paan tulokset: puuttuvan kiven pelaajalla 5 heittoa (Myötä 2, Vasta 3), muut luvut samat kuin kaavoista", vertaa_kaikki(tv, pois={(2, "punainen", 5)}) == "" and (tv[6]["heittoja"], tv[6]["myota"], tv[6]["vasta"]) == (5, 2, 3), vertaa_kaikki(tv, pois={(2, "punainen", 5)}))
    to, var2 = pt.laske(huono, kentat, jaot4, ohita_puutteelliset=True)
    tarkista("--ohita-puutteelliset: paan 2 heitot pois kaikilta (4 heittoa pelaajaa kohti), varoitus silti", all(t["heittoja"] == 4 for t in to) and len(var2) == 1 and vertaa_kaikki(to, paat=(1, 3)) == "", str([t["heittoja"] for t in to]))
    # kierron suunta tuntematon: ei Myötä- eika Vasta-luvuissa, mutta Hidastuvuudessa; huomautus kertoo maaran
    tunt = {(2, "keltainen", 3), (3, "keltainen", 3), (1, "keltainen", 4)}
    tt, var3 = pt.laske(peli(suunta_pois=tunt), kentat, jaot4)
    tarkista("suunta tuntematon 3 heitolla: pois Myötä- ja Vasta-luvuista (myos Liuku ja Heitto), Hidastuvuudessa mukana (n = 6); huomautus", vertaa_kaikki(tt, suunta_pois=tunt) == "" and (tt[1]["heittoja"], tt[1]["myota"], tt[1]["vasta"]) == (6, 1, 2)
             and tt[1]["n"] == (1, 1, 1, 2, 2, 2, 6) and len(var3) == 1 and var3[0].startswith("3 heitolta puuttuu kierron suunta"), f"{vertaa_kaikki(tt, suunta_pois=tunt)} {var3}")
    # kierre tyhja, mutta irroitus_delta_cm on: suunta paatellaan, tulos sama kuin taydellisella aineistolla
    kp = {(1, "keltainen", 3), (2, "punainen", 6), (3, "punainen", 5)}
    tk, var4 = pt.laske(peli(kierre_pois=kp), kentat, jaot4)
    tarkista("kierre tyhja kolmella heitolla: suunta paatellaan irroitus_delta_cm:sta ja heiton / liun erotuksesta, tulos tasmalleen sama kuin taydellisella aineistolla, ei huomautuksia", tk == tulokset and var4 == [], str(var4))
    # maalimerkki puuttuu: Liuku ja Heitto tyhjia, Tönäisy ja Hidastuvuus ennallaan
    mp = {(1, "keltainen", 3), (2, "keltainen", 3), (3, "keltainen", 4)}
    tm, var5 = pt.laske(peli(merkki_pois=mp), kentat, jaot4)
    tarkista("maalimerkki puuttuu kolmelta heitolta: pois Liuku- ja Heitto-luvuista (n pienempi), Tönäisy, Hidastuvuus ja heittomaarat ennallaan", vertaa_kaikki(tm, merkki_pois=mp) == "" and tm[1]["n"] == (1, 1, 3, 2, 2, 3, 6) and tm[1]["heittoja"] == 6 and var5 == [], f"{vertaa_kaikki(tm, merkki_pois=mp)} {tm[1]['n']}")
    # vanha CSV (ei merkista laskettuja sarakkeita): Liuku ja Heitto keskiviivasta, huomautus
    vanha_rivit = [{k: r[k] for k in vanhat_kentat} for r in peli()]
    tvk, var6 = pt.laske(vanha_rivit, vanhat_kentat, jaot4)
    tarkista("vanha CSV (ei liuku_merkista_cm / heitto_merkista_cm): Liuku ja Heitto keskiviivasta (liuku_T_cm, heitto_T_cm), suunnat ja muut luvut ennallaan, huomautus ensimmaisena", vertaa_kaikki(tvk, mittarit=LIUKU_T) == "" and len(var6) == 1 and "vanha CSV" in var6[0] and "keskiviivasta" in var6[0], f"{vertaa_kaikki(tvk, mittarit=LIUKU_T)} {var6}")
    # Hidastuvuus: vapaan lennon arvo (kuten paneelissa): vain vakaat heitot ja arvot 0 ... 0,25
    vh = {(1, "keltainen", 3), (2, "keltainen", 4)}
    ev = {(3, "keltainen", 3), (3, "punainen", 2)}
    tvp, var7 = pt.laske(peli(vapaa_huono=vh, epavakaa=ev), kentat, jaot4, hidastuvuus="vapaa")
    tarkista("Hidastuvuus = vapaa: hidastuvuus_m_s2, pois negatiiviset ja epavakaat heitot (pelaajalla 2: 6 - 3 = 3); Liuku, Heitto ja Tönäisy ennallaan", vertaa_kaikki(tvp, mittarit=VAPAA_M, vapaa_pois=vh | ev) == "" and tvp[1]["n"][6] == 3 and var7 == [], f"{vertaa_kaikki(tvp, mittarit=VAPAA_M, vapaa_pois=vh | ev)} {tvp[1]['n']}")
    tl, _ = pt.laske(peli(vapaa_huono=vh, epavakaa=ev), kentat, jaot4)
    tarkista("Hidastuvuus = liuku (oletus): vapaan lennon epaluotettavuus ei vaikuta (liun_hidastuvuus_m_s2, n = 6)", tl == tulokset)
    tarkista("hidastuvuus: virheellinen arvo -> ValueError", "hidastuvuus" in (virhe_viesti(pt.laske, peli(), kentat, jaot4, hidastuvuus="x") or "") and "hidastuvuus" in (virhe_viesti(pt.mitta_asetukset, kentat, "") or ""))
    ilman_hid = [k for k in kentat if k not in ("liun_hidastuvuus_m_s2", "hidastuvuus_m_s2", "vakaa")]
    th, var8 = pt.laske([{k: r[k] for k in ilman_hid} for r in peli()], ilman_hid, jaot4)
    tarkista("CSV:ssa ei hidastuvuus-saraketta: Hidastuvuus tyhja (n = 0) ja huomautus; muut luvut ennallaan", all(t["n"][6] == 0 and t["mediaani"][6] is None for t in th) and any("liun_hidastuvuus_m_s2" in v for v in var8) and [t["mediaani"][:6] for t in th] == [t["mediaani"][:6] for t in tulokset], str(var8))
    ilman_vakaa = [k for k in kentat if k != "vakaa"]
    tnv, _ = pt.laske([{k: r[k] for k in ilman_vakaa} for r in peli(vapaa_huono=vh)], ilman_vakaa, jaot4, hidastuvuus="vapaa")
    tarkista("Hidastuvuus = vapaa, CSV:ssa ei vakaa-saraketta: vain arvoalue 0 ... 0,25 rajaa (pelaajalla 2 negatiiviset pois: 6 - 2 = 4)", tnv[1]["n"][6] == 4, str(tnv[1]["n"]))
    # puuttuvia mittauksia: n ja tilastot laskevat vain saatavilla olevista; yksi arvo -> ei hajontaa; ei arvoja -> ei mediaania
    rivit_t = peli()
    for r in rivit_t:
        if r["vari"] == "keltainen" and r["kivi_nro"] == "1" and r["paa"] in ("1", "2"):
            r["nopeus_jalkeen_m_s"] = ""
    tt1, _ = pt.laske(rivit_t, kentat, jaot4)
    tarkista("puuttuvia nopeuksia: Tönäisy-n pienempi (1 arvo -> mediaani olemassa, STD tyhja), muut luvut ja heittoja ennallaan", tt1[0]["n"] == (3, 3, 1, 3, 3, 3, 6) and tt1[0]["mediaani"][2] is not None and tt1[0]["std"][2] is None and tt1[0]["std"][0] is not None and tt1[0]["heittoja"] == 6)
    for r in rivit_t:
        if r["vari"] == "keltainen" and r["kivi_nro"] == "1":
            r["nopeus_jalkeen_m_s"] = ""
    tt0, _ = pt.laske(rivit_t, kentat, jaot4)
    tarkista("ei yhtaan Tönäisya (Myötä): mediaani ja STD tyhjia, heittoja silti 6", tt0[0]["n"][2] == 0 and tt0[0]["mediaani"][2] is None and tt0[0]["std"][2] is None and tt0[0]["heittoja"] == 6)
    # paa vanhoissa CSV:issa: ilman saraketta paa vaihtuu heittosuunnan (puoli) mukana
    ilman_paata = [{k: v for k, v in r.items() if k != "paa"} for r in peli()]
    tarkista("ilman paa-saraketta paat paatellaan puolesta (3 paata)", sorted(set(pt.paa_numerot(ilman_paata, list(ilman_paata[0])))) == [1, 2, 3])
    # taulukon tuloste: otsikkorivit kuten Excelissa
    rivit_tul = pt.taulukko(tulokset)
    r0_, r1_, r2_ = rivit_tul[:3]
    mediaaneja = [i for i in range(len(r2_)) if r2_.startswith("Mediaani", i)]
    tarkista("taulukko: otsikkorivit Myötä / Vasta, Liuku Heitto Tönäisy Liuku Heitto Tönäisy Hidastuvuus ja 7 x Mediaani + STD; 8 pelaajariviä", len(rivit_tul) == 11 and "Myötä" in r0_ and "Vasta" in r0_ and "Liuku" not in r0_ and r1_.split() == ["Liuku", "Heitto", "Tönäisy", "Liuku", "Heitto", "Tönäisy", "Hidastuvuus"]
             and r2_.count("Mediaani") == 7 and r2_.count("STD") == 7 and r2_.startswith("joukkue"), "\n".join(rivit_tul[:4]))
    tarkista("taulukko: Myötä keskitetty ensimmaisen kolmen sarakeparin ylle ja Vasta seuraavien kolmen ylle", len(mediaaneja) == 7 and mediaaneja[0] <= r0_.index("Myötä") < mediaaneja[3] and mediaaneja[3] <= r0_.index("Vasta") < mediaaneja[6], f"{mediaaneja} {r0_.index('Myötä')} {r0_.index('Vasta')}")
    # CSV-tiedostot: pilkku- ja puolipisteerotin, desimaalipilkku, UTF-8 BOM; oletustulostiedosto; --fi
    tmp = tempfile.mkdtemp()
    try:
        rivit = peli()

        def kirjoita_peli(polku, rivit_, kenttalista, fi=False):
            with open(polku, "w", newline="", encoding="utf-8-sig" if fi else "utf-8") as fh:
                w = csv_mod.writer(fh, delimiter=";" if fi else ",")
                w.writerow(kenttalista + ["muu"])
                for r in rivit_:
                    w.writerow([r[k].replace(".", ",") if fi and k not in ("heitto", "vari", "kivi_nro", "puoli", "paa") else r[k] for k in kenttalista] + ["x"])
        pol = os.path.join(tmp, "heitot_peli.csv")
        kirjoita_peli(pol, rivit, kentat)
        pol_fi = os.path.join(tmp, "heitot_fi.csv")
        kirjoita_peli(pol_fi, rivit, kentat, fi=True)
        ulos = io.StringIO()
        with contextlib.redirect_stdout(ulos):
            rc = pt.main([pol, "--pelaajia", "4"])
        teksti = ulos.getvalue()
        tarkista("main: tulostaa taulukon (Myötä, Vasta, Liuku, Heitto, Tönäisy, Hidastuvuus, Mediaani, STD, 8 pelaajaa) ja tallentaa <syote>_pelaajat.csv", rc == 0 and all(x in teksti for x in ("Myötä", "Vasta", "Liuku", "Heitto", "Tönäisy", "Hidastuvuus", "Mediaani", "STD"))
                 and teksti.count("keltainen  ") + teksti.count("punainen   ") >= 8 and os.path.isfile(os.path.join(tmp, "heitot_peli_pelaajat.csv")), teksti[:400])
        with open(os.path.join(tmp, "heitot_peli_pelaajat.csv"), newline="", encoding="utf-8") as fh:
            rivit_ulos = list(csv_mod.reader(fh))
        tarkista("tulos-CSV: ryhmarivi (Myötä 6 sarakkeen paalla, Vasta 6:n), suurerivi ja Mediaani / STD -rivi kuten Excelissa; n-lohko lopussa; 3 otsikkoriviä + 8 pelaajariviä",
                 len(rivit_ulos) == 11 and rivit_ulos[0][6] == "Myötä" and rivit_ulos[0][12] == "Vasta" and all(x == "" for i, x in enumerate(rivit_ulos[0][:20]) if i not in (6, 12)) and rivit_ulos[0][20] == "n"
                 and rivit_ulos[1][6:20] == ["Liuku", "", "Heitto", "", "Tönäisy", "", "Liuku", "", "Heitto", "", "Tönäisy", "", "Hidastuvuus", ""] and rivit_ulos[2][:6] == ["joukkue", "pelaaja", "kivet", "heittoja", "n myötä", "n vasta"]
                 and rivit_ulos[2][6:20] == ["Mediaani", "STD"] * 7 and rivit_ulos[2][20:27] == ["Myötä Liuku", "Myötä Heitto", "Myötä Tönäisy", "Vasta Liuku", "Vasta Heitto", "Vasta Tönäisy", "Hidastuvuus"], str(rivit_ulos[:3]))
        tarkista("tulos-CSV: pelaajarivi: tunnisteet, heittomaarat, 14 lukua ja n-lohko", rivit_ulos[3][:6] == ["keltainen", "1", "1-2", "6", "3", "3"] and len(rivit_ulos[3]) == 27 and rivit_ulos[3][20:] == ["3", "3", "3", "3", "3", "3", "6"], str(rivit_ulos[3]))
        tarkista("tulos-CSV: arvot desimaalipisteella (2 / 2 / 4 desimaalia) ja samat kuin laskennassa", abs(float(rivit_ulos[3][6]) - round(tulokset[0]["mediaani"][0], 2)) < 1e-9 and abs(float(rivit_ulos[3][10]) - round(tulokset[0]["mediaani"][2], 4)) < 1e-9
                 and abs(float(rivit_ulos[3][18]) - round(tulokset[0]["mediaani"][6], 4)) < 1e-9, str(rivit_ulos[3][6:20]))
        with contextlib.redirect_stdout(io.StringIO()):
            rc2 = pt.main([pol_fi, "--keltainen", "4", "--punainen", "3", "--fi", "--ulos", os.path.join(tmp, "fi_ulos.csv")])
        with open(os.path.join(tmp, "fi_ulos.csv"), "rb") as fh:
            raaka = fh.read()
        with open(os.path.join(tmp, "fi_ulos.csv"), newline="", encoding="utf-8-sig") as fh:
            rivit_fi = list(csv_mod.reader(fh, delimiter=";"))
        tarkista("puolipisteeroteltu syote desimaalipilkuilla luetaan; --fi: erotin ;, desimaalipilkku ja BOM; 4 + 3 pelaajaa = 7 riviä", rc2 == 0 and raaka.startswith(b"\xef\xbb\xbf") and len(rivit_fi) == 10 and "," in rivit_fi[3][6] and "." not in rivit_fi[3][6] and rivit_fi[0][6] == "Myötä", str(rivit_fi[3]))
        ulos = io.StringIO()
        with contextlib.redirect_stdout(ulos):
            pt.main([pol, "--pelaajia", "4", "--ei-tallenna", "--ulos", os.path.join(tmp, "ei_pitaisi.csv")])
        tarkista("--ei-tallenna: ei kirjoita tiedostoa", not os.path.exists(os.path.join(tmp, "ei_pitaisi.csv")))
        ulos_v = io.StringIO()
        with contextlib.redirect_stdout(ulos_v):
            pt.main([pol, "--pelaajia", "4", "--ei-tallenna", "--hidastuvuus", "vapaa"])
        tarkista("--hidastuvuus vapaa: Hidastuvuus-luvut eri kuin oletuksessa (hidastuvuus_m_s2 vs liun_hidastuvuus_m_s2), muu taulukko sama", ulos_v.getvalue() != teksti and ulos_v.getvalue().splitlines()[4].split()[:18] == teksti.splitlines()[4].split()[:18] and ulos_v.getvalue().splitlines()[4].split()[-2:] != teksti.splitlines()[4].split()[-2:], ulos_v.getvalue()[:300])
        # interaktiivinen kysely (Enter = 4; virheellinen syote kysytaan uudelleen) ja ei-interaktiivinen oletus
        vastaukset = iter(["", "x", "9", "3"])
        kysytty = []

        def syotto(kysymys):
            kysytty.append(kysymys)
            return next(vastaukset)
        ulos = io.StringIO()
        vanha_err = sys.stderr
        sys.stderr = io.StringIO()
        try:
            with contextlib.redirect_stdout(ulos):
                rc3 = pt.main([pol, "--ei-tallenna"], syotto=syotto, interaktiivinen=True)
        finally:
            sys.stderr = vanha_err
        tarkista("interaktiivinen: kysyy kummankin joukkueen pelaajamaaran (Enter = 4, virheellinen syote kysytaan uudelleen), 4 + 3 pelaajaa", rc3 == 0 and len(kysytty) == 4 and "keltainen" in kysytty[0] and "punainen" in kysytty[1] and "kivet 1-2, 3-4, 5-6, 7-8" in ulos.getvalue() and "kivet 1-3, 4-6, 7-8" in ulos.getvalue(), str(kysytty))
        ulos = io.StringIO()
        sys.stderr = io.StringIO()
        try:
            with contextlib.redirect_stdout(ulos):
                rc4 = pt.main([pol, "--ei-tallenna"], interaktiivinen=False)
            ilmoitus = sys.stderr.getvalue()
        finally:
            sys.stderr = vanha_err
        tarkista("ei-interaktiivinen ilman maaraa: oletus 4 + 4 ja ilmoitus", rc4 == 0 and "oletus 4" in ilmoitus and ulos.getvalue().count("4 pelaajaa") == 2, ilmoitus)
        # virheet: puuttuva sarake, puuttuva tiedosto
        pol_vika = os.path.join(tmp, "vika.csv")
        with open(pol_vika, "w", newline="", encoding="utf-8") as fh:
            fh.write("heitto,vari,kivi_nro\n1,keltainen,1\n")
        sys.stderr = io.StringIO()
        try:
            rc5 = pt.main([pol_vika, "--pelaajia", "4"])
            ilm5 = sys.stderr.getvalue()
            rc6 = pt.main([os.path.join(tmp, "ei_ole.csv"), "--pelaajia", "4"])
        finally:
            sys.stderr = vanha_err
        tarkista("puuttuva sarake / tiedosto: selva virheilmoitus ja paluukoodi 2", rc5 == 2 and "liuku_T_cm" in ilm5 and rc6 == 2)
        # selainnakyman kayttamat funktiot: laske_tiedosto, csv_tavuina, jakohuomautukset (komentorivi tekee saman vaiheittain)
        lt = pt.laske_tiedosto(pol, {"keltainen": "4", "punainen": "3"})
        tarkista("laske_tiedosto: tiedosto, 48 heittoa, jaot ja 7 pelaajaa; tulokset samat kuin laske()-funktiolla, ei varoituksia", lt["tiedosto"] == "heitot_peli.csv" and lt["heittoja"] == 48 and lt["jaot"] == {"keltainen": [2, 2, 2, 2], "punainen": [3, 3, 2]} and len(lt["tulokset"]) == 7
                 and lt["varoitukset"] == [] and lt["tulokset"] == pt.laske(peli(), kentat, {"keltainen": pt.jako("4"), "punainen": pt.jako("3")})[0])
        tarkista("laske_tiedosto: puuttuva tai tyhja maara -> oletus (4, tai oletus-parametri); oma kivijako sellaisenaan", [len(x) for x in pt.laske_tiedosto(pol)["jaot"].values()] == [4, 4] and pt.laske_tiedosto(pol, {"punainen": "2,3,3"})["jaot"]["punainen"] == [2, 3, 3]
                 and pt.laske_tiedosto(pol, {"keltainen": "", "punainen": None}, oletus=3)["jaot"]["keltainen"] == [3, 3, 2])
        pol_vajaa = os.path.join(tmp, "vajaa.csv")
        kirjoita_peli(pol_vajaa, peli(pois={(2, "punainen", 5)}), kentat)
        lv, lo, lp = pt.laske_tiedosto(pol_vajaa), pt.laske_tiedosto(pol_vajaa, ohita_puutteelliset=True), pt.laske_tiedosto(pol, populaatio=True)
        tarkista("laske_tiedosto: vajaa paa -> varoitus; ohita_puutteelliset: 4 heittoa pelaajaa kohti; populaatio: STD jakajalla n", len(lv["varoitukset"]) == 1 and "paa 2" in lv["varoitukset"][0] and all(t["heittoja"] == 4 for t in lo["tulokset"]) and vertaa_kaikki(lp["tulokset"], populaatio=True) == "")
        lvap = pt.laske_tiedosto(pol, hidastuvuus="vapaa")
        tarkista("laske_tiedosto: hidastuvuus='vapaa' (Hidastuvuus = hidastuvuus_m_s2); virheellinen arvo -> ValueError", vertaa_kaikki(lvap["tulokset"], mittarit=VAPAA_M) == "" and "hidastuvuus" in (virhe_viesti(pt.laske_tiedosto, pol, hidastuvuus="x") or ""))
        pol_tyhja = os.path.join(tmp, "tyhja.csv")
        with open(pol_tyhja, "w", newline="", encoding="utf-8") as fh:
            fh.write(",".join(kentat) + "\n")
        pol_bin = os.path.join(tmp, "binaari.csv")
        with open(pol_bin, "wb") as fh:
            fh.write(b"\xff\xfe\x00\x81\x82\n1,2\n")
        tarkista("laske_tiedosto: virheellinen pelaajamaara -> ValueError, viestissa joukkue", "joukkue 'keltainen'" in (virhe_viesti(pt.laske_tiedosto, pol, {"keltainen": "9"}) or "") and "joukkue 'punainen'" in (virhe_viesti(pt.laske_tiedosto, pol, {"punainen": "x"}) or ""))
        tarkista("laske_tiedosto: puuttuvat sarakkeet, pelkka otsikko ja ei-UTF-8-tiedosto -> selkea ValueError (ei teknista poikkeusta)", "puuttuvat sarakkeet" in (virhe_viesti(pt.laske_tiedosto, pol_vika) or "") and "ei ole heittoja" in (virhe_viesti(pt.laske_tiedosto, pol_tyhja) or "")
                 and "ei voi lukea" in (virhe_viesti(pt.laske_tiedosto, pol_bin) or "") and "ei voi lukea" in (virhe_viesti(pt.laske_tiedosto, os.path.join(tmp, "ei_ole.csv")) or ""))
        sys.stderr = io.StringIO()
        try:
            rc7 = pt.main([pol_bin, "--pelaajia", "4"])
            ilm7 = sys.stderr.getvalue()
        finally:
            sys.stderr = vanha_err
        tarkista("main: ei-UTF-8-tiedosto -> selkea virhe ja paluukoodi 2 (ei poikkeusta)", rc7 == 2 and "ei voi lukea" in ilm7, ilm7)
        tarkista("jakohuomautukset: kivijako, jonka kivet eivat ole yhteensa 8, antaa huomautuksen; 4 pelaajaa, 3,3,2 ja 2,3,3 eivat", pt.jakohuomautukset({"keltainen": [2, 2], "punainen": [3, 3, 2], "x": [2, 3, 3]}) == ["joukkueen 'keltainen' kivijako 2,2 on yhteensa 4 kivea (paassa oletetaan 8)"])
        tarkista("laske_tiedosto: kivijako 2,2 -> huomautus ensimmaisena, sen jalkeen paiden varoitukset", pt.laske_tiedosto(pol, {"keltainen": "2,2"})["varoitukset"][0].startswith("joukkueen 'keltainen' kivijako 2,2 on yhteensa 4 kivea") and len(pt.laske_tiedosto(pol, {"keltainen": "2,2"})["varoitukset"]) > 1)
        sys.stderr = io.StringIO()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                pt.main([pol, "--keltainen", "2,2", "--punainen", "4", "--ei-tallenna"])
            ilm8 = sys.stderr.getvalue()
        finally:
            sys.stderr = vanha_err
        tarkista("main: kivijaon summa != 8 -> huomautus stderriin (kuten ennen)", "Huom: joukkueen 'keltainen' kivijako 2,2 on yhteensa 4 kivea" in ilm8, ilm8)
        tavut_fi, tavut_en = pt.csv_tavuina(lt["tulokset"], fi=True), pt.csv_tavuina(lt["tulokset"], fi=False)
        pt.kirjoita_csv(os.path.join(tmp, "verrokki_fi.csv"), lt["tulokset"], fi=True)
        pt.kirjoita_csv(os.path.join(tmp, "verrokki_en.csv"), lt["tulokset"], fi=False)
        with open(os.path.join(tmp, "verrokki_fi.csv"), "rb") as fh1, open(os.path.join(tmp, "verrokki_en.csv"), "rb") as fh2:
            tarkista("csv_tavuina: tavu tavulta sama kuin kirjoita_csv-tiedosto (fi: UTF-8 BOM, ;, desimaalipilkku; muuten pilkkuerotin ja piste)", tavut_fi == fh1.read() and tavut_en == fh2.read() and tavut_fi.startswith(b"\xef\xbb\xbf") and not tavut_en.startswith(b"\xef\xbb\xbf"))
        luettu = list(csv_mod.reader(io.StringIO(tavut_fi.decode("utf-8-sig")), delimiter=";"))
        tarkista("csv_tavuina: kolme otsikkoriviä, 7 pelaajariviä ja n-lohko lopussa", len(luettu) == 10 and luettu[0][6] == "Myötä" and luettu[0][12] == "Vasta" and luettu[0][20] == "n" and luettu[1][6] == "Liuku" and luettu[2][:6] == ["joukkue", "pelaaja", "kivet", "heittoja", "n myötä", "n vasta"]
                 and luettu[3][20:] == ["3", "3", "3", "3", "3", "3", "6"], str(luettu[:4]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def testaa_videon_nimi():
    print("YouTube-videon nimi tulostiedostojen nimiin (siisti_otsikko, otsikko_polkuun, youtube_tiedot, Lahde.otsikko)")
    import subprocess
    import types
    import netti_live as nl

    def siisti(t, **k):
        return nl.siisti_otsikko(t, ascii_vain=k.pop("ascii_vain", False), **k)
    tarkista("siisti_otsikko: tavallinen nimi ja aakkoset sailyvat (Linux / palvelin)", siisti("Matarmaa SM-finaali 2026") == "Matarmaa SM-finaali 2026" and siisti("Hyvinkään Jäähalli – Ääkköset") == "Hyvinkään Jäähalli – Ääkköset")
    tarkista("siisti_otsikko: kielletyt merkit (< > : \" / \\ | ? *) pois, valilyonnit yhdeksi", siisti('Curling: SM-finaali | "Hyvinkää" <live> a/b\\c?*') == "Curling SM-finaali Hyvinkää live a b c", siisti('Curling: SM-finaali | "Hyvinkää" <live> a/b\\c?*'))
    tarkista("siisti_otsikko: emojit (BMP:n ulkopuoliset) pois", siisti("Finaali \U0001F94C\U0001F525 päivä") == "Finaali päivä")
    tarkista("siisti_otsikko: % ja $ pois (yt_dlp:n tiedostonimipohja ja ymparistomuuttujien laajennus tulkitsisivat ne)", all(c not in siisti("100% $HOME ${PATH} 50%(ext)s") for c in "%$") and siisti("100% curling") == "100 curling")
    tarkista("siisti_otsikko: ohjausmerkit (ESC, NUL, rivinvaihto, sarkain) pois", all(c not in siisti("Nimi\x1b[31m punainen\x00\n rivi\tloppu") for c in "\x1b\x00\n\t") and siisti("a\nb\tc") == "a b c")
    tarkista("siisti_otsikko: alku- ja loppupisteet, -valit, -viivat ja -alaviivat pois (Windows ei salli loppupistetta)", siisti("  ..Nimi..  ") == "Nimi" and siisti("___Nimi---") == "Nimi" and siisti("Odota…") == "Odota")
    tarkista("siisti_otsikko: NFKC: kokoleveat erottimet ja matemaattiset kirjaimet normalisoidaan (： -> : -> valilyonti)", siisti("A：B") == "A B" and siisti("\U0001D400\U0001D401") == "AB")
    tarkista("siisti_otsikko: tyhja, None, ei-teksti ja pelkat kielletyt merkit -> ''", siisti("") == "" and siisti(None) == "" and siisti(123) == "" and siisti('<>:"/\\|?*') == "" and siisti("\U0001F94C") == "")
    pitka = siisti("Pitkä nimi " * 30)
    tarkista("siisti_otsikko: pituus rajattu (merkkeja)", 0 < len(pitka) <= nl.OTSIKKO_MAX_MERKKEJA and not pitka.endswith((" ", ".", "_", "-")), f"{len(pitka)} merkkia")
    laaja = siisti("ä" * 200)
    tarkista("siisti_otsikko: pituus rajattu myos UTF-8-tavuina (tiedostonimen raja 255 tavua)", 0 < len(laaja.encode("utf-8")) <= nl.OTSIKKO_MAX_TAVUA and set(laaja) == {"ä"}, f"{len(laaja)} merkkia, {len(laaja.encode('utf-8'))} tavua")
    tarkista("siisti_otsikko: ASCII-tila (Windows): aakkoset perusmerkeiksi, muut ei-ASCII-merkit pois", nl.siisti_otsikko("Hyvinkään Jäähalli – Ääkköset", ascii_vain=True) == "Hyvinkaan Jaahalli Aakkoset" and nl.siisti_otsikko("Привет мир", ascii_vain=True) == "")
    tarkista("siisti_otsikko: oletus ascii_vain on Windowsissa tosi, muualla epatosi", nl.siisti_otsikko("Äiti") == ("Aiti" if os.name == "nt" else "Äiti"))
    tarkista("puhdista_otsikko: ohjausmerkit pois, valilyonnit yhdeksi, pituus rajattu, ei tekstia -> None", nl.puhdista_otsikko("a\x1b[2Jb\n c") == "a [2Jb c" and nl.puhdista_otsikko("x" * 500, 50) == "x" * 50
             and nl.puhdista_otsikko("  \n ") is None and nl.puhdista_otsikko(None) is None and nl.puhdista_otsikko(5) is None and nl.puhdista_otsikko("​​") is None)

    pohja = os.path.join("ulos", "kivenseuranta_{otsikko}_yt_hnTTLqHr5x8_20260101_120000.mp4")
    tarkista("otsikko_polkuun: paikka korvautuu siistityllä nimella (tunniste ja aikaleima perassa)", nl.otsikko_polkuun(pohja, "Matarmaa SM: Hyvinkää", ascii_vain=False) == os.path.join("ulos", "kivenseuranta_Matarmaa SM Hyvinkää_yt_hnTTLqHr5x8_20260101_120000.mp4"))
    ilman = os.path.join("ulos", "kivenseuranta_yt_hnTTLqHr5x8_20260101_120000.mp4")
    tarkista("otsikko_polkuun: ilman nimea (None, tyhja, pelkat kielletyt merkit) nimi on kuten ennen: paikka ja sen _ poistuvat", all(nl.otsikko_polkuun(pohja, o) == ilman for o in (None, "", "\U0001F94C", "///")))
    tarkista("otsikko_polkuun: polku ilman paikkaa (kayttajan oma nimi) ja tyhja polku eivat muutu", nl.otsikko_polkuun("oma.mp4", "Nimi") == "oma.mp4" and nl.otsikko_polkuun(None, "Nimi") is None and nl.otsikko_polkuun("", "Nimi") == "")
    tarkista("otsikko_polkuun: kayttajan oma nimi voi sisaltaa paikan ({otsikko}.mp4)", nl.otsikko_polkuun("{otsikko}.mp4", "Peli 1", ascii_vain=False) == "Peli 1.mp4")
    tarkista("otsikko_polkuun: nimen sisalto ei laajene uudelleen ({otsikko} nimessa)", nl.otsikko_polkuun("a_{otsikko}_b", "x{otsikko}y", ascii_vain=False) == "a_x{otsikko}y_b")
    tarkista("otsikko_polkuun: polkuerottimet nimessa muuttuvat valilyonneiksi (ei karkaa hakemistoon)", nl.otsikko_polkuun("a_{otsikko}_b", "../../etc/passwd", ascii_vain=False) == "a_etc passwd_b"
             and "/" not in nl.otsikko_polkuun("a_{otsikko}_b", "x/y\\z", ascii_vain=False) and "\\" not in nl.otsikko_polkuun("a_{otsikko}_b", "x/y\\z", ascii_vain=False))
    a = types.SimpleNamespace(ulos=os.path.join("o", "kivenseuranta_{otsikko}_20260101_120000.mp4"), csv=os.path.join("o", "heitot_{otsikko}_20260101_120000.csv"))
    nl.nimet_otsikolla(a, "Matarmaa")
    tarkista("nimet_otsikolla: --ulos ja --csv saavat nimen", a.ulos == os.path.join("o", "kivenseuranta_Matarmaa_20260101_120000.mp4") and a.csv == os.path.join("o", "heitot_Matarmaa_20260101_120000.csv"))
    a = types.SimpleNamespace(ulos=None, csv=os.path.join("o", "heitot_{otsikko}_20260101_120000.csv"))
    nl.nimet_otsikolla(a, None)
    tarkista("nimet_otsikolla: ei tallennetta (ulos None) ja ei nimea: csv kuten ennen, None pysyy None", a.ulos is None and a.csv == os.path.join("o", "heitot_20260101_120000.csv"))

    # yt_dlp antaa nimen samalla kutsulla kuin virran osoitteen (korvattu esimerkki yt_dlp-moduuli)
    class EsiYDL:
        info = {}

        def __init__(self, opts):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *e):
            return False

        def extract_info(self, url, download=False):
            EsiYDL.url = url
            return dict(EsiYDL.info)
    esi = types.ModuleType("yt_dlp")
    esi.YoutubeDL = EsiYDL
    vanha_yt = sys.modules.get("yt_dlp")
    sys.modules["yt_dlp"] = esi
    vanha_cap = nl.Lahde._avaa_cap

    class EsiCap:
        def isOpened(self):
            return True

        def get(self, p):
            return 30.0

        def set(self, p, v):
            return True

        def release(self):
            pass
    nl.Lahde._avaa_cap = lambda self, osoite, api: EsiCap()
    try:
        EsiYDL.info = dict(url="https://palvelin/video.mp4", is_live=False, title="Matarmaa \x1b[31mSM-finaali\n2026", height=1080)
        t = nl.youtube_tiedot("hnTTLqHr5x8")
        tarkista("youtube_tiedot: osoite, live ja nimi (ohjausmerkit pois) yhdella yt_dlp-kutsulla", t == dict(url="https://palvelin/video.mp4", live=False, otsikko="Matarmaa [31mSM-finaali 2026", luettava=True, muoto="") and EsiYDL.url.endswith("watch?v=hnTTLqHr5x8"), str(t))
        tarkista("youtube_virta: ennallaan (osoite, live)", nl.youtube_virta("hnTTLqHr5x8") == ("https://palvelin/video.mp4", False))
        for info_title in (None, "", "   ", 123, ["x"]):
            EsiYDL.info = dict(url="u", is_live=False, title=info_title)
            tarkista(f"youtube_tiedot: nimi {info_title!r} -> None", nl.youtube_tiedot("hnTTLqHr5x8")["otsikko"] is None)
        EsiYDL.info = dict(url="u")
        tarkista("youtube_tiedot: nimi puuttuu kokonaan -> None, live epatosi", nl.youtube_tiedot("hnTTLqHr5x8") == dict(url="u", live=False, otsikko=None, luettava=True, muoto=""))
        EsiYDL.info = dict(url="https://palvelin/live.m3u8", is_live=True, title="Live-lähetys 2026-01-01 12:00")
        l = nl.Lahde(youtube="hnTTLqHr5x8")
        tarkista("Lahde: YouTube-lahteella nimi ja live tulevat yt_dlp:lta", l.otsikko == "Live-lähetys 2026-01-01 12:00" and l.live is True)
        tarkista("Lahde: tiedostolla ja --url-lahteella ei nimea", nl.Lahde(tiedosto="x.mp4").otsikko is None and nl.Lahde(url="http://x/y.m3u8").otsikko is None)
    finally:
        nl.Lahde._avaa_cap = vanha_cap
        if vanha_yt is None:
            sys.modules.pop("yt_dlp", None)
        else:
            sys.modules["yt_dlp"] = vanha_yt
    ohje = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "netti_live.py"), "--help"], capture_output=True, text=True, timeout=120).stdout
    tarkista("netti_live --help: --ulos ja --csv kertovat videon nimesta ja {otsikko}-paikasta", "{otsikko}" in ohje and "<videon nimi>" in ohje)


def testaa_youtube_lataus():
    print("YouTube-video, jota OpenCV ei lue suoraan (DASH-palat, AV1), ladataan tiedostoksi (opencv_lukee, YT_FORMAATTI, yt_lataus_formaatti, lataa_youtube, youtube_tiedostoksi_tarvittaessa)")
    import argparse
    import shutil
    import subprocess
    import tempfile
    import types
    import cv2
    import netti_live as nl

    # opencv_lukee: suora tiedosto ja HLS kelpaavat, DASH-palat ja AV1 eivat
    tarkista("opencv_lukee: https / http / m3u8 H.264 tai VP9 -> luetaan suoraan", all(nl.opencv_lukee(dict(protocol=p, vcodec=v)) for p in ("https", "http", "m3u8", "m3u8_native") for v in ("avc1.640028", "vp9", None)))
    tarkista("opencv_lukee: DASH-palat (juuri paattynyt lahetys) -> ei", not nl.opencv_lukee(dict(protocol="http_dash_segments", vcodec="avc1.640028"))
             and not nl.opencv_lukee(dict(protocol="http_dash_segments_generator", vcodec="avc1.640028")) and not nl.opencv_lukee(dict(protocol="https", vcodec="avc1", fragments=[{"url": "x"}])))
    tarkista("opencv_lukee: AV1 -> ei (OpenCV:n FFmpeg ei pura sita)", not nl.opencv_lukee(dict(protocol="https", vcodec="av01.0.08M.08")))
    tarkista("opencv_lukee: protokolla puuttuu -> tavallinen osoite (kuten ennen)", nl.opencv_lukee(dict(url="u")))

    # muodot kuten YouTube antoi juuri paattyneesta lahetyksesta (yt-dlp -F): kaikki kuvat DASH-paloina, H.264 / VP9 / AV1 joka koossa
    def video(i, ext, w, h, vcodec, tbr, proto="http_dash_segments"):
        return dict(format_id=str(i), ext=ext, width=w, height=h, fps=30, vcodec=vcodec, acodec="none", tbr=tbr, protocol=proto, url=f"https://manifest/{i}",
                    fragments=[{"url": f"https://x/{i}/sq/0"}] if proto.startswith("http_dash") else None)

    def aani(i, abr, codec):
        return dict(format_id=str(i), ext="m4a", vcodec="none", acodec=codec, abr=abr, tbr=abr, protocol="http_dash_segments", url=f"https://manifest/{i}", fragments=[{"url": f"https://x/{i}/sq/0"}])
    dash = [aani(139, 64, "mp4a.40.5"), aani(140, 144, "mp4a.40.2")]
    for (h, w), (i_avc, avc, t_avc), (i_vp9, t_vp9), (i_av1, av1) in zip(
            ((144, 256), (240, 426), (360, 640), (480, 854), (720, 1280), (1080, 1920)),
            ((160, "avc1.42C00B", 192), (133, "avc1.4D4015", 419), (134, "avc1.4D401E", 773), (135, "avc1.4D401F", 1077), (136, "avc1.4D401F", 2187), (137, "avc1.640028", 4200)),
            ((278, 111), (242, 121), (243, 237), (244, 528), (247, 733), (248, 2896)),
            ((394, "av01.0.00M.08"), (395, "av01.0.00M.08"), (396, "av01.0.01M.08"), (397, "av01.0.04M.08"), (398, "av01.0.05M.08"), (399, "av01.0.08M.08"))):
        dash += [video(i_avc, "mp4", w, h, avc, t_avc), video(i_vp9, "webm", w, h, "vp9", t_vp9), video(i_av1, "mp4", w, h, av1, t_vp9)]
    for f in dash:
        if f.get("fragments") is None:
            f.pop("fragments")

    def https(fs):
        return [{k: v for k, v in dict(f, protocol="https").items() if k != "fragments"} for f in fs]
    try:
        import yt_dlp
    except ImportError:
        yt_dlp = None
    if yt_dlp is None:
        print("  (yt_dlp puuttuu: muodon valinnan testit ohitetaan)")
    else:
        def valitse(formaatti, muodot):
            """yt_dlp:n oma muodon kasittely (lajittelu ja valinta) ilman verkkoa: (format_id, valitun tiedot)."""
            with yt_dlp.YoutubeDL(dict(format=formaatti, quiet=True, no_warnings=True, merge_output_format="mp4/mkv", simulate=True, skip_download=True)) as ydl:
                info = ydl.process_ie_result(dict(id="pYJJTMWInyA", title="peli", extractor="youtube", extractor_key="Youtube", webpage_url="https://www.youtube.com/watch?v=pYJJTMWInyA",
                                                  formats=[dict(f) for f in muodot]), download=False)
            return info.get("format_id"), info
        fid, info = valitse(nl.YT_FORMAATTI, https(dash))
        tarkista("YT_FORMAATTI: tavallinen video (https) -> 1080p H.264 kuten ennen (137), luetaan suoraan", fid == "137" and nl.opencv_lukee(info), str(fid))
        fid, info = valitse(nl.YT_FORMAATTI, https([f for f in dash if not str(f["vcodec"]).startswith("avc1")]))
        tarkista("YT_FORMAATTI: ei H.264:aa -> VP9, ei AV1:ta (ennen valittiin AV1, jota OpenCV ei pura)", fid == "248" and nl.opencv_lukee(info), str(fid))
        fid, info = valitse(nl.YT_FORMAATTI, dash)
        tarkista("YT_FORMAATTI: vain DASH-palat (juuri paattynyt lahetys) -> valinta ei ole AV1, mutta OpenCV ei lue sita -> ladataan tiedostoksi", fid in ("137", "248") and not nl.opencv_lukee(info), str(fid))
        live = [dict(format_id=str(i), ext="mp4", width=w, height=h, fps=30, vcodec="avc1.4D401F", acodec="none", tbr=t, protocol="m3u8_native", url=f"https://live/{i}.m3u8")
                for i, w, h, t in ((94, 854, 480, 1000), (95, 1280, 720, 2500), (96, 1920, 1080, 4500))]
        fid, info = valitse(nl.YT_FORMAATTI, live)
        tarkista("YT_FORMAATTI: live (HLS) -> 1080p HLS kuten ennen, luetaan suoraan", fid == "96" and nl.opencv_lukee(info), str(fid))
        fid, _ = valitse(nl.yt_lataus_formaatti(), dash)
        tarkista("yt_lataus_formaatti: lataus DASH-paloista -> 1080p H.264 + m4a-aani (137+140)", fid == "137+140", str(fid))
        fid, _ = valitse(nl.yt_lataus_formaatti(aani=False), dash)
        tarkista("yt_lataus_formaatti: ilman aanta (ei ffmpegia / ei tallennetta) -> pelkka kuva 137", fid == "137", str(fid))
        fid, _ = valitse(nl.yt_lataus_formaatti(), [f for f in dash if not str(f["vcodec"]).startswith("avc1")])
        tarkista("yt_lataus_formaatti: ei H.264:aa -> VP9 + aani, ei AV1:ta", fid == "248+140", str(fid))
        fid, _ = valitse(nl.yt_lataus_formaatti(), [dict(f, height=2160, width=3840) if f["format_id"] == "248" else f for f in dash if not str(f["vcodec"]).startswith("avc1")])
        tarkista("yt_lataus_formaatti: enintaan 1080p (4K VP9 ohitetaan)", fid == "247+140", str(fid))

    # latauksen edistyminen lokiin harvakseltaan
    rivit, kello = [], [100.0]
    koukku = nl.latauksen_edistyminen(rivit.append, vali_s=15.0, kello=lambda: kello[0])
    koukku(dict(status="downloading", downloaded_bytes=1.0e9, total_bytes=4.0e9, speed=12.0e6, eta=250))
    kello[0] += 5.0
    koukku(dict(status="downloading", downloaded_bytes=1.1e9, total_bytes=4.0e9))
    kello[0] += 11.0
    koukku(dict(status="downloading", downloaded_bytes=1.5e9, total_bytes_estimate=4.0e9))
    koukku(dict(status="finished", filename="/x/yt_a.f137.mp4", total_bytes=4.0e9))
    tarkista("latauksen_edistyminen: rivi enintaan 15 s valein (koko, prosentti, nopeus, arvio) ja valmis-rivi", len(rivit) == 3 and "1.00 / 4.00 Gt (25 %)" in rivit[0] and "12.0 Mt/s" in rivit[0]
             and "noin 4 min" in rivit[0] and "(38 %)" in rivit[1] and "yt_a.f137.mp4" in rivit[2], str(rivit))

    # lataa_youtube ja youtube_tiedostoksi_tarvittaessa korvatulla yt_dlp-moduulilla (ei verkkoa)
    class EsiYDL:
        info = {}
        opts = []
        lataukset = []

        def __init__(self, opts):
            EsiYDL.opts.append(opts)
            self.o = opts

        def __enter__(self):
            return self

        def __exit__(self, *e):
            return False

        def extract_info(self, url, download=False):
            if not download:
                return dict(EsiYDL.info)
            EsiYDL.lataukset.append(url)
            polku = self.o["outtmpl"].replace("%(id)s", "pYJJTMWInyA").replace("%(ext)s", "mp4")
            with open(polku, "wb") as f:
                f.write(b"video")
            return dict(EsiYDL.info, requested_downloads=[dict(filepath=polku)])
    esi = types.ModuleType("yt_dlp")
    esi.YoutubeDL = EsiYDL
    vanha_yt = sys.modules.get("yt_dlp")
    sys.modules["yt_dlp"] = esi
    kansio = tempfile.mkdtemp(prefix="yt_lataus_")
    vanha_keksit = os.environ.pop("YTDLP_KEKSIT", None)
    try:
        polku = nl.lataa_youtube("pYJJTMWInyA", os.path.join(kansio, "lataukset"), ffmpeg="/usr/bin/ffmpeg", aani=True, tulosta=lambda t: None)
        o = EsiYDL.opts[-1]
        tarkista("lataa_youtube: tiedosto kansioon yt_<tunnus>.mp4, aani mukana ffmpegin kanssa, muodot yhdistetaan mp4:aan (tai mkv)",
                 polku == os.path.join(kansio, "lataukset", "yt_pYJJTMWInyA.mp4") and os.path.isfile(polku) and o["format"] == nl.yt_lataus_formaatti(aani=True)
                 and o["merge_output_format"] == "mp4/mkv" and o["ffmpeg_location"] == "/usr/bin/ffmpeg" and o["concurrent_fragment_downloads"] == nl.YT_LATAUS_RINNAKKAIN and EsiYDL.lataukset[-1].endswith("watch?v=pYJJTMWInyA") and o["noprogress"], str(o))
        nl.lataa_youtube("pYJJTMWInyA", kansio, ffmpeg=None, aani=True, tulosta=lambda t: None)
        tarkista("lataa_youtube: ilman ffmpegia pelkka kuva (yhdistaminen vaatisi ffmpegin)", EsiYDL.opts[-1]["format"] == nl.YT_LATAUS_VIDEO and "ffmpeg_location" not in EsiYDL.opts[-1])

        class TyhjaYDL(EsiYDL):
            def extract_info(self, url, download=False):
                return dict(requested_downloads=[dict(filepath=os.path.join(kansio, "ei_ole.mp4"))])
        esi.YoutubeDL = TyhjaYDL
        try:
            nl.lataa_youtube("pYJJTMWInyA", kansio, tulosta=lambda t: None)
            tarkista("lataa_youtube: puuttuva tiedosto -> selkea virhe", False)
        except SystemExit as e:
            tarkista("lataa_youtube: puuttuva tiedosto -> selkea virhe", "ladattua tiedostoa ei loytynyt" in str(e), str(e))
        esi.YoutubeDL = EsiYDL

        def argumentit(**k):
            d = dict(youtube="pYJJTMWInyA", lahde=None, url=None, yt_formaatti=nl.YT_FORMAATTI, yt_lataus_kansio=None, ulos=os.path.join(kansio, "kivenseuranta_x.mp4"), csv="auto",
                     ffmpeg=None, aani="auto", youtube_ladattu=None)
            d.update(k)
            return argparse.Namespace(**d)
        tarkista("yt_lataus_kansio: tulostiedostojen kansion alikansio lataukset (palvelin: jakokansio)", nl.yt_lataus_kansio(argumentit()) == os.path.join(kansio, "lataukset"))
        tarkista("yt_lataus_kansio: --ulos auto ja --csv auto -> nykyinen kansio / lataukset; --yt-lataus-kansio voittaa",
                 nl.yt_lataus_kansio(argumentit(ulos="auto")) == os.path.join(os.getcwd(), "lataukset") and nl.yt_lataus_kansio(argumentit(yt_lataus_kansio="/oma")) == "/oma")

        n0 = len(EsiYDL.lataukset)
        EsiYDL.info = dict(url="https://palvelin/video.mp4", protocol="https", vcodec="avc1.640028", is_live=False, title="Peli")
        a = argumentit()
        yt, ladattu = nl.youtube_tiedostoksi_tarvittaessa(a, tulosta=lambda t: None)
        tarkista("youtube_tiedostoksi_tarvittaessa: tavallinen video -> virta kuten ennen (ei latausta)", ladattu is None and yt["luettava"] and a.youtube == "pYJJTMWInyA" and a.lahde is None and len(EsiYDL.lataukset) == n0)
        EsiYDL.info = dict(url="https://live/96.m3u8", protocol="m3u8_native", vcodec="avc1.4D401F", is_live=True, title="Live")
        a = argumentit()
        yt, ladattu = nl.youtube_tiedostoksi_tarvittaessa(a, tulosta=lambda t: None)
        tarkista("youtube_tiedostoksi_tarvittaessa: live -> virta kuten ennen", ladattu is None and yt["live"] and a.youtube == "pYJJTMWInyA" and len(EsiYDL.lataukset) == n0)
        EsiYDL.info = dict(url="https://manifest/137", protocol="http_dash_segments", vcodec="avc1.640028", format_id="137", resolution="1920x1080", is_live=False, title="Peli \x1b[31m2026",
                           fragments=[{"url": "x"}])
        rivit = []
        a = argumentit()
        yt, ladattu = nl.youtube_tiedostoksi_tarvittaessa(a, tulosta=rivit.append)
        tarkista("youtube_tiedostoksi_tarvittaessa: DASH-palat -> video ladataan ja ajetaan tiedostona (a.lahde), YouTube-tunnus talteen (esilatauspuskuri ja kiri)",
                 ladattu == os.path.join(kansio, "lataukset", "yt_pYJJTMWInyA.mp4") and a.lahde == ladattu and a.youtube is None and a.youtube_ladattu == "pYJJTMWInyA"
                 and yt["otsikko"] == "Peli [31m2026" and not yt["luettava"] and len(EsiYDL.lataukset) == n0 + 1, f"{ladattu} {vars(a)} {yt}")
        tarkista("youtube_tiedostoksi_tarvittaessa: lokiin syy, muoto ja kansio", any("137 avc1.640028 1920x1080 http_dash_segments" in r and "ladataan ensin tiedostoksi" in r for r in rivit), str(rivit))
        tarkista("youtube_tiedostoksi_tarvittaessa: aani ladataan vain tallenteeseen (ei --ulos -> pelkka kuva)",
                 nl.youtube_tiedostoksi_tarvittaessa(argumentit(ulos=None, csv=os.path.join(kansio, "heitot.csv")), tulosta=lambda t: None)[1] is not None and EsiYDL.opts[-1]["format"] == nl.YT_LATAUS_VIDEO)
        n1 = len(EsiYDL.opts)
        tarkista("youtube_tiedostoksi_tarvittaessa: tiedosto tai --url -> ei yt_dlp-kutsua", nl.youtube_tiedostoksi_tarvittaessa(argumentit(lahde="x.mp4")) == (None, None)
                 and nl.youtube_tiedostoksi_tarvittaessa(argumentit(youtube=None, url="http://x/y.m3u8")) == (None, None) and len(EsiYDL.opts) == n1)
    finally:
        if vanha_yt is None:
            sys.modules.pop("yt_dlp", None)
        else:
            sys.modules["yt_dlp"] = vanha_yt
        if vanha_keksit is not None:
            os.environ["YTDLP_KEKSIT"] = vanha_keksit

    # poista_lataus ja Lahde.loppui: ladattu video poistetaan vain, kun se on luettu loppuun
    try:
        p = os.path.join(kansio, "poisto.mp4")
        open(p, "wb").close()
        nl.poista_lataus(p, False, hiljaa=True)
        sailyi = os.path.isfile(p)
        nl.poista_lataus(p, True, hiljaa=True)
        tarkista("poista_lataus: keskeytetty ajo / --yt-pida-lataus -> jaa, loppuun analysoitu -> poistetaan", sailyi and not os.path.exists(p))
        vp = os.path.join(kansio, "lyhyt.avi")
        w = cv2.VideoWriter(vp, cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (64, 36))
        for i in range(6):
            w.write(np.full((36, 64, 3), 40 * i, np.uint8))
        w.release()
        nl_vanha_tulostus = sys.stderr
        sys.stderr = open(os.devnull, "w")
        try:
            l1 = nl.Lahde(tiedosto=vp)
            kesken = [f for f, _ in zip(range(3), l1.ruudut())]
            l2 = nl.Lahde(tiedosto=vp)
            kaikki = [f for f, _ in l2.ruudut()]
        finally:
            sys.stderr.close()
            sys.stderr = nl_vanha_tulostus
        tarkista("Lahde.loppui: tosi vasta kun tiedosto on luettu loppuun (kesken lopetettu -> epatosi)", len(kesken) == 3 and not l1.loppui and kaikki == list(range(6)) and l2.loppui, f"{kesken} {kaikki}")
    finally:
        shutil.rmtree(kansio, ignore_errors=True)
    ohje = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "netti_live.py"), "--help"], capture_output=True, text=True, timeout=120).stdout
    tarkista("netti_live --help: --yt-lataus-kansio ja --yt-pida-lataus", "--yt-lataus-kansio" in ohje and "--yt-pida-lataus" in ohje)


def testaa_kuvan_reuna():
    print("heittopaan seuranta jatkuu kuvan reunaan (Mittari.kuvassa, Heittopaa._loppu_syy): reuna on kamerakohtainen, ei kiintea metriraja")
    juuri = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

    def reuna(m, X=0.0, z=ns.KAHVA_Z):
        """Pienin Y (cm), jossa maapiste (X, Y, z) ei enaa ole kuvassa (puolitushaku)."""
        lo, hi = 400.0, 1500.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if m.kuvassa(X, mid, z) else (lo, mid)
        return lo

    kamerat = {}
    for nimi, (alku, loppu) in {"tulokset": (740.0, 765.0), "tulokset_nettivideo2": (745.0, 770.0), "tulokset_nettivideo3": (905.0, 935.0)}.items():
        m = ns.Mittari(os.path.join(juuri, nimi), "vasen", runko=False)
        kamerat[nimi] = m
        y = reuna(m)
        tarkista(f"{nimi}: kuvan reuna kahvan tasolla Y = {y:.0f} cm ({alku:.0f}...{loppu:.0f})", alku <= y <= loppu)
        tarkista(f"{nimi}: reuna ei riipu sivusuuntaisesta paikasta (X -100...100: vaihtelu < 5 cm)", max(abs(reuna(m, x) - y) for x in (-100.0, 100.0)) < 5.0)
        tarkista(f"{nimi}: maatason (z = 0) keskipiste poistuu kuvasta aiemmin kuin kahvan taso", reuna(m, 0.0, 0.0) < y - 10.0)
        tarkista(f"{nimi}: hack ja rata ennen reunaa ovat kuvassa, reunan jalkeen ja radan ulkopuolella ei", m.kuvassa(0.0, -300.0) and m.kuvassa(0.0, y - 5.0) and not m.kuvassa(0.0, y + 5.0)
                 and not m.kuvassa(600.0, 500.0))
        tarkista(f"{nimi}: nakyva_maski on laiska ja sama kutsulla toisella kerralla", m.nakyva_maski() is m.nakyva_maski() and m.nakyva_maski().ndim == 2)

    import json
    # Kivi kameran tasossa (Turku N6, kaukopaan ennuste Y ~1910 cm, kamera Y 1760 cm): leike olisi koko kuva ja C++-sovitus kaatui (segfault). valmistele -> None, tavallinen kivi ennallaan.
    mb = ns.Mittari(os.path.join(juuri, "tulokset"), "vasen")
    kY = float(json.load(open(os.path.join(juuri, "tulokset", "kalibrointi_vasen.json")))["kameran_paikka_cm"][1])
    tyhja_ruutu = np.zeros((1080, 1920, 3), np.uint8)
    lahi = mb.valmistele(tyhja_ruutu, 0.0, 300.0)
    tarkista(f"valmistele: kivi kameran tasossa (Y = {kY:.0f} cm) -> None (ei koko kuvan leiketta C++-sovitukselle)", mb.valmistele(tyhja_ruutu, -5.0, kY + 10.0) is None)
    tarkista("valmistele: tavallinen kivi (Y = 300 cm) -> pieni leike", lahi is not None and max(lahi[0].shape[:2]) < 400, None if lahi is None else lahi[0].shape)

    def heittopaa(m, hukka=0):
        h = object.__new__(ns.Heittopaa)
        h.m, h.hukka = m, hukka
        return h

    kapea, leveä = kamerat["tulokset"], kamerat["tulokset_nettivideo3"]
    tarkista("kapea kamera (video 1): ennuste 700 cm kuvassa -> heitto jatkuu, 800 cm kuvan ulkopuolella -> kuvan reuna",
             heittopaa(kapea)._loppu_syy(0.0, 700.0) is None and heittopaa(kapea)._loppu_syy(0.0, 800.0) == "kuvan reuna")
    tarkista("leveä kamera (Matarmaa / Ahrenberg): ennuste 800 cm on viela kuvassa -> heitto jatkuu (aiempi kiintea 735 cm:n raja olisi lopettanut), 1000 cm -> kuvan reuna",
             heittopaa(leveä)._loppu_syy(0.0, 800.0) is None and heittopaa(leveä)._loppu_syy(0.0, 900.0) is None and heittopaa(leveä)._loppu_syy(0.0, 1000.0) == "kuvan reuna")
    tarkista("kuvan reunaa ei tarkisteta ennen hog-viivaa: ennuste kuvan ulkopuolella (X = 900, Y = 100) ei lopeta heittoa", heittopaa(leveä)._loppu_syy(900.0, 100.0) is None)
    tarkista("kivi hukassa: ei paikkaa yli PAIKKA_PUUTE_RUUTUA ruutuun lopettaa heiton kuvan sisalla, tasan rajalla ei",
             heittopaa(leveä, ns.PAIKKA_PUUTE_RUUTUA + 1)._loppu_syy(0.0, 500.0) == "kivi hukassa" and heittopaa(leveä, ns.PAIKKA_PUUTE_RUUTUA)._loppu_syy(0.0, 500.0) is None)
    tarkista("kuvan reuna ennen hukkaa: kun kumpikin toteutuu, syy on kuvan reuna", heittopaa(leveä, 100)._loppu_syy(0.0, 1000.0) == "kuvan reuna")
    tarkista("kiintea metriraja on poistettu (LOPPU_Y_CM)", not hasattr(ns, "LOPPU_Y_CM"))


def testaa_aloitus():
    print("Aloitus-nappi (Analyysi.aloita, WebNaytto /aloitus)")
    fps = 30.0

    class An(ns.Analyysi):
        def __init__(self):
            self.fps = fps
            self.heitot = []
    an = An()
    # harjoitus: K 10 s ja P 40 s (vasen); aloitus 100 s; peli: P 120 s ja K 160 s (oikea), K 200 s (oikea, viela kesken: lahtenyt analyysissa ennen kuin nappi tuli perille)
    an.heitot = [_H(1, "keltainen", "vasen", 10 * fps, 30 * fps), _H(2, "punainen", "vasen", 40 * fps, 60 * fps),
                 _H(3, "punainen", "oikea", 120 * fps, 140 * fps), _H(4, "keltainen", "oikea", 160 * fps, 180 * fps), _H(5, "punainen", "oikea", 200 * fps, 220 * fps)]
    an.heitot[2].kivi_nro, an.heitot[3].kivi_nro, an.heitot[4].kivi_nro = 2, 2, 3            # numerointi jatkui harjoituksesta
    ennen = an.kello()
    tarkista("ennen aloitusta: harjoitusheitot kellossa", 2 in ennen and abs(ennen[2]["aika_s"] - 10.0) < 1e-6 and ennen[3]["paa"] == 2)
    n = an.aloita(100 * fps)
    k = an.kello()
    tarkista("aloita: kaksi heittoa unohdettu", n == 2, str(n))
    tarkista("unohdetut eivat ole kellossa eika mukana", 1 not in k and 2 not in k and not an.mukana(an.heitot[0]) and an.mukana(an.heitot[2]))
    tarkista("paa ja heittonumero alkavat alusta", k[3]["paa"] == 1 and k[3]["heitto_paassa"] == 1 and k[3]["aika_s"] is None and k[4]["paa"] == 1)
    tarkista("kiven numerot alusta (jo vahvistetut numeroidaan uudelleen)", [h.kivi_nro for h in an.heitot[2:]] == [1, 1, 2], str([h.kivi_nro for h in an.heitot[2:]]))
    tarkista("joukkueen aika ei sisalla harjoitusta", abs(k[4]["joukkue_yht_s"] - 20.0) < 1e-6 and abs(k[5]["joukkue_yht_s"] - 20.0) < 1e-6, f"{k[4]['joukkue_yht_s']} {k[5]['joukkue_yht_s']}")
    kn = an.kello_nyt(105 * fps)
    tarkista("kello_nyt heti aloituksen jalkeen: seis, ei aikoja", kn["kay"] is None and kn["viim"] is None and not kn["yht"], str(kn))
    import json
    import netti_web as nw
    import urllib.request
    import urllib.error
    nt = nw.WebNaytto(0, None, osoite="127.0.0.1")
    try:
        url = f"http://127.0.0.1:{nt.portti}/aloitus"

        def pyynto(osoite, metodi):
            try:
                with urllib.request.urlopen(urllib.request.Request(osoite, data=b"" if metodi == "POST" else None, method=metodi), timeout=5) as r:
                    return r.status, json.loads(r.read() or b"{}")
            except urllib.error.HTTPError as e:
                return e.code, None
        tarkista("ei analyysia (joutilas): 409", pyynto(url + "?t=5", "POST")[0] == 409 and nt.ota_aloitus() is None)
        nt.aloitus_kaytossa = True
        tarkista("GET /aloitus ei muuta tilaa: 405", pyynto(url + "?t=5", "GET")[0] == 405 and nt.ota_aloitus() is None)
        tarkista("POST /tila: 405", pyynto(f"http://127.0.0.1:{nt.portti}/tila", "POST")[0] == 405)
        koodi, d = pyynto(url + "?t=12.5", "POST")
        tarkista("POST /aloitus?t=12.5: aika talteen, kuitataan kerran", koodi == 200 and d == {"aika": 12.5} and nt.ota_aloitus() == 12.5 and nt.ota_aloitus() is None, f"{koodi} {d}")
        tarkista("ilman aikaa eika kuvaa: 409", pyynto(url, "POST")[0] == 409)
        nt.anna(np.zeros((20, 20, 3), np.uint8), 33.0)
        koodi, d = pyynto(url, "POST")
        tarkista("ilman aikaa: viimeisin kuva", koodi == 200 and nt.ota_aloitus() == 33.0, f"{koodi} {d}")
    finally:
        nt.sulje()


def testaa_pakattu_esilataus():
    """netti_live.PakattuVirta / Lahde(pakattu_s): verkkovirran esilatauspuskuri pakattuna. Puretut ruudut tavu tavulta samat kuin suoraan luettuna, puskuri rajautuu
    videoaikana, Esilataus kayttaa lahteen puskuria (ei purettuja YUV-ruutuja), avausvirhe -> suora luku; tallennusjonossa I420."""
    import contextlib
    import hashlib
    import io
    import shutil
    import subprocess
    import tempfile
    import time
    import cv2
    import netti_live as nl
    print("\n== pakattu esilataus ==")
    exe = nl._etsi_ffmpeg()
    if exe is None:
        print("  (ohitettu: ffmpeg puuttuu)")
        return
    kansio = tempfile.mkdtemp()
    try:
        video = os.path.join(kansio, "v.mkv")
        subprocess.run([exe, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30", "-t", "20", "-c:v", "libx264", "-preset", "ultrafast",
                        "-g", "30", "-bf", "2", video], check=True)
        cap = cv2.VideoCapture(video)
        suora = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            suora.append(hashlib.md5(fr.tobytes()).hexdigest())
        cap.release()
        vanha_alku = nl.PakattuVirta.ALKURAJA
        nl.PakattuVirta.ALKURAJA = 32 * 1024                                     # pieni testivideo (koko 20 s alle 8 Mt): tavuraja ennen ensimmaista videoaikaa pienemmaksi
        l = nl.Lahde(url=video, pakattu_s=4.0)
        tarkista("Lahde(url, pakattu_s): pakattu virta kaytossa, fps virrasta", l.virta is not None and abs(l.fps - 30.0) < 0.01, f"virta {l.virta}, fps {l.fps}")
        it = l.ruudut()
        virrasta, puskurit = [], []
        for f, fr in it:
            virrasta.append(hashlib.md5(cv2.resize(fr, (320, 240), interpolation=cv2.INTER_AREA).tobytes()).hexdigest() if fr.shape[1] != 320 else hashlib.md5(fr.tobytes()).hexdigest())
            if f % 30 == 29:
                time.sleep(0.6)                                                   # ffmpeg ehtii ilmoittaa videoajan; lataus pysahtyy rajaan
                puskurit.append(l.puskuri_s())
        l.sulje()
        nl.PakattuVirta.ALKURAJA = vanha_alku
        suora_k = []
        cap = cv2.VideoCapture(video)
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            suora_k.append(hashlib.md5(cv2.resize(fr, (nl.RUUTU_W, nl.RUUTU_H), interpolation=cv2.INTER_LINEAR).tobytes()).hexdigest())
        cap.release()
        l2 = nl.Lahde(url=video)                                                  # vertailu: OpenCV lukee osoitteen suoraan (Netti_01_02:n tapa)
        suora_l = [hashlib.md5(fr.tobytes()).hexdigest() for _, fr in l2.ruudut()]
        l2.sulje()
        l3 = nl.Lahde(url=video, pakattu_s=4.0)
        virta_l = [hashlib.md5(fr.tobytes()).hexdigest() for _, fr in l3.ruudut()]
        l3.sulje()
        tarkista("pakattu virta: puretut ruudut tavu tavulta samat kuin suoraan osoitteesta luettuna", len(virta_l) == len(suora_l) == 600 and virta_l == suora_l, f"{len(virta_l)} / {len(suora_l)}")
        tarkista("pakattu virta: puskuri rajautuu videoaikana (enintaan raja + ilmoitusvali)", len(puskurit) > 5 and max(puskurit[:-2]) <= 4.0 + 1.0 and min(puskurit[1:-3]) >= 2.5, str([round(x, 1) for x in puskurit]))
        tarkista("pakattu virta: lahde luettiin loppuun", l3.loppui)
        l4 = nl.Lahde(tiedosto=video, pakattu_s=30.0)
        tarkista("tiedosto + pakattu_s: puskuri = loppuosan pituus (enintaan raja), ei omaa virtaa", l4.virta is None and abs(l4.puskuri_s() - 20.0) < 0.1 and nl.Lahde(tiedosto=video).puskuri_s() is None,
                 f"{l4.puskuri_s()}")
        it4 = l4.ruudut()
        for _ in range(450):
            next(it4)
        tarkista("tiedosto + pakattu_s: puskuri pienenee loppua kohden", abs(l4.puskuri_s() - 5.0) < 0.1, f"{l4.puskuri_s()}")
        l4.sulje()
        vaara = os.path.join(kansio, "ei_ole.mkv")
        virhe = io.StringIO()
        with contextlib.redirect_stderr(virhe):
            try:
                nl.Lahde(url=vaara, pakattu_s=4.0)
                avautui = True
            except SystemExit:
                avautui = False
        tarkista("pakattu virta: avausvirhe -> ilmoitus ja suora luku (joka myos epaonnistuu: SystemExit)", not avautui and "pakattu esilatauspuskuri ei avautunut" in virhe.getvalue(), virhe.getvalue()[-200:])
        ruudut = [(f, np.full((8, 8, 3), f % 255, np.uint8)) for f in range(40)]
        e = nl.Esilataus(iter(ruudut), 4, 30.0, 10.0, lahteen_puskuri=lambda: 7.5)
        ulos = list(e)
        tarkista("Esilataus + lahteen puskuri: ruudut sellaisenaan (ei YUV-pakkausta), pituus = lahteen puskuri + jono",
                 not e.pakattu and e._kapasiteetti == 4 and [f for f, _ in ulos] == list(range(40)) and all(np.array_equal(fr, ruudut[f][1]) for f, fr in ulos) and e.pituus_s >= 7.5)
        k = nl.Kirjoittaja(os.path.join(kansio, "k.mp4"), 30.0, "cpu")
        kuva = np.zeros((nl.RUUTU_H, nl.RUUTU_W, 3), np.uint8)
        laitettu = []
        vanha_put = k.q.put
        k.q.put = lambda x, *a_, **k_: (laitettu.append(None if x is None else x.shape), vanha_put(x, *a_, **k_))
        for _ in range(5):
            k.kirjoita(kuva)
        k.q.put = vanha_put
        k.sulje()
        tarkista("tallennusjonossa I420 (puolet BGR:n muistista), tallenne valmistuu", laitettu[:5] == [(nl.RUUTU_H * 3 // 2, nl.RUUTU_W)] * 5 and k.n == 5 and k.virhe is None,
                 f"{laitettu[:2]} n={k.n} {k.virhe}")
    finally:
        shutil.rmtree(kansio, ignore_errors=True)


def testaa_kellovalinta():
    """Aikaperustan valinta: kopioruutujen osuus liikkuvan kiven ruuduista (Analyysi._paata_fps_lahde), ei videon alun liikkumattomasta kuvasta."""
    import types

    def aja(jaksot):
        """jaksot: (ruutuja, liikkuuko kivi, joka monesko ruutu on kopio; 0 = ei yhtaan, 1 = kaikki) -> fps_lahde jaksojen lopussa"""
        an = ns.Analyysi.__new__(ns.Analyysi)
        an.fps, an.fps_lahde, an._fps_auto = 30.0, 25.0, True
        an.kopioita = an.yksilollisia = an._liike_ruutuja = an._liike_kopioita = 0
        hp = types.SimpleNamespace(tila="IDLE", heitto=None)
        an.paat, ulos = dict(vasen=hp), []
        for n, liike, vali in jaksot:
            hp.tila, hp.heitto = ("LIIKKUU", types.SimpleNamespace(tila="vahvistettu")) if liike else ("IDLE", None)
            for k in range(n):
                kopio = vali > 0 and k % vali == 0
                if an._fps_auto:
                    an._laske_liikeruutu(kopio)
                if kopio:
                    an.kopioita += 1
                    continue
                an.yksilollisia += 1
                if an._fps_auto and an.yksilollisia + an.kopioita >= 150:
                    an._paata_fps_lahde()
            ulos.append(an.fps_lahde)
        return ulos

    tarkista("kellovalinta: kopioton virta, alussa pysaytyskuva -> 30 r/s heti ensimmaisessa heitossa", aja([(600, False, 1), (150, True, 0)])[-1] == 30.0)
    tarkista("kellovalinta: 25 r/s -virta (kopio joka kuudes) -> 25 r/s alusta loppuun", aja([(300, False, 6), (150, True, 6), (2000, False, 1), (1000, True, 6)]) == [25.0] * 4)
    tarkista("kellovalinta: kopioton virta, pitka tauko valissa ei muuta valintaa", aja([(300, False, 0), (150, True, 0), (5000, False, 1), (200, True, 0)]) == [30.0] * 4)
    tarkista("kellovalinta: kopioton virta, yksittainen kopioruutu liikkeessa (3 %) -> 30 r/s", aja([(600, False, 1), (300, True, 33)])[-1] == 30.0)


def main():
    for t in (testaa_pakattu_esilataus, testaa_vakiot, testaa_yhdista, testaa_pysahtymishetki, testaa_kello, testaa_aloitus, testaa_irroitus, testaa_irroitus_muutos, testaa_vakaa, testaa_aikaperusta, testaa_kellovalinta, testaa_aikaperusta_kopioton, testaa_kalibroinnin_tarkistus, testaa_kalibroinnin_uskottavuus, testaa_viivat_napin_kautta, testaa_asettelu_pesista, testaa_videon_luku, testaa_hackin_tausta, testaa_painotettu_moodikuva, testaa_hog_alue, testaa_harva_rata, testaa_kalibroinnin_valinta, testaa_tarkista_kivet, testaa_kahva_ala_mittakaava, testaa_tausta_maskit, testaa_vaihto_todennettu, testaa_kandidaatti_kivi, testaa_graniittihaku, testaa_saapuminen_graniitti, testaa_viritys_rungosta, testaa_ulottuma_vahvistettu, testaa_lepo_haku, testaa_esilataus_viive, testaa_esilataus_purkusaie, testaa_puskuri_ja_viivevaroitus, testaa_saiekuorma, testaa_mittaa_nopeus_lahde, testaa_kiri, testaa_kopioruutu, testaa_kahva_maski, testaa_jaettu_leike, testaa_b_prioriteetti, testaa_netti_fit_nopeutukset, testaa_merkki, testaa_merkki_turku, testaa_merkki_konsensus, testaa_merkki_taustaskannaus, testaa_paneeli_merkista, testaa_viivat_ilman_tekstia, testaa_paneeli_pysyy, testaa_nopea_tahti, testaa_lepo_px, testaa_piirto_liuku, testaa_piirto_nopeutukset, testaa_kierre_leikkeet, testaa_kahvamerkitsin, testaa_kierre_etiketit, testaa_kierre_vertailu, testaa_kierre_lahi_kauko, testaa_kierron_merkki_ja_palkkimalli, testaa_alustava_kierre, testaa_kiri_kierre_odotus, testaa_kopiojono_lukko, testaa_videon_nimi, testaa_youtube_lataus, testaa_pelaajatilasto, testaa_kuvan_reuna):
        t()
    print()
    if VIRHEITA:
        print(f"{len(VIRHEITA)} testia epaonnistui: {', '.join(VIRHEITA)}")
        return 1
    print("kaikki testit OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
