"""Kaukopaan kiven testit ilman videota: kenen heiton kivi, hog-viivan ylitys, poltettu tai matkalle pysahtynyt kivi: python tools/testaa_kaukopaa.py"""
import os
import sys
import types

os.environ["NETTI_KIERRE_VERKKO"] = "0"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np

import netti_live as nl
import netti_seuranta as ns

VIRHEITA = []
FPS, HOG = 30.0, ns.HOG_KESKI_CM
D = (ns.ETAISYYS_CM - 2.0 * HOG) / 100.0


def tarkista(nimi, ehto):
    print(("ok    " if ehto else "VIRHE ") + nimi)
    if not ehto:
        VIRHEITA.append(nimi)


def liuku(v1, a0=0.070, p=0.2, dt=0.002):
    """(aika, nopeus) kaukopaan hog-viivalla, kun hidastuvuus on a0 * nopeus^-p."""
    s, v, t = 0.0, v1, 0.0
    while s < D:
        v2 = v - a0 * v ** -p * dt
        s, v, t = s + 0.5 * (v + v2) * dt, v2, t + dt
    return t, v


def heitto(tunnus, hog1_s, v1, loppu_s=None, vari="keltainen", puoli="oikea"):
    h = ns.Heitto(tunnus, puoli, vari, 0, (0.0, -330.0))
    h.hog1_f, h.hog1_v, h.f_loppu, h.ala_med = hog1_s * FPS, v1, (hog1_s + 1.0 if loppu_s is None else loppu_s) * FPS, 300.0
    return h


class _Mittari:
    cam = None
    ast = dict(z0_cm=0.0)
    oikaistu_maahan = staticmethod(lambda u, v: (u, v))
    skaala = staticmethod(lambda X, Y: 1.0)


class _An:
    """Analyysin osat, joita Saapuminen kayttaa. B toteaa jokaisen pisteen kiveksi."""
    fps, tarkka = FPS, True

    def __init__(self, heitot):
        self.heitot, self.saapumiset, self.kaukoseurannat, self.tapahtumat = heitot, [], [], []

    def _paivita_kierre(self, h):
        h.kulku = ns.heiton_kulku(h, self.fps)

    def pyyda_b(self, hp, kh, n, ruutu, X, Y, *a, **k):
        n.B, n.peitto, n.kelv, n.rms = (X, Y), 0.8, 0.8, 0.1


def saapuminen(an, h, kivet):
    """Oikea Saapuminen ilman kameraa. kivet = [(ylitys s, nopeus cm/s, vari)]: kaukopaan hog-viivan ylittavat kivet."""
    s = ns.Saapuminen.__new__(ns.Saapuminen)
    s.an, s.h, s.puoli, s.m, s.ok, s.haku, s.verkko = an, h, "vasen", _Mittari(), True, None, None
    s.radat, s.radat_g, s.radat_v, s.karttat, s._kartta_f, s._n_g, s._n_v = [], [], [], [], 10 ** 9, 0, 0
    s.f_alku, s.f_loppu = int(h.f_loppu + ns.SAAP_ALKU_S * FPS), int(h.hog1_f + ns.SAAP_LOPPU_S * FPS)

    def blobit(f):
        Y = [HOG - v * (f / FPS - t) for t, v, vari in kivet if vari == h.vari]
        return [(20.0, y, 300, (0, 0, 20, 20)) for y in Y if 450.0 < y < 735.0]
    s._blobit = blobit
    h.saapuminen = "haku"
    return s


def aja(heitot, kivet, jarjestys=1):
    """Haut ajetaan rinnakkain; palauttaa {tunnus: kaukopaan hog-ylitys s tai None}."""
    oikea, ns.KaukoSeuranta = ns.KaukoSeuranta, lambda an, h, r, k: types.SimpleNamespace(h=h)
    try:
        an = _An(heitot)
        an.saapumiset = [saapuminen(an, h, kivet) for h in heitot][::jarjestys]
        for f in range(int(min(h.f_loppu for h in heitot)), int(max(h.hog1_f for h in heitot) + 50 * FPS)):
            for s in list(an.saapumiset):
                if not s.kasittele(f, f):
                    an.saapumiset.remove(s)
    finally:
        ns.KaukoSeuranta = oikea
    return {h.tunnus: None if h.saapui_f is None else round(h.saapui_f / FPS, 1) for h in heitot}


def testaa_omistaja():
    print("yksi kivi yhdelle heitolle (ajat ja nopeudet todellisista peleista, joissa usea heitto sai saman kiven)")
    for jarj in (1, -1):
        r = aja([heitto(5, 279.49, 1.75), heitto(6, 291.83, 2.23), heitto(7, 299.71, 2.12)], [(304.28, 128.0, "keltainen")], jarj)
        tarkista(f"kolme heittoa odottaa: kivi kuuluu heitolle, jonka aikaan se sopii ({r})", r == {5: None, 6: 304.3, 7: None})
        r = aja([heitto(112, 8216.46, 2.17, 8397.90), heitto(114, 8409.12, 2.13)], [(8422.06, 119.0, "keltainen")], jarj)
        tarkista(f"heittopaan seuranta jatkui 180 s: haku ei siirry myohemman heiton kiveen ({r})", r == {112: None, 114: 8422.1})
        r = aja([heitto(30, 1532.85, 1.89), heitto(31, 1547.2, 1.92)], [(1562.42, 92.0, "keltainen")], jarj)
        tarkista(f"edellisen heiton kivi ei tullut perille: seuraavan kivi jaa seuraavalle ({r})", r == {30: None, 31: 1562.4})
        T1, v1 = liuku(2.0)
        T2, v2 = liuku(2.4)
        r = aja([heitto(1, 100.0, 2.0), heitto(2, 108.0, 2.4)], [(100.0 + T1, 100 * v1, "keltainen"), (108.0 + T2, 100 * v2, "keltainen")], jarj)
        tarkista(f"kaksi kivea perakkain: kumpikin saa omansa ({r})", r == {1: round(100 + T1, 1), 2: round(108 + T2, 1)})
    r = aja([heitto(1, 100.0, 2.9)], [(104.5, 200.0, "keltainen")])
    tarkista("kivi, joka olisi perilla nopeammin kuin vakionopeudella, ei ole heiton kivi", r == {1: None})
    r = aja([heitto(1, 100.0, 1.9), heitto(2, 112.0, 2.9, vari="punainen")], [(119.0, 150.0, "keltainen"), (120.2, 200.0, "punainen")])
    tarkista("erivariset kivet eivat kilpaile keskenaan", r == {1: 119.0, 2: 120.2})


def testaa_poltettu():
    print("poltettu tai matkalle pysahtynyt kivi tulee perille outoon aikaan ja oudolla nopeudella")
    h = heitto(1, 100.0, 1.9)
    r = aja([h], [(138.0, 210.0, "keltainen")])
    tarkista("myohassa siirretty kivi on yha heiton kivi, kun kukaan muu ei odota sita", r == {1: 138.0} and h.saapuminen == "loytyi")
    h.hog2_f, h.kauko = h.saapui_f, dict(v_hog_cm_s=210.0)
    tarkista("... mutta se on poikkeava eika siita tule mitattua hog-hog-aikaa", ns.heiton_kulku(h, FPS)["tila"] == "poikkeava" and ns.hog_hog_mitattu(h, FPS) is None)
    T, v2 = liuku(2.0)
    for nimi, t, v, odotus in (("vapaa liuku", T, v2, "normaali"), ("kivi viipyi 20 %", 1.2 * T, v2, "poikkeava"), ("kivi kiihtyi matkalla", T, 2.6, "poikkeava"), ("viela liikkuvaa kivea tyonnettiin hitaasti", 30.0, 0.4, "poikkeava"),
                               ("nopeus viivalla mitattu liian pieneksi", T, 0.35 * v2, "epavarma"), ("nopeutta ei mitattu", T, None, "normaali"), ("nopeutta ei mitattu, aika liian pitka", 1.6 * T, None, "poikkeava")):
        h = heitto(1, 100.0, 2.0)
        h.hog2_f, h.kauko = (100.0 + t) * FPS, dict(v_hog_cm_s=None if v is None else 100 * v)
        k = ns.heiton_kulku(h, FPS)
        mit = ns.hog_hog_mitattu(h, FPS)
        tarkista(f"{nimi}: {k['tila']}, matka {'-' if k['matka_ero'] is None else format(100 * k['matka_ero'], '+.0f')} %", k["tila"] == odotus and (mit is None) == (odotus == "poikkeava"))
    huonot = []
    for v1 in np.arange(1.82, 4.01, 0.06):
        for a0 in (0.060, 0.070, 0.076):
            if v1 ** 2 < 2.2 * a0 * D + 0.1:
                continue
            T, v2 = liuku(v1, a0)
            h = heitto(1, 100.0, v1)
            h.hog2_f, h.kauko = (100.0 + T) * FPS, dict(v_hog_cm_s=100 * v2)
            if ns.heiton_kulku(h, FPS)["tila"] != "normaali":
                huonot.append((round(v1, 2), a0, round(T, 1), round(v2, 2)))
    tarkista(f"vapaat liu'ut 1,8-4 m/s ja eri jaat ovat normaaleja {huonot or ''}", not huonot)


def testaa_poikkeava_ulos():
    print("poikkeavan kiven tulokset: havainnot sailyvat, johdettuja lukuja ei lasketa")
    an = ns.Analyysi.__new__(ns.Analyysi)
    an.fps, an.fps_lahde, an.laske_kierre, an.toistettava, an.tapahtumat = FPS, 30.0, True, False, []
    T, v2 = liuku(2.0)
    rivit = {}
    for nimi, t, v in (("normaali", T, v2), ("poikkeava", 33.0, 2.3), ("epavarma", T, 0.3 * v2), ("malli", None, None)):
        h = heitto(1, 100.0, 2.0)
        h.f_alku, h.tila, h.kivi_nro = 95 * FPS, "valmis", 1
        h.viivat = dict(nopeus_hog1=2.0, nopeus_jalkeen=2.05, nopeus_ennen=2.2, irr_Y=500.0, irr_X=0.0, irr_suunta_deg=0.0, irr_virhe_deg=0.1, liuku_a=0.0, liuku_b=0.0, liuku_suunta_deg=0.0, liuku_hidastuvuus=0.0,
                        vapaa_hidastuvuus=0.07, vapaa_matka_cm=300.0, kaarevuus_1_cm=0.0, t_irr=99.0, vakaa=True, suunta_hog1_deg=0.0)
        h.kierto = dict(omega_deg_s=-60.0, omega_sd_deg_s=2.0, varma=True, p_suunta=0.99, t_keski=99.5, f_keski=99.5 * FPS, t0=99.0, t1=100.0, ruutuja=60)
        if t is not None:
            h.hog2_f = (100.0 + t) * FPS
        else:
            h.saapuminen = "ei_loytynyt"
        h.kauko = None if t is None else dict(tila="pysahtyi", f_pys=(110.0 + t) * FPS, X_pys=-150.0, Y_pys=30.0, f_hog2=h.hog2_f, hog2_lahde="B-rata", v_hog_cm_s=100 * v, X_hog2=5.0, tormays=None, f_viim_b=None, f_ulos=None, pisteet=[], vahva=[], t=[])
        an._paivita_kierre(h)
        an._vakiot_aloita(h) if nimi == "poikkeava" else None
        kirj = nl.Kirjaaja(None, hiljaa=True, fps=FPS)
        rivi = kirj._rivi(1, h, dict(f_stop=None, aika_s=None, joukkue_yht_s=0.0), dict(paa=1, heitto_paassa=1))
        rivit[nimi] = dict(zip(kirj.OTSIKKO, rivi))
        tarkista(f"{nimi}: rivilla yhta monta arvoa kuin otsikossa", len(rivi) == len(kirj.OTSIKKO))
        s = ns.heiton_suureet(h, FPS)
        tarkista(f"{nimi}: paneelin hog-hog-aika ({s['hh_s'] if s['hh_s'] is None else round(s['hh_s'], 1)})", (s["hh_s"] is None) == (nimi == "poikkeava") and s["hh_mitattu"] == (nimi not in ("poikkeava", "malli")))
        if nimi == "poikkeava":
            import netti_piirto as npi
            teksti = str(npi.paneelin_rivit(h, s))
            tarkista("poikkeava: paneeli kertoo syyn", "pysähtyi tai poltettu" in teksti)
            tarkista("poikkeava: kaarto ei ratkaise kiertosuuntaa, eika kiven vakioita sovitettu", ns.kaukokaarto(h) == (0, None) and h.vakiot_tila == "virhe")
    n, p, e = (rivit[k] for k in ("normaali", "poikkeava", "epavarma"))
    m = rivit["malli"]
    tarkista("hog_hog_lahde: mitattu, mallista laskettu tai tyhja", [x["hog_hog_lahde"] for x in (n, p, e, m)] == ["mitattu", "", "mitattu", "malli"] and m["hog_hog_s"] != "" and m["hog2_s"] == "")
    tarkista("jaan hidastuvuus vain normaalilta heitolta", n["hidastuvuus_hog_hog_m_s2"] != "" and abs(float(n["hidastuvuus_hog_hog_m_s2"]) - (2.0 - v2) / T) < 1e-3 and all(x["hidastuvuus_hog_hog_m_s2"] == "" for x in (p, e, m)))
    tarkista("kulku-sarake", [x["kulku"] for x in (n, p, e)] == ["normaali", "poikkeava", "epavarma"])
    tarkista("normaali: hog-hog-aika ja nopeus kirjataan", abs(float(n["hog_hog_s"]) - T) < 0.02 and n["kierre_mitattu"] == 1 and abs(float(n["nopeus_hog2_m_s"]) - v2) < 0.01)
    tarkista("poikkeava: ylitys, nopeus ja lepopaikka kirjataan havaintoina", p["hog2_s"] == "133.00" and p["nopeus_hog2_cm_s"] == "230.0" and p["lepo_Y_cm"] == "30.0")
    tarkista("poikkeava: hog-hog-aika, kierrokset ja vertailunopeus ovat tyhjia", p["hog_hog_s"] == "" and p["kierre"] == "" and p["kierre_mitattu"] == 0 and p["nopeus_hog2_m_s"] == "")
    tarkista("epavarma: aika kirjataan, vertailunopeus on tyhja", e["kierre_mitattu"] == 1 and e["nopeus_hog2_m_s"] == "" and e["nopeus_hog2_cm_s"] != "")


def testaa_lepo_varmuus():
    print("lepopaikan varmuus: seuranta ja pesan kartta")
    kirj = nl.Kirjaaja(None, hiljaa=True, fps=FPS)
    pys = dict(tila="pysahtyi", X_pys=-50.0, Y_pys=30.0, f_pys=4000.0)
    for nimi, kauko, odotus in (("sama paikka", dict(pys, lepo_kartta=dict(X=-47.0, Y=35.0, ero_cm=6.0, ehdokkaita=1)), "vahvistettu"), ("eri paikka", dict(pys, lepo_kartta=dict(X=-47.0, Y=60.0, ero_cm=30.0, ehdokkaita=1)), "ristiriita"),
                                ("kartta ei loytanyt", dict(pys, lepo_kartta=dict(ei_loytynyt=True, ehdokkaita=0)), "vahvistamaton"), ("karttaa ei tutkittu", dict(pys), "tarkistamatta"),
                                ("vain kartasta", dict(tila="hukassa", X_pys=0.0, Y_pys=200.0, f_pys=4000.0, lepo_kartta=dict(X=-47.0, Y=35.0, ero_cm=170.0, ehdokkaita=1)), "vahvistamaton"),
                                ("ei mistaan", dict(tila="hukassa", X_pys=0.0, Y_pys=200.0, f_pys=4000.0, lepo_kartta=dict(epaselva=True, ehdokkaita=2)), None),
                                ("vain ehdotelma verkosta, ei hog-ylitysta", dict(tila="hukassa", X_pys=None, Y_pys=None, f_pys=None, lepo_kartta=dict(X=1.0, Y=2.0, ero_cm=0.0, ehdokkaita=1)), "vahvistamaton")):
        h = heitto(1, 100.0, 2.0)
        h.f_alku = 95 * FPS
        h.kauko = dict(dict(f_hog2=None, hog2_lahde=None, v_hog_cm_s=None, X_hog2=None, tormays=None, f_ulos=None), **kauko)
        h.vakiot = dict(ok=True, A=0.008, kappa=3.0, kappa_ok=True, rms_y_cm=2.0, rms_x_cm=2.0, irr_tarkistus=dict(epailyttava=True, matka_ero_m=3.0, A_matka=0.01, sivu_ero_cm=10.0))
        r = dict(zip(kirj.OTSIKKO, kirj._rivi(1, h, dict(f_stop=None, aika_s=None, joukkue_yht_s=0.0), dict(paa=1, heitto_paassa=1))))
        tarkista(f"{nimi}: {odotus}", ns.lepo_varmuus(h) == odotus and r["lepo_varmuus"] == (odotus or "") and (r["irr_tarkistus"] == "") == (odotus == "ristiriita"))


def rata(v2, stop=None, alku=1.4, a0=0.07, p=0.2):
    """Kiven rata kaukopaan hog-viivan ymparilla: (t, Y cm, v); viivan ylitys t = 0. stop: kivi pysahtyy seinaan tormaten nain monta metria viivan jalkeen."""
    dt = 1 / FPS / 10
    Y, v = [0.0], [v2]
    while Y[-1] > -alku:
        v.append(v[-1] + a0 * v[-1] ** -p * dt)
        Y.append(Y[-1] - v[-1] * dt)
    n0, Y, v, s, w = len(Y), Y[::-1], v[::-1], 0.0, v2
    while w > 0.01 and len(Y) - n0 < 30 / dt and (stop is None or s < stop):
        w = w - a0 * w ** -p * dt
        s += max(w, 0.0) * dt
        Y.append(s)
        v.append(max(w, 0.0))
    Y += [s] * int(3 / dt)
    v += [0.0] * int(3 / dt)
    return (np.arange(len(Y)) - n0 + 1) * dt, HOG - 100 * np.array(Y), np.array(v)


def testaa_hog_ylitys():
    print("kaukopaan hog-viivan ylitys: viivan jalkeen pysahtyva tai tormaava kivi")
    rng = np.random.default_rng(1)

    def mittaa(v2, alku=1.4, stop=None, n=40):
        t, Y, v = rata(v2, stop, max(alku, 0.0))
        out = []
        for _ in range(n):
            i, j = [], int(rng.integers(0, 10))
            while j < len(t):
                i.append(j)
                j += 10 * (1 if v[j] > 0.3 else 4 if v[j] > 0.03 else 10)
            i = np.array(i)
            i = i[rng.random(len(i)) > 0.25]
            if alku < 0:
                i = i[Y[i] < HOG + 100 * alku]
            P = np.column_stack([np.full(len(i), 12.0), Y[i]]) + rng.normal(0, 1.5, (len(i), 2)) + (rng.random((len(i), 1)) < 0.03) * rng.normal(0, 15, (len(i), 2))
            r = ns.hog_ylitys(t[i] * FPS + 1000, P, np.ones(len(i), bool), FPS)
            out.append((np.nan, np.nan, np.nan, r[3]) if r[0] is None else ((r[0] - 1000) / FPS, r[1] / 100 - v2, r[2] - 12.0, r[3]))
        return np.median([x[0] for x in out]), np.median([x[1] for x in out]), np.median([x[2] for x in out]), {x[3] for x in out}
    for v2 in (0.2, 0.3, 0.5, 0.8, 1.3, 2.0, 3.0):
        dt, dv, dx, l = mittaa(v2)
        tarkista(f"{v2:.1f} m/s: aikavirhe {dt:+.2f} s, nopeusvirhe {dv:+.2f} m/s", abs(dt) <= 0.1 and abs(dv) <= 0.03 and abs(dx) <= 1.5 and l == {"B-rata"})
    for v2 in (0.5, 0.8, 1.3, 2.0):
        for stop in (0.2, 0.6):
            dt, dv, _, _ = mittaa(v2, stop=stop)
            tarkista(f"{v2:.1f} m/s, tormays {100 * stop:.0f} cm viivan jalkeen: {dt:+.2f} s, {dv:+.2f} m/s", abs(dt) <= 0.05 and abs(dv) <= 0.08)
    for v2 in (0.6, 1.0, 2.0):
        dt, dv, _, l = mittaa(v2, alku=-0.6)
        tarkista(f"{v2:.1f} m/s, kivi nakyviin 60 cm viivan jalkeen: {dt:+.2f} s, {dv:+.2f} m/s", abs(dt) <= 0.1 and abs(dv) <= 0.05 and l == {"ekstrapolointi"})
    F, P = np.arange(40) + 1000.0, np.column_stack([np.zeros(40), np.full(40, HOG - 30.0)])
    tarkista("paikallaan oleva kivi viivan jalkeen: ei ylitysta", ns.hog_ylitys(F, P, np.ones(40, bool), FPS)[0] is None)
    P[:, 1] = HOG + np.linspace(-60, 60, 40)
    tarkista("poispain pesasta liikkuva kivi: ei ylitysta", ns.hog_ylitys(F, P, np.ones(40, bool), FPS)[0] is None)


def main():
    for t in (testaa_omistaja, testaa_poltettu, testaa_poikkeava_ulos, testaa_lepo_varmuus, testaa_hog_ylitys):
        t()
    print("\nVIRHEITA: " + ", ".join(VIRHEITA) if VIRHEITA else "\nkaikki ok")
    return 1 if VIRHEITA else 0


if __name__ == "__main__":
    sys.exit(main())
