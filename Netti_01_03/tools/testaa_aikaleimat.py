"""Ruutunumerot videon aikaleimoista (aikaleimat.Lukija, netti_live.Lahde): vaihteleva ruutunopeus, aukot, live-katko ja kaukopaan aikaperusta: python tools/testaa_aikaleimat.py"""
import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
import cv2
import numpy as np

import aikaleimat as al
import aikaperusta as ap
import netti_live as nl
import netti_seuranta as ns

VIRHEITA = []


def tarkista(nimi, ehto, lisa=""):
    print(("ok    " if ehto else "VIRHE ") + nimi + (f"  ({lisa})" if lisa and not ehto else ""), flush=True)
    if not ehto:
        VIRHEITA.append(nimi)


class Kahva:
    """Videokahva, jonka ruutujen aikaleimat annetaan (s, None = ei aikaleimaa); kuva = ruudun jarjestysnumero."""

    def __init__(self, ajat):
        self.ajat, self.i, self.haettu = list(ajat), -1, 0

    def grab(self):
        self.i += 1
        return self.i < len(self.ajat)

    def retrieve(self):
        self.haettu += 1
        return True, np.full((2, 2), self.i, np.uint16)

    def get(self, prop):
        t = self.ajat[self.i]
        return 0.0 if t is None else 1000.0 * t

    def isOpened(self):
        return True

    def release(self):
        pass


def lue(ajat, fps, harvennus=1, **k):
    l, out = al.Lukija(Kahva(ajat), fps, harvennus, **k), []
    while True:
        osa = l.seuraava()
        if not osa:
            return l, [f for f, _ in out], [int(q[0, 0]) for _, q in out]
        out += osa


def testaa_lukija():
    print("Lukija: numero aikaleimasta")
    n = np.arange(600)
    rng = np.random.default_rng(0)
    for nimi, ajat, fps in (("30 r/s", n / 30.0, 30.0), ("29,97 r/s, leimat millisekunteina", np.round(n * 1001 / 30000, 3), 30000 / 1001), ("25 r/s", n / 25.0, 25.0),
                            ("30 r/s, leimat varisevat +-10 ms", n / 30.0 + rng.uniform(-0.01, 0.01, 600), 30.0)):
        l, f, q = lue(ajat, fps)
        tarkista(f"tasainen video ({nimi}): ruudut ja numerot kuten laskemalla", f == q == list(range(600)) and l.yhteenveto() is None, str(l.yhteenveto()))
    l, f, q = lue(n / 60.0, 60.0, 2)
    tarkista("60 r/s, joka toinen ruutu: samat ruudut kuin ennen, valiruutuja ei muunneta", f == list(range(300)) and q == list(range(1, 600, 2)) and l.cap.haettu == 300)
    poissa = np.r_[100, 200:203, 300:390]                                    # 1 ruutu, 3 ruutua ja 3 s
    l, f, q = lue(np.delete(n, poissa) / 30.0, 30.0)
    jalj = np.delete(n, poissa)
    tarkista("puuttuvat ruudut: numerointi jatkuvaa, tilalla edellinen kuva", f == list(range(600)) and l.taytetty == 94 and all(jalj[q[i]] == (i if i not in poissa else jalj[jalj < i][-1]) for i in range(600)))
    t = np.r_[n[:300] / 30.0, 40.0 + n[:60] / 30.0]                           # 30 s:n aukko
    ilm = []
    l, f, q = lue(t, 30.0, ilmoita=ilm.append)
    tarkista("30 s:n aukko: tayte 10 s, sitten numero hyppaa videon aikaan, ja siita kerrotaan", f[:600] == list(range(600)) and f[600] == 1200 and len(f) == 660 and len(ilm) == 1 and "30.0 s:n aukko kohdassa 10.0 s" in ilm[0], f"{f[595:605]} {ilm}")
    tiheat = np.sort(np.r_[n[:300] / 30.0, 5.0 + (np.arange(60) + 0.5) / 30.0])
    l, f, q = lue(tiheat, 30.0)
    virhe = np.abs(np.array(f) - 30.0 * tiheat[q])
    tarkista("ylimaaraiset ruudut ohitetaan: numero on videon ajassa", f == list(range(300)) and l.pudotettu == 60 and virhe.max() <= 1.0, f"{l.pudotettu} {virhe.max()}")
    l, f, q = lue([None] * 100, 30.0)
    tarkista("ei aikaleimoja: numerointi laskemalla", f == q == list(range(100)) and not l.kaytossa)
    purku = np.array([0, 3, 1, 2, 6, 4, 5, 9, 7, 8] + list(range(10, 200))) / 30.0
    l, f, q = lue(purku, 30.0)
    tarkista("leimat pakettien jarjestyksessa (vanha OpenCV, B-ruudut): ei kayteta, ajat enintaan 3 ruutua pielessa", not l.kaytossa and max(abs(a - b) for a, b in zip(f, q)) <= 3, f"{f[:15]}")
    l, f, q = lue(np.r_[1000.0 + n[:100] / 30.0, n[:100] / 30.0], 30.0)
    tarkista("virran kello alkaa alusta: numerointi jatkuu", f == list(range(200)) and l.taytetty == 0)
    l, f, q = lue(20.0 + n[:50] / 30.0, 30.0, f0=300)
    tarkista("kelaus osui muualle kuin pyydettiin (20 s, pyydetty 10 s): numero ruudun omasta ajasta", f[0] == 600 and f[-1] == 649, str(f[:3]))
    k = Kahva(n[:10] / 30.0)
    l = al.Lukija(k, 30.0, kopioi=True)
    kuvat = [l.seuraava()[0][1] for _ in range(10)]
    kuvat[-1][:] = 99
    tarkista("live-katko 2,0 s: taytekuvat ovat edellinen kuva ilman piirroksia, ja uusi virta jatkaa numerointia", [(f, int(q[0, 0])) for f, q in l.jatka(Kahva(n[:5] / 30.0), 2.0)] == [(f, 9) for f in range(10, 70)]
             and l.seuraava()[0][0] == 70)
    tarkista("nimellisnopeus mediaanivalista", al.nimellisnopeus(np.delete(n, np.arange(0, 600, 5)) / 30.0, 24.0) == 30.0 and al.nimellisnopeus(n / 29.87, 29.87) == 29.87 and al.on_vakionopeus(29.97) and not al.on_vakionopeus(23.917))


def testaa_video(tmp):
    print("oikea video (ffmpeg): vaihteleva ruutunopeus")
    exe = nl._etsi_ffmpeg()
    if exe is None:
        print("  (ohitettu: ffmpeg puuttuu)")
        return

    def ff(*a):
        subprocess.run([exe, "-hide_banner", "-loglevel", "error", "-y", *a], check=True)
    koodaus = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "12", "-bf", "3", "-g", "30"]
    tasainen, vaihteleva = os.path.join(tmp, "tasainen.mp4"), os.path.join(tmp, "vaihteleva.mp4")
    lahde = ["-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=12"]
    ff(*lahde, *koodaus, tasainen)
    ff(*lahde, "-vf", "select='not(between(t,4,5)*mod(n,2))*not(between(t,7,8.9))'", "-fps_mode", "vfr", *koodaus, vaihteleva)
    cap, malli = cv2.VideoCapture(tasainen), []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        malli.append(fr)
    malli_p = np.array([cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)[::2, ::2] for fr in malli], np.int16)

    def ruudut(polku, **k):
        with contextlib.redirect_stdout(io.StringIO()) as ulos, contextlib.redirect_stderr(io.StringIO()):
            l = nl.Lahde(tiedosto=polku, **k)
            out = [(f, cv2.resize(fr, (320, 180), interpolation=cv2.INTER_AREA)) for f, fr in l.ruudut()]
            l.sulje()
        return l, out, ulos.getvalue()

    def oikea_ruutu(fr):
        return int(np.argmin(np.abs(malli_p - cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)[::2, ::2]).mean(axis=(1, 2))))
    l, out, teksti = ruudut(tasainen)
    tarkista("tasainen video: kaikki ruudut kerran, ei huomautuksia", [f for f, _ in out] == list(range(360)) and teksti == "" and l.fps == 30.0, teksti)
    for alku in (0.0, 6.0):
        l, out, teksti = ruudut(vaihteleva, alku_s=alku)
        f = [x[0] for x in out]
        erot = [x - oikea_ruutu(fr) for x, fr in out[::7]]
        aukko = [e for x, e in zip(f[::7], erot) if not 210 <= x <= 267]
        tarkista(f"vaihteleva nopeus, alku {alku:.0f} s: nopeus 30 r/s (keskinopeus 23,9), kuva ja numero vastaavat toisiaan", l.fps == 30.0 and l.ruutuja == 360 and f[-1] == 359 and f == list(range(f[0], 360)) and 0 <= min(aukko) and max(aukko) <= 1,
                 f"fps {l.fps} ruutuja {l.ruutuja} {f[:2]} {f[-1]} erot {sorted(set(aukko))}")
    tarkista("ajon loki kertoo vaihtelusta", "vaihteleva ruutunopeus" in teksti and "1.9 s:n aukko" in teksti and "kopioruutua" in teksti, teksti)
    _, out, _ = ruudut(vaihteleva, loppu_s=8.0)
    tarkista("--loppu on videon aikaa", out[-1][0] == 239, str(out[-1][0]))


def testaa_live():
    print("live-lahetyksen katko (Lahde.ruudut)")
    l = nl.Lahde.__new__(nl.Lahde)
    l.tiedosto, l.alku_s, l.loppu_s, l.fps, l.fps_lahde, l.harvennus, l.live, l.testi_live, l.virta = None, 0.0, None, 30.0, 30.0, 1, True, False, None
    l.cap = Kahva(np.arange(30) / 30.0)
    avauksia = []

    def avaa():
        avauksia.append(1)
        if len(avauksia) == 1:
            raise SystemExit("Videolahdetta ei voitu avata")
        l.cap = Kahva(np.arange(40) / 30.0) if len(avauksia) == 2 else Kahva([])
    l._avaa = avaa
    kello, uni = [100.0], time.sleep
    alkup = nl.time.monotonic
    try:
        nl.time.sleep = lambda s: kello.__setitem__(0, kello[0] + s)
        nl.time.monotonic = lambda: kello[0]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            f = [x for _, (x, _) in zip(range(30 + 180 + 40), l.ruudut())]
    finally:
        nl.time.sleep, nl.time.monotonic = uni, alkup
    tarkista("katko 6 s (ensimmainen avaus epaonnistuu): numerointi jatkuu 6 s eteenpain, ei pudota ajoa", f == list(range(250)) and len(avauksia) == 2, f"{len(f)} {avauksia}")


def testaa_kaukopaa():
    print("kaukopaan aikaperusta paaprosessissa")
    vanha = ap.FPS_LAHDE, ap.FPS_ULOS
    try:
        f = np.arange(100, 300)
        ns.aseta_aikaperusta(25.0, 25.0)
        t = ap.Aikajana(f, 6.0 * (f - 100.0), kello=ns.kopioton(25.0, 25.0)).aika(f)
        tarkista("25 r/s -video: ajat f / 25 (ennen f / 30)", np.allclose(t, f / 25.0))
    finally:
        ap.FPS_LAHDE, ap.FPS_ULOS = vanha
    with open(ns.__file__, encoding="utf-8") as tied:
        rivit = tied.read().split("\n")
    kutsut = [i for i, r in enumerate(rivit) if re.search(r"= .*aikap\.Aikajana\(", r)]
    tarkista("jokaista Aikajana-kutsua edeltaa aseta_aikaperusta", len(kutsut) == 3 and all(any("aseta_aikaperusta(" in r for r in rivit[max(0, i - 9):i]) for i in kutsut), str(kutsut))


def epatasainen_rata(kamera, siemen=0, vaihto=None, a=0.5, Y_irr=480.0, kohina=0.3):
    """Kivi, jota tyonnetaan (a m/s2) kohtaan Y_irr, 60 r/s -videossa, josta analysoidaan joka toinen ruutu. kamera: 50 = 50 r/s -kamera, 6 = joka kuudes ruutu on edellisen kopio, 30 = 30 r/s -video, josta joka kuudes ruutu on kopio (poistettu) ja seuraava ruutu myohassa, None = 60 r/s ilman kopioita.
    vaihto = analyysiruutu, josta alkaen kopion paikka siirtyy. Palauttaa ruudut, kuvaushetkien poikkeamat (s, keskiarvo 0) ja paikat."""
    f = np.arange(0, 130, dtype=float)
    k = 2 * f + 1
    if kamera == 50:
        tau = np.floor((k + 3) * 5 / 6) / 50.0
    elif kamera == 6:
        s = np.where(f >= vaihto, 2, 0) if vaihto else 0
        tau = (k - (((k + s) % 6) == 5)) / 60.0
    elif kamera == 30:
        f = f[f % 6 != 3]
        tau = (f - (f % 6 == 4)) / 30.0
    else:
        tau = k / 60.0
    hienot = np.arange(-0.2, 4.6, 0.001)
    y, v, Yh = -300.0, 185.0, []
    for _ in hienot:
        Yh.append(y)
        y += v * 0.001
        v += (100.0 * a if 250.0 < y < Y_irr else -7.0) * 0.001
    Y = np.interp(tau, hienot, Yh) + np.random.default_rng(siemen).normal(0, kohina, len(f))
    ei = np.random.default_rng(50 + siemen).random(len(f)) > 0.08
    o = tau - f / 30.0
    return f[ei], (o - o[ei].mean())[ei], Y[ei]


def testaa_epatasainen_vali():
    print("epatasainen ruutuvali (60 r/s -video, aikaperusta.vaihesiirrot)")
    import aikaperusta as ap
    import liuku_irroitus as li
    for nimi, kamera, vaihto in (("50 r/s -kamera (40, 40, 20 ms)", 50, None), ("joka kuudes ruutu kopio (50, 33, 17 ms)", 6, None), ("30 r/s -video, kopion jalkeen myohassa oleva ruutu (33, 33, 33, 33, 67 ms)", 30, None), ("kopion paikka vaihtuu kesken radan", 6, 70)):
        ennen, jalkeen, irr_e, irr_j = [], [], [], []
        for s in range(3):
            f, o, Y = epatasainen_rata(kamera, s, vaihto)
            aj = ap.Aikajana(f, Y, kello=True)
            t = aj.aika(f)
            e = t - f / 30.0 - o
            ennen.append(1000 * np.sqrt(np.mean((o - o.mean()) ** 2)))
            jalkeen.append(1000 * np.sqrt(np.mean((e - np.median(e)) ** 2)))
            X = np.random.default_rng(90 + s).normal(0, 0.3, len(f))
            for tt, lista in ((f / 30.0, irr_e), (t, irr_j)):
                r = li.irroitus_muutos(tt, X, Y, ns.ESTIMAATTI["Y_r_min"], ns.ESTIMAATTI["Y_r_max"], ns.ESTIMAATTI["min_jalkeen"], Y_r_jatko=ns.ESTIMAATTI["Y_r_jatko"])
                lista.append(abs(r["Y_r"] - 480.0))
        tarkista(f"{nimi}: kuvaushetken virhe {max(ennen):.1f} -> {max(jalkeen):.1f} ms", min(ennen) > 4.0 and max(jalkeen) < 3.0)
        tarkista(f"{nimi}: irroituksen virhe enintaan {max(irr_j):.0f} cm (tasaisella kellolla {max(irr_e):.0f} cm)", max(irr_j) <= (60.0 if kamera == 30 else 40.0))    # 30: virhe on yhta suuri myos ilman korjausta
    huonompia = 0
    for kamera in (50, 6, 30, None):
        for kohina in (0.45, 0.8, 1.3):
            for s in range(3):
                f, o, Y = epatasainen_rata(kamera, s, kohina=kohina)
                e = ap.Aikajana(f, Y, kello=True).aika(f) - f / 30.0 - o
                huonompia += float(np.std(e)) > float(np.std(o)) + 1e-4
    tarkista("kohinainen rata: korjaus ei tee ajoista huonompia kuin tasainen kello", huonompia == 0)
    f, o, Y = epatasainen_rata(None)
    tarkista("tasainen ruutuvali: ei korjausta", ap.vaihesiirrot(f, Y) is None and np.array_equal(ap.Aikajana(f, Y, kello=True).aika(f), f / 30.0))
    tarkista("lyhyt rata tai paikallaan oleva kivi: ei korjausta", ap.vaihesiirrot(f[:20], Y[:20]) is None and ap.vaihesiirrot(f, Y * 0 + np.random.default_rng(1).normal(0, 0.5, len(f))) is None)
    f, o, Y = epatasainen_rata(6)
    aj = ap.Aikajana(f, Y, kello=True)
    puuttuva = float(sorted(set(range(20, 100)) - set(f.astype(int)))[0])
    tarkista("mittaamaton ruutu saa saman vaiheen siirron, ruutujen vali ei siirtoa", abs(aj.aika(puuttuva)[0] - puuttuva / 30.0) < 0.03 and aj._siirto(50.5) == 0.0)


def testaa_hog_nopeus():
    print("nopeus hog-viivalla videon kellosta (netti_seuranta.hog_nopeus)")
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "testaa_aikaleimat_radat.json"), encoding="utf-8") as tied:
        radat = json.load(tied)                                          # Ahrenberg, heitot 1959, 5628 ja 6074 s: liikkeesta luettu ruutuindeksi lisasi tai pudotti ruudun hog-viivan kohdalla
    for q in radat:
        f, X, Y = np.array(q["f"], float), np.array(q["X"]), np.array(q["Y"])
        t, Xk, Yk, _ = ns.valmistele_rata(f, X, Y, 25.0, 30.0)
        ero = [((v + q["nopeus_hog2_m_s"]) / 2.0 * q["hog_hog_s"] / 21.82 - 1.0) * 100.0 for v in (ns.hog_ikkuna(t, Xk, Yk)["v_m_s"], ns.laske_viivat(f, X, Y, 25.0, 30.0)["nopeus_hog1"])]
        tarkista(f"hog-viivojen vali nopeuksista ja ajasta {ero[1]:+.1f} % oikeasta (ruutuindeksista {ero[0]:+.1f} %)", abs(ero[1]) <= 1.5 and abs(ero[0] - ero[1]) > 2.0)
    t = np.arange(0, 60) / 30.0
    Y, X = 500.0 + 200.0 * t, 0.0 * t
    tarkista("video jumitti viivan kohdalla (kello 20 % hitaampi kuin kiven liike): nopeus kiven liikkeesta", abs(ns.hog_nopeus(t, t * 1.2, X, Y)["v_m_s"] - 2.0) < 1e-6 and abs(ns.hog_nopeus(t * 1.05, t, X, Y)["v_m_s"] - 2.0) < 1e-6)


def main():
    tmp = tempfile.mkdtemp(prefix="aikaleimat_")
    try:
        testaa_lukija()
        testaa_video(tmp)
        testaa_live()
        testaa_kaukopaa()
        testaa_epatasainen_vali()
        testaa_hog_nopeus()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("\nVIRHEITA: " + ", ".join(VIRHEITA) if VIRHEITA else "\nkaikki ok")
    return 1 if VIRHEITA else 0


if __name__ == "__main__":
    sys.exit(main())
