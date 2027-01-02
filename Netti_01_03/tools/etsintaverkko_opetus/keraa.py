#!/usr/bin/env python3
"""Opetusaineisto etsintäverkolle (etsintaverkko.py): ajaa nykyisen ohjelman videolle ja tallentaa harvennetut kuvat molemmista päistä sekä jokaisesta kuvasta kiviehdokkaat ja kivien radat.

  python tools/etsintaverkko_opetus/keraa.py peli.mp4 --nimi peli --ulos kansio [--kansio tulokset | uusi kalibrointi, ellei annettu] [--alku s --loppu s]

Tulos <ulos>/<nimi>_<alku>.pkl: kuvat (JPEG), ehdokkaat ja radat. Lopulliset merkinnät tekee merkitse.py, jotta niitä voi parantaa ilman uutta ajoa. Ohjelman asetuksiin tai tuloksiin ei kosketa."""
import argparse, os, pickle, sys, time
APP = os.environ.get("KIVI_APP", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, APP)
os.environ["NETTI_EI_MERKKIA"] = "1"; os.environ["NETTI_KIERRE_VERKKO"] = "1"; os.environ["NETTI_ETSINTAVERKKO"] = "0"        # merkinnät vain nykyisestä hausta
import cv2, numpy as np
import etsintaverkko as ev, kierreverkko, kivi_haku, kivi_netti as kv, netti_live as nl, netti_seuranta as ns

KAUKO_VALI, LIIKE_VALI, LEPO_VALI, MUU_VALI = 22, 15, 60, 300        # kuvien väli (ruutua): kivi tulossa tai seurannassa, kivi lähdössä, kivi hackissa, muulloin
ETU_S, TAKA_S = 50.0, 60.0                                          # ajon aloitus ennen ja jatkuminen jälkeen tallennettavan osan, jotta radat ovat ehjiä
ALUE_X, ALUE_Y = (-215.0, 215.0), (-390.0, 1150.0)


def ehdokkaat(m, haku, ruutu, kuva):
    """Kaikki kiveltä näyttävät kohdat: [dict(X, Y, vari, lahde, B, peitto, rms, kelv, z)]; B = tarkan sovituksen paikka, z = kivi / ei kivi -verkon luku."""
    C = []
    for vari in m.varit:
        for u, v, ala, bb in m.kahva(ruutu, (0, 0, m.kuvain.w, m.kuvain.h), vari, None, min_ala=12, taustaero=True):
            X, Y = m.oikaistu_maahan(u, v)
            if ALUE_X[0] <= X <= ALUE_X[1] and ALUE_Y[0] <= Y <= ALUE_Y[1]:
                C.append(dict(X=X, Y=Y, vari=vari, lahde="kahva", ala=ala / m.skaala(X, Y) ** 2))
    for c in haku.blobit(cv2.remap(ruutu, haku.mx, haku.my, cv2.INTER_LINEAR)):
        if c["suhde"] >= 0.15 and not any(np.hypot(c["X"] - q["X"], c["Y"] - q["Y"]) < 9.0 for q in C):
            C.append(dict(X=c["X"], Y=c["Y"], vari=None, lahde="graniitti", ala=c["suhde"]))
    C = [c for c in C if c["lahde"] == "graniitti" or 25.0 <= c["ala"] <= 1500.0][:24]; L = []
    for c in C:
        s = m.tarkka(ruutu, c["X"], c["Y"]); c["B"] = None
        if s is not None and "virhe" not in s:
            c.update(B=(float(s["X"]), float(s["Y"])), peitto=float(s.get("peitto", 0)), rms=float(s["rms"]), kelv=float(s["kelvolliset"]))
        x, y = c["B"] if c["B"] is not None and np.hypot(c["B"][0] - c["X"], c["B"][1] - c["Y"]) < 20 else (c["X"], c["Y"]); L.append(kierreverkko.leike(m.cam, x, y, kuva, 0, 0)[0])
    if L:
        for c, z in zip(C, ku.kivi_luku(VERKKO, np.array(L, np.uint8))):
            c["z"] = float(z)
    return C


import kulmaverkko as ku
VERKKO = ku.lataa(kierreverkko.PAINOT_KIVI)


def rata(naytteet):
    return [(n.f, n.A, n.B, n.Bs, n.Bk, n.peitto, n.kelv) for n in naytteet]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("video"); ap.add_argument("--nimi", required=True); ap.add_argument("--ulos", required=True); ap.add_argument("--kansio"); ap.add_argument("--alku", type=float, default=0.0); ap.add_argument("--loppu", type=float)
    ap.add_argument("--saikeet", type=int, default=1); a = ap.parse_args(); cv2.setNumThreads(1); os.makedirs(a.ulos, exist_ok=True); ulos = os.path.join(a.ulos, f"{a.nimi}_{int(a.alku):05d}.pkl")
    if os.path.exists(ulos):
        print(ulos, "on jo"); return
    kansio = a.kansio
    if not kansio:
        import kalibrointi_valinta as kval; kansio, sel = kval.valitse(a.video, uusi=True); print("kalibrointi:", sel[:200], flush=True)
    ns.kierto_laske = lambda m, args: dict(virhe="ei mitata"); an = ns.Analyysi(kansio, fps=30.0, saikeet=a.saikeet, tarkka=True, synkroninen=False, fps_lahde=None, kierre=True)
    for p in (an.kierto_pool, an.kauko_pool):
        p and p.shutdown(wait=False, cancel_futures=True)
    an.kierto_pool = an.kauko_pool = None; an._vakiot_aloita = lambda h: None; an.lampea(); K = []; vanha = ns.KaukoSeuranta._valmis

    def valmis(self):
        vanha(self); K.append(dict(tunnus=self.h.tunnus, puoli=self.puoli, vari=self.vari, syy=self.syy, rata=rata(self.heitto.naytteet)))
    ns.KaukoSeuranta._valmis = valmis
    l = nl.Lahde(tiedosto=a.video, alku_s=max(0.0, a.alku - ETU_S), loppu_s=None if a.loppu is None else a.loppu + TAKA_S); an.fps = l.fps; an.aseta_toistettava(True)
    alueet = {p: ev.Alue(m) for p, m in an.M.items()}; haut = {p: kivi_haku.GraniittiHaku(m, X=ALUE_X, Y=ALUE_Y, deci=3) for p, m in an.M.items()}; seur = {p: 0 for p in an.M}; S = []; t0 = time.time(); n = 0; te = 0.0
    f0, f1 = a.alku * l.fps, 1e12 if a.loppu is None else a.loppu * l.fps
    for f, r in l.ruudut():
        an.syota(f, r); n += 1
        if an.viim_f != f or not f0 <= f < f1:
            continue
        for p, m in an.M.items():
            kauko = any(s.puoli == p and f >= s.f_alku for s in an.saapumiset) or any(k.puoli == p for k in an.kaukoseurannat); tila = an.paat[p].tila
            vali, syy = (KAUKO_VALI, "kauko") if kauko else (LIIKE_VALI, "liike") if tila == "LIIKKUU" else (LEPO_VALI, "lepo") if tila == "ARMED" else (MUU_VALI, "muu")
            if f - seur[p] < vali:
                continue
            seur[p] = f; t1 = time.time(); kuva = m.cam.muunna(r); ok, j = cv2.imencode(".jpg", alueet[p].kuva(r), [cv2.IMWRITE_JPEG_QUALITY, 91, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
            S.append(dict(f=int(f), puoli=p, syy=syy, jpg=j.tobytes(), ehd=ehdokkaat(m, haut[p], r, kuva))); te += time.time() - t1
    an.viimeistele()
    H = [dict(tunnus=h.tunnus, puoli=h.puoli, vari=h.vari, f_alku=h.f_alku, f_loppu=h.f_loppu, syy=h.loppu_syy, hog1_f=h.hog1_f, hog2_f=h.hog2_f, v_hog1=(h.viivat or {}).get("nopeus_hog1"), saapuminen=h.saapuminen, ala_med=h.ala_med,
              kauko={k: v for k, v in (h.kauko or {}).items() if isinstance(v, (str, int, float)) or k in ("lepo_kartta", "tormays")}, rata=rata(h.naytteet)) for h in an.heitot]
    D = dict(versio=1, nimi=a.nimi, fps=l.fps, alku=a.alku, loppu=a.loppu, kansio=kansio, S=S, H=H, K=K, tapahtumat=[t for t in an.tapahtumat if t[0] in ("lahto", "hylatty", "vahvistettu", "valmis", "ei_kivi")],
             kamera={p: dict(kalib=open(os.path.join(kansio, f"kalibrointi_{p}.json")).read(), tausta=cv2.imencode(".png", alueet[p].tausta)[1].tobytes(), koko=alueet[p].koko, x0=alueet[p].x0, y0=alueet[p].y0) for p in an.M})
    pickle.dump(D, open(ulos + ".osa", "wb"), protocol=4); os.replace(ulos + ".osa", ulos); an.sulje()
    print(f"{os.path.basename(ulos)}: {n} ruutua {time.time() - t0:.0f} s (josta ehdokkaat {te:.0f} s), kuvia {len(S)}, heittoja {len(H)}, löytyi toisesta päästä {sum(h['saapuminen'] == 'loytyi' for h in H)}, {os.path.getsize(ulos) / 1e6:.0f} Mt", flush=True)


if __name__ == "__main__":
    main()
