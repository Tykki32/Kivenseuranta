#!/usr/bin/env python3
"""Leikkaa kivet peleistä kierreverkon opetusta varten (ajetaan kontissa kivenseuranta).

Käsittelee kansion /data/ulos valmiiksi ladatut tiedostot hd_<tunnus>.mp4 yksi kerrallaan: kalibroi videon, seuraa kiviä kuten ohjelma normaalisti ja tallentaa kiven pienet kuvat
(112 x 112 px), ajat ja paikat tiedostoon /data/ulos/leikkeet2_<tunnus>.txt (NumPyn pakattu npz; pääte .txt, jotta tiedosto näkyy sivulla). Kierrettä ei mitata eikä videota tallenneta.
Versio 3: myös siniset kivet; kalibrointi sietää esineen renkaan reunan edessä.
Versio 2: kivi seurataan kuvan reunaan asti ja väärät kohteet (pää, takki, nauha) hylätään verkolla. Asennettuun ohjelmaan ei kosketa: ohjelmasta (/app) tehdään
tilapäinen kopio, johon vaihdetaan kansion uusi_ohjelma tiedostot. Leikkaa myös aiemmin leikatut pelit uudelleen; vanhat leikkeet_-tiedostot jäävät ennalleen.
Ei muuta eikä poista mitään: videot, youtube.txt, käsiteltyjen lista ja ohjelman asetukset jäävät ennalleen. Kalibroinnit kirjoitetaan tilapäiskansioon.

  docker exec -d kivenseuranta sh -c 'nice -n 10 python /data/leikkaus2/leikkaa_kivet2.py > /data/ulos/leikkaus2.log 2>&1'

Loki: leikkaus2.log. Keskeytys: Unraidin terminaalissa  pkill -f leikkaa_kivet2.py   (jo valmiit pelit säilyvät; sama komento jatkaa seuraavasta)."""
import glob, json, os, re, shutil, subprocess, sys, time
ULOS = os.environ.get("LEIKKAUS_KANSIO", "/data/ulos"); TILAP = os.environ.get("LEIKKAUS_TILAP", "/tmp/leikkaus2"); ASENNETTU = os.environ.get("LEIKKAUS_APP", "/app"); APP = os.path.join(TILAP, "app"); UUSI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uusi_ohjelma")
ALKU_S, KESTO_S, KOKO, PXCM, Z_CM = 1200.0, 2400.0, 112, 1.75, 20.0
KOKONAAN = {"jwE8dAViw2s", "THeEAsTpjXo"}        # testipelit: koko peli
SINISET = {"cszlyeuK7IE", "6_RkW1Q52Zc", "05uWa1kedD8"}      # siniset kivet: leikataan kertaalleen uudelleen versiolla 3


def valmis_lataus(tunnus):
    try:
        with open(os.path.join(ULOS, f"hd_{tunnus}_lataus.log"), "rb") as f:
            f.seek(0, 2); f.seek(max(0, f.tell() - 4000)); s = f.read().decode("utf-8", "replace")
    except OSError:
        return False
    return bool(re.search(r"100(\.0)?% of.* in |has already been downloaded", s)) and os.path.exists(os.path.join(ULOS, f"hd_{tunnus}.mp4"))


def leikattu(x):
    """Valmis, jos kiviä löytyi (tyhjä tulos yritetään kerran uudelleen: kalibrointi on voinut korjaantua ohjelman päivityksessä)."""
    p = os.path.join(ULOS, f"leikkeet2_{x}.txt")
    if x in SINISET and not os.path.exists(os.path.join(TILAP, x + ".siniset")):
        return False
    return os.path.exists(p) and (os.path.getsize(p) > 100000 or os.path.exists(os.path.join(TILAP, x + ".tyhja")))


def pelit():
    t = [os.path.basename(p)[3:-4] for p in glob.glob(os.path.join(ULOS, "hd_*.mp4"))]
    return sorted((x for x in t if valmis_lataus(x) and not leikattu(x) and not os.path.exists(os.path.join(TILAP, x + ".virhe"))), key=lambda x: os.path.getmtime(os.path.join(ULOS, f"hd_{x}.mp4")), reverse=True)


def leikkaa(tunnus):
    """Yksi peli (omassa prosessissaan, jotta muisti vapautuu)."""
    os.environ["NETTI_EI_MERKKIA"] = "1"; os.environ["NETTI_KIERRE_VERKKO"] = "1"      # kivi / ei kivi -tarkistus ja seuranta kuvan reunaan asti
    os.environ["NETTI_KALIBROINNIT"] = os.path.join(TILAP, "kalibroinnit"); os.makedirs(os.environ["NETTI_KALIBROINNIT"], exist_ok=True)
    os.chdir(APP); sys.path.insert(0, APP)
    import cv2, numpy as np
    import kalibrointi_valinta as kval, kierreverkko, kivi_netti as kv, netti_live as nl, netti_seuranta as ns
    if not hasattr(ns, "KIERTO_Y_MAX_VERKKO_CM") or not os.path.exists(kierreverkko.PAINOT_KIVI):
        sys.exit("Kansio uusi_ohjelma puuttuu tai on vajaa: pura leikkaus2.zip uudelleen.")
    ns.KIERTO_MAX_RUUTUJA = ns.KAUKO_KIERTO_MAX_RUUTUJA = 400
    video, out = os.path.join(ULOS, f"hd_{tunnus}.mp4"), os.path.join(ULOS, f"leikkeet2_{tunnus}.txt")
    c = cv2.VideoCapture(video); kesto = c.get(cv2.CAP_PROP_FRAME_COUNT) / max(c.get(cv2.CAP_PROP_FPS), 1.0); c.release()
    if tunnus in KOKONAAN:
        a, b = 0.0, None
    else:
        a = max(0.0, min(ALKU_S, kesto - KESTO_S - 30.0)); b = min(a + KESTO_S, kesto - 5.0)
    kansio, sel = kval.valitse(video, uusi=True); print("kalibrointi:", sel[:200], flush=True)
    j, i = np.meshgrid(np.arange(KOKO), np.arange(KOKO)); m = (KOKO - 1) / 2.0; S = []

    def leike(cam, X, Y, roi, cx0, cy0):
        P = np.column_stack([(X - (j - m) / PXCM).ravel(), (Y + (i - m) / PXCM).ravel(), np.full(KOKO * KOKO, Z_CM)])
        u, v = kv.kivimalli.project_3d(cam.K, cam.R, cam.t, P); mx = (u.reshape(KOKO, KOKO) - cx0).astype(np.float32); my = (v.reshape(KOKO, KOKO) - cy0).astype(np.float32)
        return cv2.remap(roi, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), float(np.mean((mx < 0) | (my < 0) | (mx > roi.shape[1] - 1) | (my > roi.shape[0] - 1)))

    def kaappaa(mit, args):
        puoli, vari, hav, t0 = args[:4]; L = [(t, f, X, Y) + leike(mit.cam, X, Y, roi, cx0, cy0) for t, f, X, Y, roi, cx0, cy0 in hav]
        if L:
            S.append(dict(kauko=len(args) > 4, puoli=puoli, vari=vari, t_irr=t0, A=np.array([(q[0], q[1], q[2], q[3], q[5]) for q in L], np.float64), kuvat=np.array([q[4] for q in L], np.uint8)))
        return dict(virhe="keruu")
    ns.kierto_laske = kaappaa
    an = ns.Analyysi(kansio, fps=30.0, saikeet=int(os.environ.get("LEIKKAUS_SAIKEET", "3")), tarkka=True, synkroninen=False, fps_lahde=None, kierre=True)
    an.kierto_pool = an.kauko_pool = None; an._vakiot_aloita = lambda h: None; an.lampea()
    l = nl.Lahde(tiedosto=video, alku_s=a, loppu_s=b); an.fps = l.fps; an.aseta_toistettava(True); t0 = time.time(); n = 0
    print(f"peli {tunnus}: kesto {kesto:.0f} s, leikataan {a:.0f}-{b or kesto:.0f} s, {l.fps:g} r/s", flush=True)
    for f, r in l.ruudut():
        an.syota(f, r); n += 1
        if n % 9000 == 0:
            print(time.strftime("%H:%M:%S"), f"  kohta {f / l.fps:.0f} s, heittoja {len(an.heitot)}, sarjoja {len(S)}, nopeus {n / l.fps / (time.time() - t0):.2f}x", flush=True)
    an.viimeistele(); H = []
    for h in an.heitot:
        k, v = h.kauko or {}, h.viivat or {}; g = lambda x: None if x is None else (float(x) if isinstance(x, (int, float, np.floating, np.integer)) else str(x))
        H.append(dict(tunnus=h.tunnus, puoli=h.puoli, vari=h.vari, f_alku=g(h.f_alku), hog1_f=g(h.hog1_f), hog2_f=g(getattr(h, "hog2_f", None)), kauko={x: g(k.get(x)) for x in ("tila", "f_pys") if x in k}, tormays_f=g((k.get("tormays") or {}).get("f")) if isinstance(k.get("tormays"), dict) else None,
                      v={x: g(v.get(x)) for x in ("t_irr", "nopeus_hog1", "liuku_a", "liuku_b", "irr_X", "irr_Y", "irr_suunta_deg")}, X_pys=g(k.get("X_pys")), Y_pys=g(k.get("Y_pys"))))
    try:
        an.sulje()
    except Exception:
        pass
    meta = dict(versio=3, ei_kivi=[[str(q) for q in x] for x in an.tapahtumat if x[0] == "ei_kivi"], tunnus=tunnus, fps=float(l.fps), kesto=kesto, alku=a, loppu=b, heitot=H, sarjat=[{k: (None if x[k] is None else x[k] if isinstance(x[k], (bool, str)) else float(x[k])) for k in ("kauko", "puoli", "vari", "t_irr")} for x in S])
    D = {"meta": np.frombuffer(json.dumps(meta).encode(), np.uint8)}
    for k, x in enumerate(S):
        D[f"A{k}"], D[f"K{k}"] = x["A"], x["kuvat"]
    with open(out + ".osa", "wb") as g_:
        np.savez_compressed(g_, **D)
    os.replace(out + ".osa", out)
    print(time.strftime("%H:%M:%S"), f"VALMIS {tunnus}: heittoja {len(H)}, sarjoja {len(S)}, kuvia {sum(len(x['kuvat']) for x in S)}, {os.path.getsize(out) / 1e6:.0f} Mt, {time.time() - t0:.0f} s", flush=True)


def valmistele_ohjelma():
    """Tilapäinen kopio asennetusta ohjelmasta + uudet tiedostot (asennettu ohjelma ei muutu)."""
    shutil.rmtree(APP, ignore_errors=True); shutil.copytree(ASENNETTU, APP, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "tulokset_auto_*", "*.mp4"))
    n = [f for f in sorted(os.listdir(UUSI)) if f.endswith((".py", ".npz"))]
    for f in n:
        shutil.copy2(os.path.join(UUSI, f), os.path.join(APP, f))
    print(time.strftime("%H:%M:%S"), "ohjelman kopio valmis, uudet tiedostot:", ", ".join(n), flush=True)


def main():
    os.makedirs(TILAP, exist_ok=True); tyhja = 0; valmistele_ohjelma()
    for p in glob.glob(os.path.join(TILAP, "*.tyhja")) + glob.glob(os.path.join(TILAP, "*.virhe")):       # uusi versio: aiemmin epäonnistuneet pelit yritetään uudelleen
        os.remove(p)
    while tyhja < 240:                              # lopettaa, kun uusia valmiita latauksia ei ole tullut neljään tuntiin
        q = pelit()
        if not q:
            tyhja += 1; time.sleep(60); continue
        tyhja = 0; print(time.strftime("%H:%M:%S"), "aloitetaan", q[0], f"(jonossa {len(q)})", flush=True)
        if subprocess.run([sys.executable, os.path.abspath(__file__), "--peli", q[0]]).returncode != 0:
            open(os.path.join(TILAP, q[0] + ".virhe"), "w").close(); print("  epäonnistui, siirrytään seuraavaan", flush=True)
        elif q[0] in SINISET:
            open(os.path.join(TILAP, q[0] + ".siniset"), "w").close()
        p = os.path.join(ULOS, f"leikkeet2_{q[0]}.txt")
        if os.path.exists(p) and os.path.getsize(p) <= 100000:
            open(os.path.join(TILAP, q[0] + ".tyhja"), "w").close(); print("  kiviä ei löytynyt", flush=True)
    print("ei uusia pelejä neljään tuntiin: lopetetaan", flush=True)


if __name__ == "__main__":
    leikkaa(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[1] == "--peli" else main()
