#!/usr/bin/env python3
"""Opetuspaketin samat ruudut uudelleen videosta jääkuvina (etsintaverkko.Jaa: jää suoraan ylhäältä, 2 cm / px), jotta verkkoa voi opettaa myös niillä. Merkinnät tulevat paketista, joten niitä ei tehdä uudelleen.

Turun pelit palvelimella (kontti kivenseuranta, keruun palvelimella.py jälkeen; jos keruu on vielä kesken, tämä odottaa sen valmistumista):
  docker exec -d kivenseuranta sh -c 'nice -n 10 python /data/kivihaku/uusi/Netti_01_03/tools/etsintaverkko_opetus/jaakuvat.py > /data/ulos/kivijaa.log 2>&1'
Muualla:  python tools/etsintaverkko_opetus/jaakuvat.py --paketti kansio --data keraa.py:n-kansio --videot "polku/{peli}.mp4" --ulos kansio --nimi kivijaa_hyvinkaa

Tulos <ulos>/<nimi>_01.zip ... (palvelimella /data/ulos/kivijaa_turku_01.txt ..., zip-tiedostoja): jaa_kuvat_NN.bin ja jaa.npz: kuvat (kamera, ruutu, pätkän alku) samassa järjestyksessä kuin paketissa,
alku, tausta{i}, sallittu{i}, kartta{i} = harvennetun kuvan pikseli -> jääkuvan pikseli (x, y). Videoihin, ohjelmaan ja asetuksiin ei kosketa."""
import argparse, glob, os, pickle, sys, time, zipfile
TAMA = os.path.dirname(os.path.abspath(__file__)); OMA = os.path.dirname(os.path.dirname(TAMA)); E = os.environ.get; TILAP = E("KIVIHAKU_TILAP", "/data/kivihaku/tyo"); ULOS = E("KIVIHAKU_KANSIO", "/data/ulos"); PALVELIN = os.path.isdir(TILAP)
APP = E("KIVI_APP") or (os.path.join(TILAP, "app") if PALVELIN else OMA)


def loki(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


def odota(a):
    """Palvelimella: odottaa, että keruu on tehnyt paketin (lokin viimeinen rivi VALMIS) eikä se enää ole käynnissä."""
    t0 = time.time(); n = 0
    while time.time() - t0 < 12 * 3600:
        kesken = False
        for f in glob.glob("/proc/[0-9]*/cmdline"):
            try:
                k = open(f, "rb").read().split(b"\0")
            except OSError:
                continue
            kesken |= any(q.endswith((b"palvelimella.py", b"merkitse.py", b"keraa.py", b"tarkista.py")) for q in k[1:3])
        if not kesken and os.path.exists(os.path.join(a.paketti, "palat.npz")) and os.path.exists(os.path.join(a.paketti, "indeksi.npz")):
            return True
        if n % 30 == 0:
            loki("odotan, että kuvien keruu valmistuu" if kesken else "pakettia ei vielä ole")
        n += 1; time.sleep(20)
    return False


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--paketti", default=os.path.join(TILAP, "paketti")); ap.add_argument("--data", default=os.path.join(TILAP, "data")); ap.add_argument("--videot", default=os.path.join(ULOS, "hd_{peli}.mp4")); ap.add_argument("--ulos", default=ULOS)
    ap.add_argument("--nimi", default="kivijaa_turku"); ap.add_argument("--paate", default=".txt" if PALVELIN else ".zip"); ap.add_argument("--laatu", type=int, default=88); ap.add_argument("--pelit", help="vain nämä pelit (pilkuin)"); ap.add_argument("--ruutuja", type=int, help="kokeilu: vain näin monta kuvaa pätkää kohti"); a = ap.parse_args()
    if PALVELIN and not odota(a):
        loki("KERUU EI VALMISTUNUT: lähetä kivihaku.log ja kivihaku2.log Claudelle"); return
    import cv2, numpy as np
    sys.path.insert(0, APP); import netti_live as nl, netti_seuranta as ns
    import importlib.util as iu; s = iu.spec_from_file_location("etsintaverkko_jaa", os.path.join(OMA, "etsintaverkko.py")); ev = iu.module_from_spec(s); s.loader.exec_module(ev); cv2.setNumThreads(2)
    t0 = time.time(); d = np.load(os.path.join(a.paketti, "indeksi.npz")); I, alku, pelit, puolet = d["kuvat"], d["alku"], [str(p) for p in d["pelit"]], [str(p) for p in d["puolet"]]; vanhat = open(os.path.join(a.paketti, "kuvat.bin"), "rb")
    P = {}                                                                     # pätkä (peli, tiedosto) -> ruudut: alku tiedoston nimestä, jotta video avataan samasta kohdasta kuin keruussa
    for t in sorted(glob.glob(os.path.join(a.data, "*.pkl"))):
        n = os.path.basename(t)[:-4]
        if "." not in n:
            P[(n.rsplit("_", 1)[0], int(n.rsplit("_", 1)[1]))] = t
    ulos = os.path.join(TILAP if PALVELIN else a.ulos, a.nimi + "_kuvat.bin"); g = open(ulos, "wb"); osoite = np.zeros((len(I), 2), np.int64); J, G, erot, pos = {}, {}, [], 0
    halutut = [p for p in dict.fromkeys(pelit) if not a.pelit or p in a.pelit.split(",")]
    for peli in halutut:
        video = a.videot.replace("{peli}", peli); omat = [i for i, p in enumerate(pelit) if p == peli]; R = {}
        for i in np.flatnonzero(np.isin(I[:, 0], omat)):
            R.setdefault(int(I[i, 1]), []).append(int(i))
        if not os.path.exists(video):
            loki(f"peli {peli}: videota ei ole, ohitetaan"); continue
        for (p, alku_s), t in sorted(P.items()):
            if p != peli or not R:
                continue
            with open(t, "rb") as f:
                D = pickle.load(f)
            fps, kansio, loppu_s = D["fps"], D["kansio"], D["loppu"]; del D; F = [f for f in sorted(R) if alku_s * fps <= f < loppu_s * fps][:a.ruutuja]
            if not F:
                continue
            for i in omat:
                if i not in J:
                    m = ns.Mittari(kansio, puolet[i], runko=False); J[i], G[i] = ev.Jaa(m), ev.Alue(m)
            l = nl.Lahde(tiedosto=video, alku_s=max(0.0, alku_s - 50.0), loppu_s=(F[-1] + 2) / fps); F = set(F); n = 0
            for f, r in l.ruudut():
                if f not in F:
                    continue
                for i in R.pop(f):
                    c = int(I[i, 0]); b = cv2.imencode(".jpg", J[c].kuva(r), [cv2.IMWRITE_JPEG_QUALITY, a.laatu, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])[1].tobytes(); g.write(b); osoite[i] = pos, len(b); pos += len(b); n += 1
                    if n % 40 == 1:                                            # onko ruutu varmasti sama kuin paketissa
                        vanhat.seek(int(alku[i])); q = cv2.imdecode(np.frombuffer(vanhat.read(int(alku[i + 1] - alku[i])), np.uint8), 1); erot.append(float(cv2.absdiff(q, G[c].kuva(r)).mean()))
            loki(f"peli {peli}, {alku_s // 60} min kohdalta: {n} kuvaa, ero paketin kuviin {np.median(erot[-max(n // 40, 1):]):.1f} (enintään {max(erot[-max(n // 40, 1):]):.1f}), yhteensä {pos / 1e6:.0f} Mt, kulunut {(time.time() - t0) / 60:.0f} min")
    g.close(); X = {}
    for c, j in J.items():
        H, W = G[c].koko; x, y = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64)); k = j.m.cam
        S = k.R.T @ np.linalg.solve(k.K, np.stack([3 * x.ravel(), 3 * y.ravel(), np.ones(W * H)])); O = -k.R.T @ np.ravel(k.t); e = (ev.Z_KIVI - O[2]) / np.where(np.abs(S[2]) < 1e-9, 1e-9, S[2]); u, v = j.ruudukkoon(O[0] + e * S[0], O[1] + e * S[1]); u[e < 0] = v[e < 0] = -9999
        X[f"tausta{c}"], X[f"sallittu{c}"], X[f"kartta{c}"] = j.tausta, j.sallittu(), np.clip(np.stack([u, v]).reshape(2, H, W), -9999, 9999).astype(np.float32)
    tiedot = os.path.join(TILAP if PALVELIN else a.ulos, a.nimi + "_jaa.npz"); np.savez_compressed(tiedot, kuvat=I, osoite=osoite, pelit=np.array(pelit), puolet=np.array(puolet), jaa=np.array([ev.JAA_X0, ev.JAA_Y0, ev.JAA_CM]), **X); n = 0
    with open(ulos, "rb") as f:
        while (b := f.read(180_000_000)):
            n += 1; u = os.path.join(a.ulos, f"{a.nimi}_{n:02d}{a.paate}")
            with zipfile.ZipFile(u + ".osa", "w", zipfile.ZIP_STORED) as z:
                z.writestr(f"jaa_kuvat_{n:02d}.bin", b)
                if n == 1:
                    z.write(tiedot, "jaa.npz")
            os.replace(u + ".osa", u); loki("valmis tiedosto:", os.path.basename(u), os.path.getsize(u) // 1_000_000, "Mt")
    os.remove(ulos); os.remove(tiedot); loki(f"VALMIS, {int((osoite[:, 1] > 0).sum())} / {len(I)} kuvaa, {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
