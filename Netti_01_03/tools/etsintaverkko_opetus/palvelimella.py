#!/usr/bin/env python3
"""Kerää etsintäverkon opetuskuvat Turun peleistä palvelimella (ajetaan kontissa kivenseuranta). Videoita ei siirretä minnekään.

Jokaisesta pelistä ajetaan muutama 10 minuutin pätkä: nykyinen ohjelma seuraa kiviä, etsintäverkon ensimmäinen versio ehdottaa niitä, joita ohjelma ei löydä, ja kuvat tallennetaan merkintöineen.
Tulos: /data/ulos/kivihaku_turku_01.txt, _02.txt ... (zip-tiedostoja; pääte .txt, jotta ne näkyvät sivulla). Ohjelmaan, videoihin ja asetuksiin ei kosketa: ohjelmasta tehdään kopio kansioon /data/kivihaku/tyo, jonka voi lopuksi poistaa.

  mkdir -p /mnt/user/kivenseuranta/kivihaku && cd /mnt/user/kivenseuranta/kivihaku
  curl -L https://codeload.github.com/Tykki32/Kivenseuranta/tar.gz/VERSIO | tar xz --strip-components=1 --wildcards '*/Netti_01_03/*'
  docker exec -d kivenseuranta sh -c 'nice -n 10 python /data/kivihaku/Netti_01_03/tools/etsintaverkko_opetus/palvelimella.py > /data/ulos/kivihaku.log 2>&1'

Loki: kivihaku.log. Keskeytys: Unraidin terminaalissa  docker exec kivenseuranta pkill -f kivihaku   (sama komento jatkaa seuraavasta pätkästä)."""
import glob, os, shutil, subprocess, sys, time
TAMA = os.path.dirname(os.path.abspath(__file__)); E = os.environ.get; ULOS, TILAP, ASENNETTU = E("KIVIHAKU_KANSIO", "/data/ulos"), E("KIVIHAKU_TILAP", "/data/kivihaku/tyo"), E("KIVIHAKU_APP", "/app"); APP, DATA = os.path.join(TILAP, "app"), os.path.join(TILAP, "data")
PATKA_S = float(E("KIVIHAKU_PATKA", "600")); SAIKEET = E("KIVIHAKU_SAIKEET", "2")
# tunnus: pätkien määrä. Kaksi viimeistä ovat testipelejä, joita verkko ei näe opetuksessa.
PELIT = dict(p.split("=") for p in E("KIVIHAKU_PELIT", "N6_-KcwwhIg=5,5hqF4JGuYEo=5,cszlyeuK7IE=6,jwE8dAViw2s=2,THeEAsTpjXo=2").split(",")); TESTI = E("KIVIHAKU_TESTI", "jwE8dAViw2s,THeEAsTpjXo")


def loki(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


def aja(*k):
    return subprocess.run([sys.executable, *map(str, k)], cwd=APP, env=dict(os.environ, KIVI_APP=APP, NETTI_KALIBROINNIT=os.path.join(TILAP, "kalibroinnit"), NETTI_EI_MERKKIA="1", OPENBLAS_NUM_THREADS="1")).returncode


KALIB = "import sys, kalibrointi_valinta as k; d, s = k.valitse(sys.argv[1], uusi=True); print('kalibrointi:', s[:300], flush=True); open(sys.argv[2], 'w').write(d)"


def main():
    os.makedirs(DATA, exist_ok=True); os.makedirs(os.path.join(TILAP, "kalibroinnit"), exist_ok=True); shutil.copytree(ASENNETTU, APP, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__")); shutil.copytree(os.path.dirname(os.path.dirname(TAMA)), APP, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "kierreverkko_opetus")); W = os.path.join(APP, "tools", "etsintaverkko_opetus"); t0 = time.time()
    for x, n in PELIT.items():
        video, kt, n = os.path.join(ULOS, f"hd_{x}.mp4"), os.path.join(TILAP, f"{x}.kalibrointi"), int(n)
        if not os.path.exists(video):
            loki(f"peli {x}: videota hd_{x}.mp4 ei ole, ohitetaan"); continue
        if not os.path.exists(kt):
            loki(f"peli {x}: kalibrointi"); aja("-c", KALIB, video, kt)
        if not os.path.exists(kt):
            loki(f"peli {x}: kalibrointi ei onnistunut, ohitetaan"); continue
        kansio = open(kt).read(); q = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", video], capture_output=True, text=True); kesto = float(q.stdout.strip() or 0)
        alku, loppu = (600.0, kesto - 300.0) if kesto > 3600 else (60.0, kesto - 70.0)
        for k in range(n):                                                    # pätkät tasaisin välein koko pelistä
            a = int(alku + (loppu - alku - PATKA_S) * (k / max(n - 1, 1))); t = os.path.join(DATA, f"{x}_{a:05d}.pkl"); loki(f"peli {x}: pätkä {k + 1}/{n} ({a // 60} min kohdalta), kulunut {(time.time() - t0) / 60:.0f} min")
            if not os.path.exists(t):
                aja(os.path.join(W, "keraa.py"), video, "--nimi", x, "--ulos", DATA, "--kansio", kansio, "--alku", a, "--loppu", a + PATKA_S, "--saikeet", SAIKEET)
            if os.path.exists(t) and not os.path.exists(t[:-4] + ".verkko.pkl"):
                aja(os.path.join(W, "tarkista.py"), video, t, "--verkko", os.path.join(TAMA, "kierros1.onnx"))
    T = sorted(t for t in glob.glob(os.path.join(DATA, "*.pkl")) if not t.endswith((".verkko.pkl", ".palat.pkl")))
    if not T:
        loki("EI YHTÄÄN PELIÄ: lähetä tämä loki Claudelle"); return
    for f in glob.glob(os.path.join(TILAP, "kivihaku_turku_*.zip")):
        os.remove(f)
    aja(os.path.join(W, "merkitse.py"), *T, "--ulos", os.path.join(TILAP, "paketti"), "--zip", os.path.join(TILAP, "kivihaku_turku"), "--harvenna", 0.5, "--testi", TESTI, "--testikuvia", 1500)
    for f in sorted(glob.glob(os.path.join(TILAP, "kivihaku_turku_*.zip"))):
        u = os.path.join(ULOS, os.path.basename(f)[:-4] + ".txt"); shutil.copyfile(f, u + ".osa"); os.replace(u + ".osa", u); loki("valmis tiedosto:", os.path.basename(u), os.path.getsize(u) // 1_000_000, "Mt")
    loki(f"VALMIS, {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
