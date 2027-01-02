"""Videon purku naytonohjaimella (netti_purku, --purku auto / gpu): tavu tavulta sama kuin prosessoripurku (OpenCV) ja paljonko se saastaa prosessoria. Ajetaan palvelimella:

    docker exec kivenseuranta python tools/testaa_gpu_purku.py                         (uusin video kansiosta /data/video tai /data/ulos)
    docker exec kivenseuranta python tools/testaa_gpu_purku.py --youtube <linkki>      (lataa 20 s YouTube-videota, esim. 60 fps:n peli)
    docker exec kivenseuranta python tools/testaa_gpu_purku.py /data/video/peli.mp4

Purkaa saman alun (oletus 600 analysoitavaa ruutua; 60 fps:n videosta joka toinen kuten analyysissa) kummallakin tavalla, vertaa ruutujen tarkistussummat ja mittaa prosessoriajan
(kaikki saikeet) ruutua kohden. Prosessoripurku yhdella saikeella kuten reaaliaika-ajossa (--dekoodaus-saikeet 1). Kaynnissa olevat ajot hidastavat seinakelloaikaa, mutta prosessoriaika
on vertailukelpoinen."""
import argparse
import glob
import hashlib
import os
import resource
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import netti_live as nl  # noqa: E402


def prosessoriaika():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def lue(cap, harvennus, n):
    """(tarkistussummat, ruudut-naytteet, prosessori-s, seinakello-s): n analysoitavaa ruutua kuten Lahde.ruudut (grab valiin jaaville, read analysoitavalle)."""
    summat, naytteet = [], []
    t0, c0 = time.time(), prosessoriaika()
    while len(summat) < n:
        ok = True
        for _ in range(harvennus - 1):
            ok = cap.grab()
            if not ok:
                break
        if not ok:
            break
        ok, fr = cap.read()
        if not ok:
            break
        summat.append(hashlib.md5(np.ascontiguousarray(fr)).digest())
        if len(naytteet) < 3 or len(summat) % 100 == 0:
            naytteet.append((len(summat) - 1, fr))
    return summat, dict(naytteet), prosessoriaika() - c0, time.time() - t0


def valitse_video():
    ehdokkaat = []
    for kansio in ("/data/video", "/data/ulos"):
        for p in glob.glob(os.path.join(kansio, "*.mp4")) + glob.glob(os.path.join(kansio, "*.mkv")):
            if time.time() - os.path.getmtime(p) > 120:          # ei kesken kirjoitettavaa tallennetta
                ehdokkaat.append(p)
        if ehdokkaat:
            break
    for p in sorted(ehdokkaat, key=os.path.getmtime, reverse=True):
        cap = cv2.VideoCapture(p)
        ok = cap.isOpened() and cap.read()[0]
        cap.release()
        if ok:
            return p
    return None


def lataa_youtube(ref, sekunnit, kansio):
    t = nl.youtube_tiedot(ref, nl.YT_FORMAATTI)
    exe = nl._etsi_ffmpeg()
    polku = os.path.join(kansio, "youtube.mkv")
    print(f"Ladataan {sekunnit:g} s: {t['otsikko']} ({'live' if t['live'] else 'tallenne'}) ...", flush=True)
    subprocess.run([exe, "-hide_banner", "-loglevel", "error", "-y", "-i", t["url"], "-t", f"{sekunnit:g}", "-map", "0:v:0", "-c", "copy", polku], check=True, timeout=600)
    return polku


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="?", help="videotiedosto (oletus: uusin /data/video- tai /data/ulos-kansiosta)")
    ap.add_argument("--youtube", help="YouTube-linkki: lataa testiin --sekunnit sekuntia videota")
    ap.add_argument("--sekunnit", type=float, default=20.0)
    ap.add_argument("--ruutuja", type=int, default=600, help="analysoitavia ruutuja (oletus 600)")
    ap.add_argument("--laite", default=None, help="VA-API-laite (oletus ensimmainen /dev/dri/renderD*); %s = netti_purku prosessorilla (testi)" % nl.PURKU_OHJELMISTO)
    a = ap.parse_args()
    cv2.setNumThreads(1)
    laite, syy = nl.purku_laite(a.laite)
    if laite is None:
        print(f"Naytonohjainpurku ei ole kaytettavissa: {syy}")
        return 1
    print(f"netti_purku: {nl._netti_purku.versio()}; laite {laite or '(ohjelmisto)'}; OpenCV {cv2.__version__}")
    with tempfile.TemporaryDirectory() as kansio:
        video = lataa_youtube(a.youtube, a.sekunnit, kansio) if a.youtube else (a.video or valitse_video())
        if not video:
            print("Videota ei loytynyt: anna tiedosto tai --youtube <linkki>")
            return 1
        cap = cv2.VideoCapture(video, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
        if not cap.isOpened():
            print(f"OpenCV ei avaa videota {video}")
            return 1
        fps = cap.get(cv2.CAP_PROP_FPS)
        harvennus = nl.harvennus(fps) if fps and 1.0 < fps < 120.0 else 1
        print(f"Video: {video} ({int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}, {fps:g} fps"
              + (f"; analyysiin joka {harvennus}. ruutu" if harvennus > 1 else "") + ")", flush=True)
        try:
            g = nl.GpuKahva(video, laite)
        except Exception as e:
            print(f"Naytonohjain ei pura tata videota: {e}\n-> ajossa purku tehdaan prosessorilla (sama tulos, ei saastoa)")
            return 1
        print(f"Naytonohjain: {g.kuvaus()}", flush=True)
        A, nA, cA, sA = lue(cap, harvennus, a.ruutuja)
        cap.release()
        B, nB, cB, sB = lue(g, harvennus, a.ruutuja)
        g.release()
    n = min(len(A), len(B))
    samat = sum(A[i] == B[i] for i in range(n))
    print(f"\nRuutuja: prosessori {len(A)}, naytonohjain {len(B)}; tavu tavulta samoja {samat} / {n}")
    if samat < n or len(A) != len(B):
        eka = next((i for i in range(n) if A[i] != B[i]), n)
        ero = ""
        if eka in nA and eka in nB:
            ero = f", suurin ero {int(np.abs(nA[eka].astype(np.int16) - nB[eka].astype(np.int16)).max())}"
        print(f"  ENSIMMAINEN ERO ruudussa {eka}{ero}: ala kayta naytonohjainpurkua (NETTI_PURKU=cpu) ja kerro tulos")
    if len(A) and len(B):
        pa, pb = 1000 * cA / len(A), 1000 * cB / len(B)
        print(f"Prosessoriaika / analysoitava ruutu: prosessoripurku {pa:.2f} ms, naytonohjainpurku {pb:.2f} ms -> saasto {pa - pb:.2f} ms ({100 * (pa - pb) / pa:.0f} %)")
        print(f"  {fps / harvennus:g} ruutua / s analyysissa: saasto {(pa - pb) * fps / harvennus / 1000:.2f} ydinta reaaliaika-ajoa kohden")
        print(f"Nopeus (seinakello): prosessoripurku {len(A) / sA:.0f}, naytonohjainpurku {len(B) / sB:.0f} analysoitavaa ruutua / s")
    return 0 if samat == n and len(A) == len(B) and n > 0 else 2


if __name__ == "__main__":
    sys.exit(main())
