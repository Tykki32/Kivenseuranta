"""Yleinen vertailukuva painotetulle moodikuvalle (moodi_painotettu.py): tyhjan jaan kuva ja sen kalibrointi.

    python tools/tee_vertailukuva.py peli.mp4                  # mediaani N ruudusta tasaisesti koko videon yli (oletus 256), kalibrointi molemmille puoliskoille
    python tools/tee_vertailukuva.py mediaani.png              # valmis kuva (1920 x 1080)

Kirjoittaa vertailukuva_yleinen.png ja vertailukuva_yleinen.json ohjelman kansioon (--ulos: muualle). Yksi kuva riittaa samalle hallille (pesien kuviointi sama): eri rata, kamerakulma
ja mainokset sovitetaan kalibroinnin avulla. Kayta koko pelin videota: pitkan videon mediaanissa ei ole ihmisia eika kivia."""
import argparse
import contextlib
import io
import json
import os
import sys
import tempfile

import cv2
import numpy as np

KOHDE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, KOHDE)

import kalibrointi_netti as kn  # noqa: E402
import moodi_painotettu as mp  # noqa: E402
import videon_luku as vl  # noqa: E402


def mediaani_videosta(video, n):
    fps, maara = vl.tiedot(video)
    paikat = np.linspace(int(20 * fps), max(int(20 * fps) + 1, maara - int(20 * fps)), n).astype(int)
    ruudut = [r for r in vl.lue_ruudut(video, paikat, lambda fr: fr) if r is not None]
    if not ruudut:
        raise SystemExit(f"videosta ei saatu luettua ruutuja: {video}")
    return np.median(np.stack(ruudut), axis=0).astype(np.uint8), len(ruudut)


def kalibroi_kuva(kuva):
    """{puoli: kalibrointi_<puoli>.json:n H, k1 ja keskipiste} koko ruudun kuvasta."""
    tulos = {}
    for p, (x, y, w, h) in kn.PUOLET.items():
        kierretty = cv2.rotate(kuva[y:y + h, x:x + w], cv2.ROTATE_90_COUNTERCLOCKWISE)
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as d:
            try:
                with contextlib.redirect_stdout(buf):
                    kn.kalibroi_puoli(None, p, d, moodi=(kierretty, 1))
            except Exception as e:
                print(buf.getvalue())
                raise SystemExit(f"{p}: kalibrointi epaonnistui: {e}")
            with open(os.path.join(d, f"kalibrointi_{p}.json")) as f:
                kal = json.load(f)
        tulos[p] = {k: kal[k] for k in ("H_kuva_fyysinen", "k1", "kuvan_keskipiste", "residuaalit_cm_rms")}
        print(f"{p}: kalibroitu, k1 {kal['k1']:+.4f}")
    return tulos


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lahde", help="video (mediaani koko videon yli) tai valmis kuva")
    ap.add_argument("--ruutuja", type=int, default=256)
    ap.add_argument("--ulos", default=KOHDE, help="kansio (oletus: ohjelman kansio)")
    a = ap.parse_args()
    kuva = cv2.imread(a.lahde) if a.lahde.lower().endswith((".png", ".jpg", ".jpeg")) else None
    if kuva is None:
        kuva, n = mediaani_videosta(a.lahde, a.ruutuja)
        print(f"mediaani {n} ruudusta")
    if kuva.shape[:2] != (1080, 1920):
        raise SystemExit(f"kuvan koko {kuva.shape[1]}x{kuva.shape[0]}, pitaa olla 1920x1080")
    puolet = kalibroi_kuva(kuva)
    os.makedirs(a.ulos, exist_ok=True)
    png = os.path.join(a.ulos, os.path.basename(mp.YLEINEN_KUVA))
    cv2.imwrite(png, kuva)
    with open(os.path.join(a.ulos, os.path.basename(mp.YLEINEN_KALIBROINTI)), "w") as f:
        json.dump({"lahde": os.path.basename(a.lahde), "kuva": os.path.basename(png), "puolet": puolet}, f, indent=1)
    print(f"kirjoitettu {png} ja {os.path.basename(mp.YLEINEN_KALIBROINTI)}")


if __name__ == "__main__":
    main()
