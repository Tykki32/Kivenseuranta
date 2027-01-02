"""Kalibrointikansio uudelle videolle (toinen kamera-asento, kentta tai peli): kameran kalibrointi ja taustakuva videosta, kivi- ja kahvamallit vanhasta kansiosta.

    python tools/uusi_kalibrointi.py uusi_video.mp4 --ulos tulokset_uusi              # kalibroi kummankin puoliskon ja tarkistaa tuloksen
    python netti_live.py --lahde uusi_video.mp4 --kansio tulokset_uusi ...            # seuranta uudella kalibroinnilla

Kalibrointi (kalibrointi_netti.py: homografia + kamera renkaista ja viivoista) ja moodikuva (taustakuva, jota B-sovitus vertaa ruutuun) kuuluvat yhteen kameran asentoon; toinen asento antaa
paikkavirheen (videolla 2: 6-17 cm), ~1 % nopeusvirheen ja B-sovitukseen haamureunoja (rata harva ja kohiseva, hog-viivan kohdalla 3-8 cm:n askel, irroitus lukittuu siihen). Tarkista, tarvitaanko
uutta kalibrointia: tools/tarkista_kalibrointi.py video.mp4 --kansio tulokset. Kivi-, kahva- ja kierremallit (kivimalli_*, kahvamalli_asetukset_*, kierto_muoto_*) kopioidaan --pohja-kansiosta
(oletus tulokset): ne ovat kiven ja kahvan muotoja senttimetreina, eivat kameran asentoa. Kalibrointi tehdaan videon 2 ensimmaisen minuutin moodikuvasta; lopullinen moodikuva on
ruuduista, joissa kaikki hackit ovat tyhjia, ja niita luetaan tarvittaessa pidemmalta (kalibrointi_netti.puhdista_tausta). Ellei se onnistu (tuloste: VAROITUS: tausta ...), korjaa tausta kasin:
`python netti_tausta.py VIDEO --tyhja-vasen ... --ulos <kansio>`.

    python tools/uusi_kalibrointi.py --live VIRRAN_OSOITE --ulos tulokset_live           # live-virta: luetaan eteenpain 2-10 min, ei tarkistusta (koko videon yli ei voi hakea)"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import tempfile
import time

import cv2

KOHDE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, KOHDE)

MALLIT = ("kivimalli_*.json", "kahvamalli_asetukset_*.json", "kierto_muoto_*.json")


def kopioi_mallit(pohja, ulos):
    n = 0
    os.makedirs(ulos, exist_ok=True)
    for kuvio in MALLIT:
        for p in glob.glob(os.path.join(pohja, kuvio)):
            shutil.copy2(p, os.path.join(ulos, os.path.basename(p)))
            n += 1
    return n


AIKARAJA_KOODI = 124                                           # paluukoodi, kun vaihe keskeytettiin aikarajaan (kuten GNU timeout)


def _aja(komento, aikaraja_s, tulosta):
    """Ajaa komennon (cwd = ohjelman kansio) ja palauttaa paluukoodin. aikaraja_s (None = ei rajaa): virran osoitteella verkko voi jumittaa, jolloin lapsi tapetaan ja palautetaan AIKARAJA_KOODI."""
    try:
        return subprocess.run(komento, cwd=KOHDE, timeout=aikaraja_s).returncode
    except subprocess.TimeoutExpired:
        tulosta(f"vaihe keskeytettiin: aikaraja {aikaraja_s:.0f} s ylittyi ({os.path.basename(komento[1])})")
        return AIKARAJA_KOODI


def _lopeta(proc):
    """Taustaprosessi pois (jos se on viela kaynnissa)."""
    if proc is not None and proc.poll() is None:
        proc.kill()
        proc.wait()


AIKARAJA_TAUSTA = 0.75                                        # moodikuvan lisaruutuja (tyhjat hackit) luetaan enintaan tama osuus kalibrointivaiheen aikarajasta (loput kalibrointiin ja kirjoitukseen)


def _paranna_heikkoa(komento, ulos, toinen, aikaraja_s, tulosta):
    """Kalibrointi onnistui, mutta hog-viiva tai keskiviiva ei nakynyt alun moodikuvassa: kokeillaan moodikuvaa koko videon yli (kansioon toinen) ja otetaan se, jos siina viivoja puuttuu vahemman.
    Palauttaa 0 (ensimmainen kalibrointi kelpaa joka tapauksessa)."""
    import kalibrointi_valinta as kval
    p1 = kval.puutteet(ulos)
    if not p1:
        return 0
    tulosta(f"kalibroinnista puuttuu ({', '.join(p1)}): yritetaan moodikuvalla koko videon yli")
    k = list(komento)
    k[k.index("--ulos") + 1] = toinen
    r = _aja(k + ["--koko-video", "40"], aikaraja_s, tulosta)
    p2 = None if r else kval.puutteet(toinen)
    if p2 is None or len(p2) >= len(p1):
        tulosta("koko videon moodikuva ei ollut parempi: pidetaan ensimmainen kalibrointi")
        return 0
    for nimi in os.listdir(toinen):
        shutil.copy2(os.path.join(toinen, nimi), os.path.join(ulos, nimi))
    tulosta("kaytetaan koko videon moodikuvan kalibrointia" + (f" (puuttuu {', '.join(p2)})" if p2 else " (viivat loytyivat)"))
    return 0


def kalibroi_video(video, ulos, pohja=None, koko_video=0, tulosta=print, aikaraja_s=None, live=False):
    """Kalibroi video kansioon ulos (mallit kopioidaan pohjasta, oletus tulokset); palauttaa 0, jos onnistui ja tulos sopii videoon (tools/tarkista_kalibrointi.py). Sama kuin komentorivi.
    video: tiedosto tai virran osoite (YouTube-VOD: ruudut haetaan hakemalla virrasta); aikaraja_s: kunkin vaiheen (kalibrointi, varakalibrointi, tarkistus) enimmaisaika, None = ei rajaa.
    Videota luetaan vain kahdesti: kalibrointi lukee molempien puoliskojen ruudut kerralla (kalibrointi_netti.moodikuvat), ja tarkistuksen vertailukuvat (ruudut koko videon yli) luetaan toisessa
    prosessissa jo kalibroinnin aikana, kun kalibrointi sovittaa eika odota verkkoa; tarkistus vertaa vain valmiiseen vertailuun (aiemmin vasen, oikea ja tarkistus luettiin erikseen).
    live: live-virta (kalibrointi_netti.py --live): ruudut luetaan eteenpain (vahintaan 2 min, moodikuvaa varten enintaan 10 min); varakalibrointia koko videon yli ja tarkistusta ei tehda."""
    pohja = os.path.join(KOHDE, "tulokset") if pohja is None else pohja
    n = kopioi_mallit(pohja, ulos)
    tulosta(f"kopioitu {n} mallitiedostoa kansiosta {pohja}")
    komento = [sys.executable, os.path.join(KOHDE, "kalibrointi_netti.py"), video, "--ulos", ulos]
    if aikaraja_s is not None:
        komento += ["--aikaraja", f"{AIKARAJA_TAUSTA * aikaraja_s:.0f}"]
    if live:
        r = _aja(komento + ["--live"], aikaraja_s, tulosta)
        if r:
            tulosta("kalibrointi live-virrasta epaonnistui: katso kalibrointi_netti.py:n tuloste")
        return r
    tarkistus = [sys.executable, os.path.join(KOHDE, "tools", "tarkista_kalibrointi.py"), video]
    tmp = tempfile.mkdtemp(prefix="kalibrointi_ref_")
    ref = os.path.join(tmp, "ref.npz")
    ref_proc = None
    try:
        t_ref = time.monotonic()
        try:
            ref_proc = subprocess.Popen(tarkistus + ["--ref-ulos", ref], cwd=KOHDE)           # vertailukuvat taustalla; ellei kaynnisty, tarkistus lukee videon itse
        except OSError as e:
            tulosta(f"tarkistuksen vertailukuvien luku taustalla ei kaynnistynyt ({e!r}); tarkistus lukee videon itse")
        r = _aja(komento + (["--koko-video", str(koko_video)] if koko_video else []), aikaraja_s, tulosta)
        if r and r != AIKARAJA_KOODI and not koko_video:       # videon alussa voi olla ihmisia viivoilla: moodikuva koko videon yli (aikarajaan keskeytynyt vaihe ei parane 40 haulla)
            tulosta("kalibrointi epaonnistui ensimmaisen 2 minuutin moodikuvalla, yritetaan moodikuvalla koko videon yli")
            r = _aja(komento + ["--koko-video", "40"], aikaraja_s, tulosta)
        elif not r and not koko_video:
            r = _paranna_heikkoa(komento, ulos, os.path.join(tmp, "toinen"), aikaraja_s, tulosta)
        if r:
            tulosta("kalibrointi epaonnistui (renkaita tai viivoja ei loytynyt moodikuvasta): katso kalibrointi_netti.py:n tuloste")
            return r
        tulosta("\ntarkistus:")
        ref_ok = False
        if ref_proc is not None:
            try:
                ref_ok = ref_proc.wait(timeout=None if aikaraja_s is None else max(1.0, aikaraja_s - (time.monotonic() - t_ref))) == 0 and os.path.exists(ref)
            except subprocess.TimeoutExpired:
                _lopeta(ref_proc)
                tulosta(f"vaihe keskeytettiin: aikaraja {aikaraja_s:.0f} s ylittyi (tarkistuksen vertailukuvien luku); tarkistus lukee videon itse")
        return _aja(tarkistus + ["--kansio", ulos] + (["--ref", ref] if ref_ok else []), aikaraja_s, tulosta)
    finally:
        _lopeta(ref_proc)
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--ulos", required=True, help="uusi kalibrointikansio")
    ap.add_argument("--pohja", default=os.path.join(KOHDE, "tulokset"), help="kansio, josta kivi- ja kahvamallit kopioidaan")
    ap.add_argument("--koko-video", type=int, default=0, metavar="N", help="moodikuva N ruudusta koko videon yli (oletus: ensin videon 2 ensimmaista minuuttia, sen epaonnistuessa 40 ruudusta koko videon yli)")
    ap.add_argument("--live", action="store_true", help="live-virta: luetaan eteenpain (2-10 min), ei varakalibrointia eika tarkistusta")
    a = ap.parse_args()
    if a.live and a.koko_video:
        ap.error("--live ja --koko-video eivat sovi yhteen")
    if not cv2.VideoCapture(a.video).isOpened():
        print("videota ei voi avata:", a.video)
        return 1
    r = kalibroi_video(a.video, a.ulos, a.pohja, a.koko_video, live=a.live)
    if r == 0:
        print(f"\nvalmis: python netti_live.py --lahde {a.video} --kansio {a.ulos} ...")
    return r


if __name__ == "__main__":
    sys.exit(main())
