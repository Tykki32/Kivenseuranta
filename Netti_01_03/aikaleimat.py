"""Ruutunumero videon aikaleimoista. Analyysi laskee ajan ruutunumerosta (aika = numero / ruutunopeus), joten numeron pitaa seurata videon omaa aikaa. Pelkka ruutujen laskeminen ei riita, jos

    - videossa on vaihteleva ruutunopeus (puhelin, ruutukaappaus, uudelleenkoodattu video: OpenCV ilmoittaa keskinopeuden, joka ei pade missaan yksittaisessa kohdassa),
    - ruutuja puuttuu (tallennus katkesi hetkeksi, virran pala jai tulematta) tai
    - live-lahetys katkesi ja avattiin uudelleen.

Silloin hog-hog-aika ja nopeudet olisivat vaaria ilman etta mikaan kertoisi siita. Lukija vertaa jokaisen ruudun aikaleimaa (PTS) laskuriin ja korjaa eron vasta, kun se on yli TOLERANSSI ruutua:
puuttuvan ruudun paikalle annetaan edellinen kuva uudelleen (analyysi tunnistaa kopioruudut ennestaan, ja kuva, aani ja tallenne pysyvat tahdissa), ylimaarainen ruutu jatetaan valiin. Tasaisessa videossa
mitaan ei korjata, ja ruudut ja numerot ovat tasmalleen samat kuin laskemalla. Jos aikaleimoja ei saa, numerointi jatkuu laskemalla."""
import cv2
import numpy as np

TOLERANSSI = 0.75                     # ruutua: aikaleiman sallittu ero laskuriin (pyoristys ja varina eivat aiheuta korjausta)
TAYTTO_MAX_S = 10.0                   # aukko taytetaan edellisella kuvalla enintaan nain pitkalta; loput numerosta hypataan yli
NOLLAUS_S = 300.0                     # aikaleima hyppaa enemman (tai taaksepain yli 1 s): virran kello alkoi alusta, ei aukko
HUONOJA_MAX = 3                       # nain monta aikaleimaa, joka ei kasva: aikaleimat eivat kelpaa (purkaja ei anna niita tai antaa pakettien jarjestyksessa)
VAKIONOPEUDET = (24.0, 25.0, 30.0, 48.0, 50.0, 60.0, 100.0, 120.0)


def on_vakionopeus(fps):
    """Ruutunopeus on tavallinen (24, 25, 30, 50, 60 ... tai naista 1/1,001): videossa on tasainen ruutunopeus tai ainakin nimellisnopeus tiedetaan."""
    return any(abs(fps / (v * k) - 1.0) < 1e-3 for v in VAKIONOPEUDET for k in (1.0, 1.0 / 1.001))


def nimellisnopeus(ajat, fps):
    """Ruutunopeus ruutujen mediaanivalista (ajat: aikaleimat s), jos se poikkeaa ilmoitetusta keskinopeudesta yli 3 %; muuten fps. Vaihtelevan ruutunopeuden videossa keskinopeus on liian pieni:
    siihen pyoristaminen hukkaisi ruutuja ja tekisi ajasta epatasaisen."""
    d = np.diff(np.asarray(ajat, float))
    d = d[d > 1e-4]
    if len(d) < 20:
        return fps
    n = 1.0 / float(np.median(d))
    if abs(n / fps - 1.0) <= 0.03 or not 1.0 < n < 130.0:
        return fps
    lahin = min(VAKIONOPEUDET, key=lambda v: abs(n / v - 1.0))
    return lahin if abs(n / lahin - 1.0) < 0.02 else n


class Lukija:
    """Ruudut kahvasta (cv2.VideoCapture tai GpuKahva) numeroituna videon ajan mukaan. harvennus: joka n:s lahteen ruutu (muut ohitetaan ilman muunnosta). f0 = ensimmaisen ruudun numero.
    kopioi: kutsuja muuttaa saamaansa kuvaa (piirtaa), joten taytteena kaytettava kuva pidetaan erillaan. seuraava() -> lista (numero, kuva), tyhja = video loppui."""

    def __init__(self, cap, fps_lahde, harvennus=1, f0=0, kopioi=False, ilmoita=None):
        self.cap, self.fps, self.harvennus, self.kopioi, self.ilmoita = cap, float(fps_lahde), int(harvennus), kopioi, ilmoita
        self.k = int(f0) * self.harvennus          # seuraavan lahderuudun numero
        self.siirto = None                          # laskurin ja aikaleiman ero (ruutua) numeroinnin alussa
        self.kelattu = self.k > 0
        self.t_ed = None
        self.huonoja = 0
        self.kaytossa = True
        self.kuva = None
        self.taytetty = self.pudotettu = 0          # lahderuutua
        self.hypatty_s = 0.0

    def _aika(self):
        """Viimeksi luetun ruudun aikaleima (s) tai None."""
        try:
            t = float(self.cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
        except Exception:                             # noqa: BLE001  (testien ja muiden lahteiden kahvat)
            return None
        return t if np.isfinite(t) and t >= 0.0 else None

    def _ero(self):
        """Juuri luetun ruudun aikaleiman ero laskuriin (ruutua; + = ruutuja puuttuu), 0, ellei aikaleima kelpaa."""
        if not self.kaytossa:
            return 0.0
        t = self._aika()
        if t is None or (self.t_ed is not None and self.t_ed - 1.0 <= t <= self.t_ed):
            self.huonoja += 1
            if self.huonoja >= HUONOJA_MAX:
                self.kaytossa = False
            return 0.0
        nollaus = self.t_ed is not None and not -1.0 <= t - self.t_ed <= NOLLAUS_S
        if self.siirto is None and self.kelattu and abs(self.k - t * self.fps) > 2.0:
            self.k = int(round(t * self.fps))        # kelaus osui muualle kuin pyydettyyn kohtaan: numero ruudun omasta ajasta
        self.kelattu = False
        if self.siirto is None or nollaus:
            self.siirto = self.k - t * self.fps
        self.t_ed = t
        return t * self.fps + self.siirto - self.k

    def _tayta(self, n, ulos):
        """Laskuri n ruutua eteenpain: edellinen kuva puuttuvien tilalle (enintaan TAYTTO_MAX_S), loput hypataan."""
        taytto = min(n, int(TAYTTO_MAX_S * self.fps)) if self.kuva is not None else 0
        for _ in range(taytto):
            if self.k % self.harvennus == self.harvennus - 1:
                ulos.append((self.k // self.harvennus, self.kuva.copy() if self.kopioi else self.kuva))
            self.k += 1
        self.k += n - taytto
        self.taytetty += taytto
        self.hypatty_s += (n - taytto) / self.fps
        if self.ilmoita is not None and n >= 0.5 * self.fps:
            self.ilmoita(f"Videossa on {n / self.fps:.1f} s:n aukko kohdassa {(self.k - n) / self.fps:.1f} s: aika jatkuu videon aikaleimojen mukaan")

    def seuraava(self):
        ulos = []
        while not ulos:
            if not self.cap.grab():
                return []
            ero = self._ero()
            if ero < -TOLERANSSI:                     # ylimaarainen ruutu (hetkellisesti tiheampi kuin nimellisnopeus)
                self.pudotettu += 1
                continue
            if ero > TOLERANSSI:
                self._tayta(int(round(ero)), ulos)
            if self.k % self.harvennus == self.harvennus - 1:
                ok, fr = self.cap.retrieve()
                if not ok or fr is None:
                    return ulos
                ulos.append((self.k // self.harvennus, fr))
                self.kuva = fr.copy() if self.kopioi else fr
            self.k += 1
        return ulos

    def jatka(self, cap, tauko_s):
        """Live-lahetys katkesi ja avattiin uudelleen (cap): uuden virran aikaleimat alkavat alusta, joten katkon pituus on mitattu seinakellosta (tauko_s). -> taytekuvat (kuten seuraava)."""
        self.cap, self.siirto, self.t_ed, self.huonoja, self.kaytossa = cap, None, None, 0, True
        ulos = []
        n = int(round(max(tauko_s, 0.0) * self.fps))
        if n > 0:
            self._tayta(n, ulos)
        return ulos

    def yhteenveto(self):
        """Teksti, jos aikaa jouduttiin korjaamaan; muuten None."""
        if not (self.taytetty or self.pudotettu or self.hypatty_s):
            return None
        return (f"Videon ruutunopeus vaihteli: puuttuvien ruutujen tilalla {self.taytetty} kopioruutua, ylimaaraisia ruutuja ohitettu {self.pudotettu}"
                + (f", yli hypattyja aukkoja {self.hypatty_s:.1f} s" if self.hypatty_s else "") + ". Ajat ovat videon aikaleimojen mukaiset.")
