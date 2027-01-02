"""Kivien asetelma toisessa päässä etsintäverkolla: mitkä kivet olivat paikallaan ennen heittoa ja mitkä sen jälkeen. Uusi kivi on heitetty kivi.

Seuranta (KaukoSeuranta) kadottaa kiven usein harjaajien alle tai törmäyksessä ja voi hypätä viereiseen kiveen. Asetelma ei tarvitse liikettä lainkaan: kun kivet ovat pysähtyneet, verkko löytää ne yksittäisistä
kuvista, ja kivi, jota ei ollut ennen heittoa, on tullut heitossa. Verkkoa katsotaan KATSO_S välein, ja kivi on paikallaan, kun se löytyy samasta kohdasta toistuvasti (pelaajat peittävät kiviä hetkittäin).

  Asetelma.katso(f, ruutu)            verkon löydöt talteen
  LepoAsetelma(asetelma, ...)         yhden heiton lepopaikka: kasittele(f) -> tulos, kun asetelma on vakaa

Tulos: dict(ehdokkaat = uudet heiton väriset kivet [(X, Y)], f_vahv, uusia, poistuneita). Ellei uusia ole, heitetty kivi ei jäänyt näkyviin (meni läpi, poistettiin pelistä tai jäi piiloon)."""
import numpy as np

KATSO_S = 0.5            # kuinka usein verkkoa katsotaan
MUISTI_S = 150.0         # kuinka kauan löydöt säilyvät
P_MIN = 0.3              # löydön pienin todennäköisyys
SAMA_CM = 7.0            # saman kiven löydöt enintään näin kaukana toisistaan (kaksi kiveä on aina vähintään 29 cm päässä toisistaan)
ENNEN_S = (14.0, 9.0)    # asetelma ennen heittoa: näin paljon ennen lähtöä ja sen jälkeen (kivi on toisen pään kuvassa aikaisintaan noin 10 s lähdöstä) ...
EDELLINEN_S = 20.0       # ... mutta aikaisintaan näin kauan edellisen heiton lähdöstä
ENNEN_OSUUS = 0.2        # vanha kivi näkyy vähintään tässä osassa katseluista
ALKU_S = 14.0            # heiton jälkeistä asetelmaa katsotaan aikaisintaan näin kauan lähdöstä ...
LOPPU_S = 90.0           # ... ja enintään näin kauan
IKKUNA_S = 5.0           # asetelma heiton jälkeen: viimeiset näin monta sekuntia
JALKEEN_OSUUS = 0.5      # uusi kivi näkyy vähintään tässä osassa ikkunan katseluista ...
JALKEEN_P = 0.5          # ... ja sen todennäköisyyden mediaani on vähintään tämä
VAKAA_S = 4.0            # uudet kivet samoissa paikoissa näin kauan: tulos on valmis
ALUE_X, ALUE_Y = 250.0, (-215.0, 700.0)      # pelialue: |X| enintään, Y välillä (takaviiva -183 cm + kiven säde ja varaa)


def ryhmat(katselut, sade=SAMA_CM):
    """[(f, [(X, Y, p, väri)])] -> [dict(X, Y, n, f0, f1, p, vari)]: samassa paikassa pysyneet löydöt. Varmin löytö määrää ryhmän keskuksen."""
    L = sorted(((p, f, X, Y, v) for f, K in katselut for X, Y, p, v in K if p >= P_MIN), key=lambda q: -q[0]); R = []
    for p, f, X, Y, v in L:
        paras, d_paras = None, sade
        for r in R:
            d = float(np.hypot(r["k"][0] - X, r["k"][1] - Y))
            if d < d_paras and f not in r["f"]:
                paras, d_paras = r, d
        if paras is None:
            R.append(dict(k=(X, Y), P=[(X, Y)], f={f}, p=[p], v=[v]))
        else:
            paras["P"].append((X, Y)); paras["f"].add(f); paras["p"].append(p); paras["v"].append(v)
    return [dict(X=float(np.median([q[0] for q in r["P"]])), Y=float(np.median([q[1] for q in r["P"]])), n=len(r["f"]), f0=min(r["f"]), f1=max(r["f"]), p=float(np.median(r["p"])), vari=max(sorted(set(r["v"])), key=r["v"].count)) for r in R]


def lahin(k, L, sade=SAMA_CM):
    """Lähin L:n samanvärinen kivi enintään säteen päässä k:sta tai None (osuman jälkeen heitetty kivi voi jäädä juuri siihen, missä vastustajan kivi oli)"""
    L = [a for a in L if a["vari"] == k["vari"]]; q = min(L, key=lambda a: np.hypot(a["X"] - k["X"], a["Y"] - k["Y"]), default=None); return q if q is not None and np.hypot(q["X"] - k["X"], q["Y"] - k["Y"]) <= sade else None


class Asetelma:
    """Yhden pään löydöt viimeisten MUISTI_S sekunnin ajalta"""

    def __init__(self, fps, etsija=None):
        self.fps, self.etsija, self.katselut, self.f_ed = float(fps), etsija, [], -10 ** 9

    def katso(self, f, ruutu):
        """True, kun tästä ruudusta katsottiin"""
        if f - self.f_ed < KATSO_S * self.fps - 0.5:
            return False
        self.lisaa(f, self.etsija.etsi(ruutu, P_MIN)); return True

    def lisaa(self, f, kivet):
        self.f_ed = f; self.katselut.append((f, [k for k in kivet if k[2] >= P_MIN]))
        while self.katselut[0][0] < f - MUISTI_S * self.fps:
            self.katselut.pop(0)

    def kivet(self, f0, f1, osuus, n_min=3):
        """Paikallaan olevat kivet ruuduissa f0 ... f1: näkyvät vähintään tässä osassa katseluista"""
        K = [q for q in self.katselut if f0 <= q[0] <= f1]; return [r for r in ryhmat(K) if r["n"] >= max(n_min, osuus * len(K))] if K else []


class LepoAsetelma:
    """Yhden heiton lepopaikka asetelmasta. edellinen = edellisen heiton LepoAsetelma samassa päässä (kivi, joka oli siinä, ei ole uusi, vaikka se olisi ollut peitossa juuri ennen heittoa)."""

    def __init__(self, asetelma, vari, f_alku, f_edellinen=None, edellinen=None):
        self.a, self.vari, self.f_alku, self.f_ed, self.edellinen, self.f_raja = asetelma, vari, float(f_alku), f_edellinen, edellinen, None
        self.ennen, self.tulos, self.jalkeen, self.ehdokas, self.f_vakaa = None, None, [], None, None

    def _ennen(self):
        fps = self.a.fps; a = self.f_alku - ENNEN_S[0] * fps
        if self.f_ed is not None:
            a = max(a, min(self.f_ed + EDELLINEN_S * fps, self.f_alku))
        E = self.a.kivet(a, self.f_alku + ENNEN_S[1] * fps, ENNEN_OSUUS); return E + [k for k in (self.edellinen.jalkeen if self.edellinen is not None else ()) if lahin(k, E) is None]

    def kasittele(self, f):
        """Katselun jälkeen. Palauttaa False, kun tulos on valmis (self.tulos)."""
        if self.tulos is not None:
            return False
        fps = self.a.fps
        if f < self.f_alku + ENNEN_S[1] * fps:
            return True
        if self.ennen is None:
            self.ennen = self._ennen(); self.edellinen = None
        if f < self.f_alku + ALKU_S * fps + IKKUNA_S * fps:
            return True
        if f > min(self.f_alku + LOPPU_S * fps, self.f_raja or 1e12):
            self.paata(f); return False
        J = [k for k in self.a.kivet(f - IKKUNA_S * fps, f, JALKEEN_OSUUS) if k["p"] >= JALKEEN_P and abs(k["X"]) <= ALUE_X and ALUE_Y[0] <= k["Y"] <= ALUE_Y[1]]; U = [k for k in J if lahin(k, self.ennen) is None]
        if self.ehdokas is None or len(U) != len(self.ehdokas) or any(lahin(k, self.ehdokas, 3.0) is None for k in U):
            self.ehdokas, self.f_vakaa = U, f
        self.jalkeen = J
        if any(k["vari"] == self.vari for k in U) and f - self.f_vakaa >= VAKAA_S * fps:
            self._valitse(f, U); return False
        return True

    def _valitse(self, f, U):
        omat = sorted((k for k in U if k["vari"] == self.vari), key=lambda q: (-q["n"], -q["p"])); poist = [e for e in self.ennen if lahin(e, self.jalkeen) is None]
        self.tulos = dict(ehdokkaat=[(k["X"], k["Y"]) for k in omat], f_vahv=int(f), uusia=len(omat), poistuneita=sum(e["vari"] == self.vari for e in poist))

    def paata(self, f):
        """Aikaraja, seuraava heitto tai videon loppu"""
        if self.tulos is None:
            if self.ennen is None:
                self.ennen = self._ennen()
            self._valitse(f, self.ehdokas or [])

    def valitse(self, viim=None, pysahtyi=False):
        """Heitetyn kiven paikka (X, Y) tai None. viim = seurannan viimeinen paikka: törmäyksessä samanvärisiä uusia paikkoja voi olla kaksi (heitetty ja siirtynyt), ja silloin seurannan on kerrottava, kumpi on heitetty."""
        E = self.tulos["ehdokkaat"]
        if len(E) < 2 or viim is None:
            return E[0] if len(E) == 1 else None
        d = sorted((float(np.hypot(X - viim[0], Y - viim[1])), X, Y) for X, Y in E)
        return d[0][1:] if d[0][0] <= (8.0 if pysahtyi else 30.0) or d[1][0] >= 3.0 * d[0][0] else None
