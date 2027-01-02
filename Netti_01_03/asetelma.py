"""Kivien asetelma toisessa päässä etsintäverkolla: mitkä kivet olivat paikallaan ennen heittoa ja mitkä sen jälkeen. Uusi kivi on heitetty kivi.

Seuranta (KaukoSeuranta) kadottaa kiven usein harjaajien alle tai törmäyksessä ja voi hypätä viereiseen kiveen. Asetelma ei tarvitse liikettä lainkaan: kun kivet ovat pysähtyneet, verkko löytää ne yksittäisistä
kuvista, ja kivi, jota ei ollut ennen heittoa, on tullut heitossa. Verkkoa katsotaan KATSO_S välein, ja kivi on paikallaan, kun se löytyy samasta kohdasta toistuvasti (pelaajat peittävät kiviä hetkittäin).

  Asetelma.katso(f, ruutu)            verkon löydöt talteen
  LepoAsetelma(asetelma, ...)         yhden heiton lepopaikka: kasittele(f) -> tulos, kun asetelma on vakaa

Törmäyksessä samanvärisiä uusia paikkoja voi olla useita (heitetty ja osuman siirtämä kivi), tai ainoa uusi kivi voi olla siirretty ja heitetty mennyt läpi. Silloin heitetty kivi tunnistetaan kulustaan (kulku: katselujen löydöt
ketjuna) ja osuman geometriasta: siirretty kivi lähtee kosketuspisteestä poispäin, ei koskaan heittäjää kohti.

Tulos: dict(ehdokkaat = uudet heiton väriset kivet [(X, Y)], heitetty = (X, Y) tai None, peruste, f_vahv, uusia, poistuneita). peruste: "ainoa uusi", "törmäys", "kulku" (paikka vain kulusta), "läpi" (kivi meni pois pelistä),
"purku" (kivet kerättiin jo pois) tai "epäselvä"."""
import itertools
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
HETKI_S = 1.5            # pään viimeinen heitto: pelaajat keräävät kivet heti pois, joten näin kauan paikallaan ollut uusi kivi riittää, jos pesä on sen jälkeen tyhjentynyt
KULKU_ALKU_S = 8.0       # heitetyn kiven kulku haetaan löydöistä aikaisintaan näin kauan lähdöstä ...
KULKU_TAUKO_S = 6.0      # ... ja kivi saa olla peitossa enintään näin kauan
TAAKSE_CM = 8.0          # osuman siirtämä kivi ei voi tulla heittäjää kohti tätä enempää
TONAISY_CM = 15.0        # löytö näin lähellä ennen heittoa ollutta samanväristä kiveä on tuo kivi tönäistynä (kivet eivät mahdu näin lähelle toisiaan) ...
TONAISY_S = 2.0          # ... ellei heitettyä kiveä näy muualla näin pitkään aikaan
TAUKO_CM = 10.0          # ... ja silloinkin näin lähellä oleva on vanha kivi: heitetty kivi jäi peittoon muualle
HALK_CM = 29.0           # kiven halkaisija: osumahetkellä keskipisteet ovat näin kaukana toisistaan
ULOS_Y = -200.0          # takaviivan (-183 cm) yli kokonaan mennyt kivi ei ole pelissä
ALUE_X, ALUE_Y = 250.0, (-215.0, 700.0)      # haettava alue: |X| enintään, Y välillä (takaviiva -183 cm + kiven säde ja varaa)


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


def kulku(katselut, vari, ennen, f0, f1, fps):
    """Heitetyn kiven kulku yksittäisten katselujen löydöistä [(f, X, Y)] tai []. Ketju alkaa pesän edestä ja jatkuu lähimpään löytöön ennustetun paikan ympärillä. Kivi ei voi kiihtyä: löytö, johon heitetty kivi ei olisi
    ehtinyt, on osuman liikkeelle sysäämä kivi, eikä sitä oteta ketjuun myöhemminkään."""
    vanhat = [e for e in ennen if e["vari"] == vari]; K = []
    for f, L in katselut:
        if f0 <= f <= f1:
            K.append((f, [(X, Y, p) for X, Y, p, v in L if v == vari and p >= 0.5 and abs(X) <= ALUE_X and Y >= ALUE_Y[0] and all(np.hypot(X - e["X"], Y - e["Y"]) > SAMA_CM for e in vanhat)]))
    paras, pisteet, kaytetyt = [], 0.0, set()
    for i, (f, P) in enumerate(K):
        for q in (q[:2] for q in P):
            if q[1] < 120.0 or (f, q) in kaytetyt:
                continue
            C, v, nop, dt_ed, muut = [(f, *q)], None, [], 0.0, []          # nop = viimeiset nopeudet (cm/s), muut = kivet, joihin heitetty kivi ei ole voinut ehtiä
            for g, Q in K[i + 1:]:
                _, x0, y0 = C[-1]; dt = (g - C[-1][0]) / fps
                if dt > KULKU_TAUKO_S:
                    break
                muut = [m for m in muut if g - m[0] <= 2.0 * fps]; E = []
                for x, y, p in Q:
                    if any(np.hypot(x - e["X"], y - e["Y"]) <= (TONAISY_CM if dt <= TONAISY_S else TAUKO_CM) for e in vanhat):
                        continue
                    if v is None:
                        ok, d = abs(x - x0) <= 40.0 * dt + 5.0 and -260.0 * dt <= y - y0 <= 8.0, float(np.hypot(x - x0, y - y0))
                    else:
                        ok = y - y0 <= 8.0 and np.hypot(x - x0, y - y0) <= 10.0 + 1.1 * max(nop[-3:] if dt > 2.0 or dt_ed > 2.0 else nop[-1:]) * dt; d = float(np.hypot(x - x0 - 0.95 * v[0] * dt, y - y0 - 0.95 * v[1] * dt))
                    m = next((m for m in muut if np.hypot(m[1] - x, m[2] - y) <= min(30.0, d)), None)
                    if m is not None or not ok:
                        muut = [n for n in muut if n is not m] + [(g, x, y)]
                    else:
                        E.append((d + 60.0 * (1.0 - p), x, y))
                if E:
                    _, x, y = min(E); v = ((x - x0) / dt, (y - y0) / dt); nop.append(float(np.hypot(*v))); dt_ed = dt; C.append((g, x, y)); kaytetyt.add((g, (x, y)))
            n = len(C) + 3.0 * sum(a[2] > 250.0 and b[2] < a[2] - 5.0 and b[0] - a[0] <= 1.1 * fps for a, b in zip(C, C[1:]))      # heitetty kivi lähestyy kaukaa ilman pitkiä katkoja
            if len(C) >= 5 and C[0][2] - C[-1][2] >= 40.0 and n > pisteet:
                paras, pisteet = C, n
    return paras


def pysahdys(C, fps):
    """Kulun ensimmäinen pysähdys (f, X, Y) tai None: vähintään kolme peräkkäistä löytöä sekunnin ajan samassa paikassa. Myöhempi liike on pelaajan siirtämä kivi (pään jälkeen kivet kerätään pois)."""
    for i in range(len(C) - 2):
        j = i + 2
        while j < len(C) and C[j][0] - C[i][0] < 0.95 * fps:
            j += 1
        if j >= len(C) or any(np.hypot(q[1] - C[i][1], q[2] - C[i][2]) > 8.0 for q in C[i:j + 1]):
            continue
        while j + 1 < len(C) and np.hypot(C[j + 1][1] - C[j][1], C[j + 1][2] - C[j][2]) <= 8.0:
            j += 1
        L = C[max(i, j - 4):j + 1]; return C[j][0], float(np.median([q[1] for q in L])), float(np.median([q[2] for q in L]))
    return None


def reitilla(x, y, C, suunta=None):
    """Lyhin etäisyys (cm) pisteestä heitetyn kiven reittiin. Katselujen välissä kivi on jatkanut suoraan, kunnes osui, joten jokaista askelta jatketaan vielä toisen mokoman.
    suunta = siirretyn kiven lähtösuunta: osuma ei lähetä kiveä tulosuuntaa vastaan, joten sellaiseen askeleeseen lisätään 30 cm."""
    d = [9e9]
    for (_, x0, y0), (_, x1, y1) in zip(C, C[1:]):
        v = np.array([x1 - x0, y1 - y0]); n = float(np.hypot(*v))
        if n >= 4.0:
            t = np.clip(((x - x0) * v[0] + (y - y0) * v[1]) / n ** 2, 0.0, 2.0); d.append(float(np.hypot(x0 + t * v[0] - x, y0 + t * v[1] - y)) + (30.0 if suunta is not None and float(v @ suunta) < 0.0 else 0.0))
    return min(d)


def osuma_hinta(r, e, C, muut=()):
    """Kuinka huonosti kiven r siirtyminen paikkaan e sopii heitetyn kiven reittiin (0 ... 2): kivi lähtee osumassa kohtisuoraan kosketuspisteestä, joten sen suunta kertoo, missä heitetyn kiven on pitänyt olla.
    muut = muut paikaltaan lähteneet kivet: jos heitetty kivi osui sellaiseen ennen tätä, sysäys on voinut tulla siltä."""
    d = np.array([e[0] - r[0], e[1] - r[1]]); n = float(np.hypot(*d))
    if n < 1.0 or len(C) < 2 or C[0][2] - r[1] < 35.0:
        return 0.5
    hinta = min(reitilla(r[0] - HALK_CM * d[0] / n, r[1] - HALK_CM * d[1] / n, C, d) / 15.0, 2.0)
    return min(hinta, 0.6) if any(m[1] > r[1] - 10.0 and reitilla(m[0], m[1], C) <= HALK_CM + 4.0 for m in muut) else hinta


def valissa(r, jako, siirtyneet):
    """Lähteneet kivet, jotka ovat voineet osua kiveen r: jos kiven uusi paikka tiedetään (jako), sen matkan pitää kulkea r:n vierestä"""
    def osuu(m):
        e = jako.get(m)
        if e is None:
            return True
        v = np.array([e[0] - m[0], e[1] - m[1]]); t = np.clip(((r[0] - m[0]) * v[0] + (r[1] - m[1]) * v[1]) / max(float(v @ v), 1.0), 0.0, 1.0); return np.hypot(m[0] + t * v[0] - r[0], m[1] + t * v[1] - r[1]) <= HALK_CM + 4.0
    return [m for m in siirtyneet if m != r and osuu(m)]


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
        self.ennen, self.tulos, self.jalkeen, self.ehdokas, self.f_vakaa, self.paras, self.n_enint = None, None, [], None, None, None, 0      # paras = (kesto, f, uudet kivet, kaikki kivet)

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
        self.jalkeen = J; self.n_enint = max(self.n_enint, len(J))
        if any(k["vari"] == self.vari for k in U):
            if f - self.f_vakaa >= VAKAA_S * fps and not self._liikkuu(f):
                self._valitse(f, U); return False
            if self.paras is None or f - self.f_vakaa > self.paras[0]:
                self.paras = (f - self.f_vakaa, f, U, J)
        return True

    def _kulku(self, f):
        return kulku(self.a.katselut, self.vari, self.ennen, self.f_alku + KULKU_ALKU_S * self.a.fps, f, self.a.fps)

    def _liikkuu(self, f):
        """Liikkuuko heitetty kivi vielä: osuman siirtämä kivi voi pysähtyä ennen sitä, ja uusi asetelma on vakaa vasta, kun molemmat ovat paikallaan"""
        C = self._kulku(f); return bool(C) and f - C[-1][0] <= 1.6 * self.a.fps and pysahdys(C, self.a.fps) is None and C[-1][2] > ALUE_Y[0] + 20.0

    def _valitse(self, f, U):
        omat = sorted((k for k in U if k["vari"] == self.vari), key=lambda q: (-q["n"], -q["p"])); poist = [(e["X"], e["Y"]) for e in self.ennen if e["vari"] == self.vari and lahin(e, self.jalkeen) is None]
        E = [(k["X"], k["Y"]) for k in omat if k["Y"] > ULOS_Y]; C = self.kulku = self._kulku(f)
        self.tulos = dict(ehdokkaat=E, f_vahv=int(f), uusia=len(E), poistuneita=len(poist), **self._ratkaise(E[:5], poist, C, f, [(e["X"], e["Y"]) for e in self.ennen if lahin(e, self.jalkeen) is None]))

    def _ratkaise(self, E, R, C, f, siirtyneet=()):
        """Mikä uusista kivistä on heitetty: dict(heitetty = (X, Y) tai None, peruste). Oma kivi, joka oli paikallaan ennen heittoa ja on nyt poissa (R), on voinut siirtyä uuteen paikkaan, ja silloin heitetty kivi on toinen uusista
        tai mennyt läpi. Jokaiselle vaihtoehdolle lasketaan hinta: sopiiko se löydöistä ketjutettuun kulkuun (C) ja osuman geometriaan."""
        purku = self.n_enint >= 3 and 2 * len(self.jalkeen) <= self.n_enint      # kiviä on kadonnut paljon: pää on ehkä ohi ja kivet kerätään pois
        P = pysahdys(C, self.a.fps); loppu = P[1:] if P else C[-1][1:] if C else None; lepo = P is not None and (purku or f - P[0] <= 3.0 * self.a.fps)
        ulos = P is None and bool(C) and (loppu[1] <= -130.0 or max(abs(q[1]) for q in C) >= 185.0) or loppu is not None and loppu[1] <= ULOS_Y
        if len(E) == 1 and not R and not purku:
            if ulos and reitilla(*E[0], C) > 20.0:      # kulku jatkui ulos eikä käynyt uuden kiven kohdalla: kivi oli siinä jo ennen heittoa, mutta jäi löytymättä
                return dict(heitetty=None, peruste="läpi")
            return dict(heitetty=E[0], peruste="ainoa uusi")
        if not E:
            T = [q for q in C if P is None or q[0] <= P[0]]; peitto = max([b[0] - a[0] for a, b in zip(T, T[1:]) if b[2] < 250.0] or [0.0]) > 2.0 * self.a.fps
            if lepo and peitto and any(np.hypot(r[0] - loppu[0], r[1] - loppu[1]) < 60.0 for r in R):       # tauon jälkeen nähty kivi voi olla vanha, jota pelaaja siirtää
                lepo = False
            return dict(heitetty=loppu if lepo and loppu[1] > ULOS_Y else None, peruste="läpi" if ulos else "kulku")
        V = [(e, 0.0 if loppu is not None and np.hypot(e[0] - loppu[0], e[1] - loppu[1]) <= 12.0 else 1.4 if P or ulos else 0.5) for e in E]
        if ulos:
            V.append((None, 0.0))
        elif lepo and all(np.hypot(e[0] - loppu[0], e[1] - loppu[1]) > 12.0 for e in E):
            V.append((loppu, 0.2))
        L = []
        for h, hinta in V:
            muut = [e for e in E if e != h]; paras = 9.0
            for jako in itertools.permutations(R[:4] + [None] * len(muut), len(muut)):
                paras = min(paras, sum(2.5 if r is None or e[1] - r[1] > TAAKSE_CM else osuma_hinta(r, e, C, valissa(r, dict(zip(jako, muut)), siirtyneet)) for r, e in zip(jako, muut)))
            L.append((hinta + paras, h, hinta))
        L.sort(key=lambda q: q[0])
        if purku and L[0][2] >= 0.5:                           # pelaajat ovat jo siirtäneet kiviä, eikä kulku vahvista paikkaa
            return dict(heitetty=None, peruste="purku")
        if len(L) > 1 and L[1][0] - L[0][0] < 0.15:
            return dict(heitetty=None, peruste="epäselvä")
        return dict(heitetty=L[0][1], peruste="läpi" if L[0][1] is None else "törmäys")

    def paata(self, f):
        """Aikaraja, seuraava heitto tai videon loppu"""
        if self.tulos is None:
            if self.ennen is None:
                self.ennen = self._ennen()
            p = self.paras; U = self.ehdokas or []
            if p is not None and p[0] >= HETKI_S * self.a.fps and not any(k["vari"] == self.vari for k in U) and 2 * sum(lahin(k, self.jalkeen) is not None for k in p[3]) <= len(p[3]):
                f, U, self.jalkeen = p[1], p[2], p[3]     # kivet kerättiin pois ennen kuin asetelma ehti olla vakaa
            self._valitse(f, U)

    def valitse(self, viim=None, pysahtyi=False):
        """Heitetyn kiven paikka (X, Y) tai None. viim = seurannan viimeinen paikka: se ratkaisee, kun kulku ja osuman geometria eivät kerro, mikä uusista kivistä on heitetty."""
        t = self.tulos; E = t["ehdokkaat"]
        if t["peruste"] != "epäselvä" or viim is None:
            return t["heitetty"]
        d = sorted((float(np.hypot(X - viim[0], Y - viim[1])), X, Y) for X, Y in E)
        return d[0][1:] if d[0][0] <= (8.0 if pysahtyi else 30.0) or (len(d) > 1 and d[1][0] >= 3.0 * d[0][0]) else None
