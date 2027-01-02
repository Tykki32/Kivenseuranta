"""Aiempi laki d omega / dt = -C omega / v (kierreverkko.py ennen 30.12. illan versiota); laki7.py, laki9.py, lahi_ikkuna.py ja kalib.py käyttävät tätä."""
import numpy as np


def kiertoaika(t, v, ref, C=0.0246):
    """tau(t): kulma = th0 + omega(ref) tau(t)."""
    k = C / v; dt = np.diff(t)
    g = np.exp(-np.r_[0.0, np.cumsum((k[1:] + k[:-1]) / 2 * dt)]); T = np.r_[0.0, np.cumsum((g[1:] + g[:-1]) / 2 * dt)]
    return (T - np.interp(ref, t, T)) / np.interp(ref, t, g)
