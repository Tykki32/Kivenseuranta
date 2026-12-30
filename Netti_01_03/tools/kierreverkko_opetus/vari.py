"""Onko leikkeessä kivi: kahvan kannen värin osuus keskellä (56 px:n sisällä r=17 px). Palauttaa sarjan mediaaniosuuden."""
import numpy as np
_j,_i=np.meshgrid(np.arange(80),np.arange(80)); YMP=((_j-39.5)**2+(_i-39.5)**2)<17**2
def osuus(K,vari):
    """K: (n,80,80,3) BGR uint8 -> ruutukohtainen kannen värin osuus."""
    x=K[:,YMP].astype(np.int16); b,g,r=x[...,0],x[...,1],x[...,2]
    m=(r-np.maximum(g,b)>45) if vari=='punainen' else ((np.minimum(r,g)-b>45)&(r-g<90))
    return m.mean(1)
