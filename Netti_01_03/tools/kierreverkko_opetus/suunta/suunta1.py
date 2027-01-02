"""1. vaihe: iso7:n lukemat kaikille opetuspelien kuville (kuva + peilikuva) -> /tmp/ope_i7.npz. 36 opetuspeliä, testipelit eivät mukana."""
import sys,time,json,pickle; sys.path.insert(0,'paketti8'); import numpy as np
X=np.load('paketti3/data/indeksi.npz'); M0=json.loads(bytes(X['meta']).decode()); EI={'09','09_b','Turku_THeE','Turku_THeE_b','02','06','Turku_jwS','Turku_v2_Nru4oxJjcR4','Turku_v2_mlPgS6GWABg','Turku_v2_jwE8dAViw2s'}; OPE=[m['peli'] for m in M0 if m['peli'] not in EI]; OPE=list(dict.fromkeys(OPE)); print(len(OPE),flush=True)
sys.argv=['x','--data','paketti3/data','--ulos','/tmp/luk','--nimi','k']
import kouluta as Q,jax,jax.numpy as jnp,cv2
from concurrent.futures import ThreadPoolExecutor
al=X['alku']; raw=np.memmap('paketti3/data/kuvat.bin',np.uint8,'r'); aa=np.r_[0,np.cumsum([m['n'] for m in M0])]; ix=np.concatenate([np.arange(aa[i],aa[i+1]) for i,m in enumerate(M0) if m['peli'] not in EI]); P={k:jnp.asarray(x,jnp.float32) for k,x in np.load('tulos7/iso7_paras.npz').items() if '/' in k}; o=np.empty((len(ix),60),np.float16); t0=time.time(); pura=lambda i:cv2.imdecode(raw[al[i]:al[i+1]],1)[12:68,12:68]
with ThreadPoolExecutor(2) as ex:
    for s in range(0,len(ix),1024):
        x=np.stack(list(ex.map(pura,ix[s:s+1024]))); b=len(x); x=np.concatenate([x,np.zeros((1024-b,56,56,3),np.uint8)]) if b<1024 else x; o[s:s+b]=np.asarray(Q._enn(P,jnp.asarray(x))[0])[:b]
        if s%51200==0: print(s,len(ix),round(time.time()-t0),flush=True)
np.savez('/tmp/ope_i7.npz',p=o,ix=ix); print('VALMIS',round(time.time()-t0))
