"""Ilmoitetun epävarmuuden kalibrointi: z = (lähi laskettuna kaukopäähän - kauko) / sd, eri LAHI_SD-kertoimilla"""
import sys; sys.path[:0]=['/home/claude/tyo','/home/claude/tyo/app']; import numpy as np,koe_alku as ka,kierreverkko as K,arvio2 as a2,pickle
w=sys.argv[1]; r=K.HIDASTUMINEN_A/K.HIDASTUMINEN_B
def z(n,f,iv,sn,sf,ss,nimi):
    s=np.sign(n)==np.sign(f); n,f,iv,sn,sf=[np.asarray(x,float)[s] for x in(abs(n),abs(f),iv,sn,sf)]; E=np.exp(-K.HIDASTUMINEN_B*iv); od=(n+r)*E-r; dk=(n+r)*E*K.HIDASTUMINEN_B*iv*ss; v=(od-f)/np.sqrt((E*sn)**2+sf**2+dk**2); return 1.48*np.median(abs(v-np.median(v))),v.std(),np.median(v),np.mean(abs(v)>3)
for peli in ('U','Turku_jwE8'):
    O=ka.laske(w,peli); t,A=ka.taulu(O,lambda s:s['t_irr']); t=t[t.vn&t.vf]
    for kk in (1.,1.5):
        for ss in (.15,.3): print(peli,'LAHI_SD',kk,'laki',ss,'z robusti %.2f sd %.2f med %+.2f |z|>3 %.0f%%'%tuple(np.array(z(t.n,t.f,t.iv,t.sn/1.5*kk,t.sf,ss,''))*[1,1,1,100]))
t=a2.parit(['02','06','09'],w); t=t[t.ok&~t.hyl]
if 'torm' in t: t=t[(t.torm>1.5)|t.torm.isna()]
for ss in (.15,.2,.3): print('Hyv laki',ss,'z robusti %.2f sd %.2f med %+.2f |z|>3 %.0f%%'%tuple(np.array(z(t.n,t.f,t.iv,t.sn,t.sf,ss,''))*[1,1,1,100]))
