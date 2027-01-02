import sys; sys.path[:0]=['/home/claude/tyo','/home/claude/tyo/app']; import numpy as np,pandas as pd,arvio2 as a2,mittaa as m,kierreverkko as K,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5}); od=lambda n,iv:np.sign(n)*K.kierre_myohemmin(np.asarray(n,float),np.asarray(iv,float))
d=m.lataa('Turku_jwE8m'); R=[]
for h,n,f in m.jarjesta(d):
    if n is None or f is None: continue
    V=[n['verkko'],f['verkko'],n['koodi'],f['koodi']]
    if any('virhe' in v for v in V) or not(V[0]['varma'] and V[1]['varma']): continue
    va,vb=K.vauhti(n['t'],n['Y']),K.vauhti(f['t'],f['Y'])
    def iv(a,b):
        t1=a.get('t_keski') or n['t'].mean(); t2=b.get('t_keski') or f['t'].mean(); v1,v2=float(np.interp(t1,n['t'],va)),float(np.interp(t2,f['t'],vb)); return np.log(v1/v2)/((v1-v2)/(t2-t1)) if abs(v1-v2)>.05 else (t2-t1)/v1
    R.append((V[2]['omega_deg_s'],V[3]['omega_deg_s'],iv(V[2],V[3]),V[0]['omega_deg_s'],V[1]['omega_deg_s'],iv(V[0],V[1])))
R=np.array(R,float); t=a2.parit(['02','06','09'],'z4'); t=t[(t.torm>1.5)&t.kn.notna()&t.kf.notna()]
P=[('Turku: nykyinen koodi',od(R[:,0],R[:,2]),R[:,1],'#8a8a86'),('Turku: neuroverkko',od(R[:,3],R[:,5]),R[:,4],'#257de0'),('Hyvinkää: nykyinen koodi',od(t.kn,t.iv),t.kf.values,'#8a8a86'),('Hyvinkää: neuroverkko',od(t.n,t.iv),t.f.values,'#257de0')]
fig,ax=plt.subplots(1,4,figsize=(15.5,4.7),facecolor='white',sharey=True)
for a,(nm,x,y,c) in zip(ax,P):
    ok=np.sign(x)==np.sign(y); yl=np.mean(~ok|(abs(abs(x)-abs(y))>.25*abs(y))); a.plot([-170,170],[-170,170],color='#191919',lw=1.2,zorder=1); a.scatter(np.clip(x,-165,165),np.clip(y,-165,165),s=30 if len(x)<60 else 17,color=c,alpha=.65,edgecolor='none',zorder=2); a.set_title(nm,loc='left',fontweight='bold',fontsize=12.5); a.text(.04,.95,f'{len(x)} heittoa\nYli 25 % pielessä: {100*yl:.0f} %',transform=a.transAxes,va='top'); a.set_xlim(-170,170); a.set_ylim(-170,170); a.set_xticks([-150,-75,0,75,150]); a.set_yticks([-150,-75,0,75,150]); a.axhline(0,color='#eee',zorder=0); a.axvline(0,color='#eee',zorder=0); [a.spines[q].set_visible(False) for q in('top','right')]; a.set_xlabel('Odotus heittopään mittauksesta (°/s)'); print(nm,len(x),round(100*yl))
ax[0].set_ylabel('Mitattu kaukopäässä (°/s)'); fig.text(.012,.012,'Piste suoralla = päiden mittaukset sopivat yhteen. Pelit, joita verkko ei ole nähnyt: Turku treenipeli 7.12. (verkko varma molemmissa päissä), Hyvinkää 02, 06 ja 09 (kaikki heitot ilman törmäystä).',fontsize=9.5,color='#555'); fig.tight_layout(rect=(0,.04,1,1)); fig.savefig('kierre_tulokset.png',dpi=125)
