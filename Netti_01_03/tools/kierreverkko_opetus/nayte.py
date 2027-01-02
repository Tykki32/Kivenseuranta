import sys; sys.path.insert(0,'/home/claude/tyo'); import numpy as np,cv2,vertaa_painot as vp,kierreverkko as K,kulmaverkko as ku,subprocess
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S=vp.sarjat(); s=S[371,'f']; K.PAINOT_MATALA='/home/claude/kivenseuranta/Netti_01_03/kierreverkko_paino_matala.npz'; K._VERKKO.clear(); vp.NYT['s']=s
n=len(s['t']); hav=[(s['t'][i],s['f'][i],s['X'][i],s['Y'][i],i,0,0) for i in range(n)]; r=K.arvioi(None,s['vari'],hav,s['t_irr'],kauko=True); idx=np.arange(n)
P,Y=K._leikkeet_matala(None,s['vari'],s['t'],s['X'],s['Y'],hav); p=ku.ennusta([K.verkko(True)],np.array(P,np.uint8),kierrot=(0,)); a=ku.KUL[p.argmax(1)]; t=s['t']-s['t'][0]; th=(r['theta0_deg']+K.kierreradat(s['t'],K.vauhti(s['t'],Y),r['t_keski'],np.array([r['omega_ml_deg_s']]))[0])
print(r['omega_deg_s'],r['varma'],n,t[-1])
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10}); fig=plt.figure(figsize=(12,5.2),facecolor='white'); m=t<4.2; pick=[int(np.argmin(abs(t-x))) for x in np.linspace(.1,3.9,8)]
for k,i in enumerate(pick):
    ax=fig.add_axes([.05+.117*k,.56,.108,.27]); ax.imshow(cv2.cvtColor(P[i],cv2.COLOR_BGR2RGB),interpolation='nearest'); w=np.radians(a[i]); d=np.array([np.cos(w),-np.sin(w)])*20; c=np.array([27.5,24]); ax.plot([c[0]-d[0],c[0]+d[0]],[c[1]-d[1],c[1]+d[1]],color='#257de0',lw=2.5); ax.set_xlim(0,55); ax.set_ylim(55,0); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(('%.1f s'%t[i]).replace('.',','),fontsize=10,color='#555'); [q.set_color('#c3c2b7') for q in ax.spines.values()]
fig.text(.05,.91,'1. Verkko näkee yhden pienen kuvan kerrallaan (56 × 56 pistettä) ja kertoo kahvan kulman (sininen viiva)',fontsize=12,fontweight='bold')
ax=fig.add_axes([.085,.09,.9,.33]); un=th[m]; ob=un+((a[m]-un+90)%180-90); ax.scatter(t[m],ob-un[0],s=16,color='#257de0',alpha=.7,edgecolor='none',label='Verkon kulma yhdestä kuvasta'); ax.plot(t[m],un-un[0],color='#191919',lw=1.6,label='Laskettu kierto'); ax.set_xlabel('Aika (s)'); ax.set_ylabel('Kahvan kulma (°)'); [ax.spines[q].set_visible(False) for q in('top','right')]; ax.grid(axis='y',color='#eee'); ax.legend(frameon=False,loc='upper right'); ax.set_xlim(0,4.2)
fig.text(.05,.455,'2. Tavallinen laskenta sovittaa kulmiin tasaisesti hidastuvan kierron: %.0f °/s'%abs(r['omega_deg_s']),fontsize=12,fontweight='bold'); fig.savefig('miten_verkko_toimii.png',dpi=130)
