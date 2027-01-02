"""Sama tarkistus omista mittauksista: matka tii-tii 34,747 m; päiden mittaushetkien väli vs. 2*matka/(v1+v2)."""
import numpy as np,pandas as pd,pickle,os,warnings; warnings.filterwarnings('ignore')
R=[]
for n in ['01','02','03','04','05','06','07','08','09','10','11','12','15','Ahrenberg','Matarmaa','Saarelainen','Video1','Hakkinen','Turku_5hqF','Turku_N6']:
    f=next((x for x in(f'S_{n}_gF.pkl',f'S_{n}_g3.pkl',f'S_{n}_tL.pkl') if os.path.exists(x)),None)
    if f is None: continue
    S=pickle.load(open(f,'rb')); H=pickle.load(open(f'keruu/{n}.pkl','rb'))['heitot']; D={(s['h'],s['paa']):s for s in S}; E={'vasen':[],'oikea':[]}
    for (h,q),a in D.items():
        if q!='n' or (h,'f') not in D: continue
        b=D[h,'f']; ya=np.interp(a['ref'],a['t'],a['Y'])
        i=np.argmin(b['t']); o=b['t']<b['t'][i]+1.5
        if o.sum()<8: continue
        tb=b['t'][o].mean(); c=np.polyfit(b['t'][o]-tb,b['Y'][o],1); yb=c[1]; v2=-c[0]/100; oa=a['t']>a['t'][-1]-1.2; ta=a['t'][oa].mean(); c=np.polyfit(a['t'][oa]-ta,a['Y'][oa],1); v1=c[0]/100; ya=c[1]
        if not(.3<v2<v1+.1): continue
        E[H[h]['puoli']].append(tb-ta-2*(34.747-ya/100-yb/100)/(v1+v2))
    a,b=[np.array(E[p]) for p in('vasen','oikea')]; a,b=a[abs(a)<8],b[abs(b)<8]; se=lambda x:1.25*1.4826*np.median(abs(x-np.median(x)))/np.sqrt(len(x)); R.append((n,len(a),np.median(a),len(b),np.median(b),(np.median(a)-np.median(b))/2,np.hypot(se(a),se(b))/2)); del S,D
print(pd.DataFrame(R,columns='peli n_v ero_v n_o ero_o viive_s keskivirhe'.split()).round(2).to_string())
