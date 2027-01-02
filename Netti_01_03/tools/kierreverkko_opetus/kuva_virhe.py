import pickle,sys,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from matplotlib.colors import LinearSegmentedColormap
U=pickle.load(open(f'virhekartta_{sys.argv[1]}.pkl','rb')); SH=np.arange(-10,11,2); plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.edgecolor':'#c3c2b7','axes.labelcolor':'#52514e','xtick.color':'#52514e','ytick.color':'#52514e'})
INK='#0b0b0b'; S='#fcfcfb'; VA={'Turku':'#2a78d6','Hyvinkää':'#eb6834'}; cm=LinearSegmentedColormap.from_list('s',['#f3f7fd','#cde2fb','#86b6ef','#3987e5','#184f95'])
fig=plt.figure(figsize=(12.4,9.6),facecolor=S); g=fig.add_gridspec(2,2,left=.075,right=.965,top=.86,bottom=.07,hspace=.46,wspace=.24)
fig.text(.075,.955,'Paljonko verkon lukema heiluu?',fontsize=17,weight='bold',color=INK); fig.text(.075,.925,'Kolme testipeliä, joita verkko ei ole nähnyt opetuksessa: Turku 7.12. ja THeE, Hyvinkää 06',color='#52514e',fontsize=10.5)
for k,h in enumerate(('Turku','Hyvinkää')):
    a=fig.add_subplot(g[0,k]); H=U[h]['H'][:,:,0]; a.imshow(H,cmap=cm,vmin=0,vmax=3,origin='upper'); a.set_xticks(range(11),SH); a.set_yticks(range(11),SH); a.tick_params(length=0); [s.set_visible(False) for s in a.spines.values()]
    a.set_xticks(np.arange(-.5,11),minor=True); a.set_yticks(np.arange(-.5,11),minor=True); a.grid(which='minor',color=S,lw=2); a.tick_params(which='minor',length=0)
    for i in range(11):
        for j in range(11): a.text(j,i,('%.1f'%H[i,j]).replace('.',','),ha='center',va='center',fontsize=8,color='white' if H[i,j]>1.9 else INK)
    a.set_title(f'{h}: sama kuva, leikkaus siirretty',loc='left',fontsize=12,weight='bold',color=INK,pad=20); a.text(0,1.025,'Kulman muutos asteina (mediaani)',transform=a.transAxes,color='#52514e',fontsize=9.5); a.set_xlabel('siirto sivulle, kuvapistettä'); a.set_ylabel('siirto pystyyn, kuvapistettä')
def siisti(a):
    a.set_facecolor(S); [a.spines[s].set_visible(False) for s in('top','right','left')]; a.grid(axis='y',color='#e1e0d9',lw=.8); a.set_axisbelow(True); a.tick_params(length=0)
a=fig.add_subplot(g[1,0]); siisti(a); B=np.arange(0,181,15)
for h in VA:
    th=np.concatenate([f['th'][f['ok']] for f in U[h]['F']]); e=np.concatenate([f['e'][f['ok']] for f in U[h]['F']]); k=np.digitize(th,B)-1; m=np.array([np.median(abs(e[k==i])) for i in range(12)]); q=np.array([np.percentile(abs(e[k==i]),90) for i in range(12)]); sg=np.array([np.median(e[k==i]) for i in range(12)]); print(h,'med',m.round(1),'90%',q.round(1),'suunnattu',sg.round(1))
    a.plot(B[:-1]+7.5,m,'-o',color=VA[h],lw=2,ms=5,label=f'{h}, tavallinen (mediaani)'); a.plot(B[:-1]+7.5,q,'--',color=VA[h],lw=1.6,label=f'{h}, joka kymmenes on suurempi')
a.set_xlim(0,180); a.set_xticks([0,45,90,135,180],['0°\nvaaka','45°','90°\npysty','135°','180°\nvaaka']); a.set_ylim(0,None); a.set_title('Virhe kahvan asennon mukaan',loc='left',fontsize=12,weight='bold',color=INK,pad=20); a.text(0,1.025,'Poikkeama heiton tasaisesta radasta, astetta',transform=a.transAxes,color='#52514e',fontsize=9.5); a.legend(frameon=False,fontsize=8.5,ncol=2,loc='upper center',labelcolor='#52514e'); a.set_ylim(0,a.get_ylim()[1]*1.28)
a=fig.add_subplot(g[1,1]); siisti(a); R=np.array([.02,.05,.09,.14,.2,.3,.45,.7,1.])
for h in VA:
    X=[[] for _ in R[1:]]; 
    for f in U[h]['F']:
        m=f['ok']&(abs(f['e'])<20); t,e=f['t'][m],f['e'][m]
        if len(t)<10: continue
        i,j=np.triu_indices(len(t),1); d=t[j]-t[i]; q=np.digitize(d,R)-1
        for b in range(len(R)-1): X[b]+=list(zip(e[i[q==b]],e[j[q==b]],d[q==b]))
    X=[np.array(x) for x in X]; c=[np.corrcoef(x[:,0],x[:,1])[0,1] for x in X]; tt=[x[:,2].mean() for x in X]; print(h,'aika',np.round(tt,2),'yhteys',np.round(c,2)); a.plot(np.r_[0,tt],np.r_[1,c],'-o',color=VA[h],lw=2,ms=5,label=h)
a.axhline(0,color='#c3c2b7',lw=1); a.set_xlim(-.01,.9); a.set_ylim(-.3,1.05); a.set_yticks([0,.5,1],['0\neri virhe','0,5','1\nsama virhe']); a.set_xlabel('kuvien väli, sekuntia'); a.xaxis.set_major_formatter(lambda x,_:('%.1f'%x).replace('.',',')); a.set_title('Toistuuko virhe seuraavissa kuvissa?',loc='left',fontsize=12,weight='bold',color=INK,pad=20); a.text(0,1.025,'Virheiden samankaltaisuus (korrelaatio)',transform=a.transAxes,color='#52514e',fontsize=9.5); a.legend(frameon=False,fontsize=9.5,labelcolor='#52514e')
fig.savefig('virhekartta.png',dpi=130,facecolor=S)
