"""Kerää kiven top-down-leikkeet heitto- ja kaukopäästä: samat ruudut, paikat ja ajat, joilla ohjelma mittaa kierteen. Kierrettä ei lasketa (nopeampi)."""
import os,sys,time,pickle,argparse
os.environ['NETTI_EI_MERKKIA']='1'
import cv2,numpy as np
import netti_live as nl, netti_seuranta as ns, kivi_netti as kv
KOKO,PXCM,Z=80,1.75,20.0
class Putki:
    """cv2.VideoCapture-korvike: ffmpeg-putki (AV1: libdav1d), 1920x1080 BGR."""
    def __init__(self,p):
        import subprocess,json; self.p=p; q=json.loads(subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=r_frame_rate,duration,width,height','-of','json',p],capture_output=True,text=True).stdout)['streams'][0]
        a,b=q['r_frame_rate'].split('/'); self.fps=int(a)/int(b); self.kesto=float(q['duration']); self.w,self.h=int(q['width']),int(q['height']); self.alku=0; self.pr=None
    def isOpened(self): return True
    def get(self,k): return {cv2.CAP_PROP_FPS:self.fps,cv2.CAP_PROP_FRAME_COUNT:self.kesto*self.fps,cv2.CAP_PROP_FRAME_WIDTH:1920,cv2.CAP_PROP_FRAME_HEIGHT:1080}.get(k,0)
    def set(self,k,v):
        if k==cv2.CAP_PROP_POS_FRAMES: self.release(); self.alku=int(v)
        return True
    def _kaynnista(self):
        import subprocess
        self.pr=subprocess.Popen(['ffmpeg','-v','error','-threads','2','-ss','%.4f'%(self.alku/self.fps),'-i',self.p,'-f','rawvideo','-pix_fmt','bgr24','-'],stdout=subprocess.PIPE,bufsize=self.w*self.h*3)
    def read(self):
        if self.pr is None: self._kaynnista()
        b=self.pr.stdout.read(self.w*self.h*3)
        return (True,np.frombuffer(b,np.uint8).reshape(self.h,self.w,3)) if len(b)==self.w*self.h*3 else (False,None)
    def grab(self): return self.read()[0]
    def release(self):
        if self.pr is not None: self.pr.kill(); self.pr.stdout.close(); self.pr.wait(); self.pr=None
def on_av1(p):
    import subprocess; return 'av1' in subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=codec_name','-of','csv',p],capture_output=True,text=True).stdout
def leike(cam,X,Y,roi,cx0,cy0,z=Z,KOKO=KOKO):
    j,i=np.meshgrid(np.arange(KOKO),np.arange(KOKO)); c=(KOKO-1)/2
    P=np.column_stack([(X-(j-c)/PXCM).ravel(),(Y+(i-c)/PXCM).ravel(),np.full(KOKO*KOKO,z)])
    u,v=kv.kivimalli.project_3d(cam.K,cam.R,cam.t,P)
    mx=(u.reshape(KOKO,KOKO)-cx0).astype(np.float32); my=(v.reshape(KOKO,KOKO)-cy0).astype(np.float32)
    ulk=float(np.mean((mx<0)|(my<0)|(mx>roi.shape[1]-1)|(my>roi.shape[0]-1)))
    return cv2.remap(roi,mx,my,cv2.INTER_AREA if False else cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE),ulk
YT={'netti_yt':'hnTTLqHr5x8','hakkinen':'_ts42UOgosk','Ahrenberg':'MBbU2gcbQNg','Saarelainen':'YtqtboVHyxY','Matarmaa':'OV0TNEbqr5o','halli2_N6_-KcwwhIg':'N6_-KcwwhIg','alkuperainen_5hqF4JGuYEo':'5hqF4JGuYEo','alkuperainen_09_Julkunen-NilhamnKuosmanen':'pYJJTMWInyA','alkuperainen_10_SaunaOpen_Sennut-Poistolaari':'tLmKqOT8TzA','alkuperainen_03_Kiiskinen-Vahala':'XNiclCgz8s8','alkuperainen_15_Junnut-Kojootit':'d2zlX2HEMGU','alkuperainen_12_SaunaOpen_VHCC-TeamAland':'rpuv0E_rdrw','alkuperainen_05_Isoniemi-Wickstrom':'aLR31XRqNmg','alkuperainen_07_Hakala-Rissanen':'GsSJetzeTxs','alkuperainen_11_SaunaOpen_FiBa-CraigsShoes':'8iabu5-3pto','alkuperainen_04_Aikia-Siltanen':'H9AjMs5CPNo','alkuperainen_06_Kiiskinen-Rantamaki':'vhFyiH2XV2Q','alkuperainen_08_NilhamnKuosmanen-Isoniemi':'sSOm3E60MGA','alkuperainen_01_Kalpamaa-Kauste':'xIXr8CdroPY','alkuperainen_02_Uusipaavalniemi-Vahala':'gkoQn_tY2eM'}
def ikkunat(video,ennen=16.,jalkeen=15.):
    sys.path.insert(0,'/home/claude/tyo'); yt=YT.get(os.path.splitext(os.path.basename(video))[0])
    if yt is None: return None
    cwd=os.getcwd(); os.chdir('/home/claude/tyo'); from valmis import data; d=data(); os.chdir(cwd); d=d[d.yt==yt]
    if len(d)<20: return None
    W=[]
    for r in d.sort_values('alku_s').itertuples():
        a=r.alku_s-ennen; b=(r.hog2_s if r.hog2_s==r.hog2_s else r.alku_s+28)+jalkeen
        if W and a<=W[-1][1]+3: W[-1][1]=max(b,W[-1][1])
        else: W.append([max(a,0),b])
    return W
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('video'); ap.add_argument('ulos'); ap.add_argument('--kansio'); ap.add_argument('--alku',type=float,default=0); ap.add_argument('--loppu',type=float,default=1e9); ap.add_argument('--raaka',action='store_true'); ap.add_argument('--jatko',type=float,default=0); a=ap.parse_args()
    kansio=a.kansio; av1=on_av1(a.video); kalvideo=a.video
    if av1:
        import subprocess
        kalvideo=os.path.splitext(a.video)[0]+'_avain.mp4'
        if not os.path.exists(kalvideo): subprocess.run(['ffmpeg','-v','error','-y','-skip_frame','nokey','-i',a.video,'-fps_mode','passthrough','-vf','setpts=N/30/TB,scale=1920:1080','-c:v','libx264','-preset','ultrafast','-crf','12','-g','10',kalvideo],check=True)
        nl.Lahde._avaa_cap=lambda self,o,api: Putki(o)
    if not kansio:
        import kalibrointi_valinta as kval
        kansio,sel=kval.valitse(kalvideo,uusi=True); print('kalibrointi',kansio,sel[:300],flush=True)
    T=[]; nyk={}
    def kaappaa(m,args):
        puoli,vari,hav,t0=args[:4]; kauko=len(args)>4; L=[]; K=112 if kv.kivi_asetus(m.cam,'kahva_tumma',False) else KOKO
        for t,f,X,Y,roi,cx0,cy0 in hav:
            im,ulk=leike(m.cam,X,Y,roi,cx0,cy0,KOKO=K); L.append((t,f,X,Y,ulk,im))
        d=dict(kauko=kauko,puoli=puoli,vari=vari,t_irr=t0,t=np.array([x[0] for x in L]),f=np.array([x[1] for x in L]),X=np.array([x[2] for x in L]),Y=np.array([x[3] for x in L]),ulk=np.array([x[4] for x in L]),kuvat=np.array([x[5] for x in L],np.uint8))
        if a.raaka: d['raaka']=args
        import copy,traceback
        yks=(puoli,vari,hav,t0)+((None,) if kauko else ())
        for nimi,arvo in (('koodi','0'),('verkko','1')):           # molemmat mittaukset samoista ruuduista, päät toisistaan riippumatta (ei ennakkoa heittopäästä)
            os.environ['NETTI_KIERRE_VERKKO']=arvo; q0=time.time()
            try: q=alkup(m,yks); q={k:v for k,v in q.items() if isinstance(v,(int,float,bool,str,type(None),np.floating,np.integer,np.bool_))}
            except Exception as e: q=dict(virhe=repr(e))
            q['kesto_s']=time.time()-q0; d[nimi]=q
        os.environ['NETTI_KIERRE_VERKKO']='0'
        T.append(d); return dict(virhe='keruu')
    alkup=ns.kierto_laske
    ns.kierto_laske=kaappaa
    an=ns.Analyysi(kansio,fps=30.0,saikeet=1,tarkka=True,synkroninen=False,fps_lahde=None,kierre=True)
    an.kierto_pool=an.kauko_pool=None; an._vakiot_aloita=lambda h:None
    print('prosesseja',an.lampea(),flush=True)
    W=ikkunat(a.video) if a.alku==0 and a.loppu>=1e9 else None; print('ikkunoita',None if W is None else (len(W),round(sum(y-x for x,y in W))),flush=True)
    if W is not None and a.jatko: W=[[max(x,a.jatko),y] for x,y in W if y>a.jatko+20]; print('jatko',a.jatko,len(W),round(sum(y-x for x,y in W)),flush=True)
    if W is None: W=[[a.alku,a.loppu if a.loppu<1e9 else None]]
    cap=Putki(a.video) if av1 else cv2.VideoCapture(a.video); kesto=cap.get(cv2.CAP_PROP_FRAME_COUNT)/max(cap.get(cv2.CAP_PROP_FPS),1); cap.release(); print('kesto',round(kesto)); W=[w for w in W if w[0]<kesto-5]
    l=nl.Lahde(tiedosto=a.video,alku_s=W[0][0],loppu_s=W[0][1]); fps=l.fps; an.fps=fps; an.aseta_toistettava(True)
    print('fps',fps,flush=True); t0=time.time(); n=0; H=[]
    def tallenna(valmis=False):
        for h in an.heitot:
            H_=dict(tunnus=h.tunnus,puoli=h.puoli,vari=h.vari,f_alku=h.f_alku,hog1_f=h.hog1_f,hog2_f=getattr(h,'hog2_f',None),numero=getattr(h,'numero',None))
            k=h.kauko or {}; H_['kauko']={x:k.get(x) for x in ('tila','f_pys','f_tormays') if x in k}; v=h.viivat or {}
            H_['v']={x:v.get(x) for x in ('t_irr','nopeus_hog1','lahdetaajuus')}; H.append(H_) if False else tul.__setitem__(h.tunnus,H_)
        with open(a.ulos+'.tmp','wb') as g: pickle.dump(dict(video=a.video,kansio=kansio,fps=fps,leikkeet=T,heitot=tul,valmis=valmis),g,protocol=4)
        os.replace(a.ulos+'.tmp',a.ulos)
    tul={}; vk=0
    def kaikki():
        for i,w in enumerate(W):
            L=l if i==0 else nl.Lahde(tiedosto=a.video,alku_s=w[0],loppu_s=w[1])
            yield from L.ruudut()
            try: L.cap.release()
            except Exception: pass
    for f,r in kaikki():
        an.syota(f,r); n+=1
        if n%9000==0: print(time.strftime('%H:%M'),'f',f,'s %.0f'%(f/fps),'heittoja',len(an.heitot),'leikesarjoja',len(T),'%.1fx'%(n/fps/(time.time()-t0)),flush=True)
        if n%9000==0: tallenna()
    an.viimeistele(); tallenna(True); an.sulje(); print('VALMIS heittoja',len(an.heitot),'sarjoja',len(T),'leikkeita',sum(len(x['t']) for x in T),'%.0f s'%(time.time()-t0),flush=True)
if __name__=='__main__': main()
