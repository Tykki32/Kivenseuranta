"""Hakee sivulta vain tarvittavan aikavälin YouTuben mp4:stä. DASH-tiedosto (sidx + moof/mdat): alkulohko + halutut palat; muuten (moov + mdat) koko tiedosto. python3 hae_osa.py nimi ulos alku_s kesto_s"""
import subprocess,sys,os,struct,time,json,urllib.parse
nimi,ulos,alku,kesto=sys.argv[1],sys.argv[2],float(sys.argv[3]),float(sys.argv[4]); URL='https://curling.iikko.eu/tiedostot/'+urllib.parse.quote(nimi); CF='/home/claude/tyo/.curlrc_cf'
def pala(a,b):
    for y in range(8):
        r=subprocess.run(['curl','-sS','-f','-K',CF,'--max-time','900','-r',f'{a}-{b}',URL],capture_output=True)
        if r.returncode==0 and len(r.stdout)==b-a+1: return r.stdout
        time.sleep(4*(y+1))
    raise SystemExit('haku epäonnistui '+r.stderr.decode()[-200:])
L=json.loads(subprocess.run(['curl','-sS','-f','-K',CF,'--max-time','40','https://curling.iikko.eu/tiedostot.json'],capture_output=True).stdout); koko=[x['koko'] for x in L if x['nimi']==nimi][0]
h=pala(0,min(262143,koko-1)); p=0; init=None; seg=None; tyypit=[]
while p+8<=len(h) and seg is None:
    n,t=struct.unpack('>I4s',h[p:p+8]); tyypit.append(t.decode('latin1'))
    if t==b'sidx':
        v=h[p+8]; q=p+12; _,ts=struct.unpack('>II',h[q:q+8]); q+=8
        if v==0: ept,fo=struct.unpack('>II',h[q:q+8]); q+=8
        else: ept,fo=struct.unpack('>QQ',h[q:q+16]); q+=16
        c=struct.unpack('>H',h[q+2:q+4])[0]; q+=4; o=p+n+fo; T=ept/ts; seg=[]
        for _ in range(c):
            r_,d,_s=struct.unpack('>III',h[q:q+12]); q+=12; seg.append((T,d/ts,o,r_&0x7fffffff)); o+=r_&0x7fffffff; T+=d/ts
        init=h[:p]
    if n<8: break
    p+=n
print('laatikot',tyypit[:6],'koko %.0f Mt'%(koko/1e6),flush=True); tmp=ulos+'.osa.mp4'; t0=time.time()
if seg:
    D=seg[-1][0]+seg[-1][1]; alku=max(0,min(alku,D-kesto-30)); S=[s for s in seg if s[0]+s[1]>alku and s[0]<alku+kesto]; a,b=S[0][2],S[-1][2]+S[-1][3]-1; print('kesto %.0f s, haetaan %.0f Mt (%d palaa, %.0f-%.0f s)'%(D,(b-a)/1e6,len(S),S[0][0],S[-1][0]+S[-1][1]),flush=True)
else: init=b''; a,b=0,koko-1; print('ei hakemistoa: koko tiedosto',flush=True)
with open(tmp,'wb') as f:
    f.write(init)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as ex:
        for x in ex.map(lambda q:pala(q,min(q+(4<<20)-1,b)),range(a,b+1,4<<20)): f.write(x)
print('haku %.0f s, %.2f Mt/s'%(time.time()-t0,(b-a)/1e6/(time.time()-t0)),flush=True)
r=subprocess.run(['ffmpeg','-v','error','-y']+([] if seg else ['-ss',str(alku),'-t',str(kesto)])+['-i',tmp,'-map','0:v:0','-c','copy','-avoid_negative_ts','make_zero','-movflags','+faststart',ulos],capture_output=True,text=True); print(r.stderr[-300:]); os.remove(tmp)
print('valmis',subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,r_frame_rate,start_time:format=duration','-of','csv=p=0',ulos],capture_output=True,text=True).stdout.split(),'alku',alku)
