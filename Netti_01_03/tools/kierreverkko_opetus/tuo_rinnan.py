"""Hakee uudet leikkeet_<id>.txt -tiedostot rinnakkaisina paloina -> tuodut/<id>.npz + .ok (loki tuonti.log)"""
import subprocess,json,time,os,urllib.parse
from concurrent.futures import ThreadPoolExecutor
os.chdir('/home/claude/tyo'); U='https://curling.iikko.eu/'; PA=3<<20
def pala(n,a,b):
    for y in range(10):
        r=subprocess.run(['curl','-sS','-f','-K','.curlrc_cf','--max-time','300','-r',f'{a}-{b}',U+'tiedostot/'+urllib.parse.quote(n)],capture_output=True)
        if r.returncode==0 and len(r.stdout)==b-a+1: return r.stdout
        time.sleep(3*(y+1))
    raise RuntimeError('pala ei tule')
while True:
    try: L=json.loads(subprocess.run(['curl','-sS','-f','-K','.curlrc_cf','--max-time','60',U+'tiedostot.json'],capture_output=True).stdout)
    except Exception: time.sleep(30); continue
    for x in sorted(L,key=lambda x:x['muutettu']):
        n,k=x['nimi'],x['koko']
        if not(n.startswith(('leikkeet_','leikkeet2_')) and n.endswith('.txt')): continue
        v=n[9:-4] if n.startswith('leikkeet_') else 'v2_'+n[10:-4]
        q=f'tuodut/{v}.npz'
        if os.path.exists(f'tuodut/{v}.ok') and os.path.exists(q) and os.path.getsize(q)==k: continue   # uudelleen leikattu peli (eri koko) haetaan uudestaan
        if os.path.exists(f'tuodut/{v}.ok'): os.remove(f'tuodut/{v}.ok'); open(q,'wb').close()
        al=os.path.getsize(q) if os.path.exists(q) else 0; al=al if al<=k else 0; t=time.time()
        try:
            with open(q,'r+b' if al else 'wb') as f, ThreadPoolExecutor(8) as ex:
                f.seek(al)
                for d in ex.map(lambda a:pala(n,a,min(a+PA,k)-1),range(al,k,PA)): f.write(d); f.flush()
            open(f'tuodut/{v}.ok','w').close(); m=f'{v} tuotu, {k//1000000} Mt, {(k-al)/1e6/(time.time()-t):.2f} Mt/s'
        except Exception as e: m=f'{v} haku kesken {e!r}'
        with open('tuonti.log','a') as g: g.write(time.strftime('%T ')+m+'\n')
    time.sleep(45)
