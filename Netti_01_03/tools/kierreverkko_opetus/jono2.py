"""Loppujen pelien keruu: jonosta seuraava vapaa. NIMI, video, lisäargumentit."""
import os,subprocess,time,sys
V='/home/claude/tyo/video/'; K='/home/claude/tyo/keruu/'; A='alkuperainen_'; T='/home/claude/tyo/app/tulokset_auto_'
v10,v15,v03,v09=A+'10_SaunaOpen_Sennut-Poistolaari',A+'15_Junnut-Kojootit',A+'03_Kiiskinen-Vahala',A+'09_Julkunen-NilhamnKuosmanen'
J=[('Turku_bLgm_b','halli2_bLgmqhGGm8o.mp4',['--alku','6000','--kansio','tulokset_auto_halli2_bLgmqhGGm8o_avain']),('11',A+'11_SaunaOpen_FiBa-CraigsShoes.mp4',[]),('07',A+'07_Hakala-Rissanen.mp4',[]),('12',A+'12_SaunaOpen_VHCC-TeamAland.mp4',[]),
('Ahrenberg','Ahrenberg.mp4',['--kansio','tulokset_nettivideo3']),('04',A+'04_Aikia-Siltanen.mp4',[]),('05',A+'05_Isoniemi-Wickstrom.mp4',[]),('06',A+'06_Kiiskinen-Rantamaki.mp4',[]),('08',A+'08_NilhamnKuosmanen-Isoniemi.mp4',[]),
('01',A+'01_Kalpamaa-Kauste.mp4',[]),('02',A+'02_Uusipaavalniemi-Vahala.mp4',[]),
('15_b',v15+'.mp4',['--jatko','4144','--kansio',T+v15]),('09_b',v09+'.mp4',['--jatko','4468','--kansio',T+v09]),('03_b',v03+'.mp4',['--jatko','4545','--kansio',T+v03]),('10_b',v10+'.mp4',['--jatko','5130','--kansio',T+v10])]
while True:
    if os.path.exists(K+'STOP') or all(os.path.exists(K+n+'.pkl.valmis') or os.path.exists(K+n+'.pkl.virhe') for n,_,_ in J): break
    for n,v,x in J:
        if os.path.exists(K+n+'.lukko') or not os.path.exists(V+v+'.ok'): continue
        try: os.mkdir(K+n+'.lukko')
        except FileExistsError: continue
        with open(K+n+'.log','w') as g: rc=subprocess.run(['python3','keruu.py',V+v,K+n+'.pkl']+x,cwd='/home/claude/tyo/app',stdout=g,stderr=subprocess.STDOUT).returncode
        open(K+n+('.pkl.valmis' if rc==0 else '.pkl.virhe'),'w').close(); break
    else: time.sleep(20)
