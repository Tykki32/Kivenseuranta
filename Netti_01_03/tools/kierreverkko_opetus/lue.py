import pandas as pd,glob,re,os,numpy as np
def lue():
    D=[]
    for f in sorted(glob.glob('csv/*.csv')):
        with open(f,encoding='utf-8-sig') as h: e=h.readline()
        sep=';' if e.count(';')>e.count(',') else ','
        d=pd.read_csv(f,sep=sep,decimal=',' if sep==';' else '.',encoding='utf-8-sig')
        n=os.path.basename(f)[7:-4]; m=re.search(r'_yt_(.{11})_(\d{8}_\d{6})$',n); m2=re.search(r'^(?:heitot_)?yt_(.{11})_(\d{8}_\d{6})$',os.path.basename(f)[7:-4])
        d['tied']=n; d['yt']=m.group(1) if m else (m2.group(1) if m2 else 'virta'); d['ajo']=n[-15:]
        D.append(d)
    return pd.concat(D,ignore_index=True)
