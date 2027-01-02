from lue import *
def data():
    d=lue()
    n=d.groupby(['yt','ajo']).omega_kauko_deg_s.count().reset_index(name='n').sort_values(['yt','n','ajo'])
    paras=n.groupby('yt').tail(1); d=d.merge(paras[['yt','ajo']],on=['yt','ajo'])
    for c in ['omega_deg_s','omega_sd_deg_s','omega_kauko_deg_s','hog1_s','hog2_s','hog_hog_s','kierre_vaimeneminen_1_s','kierre','kierre_sigma','suunta_p','pysahtyi_s','tormays_s','nopeus_hog1_m_s','nopeus_hog2_cm_s','kierre_koko_rata','vakio_kappa','vakio_A']: d[c]=pd.to_numeric(d[c],errors='coerce')
    m=d.yt=='sSOm3E60MGA'   # CSV:n ajat alkavat 635,07 s videon alusta (ajettu suorana)
    for c in ['alku_s','loppu_s','hog1_s','hog2_s','pysahtyi_s','tormays_s','tviiva_s','ulos_pelista_s']: d[c]=pd.to_numeric(d[c],errors='coerce').astype(float); d.loc[m,c]+=635.068
    return d
