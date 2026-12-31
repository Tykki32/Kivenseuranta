"""Hyvinkään testipelit: eri verkot samoilla heitoilla. python3 vert_hyv.py w1,w2 peli1,peli2"""
import sys; sys.path[:0]=['/home/claude/tyo','/home/claude/tyo/app']; import arvio2 as a2,numpy as np,pandas as pd
W=sys.argv[1].split(','); P=sys.argv[2].split(','); T={w:a2.parit(P,w).set_index(['osa','h']) for w in W}; ix=None
for w in W: g=T[w]; g=g[(g.torm>1.5)|g.torm.isna()] if 'torm' in g else g; ix=g.index if ix is None else ix.intersection(g.index)
for p in P+['yht']:
    j=ix if p=='yht' else [i for i in ix if i[0]==p]
    if not len(j): continue
    print(p,len(j),' | '.join('%s: yli25 %.0f %% suunta %d ero %.1f'%(w,m['yli25'],m['suunta'],m['d_med']) for w in W for m in [a2.mitta(T[w].loc[j].n.values,T[w].loc[j].f.values,T[w].loc[j].iv.values,True)]))
