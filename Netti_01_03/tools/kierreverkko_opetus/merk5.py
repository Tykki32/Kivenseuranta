import sys; sys.path[:0]=['/home/claude/tyo','/home/claude/tyo/app']; import opeta5 as o,numpy as np,gc
w=sys.argv[1]; PP=[dict(np.load(x+'.npz')) for x in w.split('+')]
for n in sys.argv[2].split(','): o.merkitse(n,PP,w.replace('+','_')); gc.collect()
