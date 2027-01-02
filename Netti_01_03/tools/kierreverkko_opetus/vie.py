import sys,numpy as np,kulmaverkko as kv
kv.tallenna(sys.argv[2],'pieni',dict(np.load(sys.argv[1])),kierrot=(0,)); print(sys.argv[2])
