cd /home/claude/tyo; export OMP_NUM_THREADS=2
# puhdas ketju: ei halli2_bLgm:aa missään vaiheessa (opettaja ja alku = Hyvinkään gL)
python3 t7.py gL gL c1 900 1e9 Turku_N6 > c1.log 2>&1
python3 t7.py c1 c1 c2 900 1e9 Turku_N6 > c2.log 2>&1
python3 t7.py c2 c2 c3 900 1e9 Turku_N6 > c3.log 2>&1
