cd /home/claude/tyo; export OMP_NUM_THREADS=2
# korjattu kohdistus, ei rikkinäistä videota (halli2_bLgm) missään vaiheessa: gL (Hyvinkää) -> d1..d3 (N6)
python3 t7.py gL gL d1 900 1e9 Turku_N6 > d1.log 2>&1
python3 t7.py d1 d1 d2 900 1e9 Turku_N6 > d2.log 2>&1
python3 t7.py d2 d2 d3 900 1e9 Turku_N6 > d3.log 2>&1
