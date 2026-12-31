cd /home/claude/tyo; export OMP_NUM_THREADS=2
# koe: uuden pelin alkupuoli (0-5000 s) mukaan opetukseen, testi loppupuolella
python3 t8.py tM tM v1 900 5000 Turku_N6,Turku_bLgm,Turku_U > v1.log 2>&1
