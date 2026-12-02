@echo off
rem EXPLORATORY doubling test of configuration 8 (PREREGISTRATION.md, "Notes recorded after scoring"). Tuning seeds only.
cd /d C:\Users\elias\Documents\elen6885_research
set PY=.venv\Scripts\python.exe
set T=experiments\scripts\train.py --config ppo_final_{actor} --actor unrestricted pooled --seed 101 102 103 --procs 6 --skip-finished
echo batch A 20M start %date% %time%
%PY% %T% --setting h0_0 --steps 20000000 --out results/exploratory/doubling_c08/h0_0_20m || exit /b 1
echo batch A 10M start %date% %time%
%PY% %T% --setting h0_0 --out results/exploratory/doubling_c08/h0_0_10m || exit /b 1
echo batch B 20M start %date% %time%
%PY% %T% --setting h0_0.05 --steps 20000000 --out results/exploratory/doubling_c08/h0_0.05_20m || exit /b 1
echo all done %date% %time%
