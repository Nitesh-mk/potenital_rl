@echo off
rem Big map with sparse landmarks: headroom test (heuristic thresholds, info rules, RL).
rem About 270 episodes; with 4 processes roughly 1.5-2 h. Safe to re-run (resumes).
cd /d "%~dp0"
set PY=C:\Users\nites\.julia\conda\3\x86_64\python.exe
"%PY%" run_info_eval_parallel.py flows60_S1.5_lm1000 4 > info_eval\run_big_pc.log 2>&1
echo Done. See info_eval\run_big_pc.log
pause
