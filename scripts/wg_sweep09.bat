@echo off
rem ======================================================================
rem  wg_sweep09.bat   rl15: publish L06 results, then WG-RL-09 tuning sweep
rem    1. WG-RL-10 v1.3: publish results (adds Decision Transformer L06)
rem    2. sweep (seeds 0-2, 18 jobs, 3 at a time, about 8 hours):
rem       Discrete BCQ MountainCar: lr 3e-4 + target 4000 / 300 episodes / both
rem       CQL HalfCheetah: alpha_cql 1.0 / 0.5 / 2.0 (current 5.0 stands still)
rem  Results: RL_sweep\WG-RL-09\runs\_tuning_s0-2.csv (not published)
rem  Log: wg_sweep09_log.txt  (SWEEP_END = finished)
rem ======================================================================
setlocal
set BASE=D:\Reinforcement_Learning
set TOOLS=%BASE%\RL_WG\WG-RL-13_Engineering_and_Benchmarks
cd /d "%BASE%"
>>wg_sweep09_log.txt echo %date% %time% SWEEP_START
call wg_publish.bat WG-RL-10 v1.3 report
>>wg_sweep09_log.txt echo %date% %time% WG-RL-10 publish results rc=%errorlevel%
python "%TOOLS%\tools\rl_queue.py" run --queue "%BASE%\sweep09_q.txt" --slots 3
>>wg_sweep09_log.txt echo %date% %time% queue finished
python "%TOOLS%\tools\collect_results.py" "%BASE%\RL_sweep\WG-RL-09" --seeds 0-2
>>wg_sweep09_log.txt echo %date% %time% SWEEP_END
