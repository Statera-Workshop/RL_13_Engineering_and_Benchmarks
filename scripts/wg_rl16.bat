@echo off
rem ======================================================================
rem  wg_rl16.bat   WG-RL-09 batch 2a: COMBO, MOBILE, MOOSE, MOPO, RAMBO (K02 K04-K07)
rem    1. wait until the rl15 sweep has written SWEEP_END (if it is running)
rem    2. WG-RL-09 tuning (seeds 0-2) and report (seeds 10-14), 3 jobs at a time
rem       batch-1 runs are already done and are skipped; only the K files run
rem    3. small sweep: MOPO/COMBO MountainCarContinuous real fraction 0.5 / 0.95 (12 jobs)
rem  Nothing is published (WG-RL-09 results go out with the CQL fix).
rem  About 1.5-2 days. Log: wg_rl16_log.txt (END = finished)
rem ======================================================================
setlocal
set BASE=D:\Reinforcement_Learning
cd /d "%BASE%"
>>wg_rl16_log.txt echo %date% %time% START
if not exist wg_sweep09_log.txt goto :run
findstr /c:"SWEEP_END" wg_sweep09_log.txt >nul 2>&1 && goto :run
>>wg_rl16_log.txt echo %date% %time% waiting for SWEEP_END in wg_sweep09_log.txt
:wait
timeout /t 600 /nobreak >nul
findstr /c:"SWEEP_END" wg_sweep09_log.txt >nul 2>&1 || goto :wait
:run
call wg_test.bat WG-RL-09 0-2 3
>>wg_rl16_log.txt echo %date% %time% WG-RL-09 tuning rc=%errorlevel%
call wg_test.bat WG-RL-09 10-14 3
>>wg_rl16_log.txt echo %date% %time% WG-RL-09 report rc=%errorlevel%
python "%BASE%\RL_WG\WG-RL-13_Engineering_and_Benchmarks\tools\rl_queue.py" run --queue "%BASE%\sweep16_q.txt" --slots 3
python "%BASE%\RL_WG\WG-RL-13_Engineering_and_Benchmarks\tools\collect_results.py" "%BASE%\RL_sweep\WG-RL-09" --seeds 0-2
>>wg_rl16_log.txt echo %date% %time% sweep (MCC real fraction) finished
>>wg_rl16_log.txt echo %date% %time% END
