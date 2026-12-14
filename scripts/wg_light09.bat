@echo off
rem ======================================================================
rem  wg_light09.bat   rl18: WG-RL-09 batch 2 as a learning check (replaces wg_rl16 / wg_rl17)
rem    1. wait until the rl15 sweep has written SWEEP_END (if it is running)
rem    2. learning check K01-K07 (BREMEN, COMBO, MAPLE, MOBILE, MOOSE, MOPO, RAMBO):
rem       seed 1, 25% budget, 14 runs, 3 at a time (about 4-6 hours)
rem    3. publish WG-RL-09 v1.1 (batch-1 report results + batch-2 learning check)
rem       and WG-RL-13 v1.5 (learning check tools)
rem  Log: wg_light09_log.txt (END = finished)
rem ======================================================================
setlocal
set BASE=D:\Reinforcement_Learning
cd /d "%BASE%"
>>wg_light09_log.txt echo %date% %time% START
if not exist wg_sweep09_log.txt goto :run
findstr /c:"SWEEP_END" wg_sweep09_log.txt >nul 2>&1 && goto :run
>>wg_light09_log.txt echo %date% %time% waiting for SWEEP_END in wg_sweep09_log.txt
:wait
timeout /t 600 /nobreak >nul
findstr /c:"SWEEP_END" wg_sweep09_log.txt >nul 2>&1 || goto :wait
:run
call wg_check.bat WG-RL-09 K01,K02,K03,K04,K05,K06,K07 3
>>wg_light09_log.txt echo %date% %time% WG-RL-09 learning check rc=%errorlevel%
call wg_publish.bat WG-RL-09 v1.1 report
>>wg_light09_log.txt echo %date% %time% WG-RL-09 publish rc=%errorlevel%
call wg_publish.bat WG-RL-13 v1.5
>>wg_light09_log.txt echo %date% %time% WG-RL-13 publish rc=%errorlevel%
>>wg_light09_log.txt echo %date% %time% END
