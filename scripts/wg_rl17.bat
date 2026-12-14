@echo off
rem ======================================================================
rem  wg_rl17.bat   WG-RL-09 batch 2b: MAPLE (K03), BREMEN (K01)
rem    1. wait until wg_rl16.bat has written END (if it is running)
rem    2. WG-RL-09 tuning (seeds 0-2) and report (seeds 10-14), 3 jobs at a time
rem       finished runs are skipped; only K01 and K03 run
rem  Nothing is published. About 1 day. Log: wg_rl17_log.txt (END = finished)
rem ======================================================================
setlocal
set BASE=D:\Reinforcement_Learning
cd /d "%BASE%"
>>wg_rl17_log.txt echo %date% %time% START
if not exist wg_rl16_log.txt goto :run
findstr /r /c:" END$" wg_rl16_log.txt >nul 2>&1 && goto :run
>>wg_rl17_log.txt echo %date% %time% waiting for END in wg_rl16_log.txt
:wait
timeout /t 600 /nobreak >nul
findstr /r /c:" END$" wg_rl16_log.txt >nul 2>&1 || goto :wait
:run
call wg_test.bat WG-RL-09 0-2 3
>>wg_rl17_log.txt echo %date% %time% WG-RL-09 tuning rc=%errorlevel%
call wg_test.bat WG-RL-09 10-14 3
>>wg_rl17_log.txt echo %date% %time% WG-RL-09 report rc=%errorlevel%
>>wg_rl17_log.txt echo %date% %time% END
