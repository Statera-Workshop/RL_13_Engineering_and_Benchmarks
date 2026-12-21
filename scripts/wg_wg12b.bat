@echo off
rem ======================================================================
rem  wg_wg12b.bat   rl27: MAMBA (P04) and MACAW (P05), WG-RL-12, MountainCarContinuous with varying engine power
rem    1. wait until wg_wg12.bat (rl26) has written END
rem    2. install rl27 (wg_install.bat rl27)
rem    3. learning check P04+P05 (seed 1, 25% budget, 2 jobs) -> RL_12 v1.2
rem    4. formal tuning (0-2) and report (10-14): only the two new files run -> RL_12 v1.3, WG-RL-13 v2.4
rem  Extract only this file first:  tar -xf rl27.zip wg_wg12b.bat
rem  Log: wg_wg12b_log.txt (END = finished). Restart is safe.
rem ======================================================================
setlocal
set BASE=D:\Reinforcement_Learning
cd /d "%BASE%"
>>wg_wg12b_log.txt echo %date% %time% START
if not exist wg_wg12_log.txt goto :inst
findstr /r /c:" END$" wg_wg12_log.txt >nul 2>&1 && goto :inst
>>wg_wg12b_log.txt echo %date% %time% waiting for END in wg_wg12_log.txt
:wait
timeout /t 600 /nobreak >nul
findstr /r /c:" END$" wg_wg12_log.txt >nul 2>&1 || goto :wait
:inst
call wg_install.bat rl27
if errorlevel 1 (>>wg_wg12b_log.txt echo %date% %time% install FAILED & goto :eof)
>>wg_wg12b_log.txt echo %date% %time% rl27 installed
call wg_check.bat WG-RL-12 P04+P05 2
>>wg_wg12b_log.txt echo %date% %time% WG-RL-12 learning check P04+P05 rc=%errorlevel%
call wg_publish.bat WG-RL-12 v1.2 report
>>wg_wg12b_log.txt echo %date% %time% WG-RL-12 publish v1.2 rc=%errorlevel%
call wg_test.bat WG-RL-12 0-2 3
call wg_test.bat WG-RL-12 10-14 3
>>wg_wg12b_log.txt echo %date% %time% WG-RL-12 tuning+report rc=%errorlevel%
call wg_publish.bat WG-RL-12 v1.3 report
>>wg_wg12b_log.txt echo %date% %time% WG-RL-12 publish v1.3 rc=%errorlevel%
call wg_publish.bat WG-RL-13 v2.4
>>wg_wg12b_log.txt echo %date% %time% WG-RL-13 publish rc=%errorlevel%
>>wg_wg12b_log.txt echo %date% %time% END
