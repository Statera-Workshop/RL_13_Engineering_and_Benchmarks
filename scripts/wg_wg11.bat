@echo off
rem ======================================================================
rem  wg_wg11.bat   rl25: WG-RL-11 distributed (10 models, 19 files) + A3C (WG-RL-04) + MuZero (WG-RL-06)
rem    1. wait until wg_wg07.bat (rl24) has written END
rem    2. install rl25 (wg_install.bat rl25)
rem    3. learning checks: WG-RL-11 all, WG-RL-04 F04, WG-RL-06 M08 (seed 1, 25% budget, 3 jobs)
rem       -> RL_11_Distributed_and_Scale v1.0 (first publish), RL_04 tag rl25-check, RL_06 v1.2
rem    4. formal tuning (0-2) and report (10-14) for the three repositories (finished runs are skipped)
rem       -> RL_11 v1.1, RL_04 tag rl25-report, RL_06 v1.3, WG-RL-13 v2.2
rem  Distributed algorithms are reproduced in one process (actors stepped in turn).
rem  Extract only this file first:  tar -xf rl25.zip wg_wg11.bat
rem  Log: wg_wg11_log.txt (END = finished). Restart is safe.
rem ======================================================================
setlocal
set BASE=D:\Reinforcement_Learning
cd /d "%BASE%"
>>wg_wg11_log.txt echo %date% %time% START
if not exist wg_wg07_log.txt goto :inst
findstr /r /c:" END$" wg_wg07_log.txt >nul 2>&1 && goto :inst
>>wg_wg11_log.txt echo %date% %time% waiting for END in wg_wg07_log.txt
:wait
timeout /t 600 /nobreak >nul
findstr /r /c:" END$" wg_wg07_log.txt >nul 2>&1 || goto :wait
:inst
call wg_install.bat rl25
if errorlevel 1 (>>wg_wg11_log.txt echo %date% %time% install FAILED & goto :eof)
>>wg_wg11_log.txt echo %date% %time% rl25 installed
call wg_check.bat WG-RL-11 all 3
>>wg_wg11_log.txt echo %date% %time% WG-RL-11 learning check rc=%errorlevel%
call wg_publish.bat WG-RL-11 v1.0 smoke
>>wg_wg11_log.txt echo %date% %time% WG-RL-11 publish v1.0 rc=%errorlevel%
call wg_check.bat WG-RL-04 F04 3
>>wg_wg11_log.txt echo %date% %time% WG-RL-04 learning check F04 rc=%errorlevel%
call wg_publish.bat WG-RL-04 rl25-check report
>>wg_wg11_log.txt echo %date% %time% WG-RL-04 publish rc=%errorlevel%
call wg_check.bat WG-RL-06 M08 3
>>wg_wg11_log.txt echo %date% %time% WG-RL-06 learning check M08 rc=%errorlevel%
call wg_publish.bat WG-RL-06 v1.2 report
>>wg_wg11_log.txt echo %date% %time% WG-RL-06 publish v1.2 rc=%errorlevel%
call wg_test.bat WG-RL-11 0-2 3
>>wg_wg11_log.txt echo %date% %time% WG-RL-11 tuning rc=%errorlevel%
call wg_test.bat WG-RL-11 10-14 3
>>wg_wg11_log.txt echo %date% %time% WG-RL-11 report rc=%errorlevel%
call wg_publish.bat WG-RL-11 v1.1 report
>>wg_wg11_log.txt echo %date% %time% WG-RL-11 publish v1.1 rc=%errorlevel%
call wg_test.bat WG-RL-04 0-2 3
call wg_test.bat WG-RL-04 10-14 3
>>wg_wg11_log.txt echo %date% %time% WG-RL-04 tuning+report rc=%errorlevel%
call wg_publish.bat WG-RL-04 rl25-report report
>>wg_wg11_log.txt echo %date% %time% WG-RL-04 publish rc=%errorlevel%
call wg_test.bat WG-RL-06 0-2 3
call wg_test.bat WG-RL-06 10-14 3
>>wg_wg11_log.txt echo %date% %time% WG-RL-06 tuning+report rc=%errorlevel%
call wg_publish.bat WG-RL-06 v1.3 report
>>wg_wg11_log.txt echo %date% %time% WG-RL-06 publish v1.3 rc=%errorlevel%
call wg_publish.bat WG-RL-13 v2.2
>>wg_wg11_log.txt echo %date% %time% WG-RL-13 publish rc=%errorlevel%
>>wg_wg11_log.txt echo %date% %time% END
