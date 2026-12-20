@echo off
rem ======================================================================
rem  wg_wg12.bat   rl26: WG-RL-12 meta / hierarchical (8 models, 9 files)
rem                + GCIL, EAIRL (WG-RL-08) + POMCP (WG-RL-10)
rem    1. wait until wg_wg11.bat (rl25) has written END
rem    2. install rl26 (wg_install.bat rl26)
rem    3. learning checks: WG-RL-12 all, WG-RL-08 H10+H18, WG-RL-10 L08 (seed 1, 25% budget, 3 jobs)
rem       -> RL_12_Meta_and_Hierarchical v1.0 (first publish), RL_08 and RL_10 tag rl26-check
rem    4. formal tuning (0-2) and report (10-14) for the three repositories (finished runs are skipped)
rem       -> RL_12 v1.1, RL_08 and RL_10 tag rl26-report, WG-RL-13 v2.3
rem  Extract only this file first:  tar -xf rl26.zip wg_wg12.bat
rem  Log: wg_wg12_log.txt (END = finished). Restart is safe.
rem ======================================================================
setlocal
set BASE=D:\Reinforcement_Learning
cd /d "%BASE%"
>>wg_wg12_log.txt echo %date% %time% START
if not exist wg_wg11_log.txt goto :inst
findstr /r /c:" END$" wg_wg11_log.txt >nul 2>&1 && goto :inst
>>wg_wg12_log.txt echo %date% %time% waiting for END in wg_wg11_log.txt
:wait
timeout /t 600 /nobreak >nul
findstr /r /c:" END$" wg_wg11_log.txt >nul 2>&1 || goto :wait
:inst
call wg_install.bat rl26
if errorlevel 1 (>>wg_wg12_log.txt echo %date% %time% install FAILED & goto :eof)
>>wg_wg12_log.txt echo %date% %time% rl26 installed
call wg_check.bat WG-RL-12 all 3
>>wg_wg12_log.txt echo %date% %time% WG-RL-12 learning check rc=%errorlevel%
call wg_publish.bat WG-RL-12 v1.0 smoke
>>wg_wg12_log.txt echo %date% %time% WG-RL-12 publish v1.0 rc=%errorlevel%
call wg_check.bat WG-RL-08 H10+H18 3
>>wg_wg12_log.txt echo %date% %time% WG-RL-08 learning check rc=%errorlevel%
call wg_publish.bat WG-RL-08 rl26-check report
>>wg_wg12_log.txt echo %date% %time% WG-RL-08 publish rc=%errorlevel%
call wg_check.bat WG-RL-10 L08 3
>>wg_wg12_log.txt echo %date% %time% WG-RL-10 learning check rc=%errorlevel%
call wg_publish.bat WG-RL-10 rl26-check report
>>wg_wg12_log.txt echo %date% %time% WG-RL-10 publish rc=%errorlevel%
call wg_test.bat WG-RL-12 0-2 3
call wg_test.bat WG-RL-12 10-14 3
>>wg_wg12_log.txt echo %date% %time% WG-RL-12 tuning+report rc=%errorlevel%
call wg_publish.bat WG-RL-12 v1.1 report
>>wg_wg12_log.txt echo %date% %time% WG-RL-12 publish v1.1 rc=%errorlevel%
call wg_test.bat WG-RL-08 0-2 3
call wg_test.bat WG-RL-08 10-14 3
>>wg_wg12_log.txt echo %date% %time% WG-RL-08 tuning+report rc=%errorlevel%
call wg_publish.bat WG-RL-08 rl26-report report
>>wg_wg12_log.txt echo %date% %time% WG-RL-08 publish rc=%errorlevel%
call wg_test.bat WG-RL-10 0-2 3
call wg_test.bat WG-RL-10 10-14 3
>>wg_wg12_log.txt echo %date% %time% WG-RL-10 tuning+report rc=%errorlevel%
call wg_publish.bat WG-RL-10 rl26-report report
>>wg_wg12_log.txt echo %date% %time% WG-RL-10 publish rc=%errorlevel%
call wg_publish.bat WG-RL-13 v2.3
>>wg_wg12_log.txt echo %date% %time% WG-RL-13 publish rc=%errorlevel%
>>wg_wg12_log.txt echo %date% %time% END
