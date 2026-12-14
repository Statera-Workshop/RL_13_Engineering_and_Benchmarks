@echo off
rem ======================================================================
rem  wg_cql09.bat   rl19: CQL HalfCheetah alpha_cql 5.0 -> 0.5 (rl15 sweep), then WG-RL-09 v1.2
rem    1. wait until wg_light09.bat has written END (WG-RL-09 v1.1 published)
rem    2. install rl19 (wg_install.bat rl19)
rem    3. remove the old CQL HalfCheetah report runs (seeds 10-14) and their queue marks
rem    4. WG-RL-09 report seeds 10-14: only CQL HalfCheetah runs again (about 5 hours)
rem    5. publish WG-RL-09 v1.2 and WG-RL-13 v1.6
rem  Extract only this file first:  tar -xf rl19.zip wg_cql09.bat
rem  Log: wg_cql09_log.txt (END = finished)
rem ======================================================================
setlocal
set BASE=D:\Reinforcement_Learning
set R=%BASE%\RL_WG\WG-RL-09_Offline_RL
set Q=%BASE%\RL_WG\WG-RL-13_Engineering_and_Benchmarks\queues\WG-RL-09_Offline_RL_s10-14_state
cd /d "%BASE%"
>>wg_cql09_log.txt echo %date% %time% START
if not exist wg_light09_log.txt goto :inst
findstr /r /c:" END$" wg_light09_log.txt >nul 2>&1 && goto :inst
>>wg_cql09_log.txt echo %date% %time% waiting for END in wg_light09_log.txt
:wait
timeout /t 600 /nobreak >nul
findstr /r /c:" END$" wg_light09_log.txt >nul 2>&1 || goto :wait
:inst
call wg_install.bat rl19
if errorlevel 1 (>>wg_cql09_log.txt echo %date% %time% install FAILED & goto :eof)
>>wg_cql09_log.txt echo %date% %time% rl19 installed
for %%S in (10 11 12 13 14) do (
  del /q "%Q%\HalfCheetah_J03_CQL_s%%S.done" 2>nul
  del /q "%Q%\HalfCheetah_J03_CQL_s%%S.fail" 2>nul
  if exist "%R%\runs\CQL_HalfCheetah\seed%%S" rmdir /s /q "%R%\runs\CQL_HalfCheetah\seed%%S"
)
call wg_test.bat WG-RL-09 10-14 3
>>wg_cql09_log.txt echo %date% %time% WG-RL-09 report (CQL HalfCheetah) rc=%errorlevel%
call wg_publish.bat WG-RL-09 v1.2 report
>>wg_cql09_log.txt echo %date% %time% WG-RL-09 publish rc=%errorlevel%
call wg_publish.bat WG-RL-13 v1.6
>>wg_cql09_log.txt echo %date% %time% WG-RL-13 publish rc=%errorlevel%
>>wg_cql09_log.txt echo %date% %time% END
