@echo off
rem ======================================================================
rem  wg_week09.bat   rl21: unattended work until Thursday and later (about 3 days)
rem    1. WG-RL-09 batch-2 learning check (K files) -> WG-RL-09 v1.3, WG-RL-13 v1.8
rem    2. WG-RL-10 formal tuning (0-2) and report (10-14): only GTrXL runs -> WG-RL-10 v1.5
rem    3. WG-RL-09 formal tuning (0-2) and report (10-14): only the K files run -> WG-RL-09 v1.4
rem  Finished runs are skipped when restarted. Log: wg_week09_log.txt (END = finished)
rem ======================================================================
setlocal
set BASE=D:\Reinforcement_Learning
cd /d "%BASE%"
>>wg_week09_log.txt echo %date% %time% START
call wg_k09.bat
>>wg_week09_log.txt echo %date% %time% step 1 learning check and v1.3 done (see wg_k09_log.txt)
call wg_test.bat WG-RL-10 0-2 3
>>wg_week09_log.txt echo %date% %time% WG-RL-10 tuning (GTrXL) rc=%errorlevel%
call wg_test.bat WG-RL-10 10-14 3
>>wg_week09_log.txt echo %date% %time% WG-RL-10 report (GTrXL) rc=%errorlevel%
call wg_publish.bat WG-RL-10 v1.5 report
>>wg_week09_log.txt echo %date% %time% WG-RL-10 publish rc=%errorlevel%
call wg_test.bat WG-RL-09 0-2 3
>>wg_week09_log.txt echo %date% %time% WG-RL-09 tuning (K files) rc=%errorlevel%
call wg_test.bat WG-RL-09 10-14 3
>>wg_week09_log.txt echo %date% %time% WG-RL-09 report (K files) rc=%errorlevel%
call wg_publish.bat WG-RL-09 v1.4 report
>>wg_week09_log.txt echo %date% %time% WG-RL-09 publish rc=%errorlevel%
>>wg_week09_log.txt echo %date% %time% END
