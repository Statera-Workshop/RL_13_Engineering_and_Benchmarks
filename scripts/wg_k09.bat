@echo off
rem ======================================================================
rem  wg_k09.bat   rl21: WG-RL-09 batch-2 learning check again (rl18 passed the IDs with
rem  commas, which cmd splits, so no run started), then WG-RL-09 v1.3
rem    learning check K01-K07: seed 1, 25% budget, 14 runs, 3 at a time (about 4-6 hours)
rem  Log: wg_k09_log.txt (END = finished)
rem ======================================================================
setlocal
set BASE=D:\Reinforcement_Learning
cd /d "%BASE%"
>>wg_k09_log.txt echo %date% %time% START
call wg_check.bat WG-RL-09 K 3
>>wg_k09_log.txt echo %date% %time% WG-RL-09 learning check rc=%errorlevel%
call wg_publish.bat WG-RL-09 v1.3 report
>>wg_k09_log.txt echo %date% %time% WG-RL-09 publish rc=%errorlevel%
call wg_publish.bat WG-RL-13 v1.8
>>wg_k09_log.txt echo %date% %time% WG-RL-13 publish rc=%errorlevel%
>>wg_k09_log.txt echo %date% %time% END
