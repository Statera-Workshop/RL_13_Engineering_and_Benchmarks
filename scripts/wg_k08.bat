@echo off
rem ======================================================================
rem  wg_k08.bat   rl22: K08 LQR-FLM (last WG-RL-09 model), then WG-RL-09 formal runs
rem    1. wait until wg_week09.bat has written END (it has, unless it is still running)
rem    2. install rl22 (wg_install.bat rl22)
rem    3. GitHub repository names: origin vs actual name (nothing is changed)
rem    4. learning check K08 on InvertedPendulum and MountainCarContinuous
rem       (seed 1, 25% budget, CPU numpy, about 10 minutes) -> WG-RL-09 v1.5
rem    5. WG-RL-09 formal tuning (0-2) and report (10-14): only the K08 files run
rem       (about 1 hour) -> WG-RL-09 v1.6, WG-RL-13 v1.9
rem  Extract only this file first:  tar -xf rl22.zip wg_k08.bat
rem  Log: wg_k08_log.txt (END = finished)
rem ======================================================================
setlocal
set BASE=D:\Reinforcement_Learning
cd /d "%BASE%"
>>wg_k08_log.txt echo %date% %time% START
if not exist wg_week09_log.txt goto :inst
findstr /r /c:" END$" wg_week09_log.txt >nul 2>&1 && goto :inst
>>wg_k08_log.txt echo %date% %time% waiting for END in wg_week09_log.txt
:wait
timeout /t 600 /nobreak >nul
findstr /r /c:" END$" wg_week09_log.txt >nul 2>&1 || goto :wait
:inst
call wg_install.bat rl22
if errorlevel 1 (>>wg_k08_log.txt echo %date% %time% install FAILED & goto :eof)
>>wg_k08_log.txt echo %date% %time% rl22 installed
python "%BASE%\RL_WG\WG-RL-13_Engineering_and_Benchmarks\tools\repo_names.py" "%BASE%\RL_WG" >>wg_k08_log.txt 2>&1
call wg_check.bat WG-RL-09 K08 2
>>wg_k08_log.txt echo %date% %time% WG-RL-09 learning check K08 rc=%errorlevel%
call wg_publish.bat WG-RL-09 v1.5 report
>>wg_k08_log.txt echo %date% %time% WG-RL-09 publish v1.5 rc=%errorlevel%
call wg_test.bat WG-RL-09 0-2 3
>>wg_k08_log.txt echo %date% %time% WG-RL-09 tuning (K08) rc=%errorlevel%
call wg_test.bat WG-RL-09 10-14 3
>>wg_k08_log.txt echo %date% %time% WG-RL-09 report (K08) rc=%errorlevel%
call wg_publish.bat WG-RL-09 v1.6 report
>>wg_k08_log.txt echo %date% %time% WG-RL-09 publish v1.6 rc=%errorlevel%
call wg_publish.bat WG-RL-13 v1.9
>>wg_k08_log.txt echo %date% %time% WG-RL-13 publish rc=%errorlevel%
>>wg_k08_log.txt echo %date% %time% END
