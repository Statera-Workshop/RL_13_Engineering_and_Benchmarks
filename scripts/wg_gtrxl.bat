@echo off
rem ======================================================================
rem  wg_gtrxl.bat   rl20: GTrXL (L07, WG-RL-10) learning check, then WG-RL-10 v1.4
rem    1. wait until wg_cql09.bat has written END
rem    2. install rl20 (wg_install.bat rl20)
rem    3. learning check L07 on CartPole and MountainCar without velocity (seed 1, 25% budget)
rem    4. publish WG-RL-10 v1.4 (report results + L07 learning check) and WG-RL-13 v1.7
rem  Extract only this file first:  tar -xf rl20.zip wg_gtrxl.bat
rem  Log: wg_gtrxl_log.txt (END = finished)
rem ======================================================================
setlocal
set BASE=D:\Reinforcement_Learning
cd /d "%BASE%"
>>wg_gtrxl_log.txt echo %date% %time% START
if not exist wg_cql09_log.txt goto :inst
findstr /r /c:" END$" wg_cql09_log.txt >nul 2>&1 && goto :inst
>>wg_gtrxl_log.txt echo %date% %time% waiting for END in wg_cql09_log.txt
:wait
timeout /t 600 /nobreak >nul
findstr /r /c:" END$" wg_cql09_log.txt >nul 2>&1 || goto :wait
:inst
call wg_install.bat rl20
if errorlevel 1 (>>wg_gtrxl_log.txt echo %date% %time% install FAILED & goto :eof)
>>wg_gtrxl_log.txt echo %date% %time% rl20 installed
call wg_check.bat WG-RL-10 L07 2
>>wg_gtrxl_log.txt echo %date% %time% WG-RL-10 learning check rc=%errorlevel%
call wg_publish.bat WG-RL-10 v1.4 report
>>wg_gtrxl_log.txt echo %date% %time% WG-RL-10 publish rc=%errorlevel%
call wg_publish.bat WG-RL-13 v1.7
>>wg_gtrxl_log.txt echo %date% %time% WG-RL-13 publish rc=%errorlevel%
>>wg_gtrxl_log.txt echo %date% %time% END
