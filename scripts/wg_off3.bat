@echo off
rem ======================================================================
rem  wg_off3.bat   rl33: offline RL without a model, 3 models, 6 files
rem    J10 TD3+BC, J11 AWAC (offline phase), J12 BEAR -> WG-RL-09 (MountainCarContinuous, HalfCheetah)
rem    1. wait until the LAST line of wg_fix_log.txt (rl32) is END
rem    2. install rl33 (wg_install.bat rl33)
rem    3. learning check (seed 1, 25% budget) -> tag rl33-check on RL_09
rem    4. formal tuning (0-2) and report (10-14) (finished runs are skipped) -> tag rl33-report, WG-RL-13 v3.0
rem  Extract only this file first:  tar -xf rl33.zip wg_off3.bat
rem  Log: wg_off3_log.txt (END = finished). Restart is safe.
rem ======================================================================
setlocal
set BASE=D:\Reinforcement_Learning
cd /d "%BASE%"
>>wg_off3_log.txt echo %date% %time% START
call :lastend wg_fix_log.txt && goto :inst
>>wg_off3_log.txt echo %date% %time% waiting for END as the last line of wg_fix_log.txt
:wait
timeout /t 600 /nobreak >nul
call :lastend wg_fix_log.txt || goto :wait
:inst
call wg_install.bat rl33
if errorlevel 1 (>>wg_off3_log.txt echo %date% %time% install FAILED & goto :eof)
>>wg_off3_log.txt echo %date% %time% rl33 installed
call wg_check.bat WG-RL-09 J10+J11+J12 3
>>wg_off3_log.txt echo %date% %time% WG-RL-09 learning check J10-J12 rc=%errorlevel%
call wg_publish.bat WG-RL-09 rl33-check report
>>wg_off3_log.txt echo %date% %time% WG-RL-09 publish rc=%errorlevel%
call wg_test.bat WG-RL-09 0-2 3
call wg_test.bat WG-RL-09 10-14 3
>>wg_off3_log.txt echo %date% %time% WG-RL-09 tuning+report rc=%errorlevel%
call wg_publish.bat WG-RL-09 rl33-report report
>>wg_off3_log.txt echo %date% %time% WG-RL-09 publish rc=%errorlevel%
call wg_publish.bat WG-RL-13 v3.0
>>wg_off3_log.txt echo %date% %time% WG-RL-13 publish rc=%errorlevel%
>>wg_off3_log.txt echo %date% %time% END
goto :eof

:lastend
rem errorlevel 0 when the file is missing or its last non-empty line ends with " END"
if not exist "%~1" exit /b 0
set "LAST="
for /f "usebackq delims=" %%L in ("%~1") do set "LAST=%%L"
echo(%LAST%| findstr /r /c:" END$" >nul && exit /b 0
exit /b 1
