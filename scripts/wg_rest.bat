@echo off
rem ======================================================================
rem  wg_rest.bat   rl31: rest of the PAI-SG A group, 5 models, 9 files
rem    L09 Trajectory Transformer, L10 Diffuser, L11 Decision Diffuser -> WG-RL-10 (offline, MountainCarContinuous, HalfCheetah)
rem    F21 Residual RL -> WG-RL-05 (InvertedPendulum, HalfCheetah)
rem    P13 Online Policy Adaptation (RMA) -> WG-RL-12 (MountainCarContinuous with varying engine power)
rem    1. wait until the LAST line of wg_wm3_log.txt (rl30) is END
rem    2. install rl31 (wg_install.bat rl31)
rem    3. learning checks (seed 1, 25% budget) -> tag rl31-check on RL_10, RL_05, RL_12
rem    4. formal tuning (0-2) and report (10-14) per repository (finished runs are skipped) -> tag rl31-report, WG-RL-13 v2.8
rem  Extract only this file first:  tar -xf rl31.zip wg_rest.bat
rem  Log: wg_rest_log.txt (END = finished). Restart is safe.
rem ======================================================================
setlocal
set BASE=D:\Reinforcement_Learning
cd /d "%BASE%"
>>wg_rest_log.txt echo %date% %time% START
call :lastend wg_wm3_log.txt && goto :inst
>>wg_rest_log.txt echo %date% %time% waiting for END as the last line of wg_wm3_log.txt
:wait
timeout /t 600 /nobreak >nul
call :lastend wg_wm3_log.txt || goto :wait
:inst
call wg_install.bat rl31
if errorlevel 1 (>>wg_rest_log.txt echo %date% %time% install FAILED & goto :eof)
>>wg_rest_log.txt echo %date% %time% rl31 installed
call wg_check.bat WG-RL-10 L09+L10+L11 3
>>wg_rest_log.txt echo %date% %time% WG-RL-10 learning check L09-L11 rc=%errorlevel%
call wg_publish.bat WG-RL-10 rl31-check report
>>wg_rest_log.txt echo %date% %time% WG-RL-10 publish rc=%errorlevel%
call wg_check.bat WG-RL-05 F21 2
>>wg_rest_log.txt echo %date% %time% WG-RL-05 learning check F21 rc=%errorlevel%
call wg_publish.bat WG-RL-05 rl31-check report
>>wg_rest_log.txt echo %date% %time% WG-RL-05 publish rc=%errorlevel%
call wg_check.bat WG-RL-12 P13 1
>>wg_rest_log.txt echo %date% %time% WG-RL-12 learning check P13 rc=%errorlevel%
call wg_publish.bat WG-RL-12 rl31-check report
>>wg_rest_log.txt echo %date% %time% WG-RL-12 publish rc=%errorlevel%
call wg_test.bat WG-RL-10 0-2 3
call wg_test.bat WG-RL-10 10-14 3
>>wg_rest_log.txt echo %date% %time% WG-RL-10 tuning+report rc=%errorlevel%
call wg_publish.bat WG-RL-10 rl31-report report
>>wg_rest_log.txt echo %date% %time% WG-RL-10 publish rc=%errorlevel%
call wg_test.bat WG-RL-05 0-2 3
call wg_test.bat WG-RL-05 10-14 3
>>wg_rest_log.txt echo %date% %time% WG-RL-05 tuning+report rc=%errorlevel%
call wg_publish.bat WG-RL-05 rl31-report report
>>wg_rest_log.txt echo %date% %time% WG-RL-05 publish rc=%errorlevel%
call wg_test.bat WG-RL-12 0-2 3
call wg_test.bat WG-RL-12 10-14 3
>>wg_rest_log.txt echo %date% %time% WG-RL-12 tuning+report rc=%errorlevel%
call wg_publish.bat WG-RL-12 rl31-report report
>>wg_rest_log.txt echo %date% %time% WG-RL-12 publish rc=%errorlevel%
call wg_publish.bat WG-RL-13 v2.8
>>wg_rest_log.txt echo %date% %time% WG-RL-13 publish rc=%errorlevel%
>>wg_rest_log.txt echo %date% %time% END
goto :eof

:lastend
rem errorlevel 0 when the file is missing or its last non-empty line ends with " END"
if not exist "%~1" exit /b 0
set "LAST="
for /f "usebackq delims=" %%L in ("%~1") do set "LAST=%%L"
echo(%LAST%| findstr /r /c:" END$" >nul && exit /b 0
exit /b 1
