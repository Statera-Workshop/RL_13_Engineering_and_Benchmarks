@echo off
rem ======================================================================
rem  wg_fix.bat   rl32: PILCO fix (W14, WG-RL-06) + catalog update (15 new planned models, decision 28 of PAI-SG v1.4)
rem    PILCO InvertedPendulum failed on seeds 0, 1, 10, 12 (GP Cholesky error once the pendulum was balanced).
rem    The fixed file changes both PILCO files, so every PILCO run (check, 0-2, 10-14; InvertedPendulum and
rem    MountainCarContinuous) is removed and run again. Other runs are kept (finished runs are skipped).
rem    1. wait until the LAST line of wg_rest_log.txt (rl31) is END
rem    2. install rl32 (wg_install.bat rl32)
rem    3. remove the old PILCO runs and their queue marks
rem    4. learning check W14 -> formal tuning (0-2) and report (10-14) -> RL_06 tag rl32-report, WG-RL-13 v2.9
rem  Extract only this file first:  tar -xf rl32.zip wg_fix.bat
rem  Log: wg_fix_log.txt (END = finished). Restart is safe (step 3 runs only once, see the .pilco_reset mark).
rem ======================================================================
setlocal
set BASE=D:\Reinforcement_Learning
set WS=%BASE%\RL_WG
set R=%WS%\WG-RL-06_World_Models_and_Dreamer
set Q=%WS%\WG-RL-13_Engineering_and_Benchmarks\queues
cd /d "%BASE%"
>>wg_fix_log.txt echo %date% %time% START
call :lastend wg_rest_log.txt && goto :inst
>>wg_fix_log.txt echo %date% %time% waiting for END as the last line of wg_rest_log.txt
:wait
timeout /t 600 /nobreak >nul
call :lastend wg_rest_log.txt || goto :wait
:inst
call wg_install.bat rl32
if errorlevel 1 (>>wg_fix_log.txt echo %date% %time% install FAILED & goto :eof)
>>wg_fix_log.txt echo %date% %time% rl32 installed
if exist "%R%\.pilco_reset" goto :check
for /d %%D in ("%R%\runs\PILCO_*") do rd /s /q "%%D"
for /d %%D in ("%R%\runs\_check\PILCO_*") do rd /s /q "%%D"
del /q "%Q%\WG-RL-06_check_state\*W14_PILCO*" 2>nul
del /q "%Q%\WG-RL-06_World_Models_and_Dreamer_s0-2_state\*W14_PILCO*" 2>nul
del /q "%Q%\WG-RL-06_World_Models_and_Dreamer_s10-14_state\*W14_PILCO*" 2>nul
echo reset>"%R%\.pilco_reset"
>>wg_fix_log.txt echo %date% %time% old PILCO runs removed
:check
call wg_check.bat WG-RL-06 W14 2
>>wg_fix_log.txt echo %date% %time% WG-RL-06 learning check W14 rc=%errorlevel%
call wg_test.bat WG-RL-06 0-2 3
call wg_test.bat WG-RL-06 10-14 3
>>wg_fix_log.txt echo %date% %time% WG-RL-06 tuning+report rc=%errorlevel%
call wg_publish.bat WG-RL-06 rl32-report report
>>wg_fix_log.txt echo %date% %time% WG-RL-06 publish rc=%errorlevel%
call wg_publish.bat WG-RL-13 v2.9
>>wg_fix_log.txt echo %date% %time% WG-RL-13 publish rc=%errorlevel%
>>wg_fix_log.txt echo %date% %time% END
goto :eof

:lastend
rem errorlevel 0 when the file is missing or its last non-empty line ends with " END"
if not exist "%~1" exit /b 0
set "LAST="
for /f "usebackq delims=" %%L in ("%~1") do set "LAST=%%L"
echo(%LAST%| findstr /r /c:" END$" >nul && exit /b 0
exit /b 1
