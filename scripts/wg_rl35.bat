@echo off
rem ======================================================================
rem  wg_rl35.bat   rl35: track V policy search (4 models, 8 files, CPU) + catalog track X (continual RL, planned)
rem    V01 REPS, V02 PoWER, V03 PI2, V04 GP-BO -> WG-RL-04 (InvertedPendulum, MountainCarContinuous)
rem    1. wait until the LAST line of wg_safe_log.txt (rl34) is END
rem    2. install rl35 (wg_install.bat rl35)
rem    3. learning check -> tag rl35-check on RL_04
rem    4. tuning (0-2) and report (10-14) (finished runs are skipped) -> rl35-report, RL_12 README (track X planned), WG-RL-13 v3.3
rem  Extract only this file first:  tar -xf rl35.zip wg_rl35.bat
rem  Log: wg_rl35_log.txt (END = finished). Restart is safe.
rem ======================================================================
setlocal
set BASE=D:\Reinforcement_Learning
cd /d "%BASE%"
>>wg_rl35_log.txt echo %date% %time% START
call :lastend wg_safe_log.txt && goto :inst
>>wg_rl35_log.txt echo %date% %time% waiting for END as the last line of wg_safe_log.txt
:wait
timeout /t 600 /nobreak >nul
call :lastend wg_safe_log.txt || goto :wait
:inst
call wg_install.bat rl35
if errorlevel 1 (>>wg_rl35_log.txt echo %date% %time% install FAILED & goto :eof)
>>wg_rl35_log.txt echo %date% %time% rl35 installed
call wg_check.bat WG-RL-04 V01+V02+V03+V04 3
>>wg_rl35_log.txt echo %date% %time% WG-RL-04 learning check V01-V04 rc=%errorlevel%
call wg_publish.bat WG-RL-04 rl35-check report
>>wg_rl35_log.txt echo %date% %time% WG-RL-04 publish rc=%errorlevel%
call wg_test.bat WG-RL-04 0-2 3
call wg_test.bat WG-RL-04 10-14 3
>>wg_rl35_log.txt echo %date% %time% WG-RL-04 tuning+report rc=%errorlevel%
call wg_publish.bat WG-RL-04 rl35-report report
>>wg_rl35_log.txt echo %date% %time% WG-RL-04 publish rc=%errorlevel%
call wg_publish.bat WG-RL-12 rl35-catalog report
>>wg_rl35_log.txt echo %date% %time% WG-RL-12 publish rc=%errorlevel%
call wg_publish.bat WG-RL-13 v3.3
>>wg_rl35_log.txt echo %date% %time% WG-RL-13 publish rc=%errorlevel%
>>wg_rl35_log.txt echo %date% %time% END
goto :eof

:lastend
rem errorlevel 0 when the file is missing or its last non-empty line ends with " END"
if not exist "%~1" exit /b 0
set "LAST="
for /f "usebackq delims=" %%L in ("%~1") do set "LAST=%%L"
echo(%LAST%| findstr /r /c:" END$" >nul && exit /b 0
exit /b 1
