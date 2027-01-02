@echo off
rem ======================================================================
rem  wg_rl37.bat   rl37 (v2): GP-BO fix (V04, WG-RL-04) + Lagrangian SAC fix (U03, WG-RL-05) + offline-to-online J13 RLPD, J14 Cal-QL, J15 HIL-SERL (WG-RL-09, 6 files)
rem    U03 fix: multiplier step 0.01 -> 0.1 on (J_c - d)/d, actor loss no longer divided by (1 + lambda).
rem             Old U03 runs (check, 0-2, 10-14) are deleted once (.lagsac_reset) and run again.
rem    V04 fix: GP data capped at 200 points and 400 evaluations (rl35 GP-BO ran for hours: n^3 cost). Old V04 runs reset once (.gpbo_reset).
rem    1. wait until the LAST line of wg_rl36_log.txt (rl36) is END
rem    2. install rl37 (wg_install.bat rl37)
rem    3. learning checks -> RL_05 rl37-check, RL_09 rl37-check
rem    4. tuning (0-2) and report (10-14) -> rl37-report on RL_05 and RL_09, WG-RL-13 v3.6
rem  Extract only this file first:  tar -xf rl37.zip wg_rl37.bat
rem  Log: wg_rl37_log.txt (END = finished). Restart is safe.
rem ======================================================================
setlocal
set BASE=D:\Reinforcement_Learning
set WS=%BASE%\RL_WG
set R=%WS%\WG-RL-05_Continuous_Control
set R4=%WS%\WG-RL-04_Policy_Gradient_and_PPO
set Q=%WS%\WG-RL-13_Engineering_and_Benchmarks\queues
cd /d "%BASE%"
>>wg_rl37_log.txt echo %date% %time% START
call :lastend wg_rl36_log.txt && goto :inst
>>wg_rl37_log.txt echo %date% %time% waiting for END as the last line of wg_rl36_log.txt
:wait
timeout /t 600 /nobreak >nul
call :lastend wg_rl36_log.txt || goto :wait
:inst
call wg_install.bat rl37
if errorlevel 1 (>>wg_rl37_log.txt echo %date% %time% install FAILED & goto :eof)
>>wg_rl37_log.txt echo %date% %time% rl37 installed
if exist "%R%\.lagsac_reset" goto :check
for /d %%D in ("%R%\runs\Lagrangian_SAC_*") do rd /s /q "%%D"
for /d %%D in ("%R%\runs\_check\Lagrangian_SAC_*") do rd /s /q "%%D"
del /q "%Q%\WG-RL-05_check_state\*U03_Lagrangian_SAC*" 2>nul
del /q "%Q%\WG-RL-05_Continuous_Control_s0-2_state\*U03_Lagrangian_SAC*" 2>nul
del /q "%Q%\WG-RL-05_Continuous_Control_s10-14_state\*U03_Lagrangian_SAC*" 2>nul
echo reset>"%R%\.lagsac_reset"
>>wg_rl37_log.txt echo %date% %time% old Lagrangian SAC runs removed
:check
if exist "%R4%\.gpbo_reset" goto :check2
for /d %%D in ("%R4%\runs\GP_BO_*") do rd /s /q "%%D"
for /d %%D in ("%R4%\runs\_check\GP_BO_*") do rd /s /q "%%D"
del /q "%Q%\WG-RL-04_check_state\*V04_GP_BO*" 2>nul
del /q "%Q%\WG-RL-04_Policy_Gradient_and_PPO_s0-2_state\*V04_GP_BO*" 2>nul
del /q "%Q%\WG-RL-04_Policy_Gradient_and_PPO_s10-14_state\*V04_GP_BO*" 2>nul
echo reset>"%R4%\.gpbo_reset"
>>wg_rl37_log.txt echo %date% %time% old GP-BO runs removed
:check2
call wg_check.bat WG-RL-04 V04 2
>>wg_rl37_log.txt echo %date% %time% WG-RL-04 learning check V04 rc=%errorlevel%
call wg_test.bat WG-RL-04 0-2 3
call wg_test.bat WG-RL-04 10-14 3
>>wg_rl37_log.txt echo %date% %time% WG-RL-04 tuning+report rc=%errorlevel%
call wg_publish.bat WG-RL-04 rl37-report report
>>wg_rl37_log.txt echo %date% %time% WG-RL-04 publish rc=%errorlevel%
call wg_check.bat WG-RL-05 U03 1
>>wg_rl37_log.txt echo %date% %time% WG-RL-05 learning check U03 rc=%errorlevel%
call wg_publish.bat WG-RL-05 rl37-check report
>>wg_rl37_log.txt echo %date% %time% WG-RL-05 publish rc=%errorlevel%
call wg_check.bat WG-RL-09 J13+J14+J15 3
>>wg_rl37_log.txt echo %date% %time% WG-RL-09 learning check J13-J15 rc=%errorlevel%
call wg_publish.bat WG-RL-09 rl37-check report
>>wg_rl37_log.txt echo %date% %time% WG-RL-09 publish rc=%errorlevel%
call wg_test.bat WG-RL-05 0-2 3
call wg_test.bat WG-RL-05 10-14 3
>>wg_rl37_log.txt echo %date% %time% WG-RL-05 tuning+report rc=%errorlevel%
call wg_publish.bat WG-RL-05 rl37-report report
>>wg_rl37_log.txt echo %date% %time% WG-RL-05 publish rc=%errorlevel%
call wg_test.bat WG-RL-09 0-2 3
call wg_test.bat WG-RL-09 10-14 3
>>wg_rl37_log.txt echo %date% %time% WG-RL-09 tuning+report rc=%errorlevel%
call wg_publish.bat WG-RL-09 rl37-report report
>>wg_rl37_log.txt echo %date% %time% WG-RL-09 publish rc=%errorlevel%
call wg_publish.bat WG-RL-13 v3.6
>>wg_rl37_log.txt echo %date% %time% WG-RL-13 publish rc=%errorlevel%
>>wg_rl37_log.txt echo %date% %time% END
goto :eof

:lastend
rem errorlevel 0 when the file is missing or its last non-empty line ends with " END"
if not exist "%~1" exit /b 0
set "LAST="
for /f "usebackq delims=" %%L in ("%~1") do set "LAST=%%L"
echo(%LAST%| findstr /r /c:" END$" >nul && exit /b 0
exit /b 1
