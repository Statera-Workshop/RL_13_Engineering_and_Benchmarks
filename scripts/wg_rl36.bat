@echo off
rem ======================================================================
rem  wg_rl36.bat   rl36: track X continual RL (4 models, 4 files) + long-budget runs 3 (8 runs)
rem    X01 Progress and Compress, X02 CLEAR (CartPole, 4 tasks), X03 CompoNet, X04 HyperCRL (MountainCarContinuous, 4 tasks) -> WG-RL-12
rem    1. wait until the LAST line of wg_rl35_log.txt (rl35) is END
rem    2. install rl36 (wg_install.bat rl36)
rem    3. learning check -> tag rl36-check on RL_12
rem    4. tuning (0-2) and report (10-14) -> rl36-report, WG-RL-13 v3.4
rem    5. long-budget queue 3 (TD-MPC2, TD-MPC, MBPO HalfCheetah; IRIS, DIAMOND, Dreamer V2/V3, World Models Breakout 200k)
rem       -> D:\Reinforcement_Learning\RL_long3, summary results\long_budget_3.csv -> WG-RL-13 v3.5
rem  Extract only this file first:  tar -xf rl36.zip wg_rl36.bat
rem  Log: wg_rl36_log.txt (END = finished). Restart is safe (finished runs are skipped).
rem ======================================================================
setlocal
set BASE=D:\Reinforcement_Learning
set WS=%BASE%\RL_WG
set W13=%WS%\WG-RL-13_Engineering_and_Benchmarks
cd /d "%BASE%"
>>wg_rl36_log.txt echo %date% %time% START
call :lastend wg_rl35_log.txt && goto :inst
>>wg_rl36_log.txt echo %date% %time% waiting for END as the last line of wg_rl35_log.txt
:wait
timeout /t 600 /nobreak >nul
call :lastend wg_rl35_log.txt || goto :wait
:inst
call wg_install.bat rl36
if errorlevel 1 (>>wg_rl36_log.txt echo %date% %time% install FAILED & goto :eof)
>>wg_rl36_log.txt echo %date% %time% rl36 installed
call wg_check.bat WG-RL-12 X01+X02+X03+X04 3
>>wg_rl36_log.txt echo %date% %time% WG-RL-12 learning check X01-X04 rc=%errorlevel%
call wg_publish.bat WG-RL-12 rl36-check report
>>wg_rl36_log.txt echo %date% %time% WG-RL-12 publish rc=%errorlevel%
call wg_test.bat WG-RL-12 0-2 3
call wg_test.bat WG-RL-12 10-14 3
>>wg_rl36_log.txt echo %date% %time% WG-RL-12 tuning+report rc=%errorlevel%
call wg_publish.bat WG-RL-12 rl36-report report
>>wg_rl36_log.txt echo %date% %time% WG-RL-12 publish rc=%errorlevel%
call wg_publish.bat WG-RL-13 v3.4
>>wg_rl36_log.txt echo %date% %time% WG-RL-13 publish rc=%errorlevel%
if not exist "%W13%\queues" mkdir "%W13%\queues"
copy /y "%W13%\scripts\long3_queue.txt" "%W13%\queues\RL_long3.txt" >nul
>>wg_rl36_log.txt echo %date% %time% long-budget queue 3 start (8 runs, 3 slots)
python "%W13%\tools\rl_queue.py" run --queue "%W13%\queues\RL_long3.txt" --slots 3
>>wg_rl36_log.txt echo %date% %time% long-budget queue 3 rc=%errorlevel%
python "%W13%\tools\long_summary.py" "%BASE%\RL_long3" --out "%W13%\results\long_budget_3.csv"
>>wg_rl36_log.txt echo %date% %time% long summary rc=%errorlevel%
call wg_publish.bat WG-RL-13 v3.5
>>wg_rl36_log.txt echo %date% %time% WG-RL-13 publish rc=%errorlevel%
>>wg_rl36_log.txt echo %date% %time% END
goto :eof

:lastend
rem errorlevel 0 when the file is missing or its last non-empty line ends with " END"
if not exist "%~1" exit /b 0
set "LAST="
for /f "usebackq delims=" %%L in ("%~1") do set "LAST=%%L"
echo(%LAST%| findstr /r /c:" END$" >nul && exit /b 0
exit /b 1
