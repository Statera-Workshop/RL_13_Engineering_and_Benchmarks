@echo off
rem ======================================================================
rem  wg_safe.bat   rl34: track U safe RL (3 models, 5 files) + long-budget runs (9 runs)
rem    U01 CPO, U02 Lagrangian PPO -> WG-RL-04 (CartPole, HalfCheetah)
rem    U03 Lagrangian SAC -> WG-RL-05 (HalfCheetah)
rem    cost: HalfCheetah forward velocity > 3.2096 m/s (limit 25 per episode), CartPole |x| > 0.5 (limit 10)
rem    1. wait until the LAST line of wg_off3_log.txt (rl33) is END
rem    2. install rl34 (wg_install.bat rl34)
rem    3. learning checks -> tags rl34-check on RL_04 and RL_05
rem    4. tuning (0-2) and report (10-14) per repository -> rl34-report, WG-RL-13 v3.1
rem    5. long-budget queue (TD-MPC, TD-MPC2, MBPO, Dreamer V1-V3, PETS on HalfCheetah, 2-5x budget)
rem       -> D:\Reinforcement_Learning\RL_long2, summary results\long_budget_2.csv -> WG-RL-13 v3.2
rem  Extract only this file first:  tar -xf rl34.zip wg_safe.bat
rem  Log: wg_safe_log.txt (END = finished). Restart is safe (finished runs are skipped).
rem ======================================================================
setlocal
set BASE=D:\Reinforcement_Learning
set WS=%BASE%\RL_WG
set W13=%WS%\WG-RL-13_Engineering_and_Benchmarks
cd /d "%BASE%"
>>wg_safe_log.txt echo %date% %time% START
call :lastend wg_off3_log.txt && goto :inst
>>wg_safe_log.txt echo %date% %time% waiting for END as the last line of wg_off3_log.txt
:wait
timeout /t 600 /nobreak >nul
call :lastend wg_off3_log.txt || goto :wait
:inst
call wg_install.bat rl34
if errorlevel 1 (>>wg_safe_log.txt echo %date% %time% install FAILED & goto :eof)
>>wg_safe_log.txt echo %date% %time% rl34 installed
call wg_check.bat WG-RL-04 U01+U02 3
>>wg_safe_log.txt echo %date% %time% WG-RL-04 learning check U01-U02 rc=%errorlevel%
call wg_publish.bat WG-RL-04 rl34-check report
>>wg_safe_log.txt echo %date% %time% WG-RL-04 publish rc=%errorlevel%
call wg_check.bat WG-RL-05 U03 1
>>wg_safe_log.txt echo %date% %time% WG-RL-05 learning check U03 rc=%errorlevel%
call wg_publish.bat WG-RL-05 rl34-check report
>>wg_safe_log.txt echo %date% %time% WG-RL-05 publish rc=%errorlevel%
call wg_test.bat WG-RL-04 0-2 3
call wg_test.bat WG-RL-04 10-14 3
>>wg_safe_log.txt echo %date% %time% WG-RL-04 tuning+report rc=%errorlevel%
call wg_publish.bat WG-RL-04 rl34-report report
>>wg_safe_log.txt echo %date% %time% WG-RL-04 publish rc=%errorlevel%
call wg_test.bat WG-RL-05 0-2 3
call wg_test.bat WG-RL-05 10-14 3
>>wg_safe_log.txt echo %date% %time% WG-RL-05 tuning+report rc=%errorlevel%
call wg_publish.bat WG-RL-05 rl34-report report
>>wg_safe_log.txt echo %date% %time% WG-RL-05 publish rc=%errorlevel%
call wg_publish.bat WG-RL-13 v3.1
>>wg_safe_log.txt echo %date% %time% WG-RL-13 publish rc=%errorlevel%
if not exist "%W13%\queues" mkdir "%W13%\queues"
copy /y "%W13%\scripts\long2_queue.txt" "%W13%\queues\RL_long2.txt" >nul
>>wg_safe_log.txt echo %date% %time% long-budget queue start (9 runs, 3 slots)
python "%W13%\tools\rl_queue.py" run --queue "%W13%\queues\RL_long2.txt" --slots 3
>>wg_safe_log.txt echo %date% %time% long-budget queue rc=%errorlevel%
python "%W13%\tools\long_summary.py" "%BASE%\RL_long2" --out "%W13%\results\long_budget_2.csv"
>>wg_safe_log.txt echo %date% %time% long summary rc=%errorlevel%
call wg_publish.bat WG-RL-13 v3.2
>>wg_safe_log.txt echo %date% %time% WG-RL-13 publish rc=%errorlevel%
>>wg_safe_log.txt echo %date% %time% END
goto :eof

:lastend
rem errorlevel 0 when the file is missing or its last non-empty line ends with " END"
if not exist "%~1" exit /b 0
set "LAST="
for /f "usebackq delims=" %%L in ("%~1") do set "LAST=%%L"
echo(%LAST%| findstr /r /c:" END$" >nul && exit /b 0
exit /b 1
