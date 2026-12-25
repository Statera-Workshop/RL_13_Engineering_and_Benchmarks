@echo off
rem ======================================================================
rem  wg_wm2.bat   rl29: WG-RL-06 world models, part 2 (6 models, 11 files)
rem    W11 World Models (CartPole, Breakout), W12 PETS (CartPole, HalfCheetah), W13 MBPO (MountainCarContinuous, HalfCheetah)
rem    W14 PILCO (InvertedPendulum, MountainCarContinuous), W15 TD-MPC (CartPole, HalfCheetah), W16 TD-MPC2 (HalfCheetah)
rem    1. wait until the LAST line of wg_qs_log.txt (rl28) is END (an older END from a rerun does not count)
rem    2. install rl29 (wg_install.bat rl29)
rem    3. learning check W11-W16 (seed 1, 25% budget, 3 jobs) -> RL_06 tag rl29-check
rem    4. formal tuning (0-2) and report (10-14) (finished runs are skipped) -> RL_06 tag rl29-report, WG-RL-13 v2.6
rem  Extract only this file first:  tar -xf rl29.zip wg_wm2.bat
rem  Log: wg_wm2_log.txt (END = finished). Restart is safe.
rem ======================================================================
setlocal
set BASE=D:\Reinforcement_Learning
cd /d "%BASE%"
>>wg_wm2_log.txt echo %date% %time% START
call :lastend wg_qs_log.txt && goto :inst
>>wg_wm2_log.txt echo %date% %time% waiting for END as the last line of wg_qs_log.txt
:wait
timeout /t 600 /nobreak >nul
call :lastend wg_qs_log.txt || goto :wait
:inst
call wg_install.bat rl29
if errorlevel 1 (>>wg_wm2_log.txt echo %date% %time% install FAILED & goto :eof)
>>wg_wm2_log.txt echo %date% %time% rl29 installed
call wg_check.bat WG-RL-06 W11+W12+W13+W14+W15+W16 3
>>wg_wm2_log.txt echo %date% %time% WG-RL-06 learning check W11-W16 rc=%errorlevel%
call wg_publish.bat WG-RL-06 rl29-check report
>>wg_wm2_log.txt echo %date% %time% WG-RL-06 publish rc=%errorlevel%
call wg_test.bat WG-RL-06 0-2 3
call wg_test.bat WG-RL-06 10-14 3
>>wg_wm2_log.txt echo %date% %time% WG-RL-06 tuning+report rc=%errorlevel%
call wg_publish.bat WG-RL-06 rl29-report report
>>wg_wm2_log.txt echo %date% %time% WG-RL-06 publish rc=%errorlevel%
call wg_publish.bat WG-RL-13 v2.6
>>wg_wm2_log.txt echo %date% %time% WG-RL-13 publish rc=%errorlevel%
>>wg_wm2_log.txt echo %date% %time% END
goto :eof

:lastend
rem errorlevel 0 when the file is missing or its last non-empty line ends with " END"
if not exist "%~1" exit /b 0
set "LAST="
for /f "usebackq delims=" %%L in ("%~1") do set "LAST=%%L"
echo(%LAST%| findstr /r /c:" END$" >nul && exit /b 0
exit /b 1
