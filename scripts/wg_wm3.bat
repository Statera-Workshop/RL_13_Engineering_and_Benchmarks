@echo off
rem ======================================================================
rem  wg_wm3.bat   rl30: WG-RL-06 W17 IRIS and W18 DIAMOND (Breakout 64 x 64, 100k environment steps)
rem               + results/summary.csv collected again with the loss and normalized columns (RL_02, RL_06)
rem    1. wait until the LAST line of wg_wm2_log.txt (rl29) is END
rem    2. install rl30 (wg_install.bat rl30)
rem    3. collect RL_02 and RL_06 report results again (no new runs) -> RL_02 tag rl30-results
rem    4. learning check W17+W18 (seed 1, 25% budget, 2 jobs) -> RL_06 tag rl30-check
rem    5. formal tuning (0-2) and report (10-14) (finished runs are skipped) -> RL_06 tag rl30-report, WG-RL-13 v2.7
rem  Extract only this file first:  tar -xf rl30.zip wg_wm3.bat
rem  Log: wg_wm3_log.txt (END = finished). Restart is safe.
rem ======================================================================
setlocal
set BASE=D:\Reinforcement_Learning
set WS=%BASE%\RL_WG
set TOOLS=%WS%\WG-RL-13_Engineering_and_Benchmarks
cd /d "%BASE%"
>>wg_wm3_log.txt echo %date% %time% START
call :lastend wg_wm2_log.txt && goto :inst
>>wg_wm3_log.txt echo %date% %time% waiting for END as the last line of wg_wm2_log.txt
:wait
timeout /t 600 /nobreak >nul
call :lastend wg_wm2_log.txt || goto :wait
:inst
call wg_install.bat rl30
if errorlevel 1 (>>wg_wm3_log.txt echo %date% %time% install FAILED & goto :eof)
>>wg_wm3_log.txt echo %date% %time% rl30 installed
pushd "%TOOLS%"
for %%R in (WG-RL-02 WG-RL-06) do (
  for /d %%D in ("%WS%\%%R_*") do python tools\collect_results.py "%%~fD" --seeds 10-14 >>"%BASE%\wg_wm3_log.txt" 2>&1
  python tools\make_repo_readme.py .. --repo %%R >>"%BASE%\wg_wm3_log.txt" 2>&1
)
popd
>>wg_wm3_log.txt echo %date% %time% RL_02 and RL_06 results collected again
call wg_publish.bat WG-RL-02 rl30-results report
>>wg_wm3_log.txt echo %date% %time% WG-RL-02 publish rc=%errorlevel%
call wg_check.bat WG-RL-06 W17+W18 2
>>wg_wm3_log.txt echo %date% %time% WG-RL-06 learning check W17+W18 rc=%errorlevel%
call wg_publish.bat WG-RL-06 rl30-check report
>>wg_wm3_log.txt echo %date% %time% WG-RL-06 publish rc=%errorlevel%
call wg_test.bat WG-RL-06 0-2 2
call wg_test.bat WG-RL-06 10-14 2
>>wg_wm3_log.txt echo %date% %time% WG-RL-06 tuning+report rc=%errorlevel%
call wg_publish.bat WG-RL-06 rl30-report report
>>wg_wm3_log.txt echo %date% %time% WG-RL-06 publish rc=%errorlevel%
call wg_publish.bat WG-RL-13 v2.7
>>wg_wm3_log.txt echo %date% %time% WG-RL-13 publish rc=%errorlevel%
>>wg_wm3_log.txt echo %date% %time% END
goto :eof

:lastend
rem errorlevel 0 when the file is missing or its last non-empty line ends with " END"
if not exist "%~1" exit /b 0
set "LAST="
for /f "usebackq delims=" %%L in ("%~1") do set "LAST=%%L"
echo(%LAST%| findstr /r /c:" END$" >nul && exit /b 0
exit /b 1
