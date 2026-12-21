@echo off
rem ======================================================================
rem  wg_qs.bat   rl28: new tracks Q (optimal control) and S (learned dynamics), 8 models, 16 files
rem    Q01 iLQR, Q02 DDP, Q03 MPPI          -> WG-RL-02 (InvertedPendulum, MountainCarContinuous, HalfCheetah; CPU)
rem    S01 Neural ODE, S02 HNN, S03 Deep Koopman, S04 Deep Kalman Filter, S05 VRNN -> WG-RL-06 (InvertedPendulum, HalfCheetah)
rem    1. wait until wg_wg12b.bat (rl27) has written END
rem    2. install rl28 (wg_install.bat rl28)
rem    3. learning checks: WG-RL-02 Q, WG-RL-06 S (seed 1, 25% budget, 3 jobs) -> RL_02 and RL_06 tag rl28-check
rem    4. formal tuning (0-2) and report (10-14) (finished runs are skipped)
rem       -> RL_02 and RL_06 tag rl28-report, WG-RL-13 v2.5
rem  Extract only this file first:  tar -xf rl28.zip wg_qs.bat
rem  Log: wg_qs_log.txt (END = finished). Restart is safe.
rem ======================================================================
setlocal
set BASE=D:\Reinforcement_Learning
cd /d "%BASE%"
>>wg_qs_log.txt echo %date% %time% START
if not exist wg_wg12b_log.txt goto :inst
findstr /r /c:" END$" wg_wg12b_log.txt >nul 2>&1 && goto :inst
>>wg_qs_log.txt echo %date% %time% waiting for END in wg_wg12b_log.txt
:wait
timeout /t 600 /nobreak >nul
findstr /r /c:" END$" wg_wg12b_log.txt >nul 2>&1 || goto :wait
:inst
call wg_install.bat rl28
if errorlevel 1 (>>wg_qs_log.txt echo %date% %time% install FAILED & goto :eof)
>>wg_qs_log.txt echo %date% %time% rl28 installed
python -c "import mujoco; print('mujoco', mujoco.__version__)" >>wg_qs_log.txt 2>&1
call wg_check.bat WG-RL-02 Q 3
>>wg_qs_log.txt echo %date% %time% WG-RL-02 learning check Q rc=%errorlevel%
call wg_publish.bat WG-RL-02 rl28-check report
>>wg_qs_log.txt echo %date% %time% WG-RL-02 publish rc=%errorlevel%
call wg_check.bat WG-RL-06 S 3
>>wg_qs_log.txt echo %date% %time% WG-RL-06 learning check S rc=%errorlevel%
call wg_publish.bat WG-RL-06 rl28-check report
>>wg_qs_log.txt echo %date% %time% WG-RL-06 publish rc=%errorlevel%
call wg_test.bat WG-RL-02 0-2 3
call wg_test.bat WG-RL-02 10-14 3
>>wg_qs_log.txt echo %date% %time% WG-RL-02 tuning+report rc=%errorlevel%
call wg_publish.bat WG-RL-02 rl28-report report
>>wg_qs_log.txt echo %date% %time% WG-RL-02 publish rc=%errorlevel%
call wg_test.bat WG-RL-06 0-2 3
call wg_test.bat WG-RL-06 10-14 3
>>wg_qs_log.txt echo %date% %time% WG-RL-06 tuning+report rc=%errorlevel%
call wg_publish.bat WG-RL-06 rl28-report report
>>wg_qs_log.txt echo %date% %time% WG-RL-06 publish rc=%errorlevel%
call wg_publish.bat WG-RL-13 v2.5
>>wg_qs_log.txt echo %date% %time% WG-RL-13 publish rc=%errorlevel%
>>wg_qs_log.txt echo %date% %time% END
