@echo off
rem ======================================================================
rem  wg_wg06.bat   rl23: WG-RL-06 world models (legacy converted), 24 files / 14 models
rem    1. wait until wg_legacy06.bat has written END (legacy runs as they are)
rem    2. install rl23 (wg_install.bat rl23)
rem    3. ale-py check (Breakout files)
rem    4. learning check, all 24 files (seed 1, 25% budget, 3 jobs)  about 3-5 h
rem       -> first publish: GitHub Statera-Workshop/RL_06_World_Models_and_Dreamer v1.0
rem    5. formal tuning (seeds 0-2) and report (seeds 10-14), 3 jobs   about 1-2 days
rem       -> RL_06 v1.1, WG-RL-13 v2.0
rem  From rl23 on, wg_publish.bat pushes to the RL_NN_... GitHub names and moves the
rem  origin of an old repository to its new name the next time it is published.
rem  Extract only this file first:  tar -xf rl23.zip wg_wg06.bat
rem  Log: wg_wg06_log.txt (END = finished). Restart is safe (finished runs are skipped).
rem ======================================================================
setlocal
set BASE=D:\Reinforcement_Learning
cd /d "%BASE%"
>>wg_wg06_log.txt echo %date% %time% START
if not exist wg_legacy06_log.txt goto :inst
findstr /r /c:" END$" wg_legacy06_log.txt >nul 2>&1 && goto :inst
>>wg_wg06_log.txt echo %date% %time% waiting for END in wg_legacy06_log.txt
:wait
timeout /t 600 /nobreak >nul
findstr /r /c:" END$" wg_legacy06_log.txt >nul 2>&1 || goto :wait
:inst
call wg_install.bat rl23
if errorlevel 1 (>>wg_wg06_log.txt echo %date% %time% install FAILED & goto :eof)
>>wg_wg06_log.txt echo %date% %time% rl23 installed
python -c "import ale_py" 2>nul
if errorlevel 1 pip install ale-py
python -c "import ale_py, gymnasium as gym; gym.register_envs(ale_py); gym.make('ALE/Breakout-v5'); print('ale ok', ale_py.__version__)" >>wg_wg06_log.txt 2>&1
call wg_check.bat WG-RL-06 all 3
>>wg_wg06_log.txt echo %date% %time% WG-RL-06 learning check rc=%errorlevel%
call wg_publish.bat WG-RL-06 v1.0 smoke
>>wg_wg06_log.txt echo %date% %time% WG-RL-06 publish v1.0 rc=%errorlevel%
call wg_test.bat WG-RL-06 0-2 3
>>wg_wg06_log.txt echo %date% %time% WG-RL-06 tuning rc=%errorlevel%
call wg_test.bat WG-RL-06 10-14 3
>>wg_wg06_log.txt echo %date% %time% WG-RL-06 report rc=%errorlevel%
call wg_publish.bat WG-RL-06 v1.1 report
>>wg_wg06_log.txt echo %date% %time% WG-RL-06 publish v1.1 rc=%errorlevel%
call wg_publish.bat WG-RL-13 v2.0
>>wg_wg06_log.txt echo %date% %time% WG-RL-13 publish rc=%errorlevel%
>>wg_wg06_log.txt echo %date% %time% END
