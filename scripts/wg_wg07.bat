@echo off
rem ======================================================================
rem  wg_wg07.bat   rl24: WG-RL-07 multi-agent, 11 models on MPE2 simple_spread
rem    1. wait until wg_wg06.bat (rl23) has written END
rem    2. install rl24 (wg_install.bat rl24)
rem    3. packages: mpe2 (MPE2 environments), opencv-python (Breakout files)
rem    4. learning check, all 11 files (seed 1, 25% budget, 3 jobs)
rem       -> first publish: GitHub Statera-Workshop/RL_07_Multi_Agent v1.0
rem    5. formal tuning (seeds 0-2) and report (seeds 10-14), 3 jobs
rem       -> RL_07 v1.1, WG-RL-13 v2.1
rem  Small networks: mostly CPU work, the GPU is used only lightly.
rem  Extract only this file first:  tar -xf rl24.zip wg_wg07.bat
rem  Log: wg_wg07_log.txt (END = finished). Restart is safe (finished runs are skipped).
rem ======================================================================
setlocal
set BASE=D:\Reinforcement_Learning
cd /d "%BASE%"
>>wg_wg07_log.txt echo %date% %time% START
if not exist wg_wg06_log.txt goto :inst
findstr /r /c:" END$" wg_wg06_log.txt >nul 2>&1 && goto :inst
>>wg_wg07_log.txt echo %date% %time% waiting for END in wg_wg06_log.txt
:wait
timeout /t 600 /nobreak >nul
findstr /r /c:" END$" wg_wg06_log.txt >nul 2>&1 || goto :wait
:inst
call wg_install.bat rl24
if errorlevel 1 (>>wg_wg07_log.txt echo %date% %time% install FAILED & goto :eof)
>>wg_wg07_log.txt echo %date% %time% rl24 installed
python -c "import mpe2" 2>nul
if errorlevel 1 pip install mpe2
python -c "import cv2" 2>nul
if errorlevel 1 pip install opencv-python
python -c "from mpe2 import simple_spread_v4; e = simple_spread_v4.parallel_env(N=3, max_cycles=25); e.reset(seed=0); print('mpe2 ok', len(e.agents), 'agents')" >>wg_wg07_log.txt 2>&1
call wg_check.bat WG-RL-07 all 3
>>wg_wg07_log.txt echo %date% %time% WG-RL-07 learning check rc=%errorlevel%
call wg_publish.bat WG-RL-07 v1.0 smoke
>>wg_wg07_log.txt echo %date% %time% WG-RL-07 publish v1.0 rc=%errorlevel%
call wg_test.bat WG-RL-07 0-2 3
>>wg_wg07_log.txt echo %date% %time% WG-RL-07 tuning rc=%errorlevel%
call wg_test.bat WG-RL-07 10-14 3
>>wg_wg07_log.txt echo %date% %time% WG-RL-07 report rc=%errorlevel%
call wg_publish.bat WG-RL-07 v1.1 report
>>wg_wg07_log.txt echo %date% %time% WG-RL-07 publish v1.1 rc=%errorlevel%
call wg_publish.bat WG-RL-13 v2.1
>>wg_wg07_log.txt echo %date% %time% WG-RL-13 publish rc=%errorlevel%
>>wg_wg07_log.txt echo %date% %time% END
