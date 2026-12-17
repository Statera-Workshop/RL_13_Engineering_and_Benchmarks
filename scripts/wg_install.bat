@echo off
rem ======================================================================
rem  wg_install.bat [patch]      e.g.  wg_install.bat rl23
rem  Extracts D:\Reinforcement_Learning\<patch>.zip into D:\Reinforcement_Learning
rem  (creates or updates RL_WG\ and the wg_*.bat files), then runs the L0 checks.
rem  Run from the Anaconda Prompt after: conda activate rl
rem  Existing runs\ and results\ folders are not touched.
rem ======================================================================
setlocal
set BASE=D:\Reinforcement_Learning
set PATCH=%~1
if "%PATCH%"=="" set PATCH=rl23
cd /d "%BASE%" || goto :nobase
if not exist "%PATCH%.zip" goto :nozip

echo === environment
python -c "import sys; print('python', sys.executable)"
python -c "import torch, gymnasium, numpy; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| gymnasium', gymnasium.__version__, '| numpy', numpy.__version__)"
if errorlevel 1 goto :noenv
python -c "import openpyxl" 2>nul
if errorlevel 1 pip install openpyxl

echo === extract %PATCH%.zip
tar -xf "%PATCH%.zip"
if errorlevel 1 goto :fail

cd /d "%BASE%\RL_WG\WG-RL-13_Engineering_and_Benchmarks"
echo === verify files against the manifest
python tools\verify_patch.py %PATCH%
if errorlevel 1 goto :fail
echo === L0 pseudocode order
python tools\check_pc_order.py ..
if errorlevel 1 goto :fail
echo.
echo [OK] %PATCH% installed in %BASE%\RL_WG
exit /b 0

:nobase
echo [FAIL] folder %BASE% not found
exit /b 1
:nozip
echo [FAIL] %BASE%\%PATCH%.zip not found - save the download into %BASE% first
exit /b 1
:noenv
echo [FAIL] torch / gymnasium not importable - open the Anaconda Prompt and run: conda activate rl
exit /b 1
:fail
echo [FAIL] stopped - see the messages above
exit /b 1
