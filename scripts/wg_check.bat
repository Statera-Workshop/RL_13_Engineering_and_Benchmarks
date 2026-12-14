@echo off
rem ======================================================================
rem  wg_check.bat <repo> [ids or all] [slots]     e.g.  wg_check.bat WG-RL-06 all 3
rem    ids: ID prefixes joined with + (no commas: cmd splits arguments at commas)
rem         e.g. K = every K file, K01+K03 = two files
rem    learning check (2026-12-14 policy): pseudocode order -> smoke -> one seed at
rem    25% of the budget per file -> results/learning_check.csv -> README
rem    runs go to <repo>\runs\_check (not published). Finished runs are skipped.
rem  Then publish with:  wg_publish.bat <repo> <tag> smoke
rem ======================================================================
setlocal
set BASE=D:\Reinforcement_Learning
set WS=%BASE%\RL_WG
set TOOLS=%WS%\WG-RL-13_Engineering_and_Benchmarks\tools
set REPO=%1
set IDS=%2
set SLOTS=%3
if "%REPO%"=="" (echo usage: wg_check.bat ^<repo^> [ids or all] [slots] & exit /b 1)
if "%SLOTS%"=="" set SLOTS=3
set IDARG=
if not "%IDS%"=="" if /i not "%IDS%"=="all" set IDARG=--ids %IDS%
cd /d "%BASE%"
echo === pseudocode order
python "%TOOLS%\check_pc_order.py" "%WS%" || goto :fail
echo === smoke
python "%TOOLS%\smoke_all.py" "%WS%" --repo %REPO% || goto :fail
echo === learning check queue
python "%TOOLS%\learning_check.py" queue "%WS%" --repo %REPO% %IDARG% --queue "%WS%\WG-RL-13_Engineering_and_Benchmarks\queues\%REPO%_check.txt" || goto :fail
python "%TOOLS%\rl_queue.py" run --queue "%WS%\WG-RL-13_Engineering_and_Benchmarks\queues\%REPO%_check.txt" --slots %SLOTS%
echo === collect
python "%TOOLS%\learning_check.py" collect "%WS%" --repo %REPO% || goto :fail
python "%TOOLS%\make_repo_readme.py" "%WS%" --repo %REPO% || goto :fail
echo [OK] learning check finished: %REPO%
exit /b 0
:fail
echo [FAIL] stopped - see the messages above
exit /b 1
