@echo off
rem ======================================================================
rem  wg_publish.bat <repo> [tag] [level]   e.g.  wg_publish.bat WG-RL-01 v1.0
rem    level: report (default, needs results/summary.csv) or smoke (code-first release)
rem  Runs the release check (report level). If it passes:
rem    first time : git init + commit + create Statera-Workshop/<GitHub name> on GitHub (gh CLI) + push
rem    afterwards : origin -> GitHub name (if needed) + commit + push
rem  GitHub name = folder name with WG-RL- replaced by RL_  (repositories renamed on 2026-12-16,
rem  e.g. WG-RL-09_Offline_RL -> RL_09_Offline_RL). Local folder names stay WG-RL-NN_...
rem  Optional tag is pushed after the commit.
rem  Needs: git, GitHub CLI (gh auth login once).
rem ======================================================================
setlocal
set BASE=D:\Reinforcement_Learning
set WS=%BASE%\RL_WG
set TOOLS=%WS%\WG-RL-13_Engineering_and_Benchmarks
set ORG=Statera-Workshop
set REPO=%~1
set TAG=%~2
set LEVEL=%~3
if "%LEVEL%"=="" set LEVEL=report
if "%REPO%"=="" goto :usage
set RDIR=
for /d %%D in ("%WS%\%REPO%_*") do set RDIR=%%~fD
if "%RDIR%"=="" goto :norepo
for %%N in ("%RDIR%") do set RNAME=%%~nxN
set GH=%RNAME:WG-RL-=RL_%

cd /d "%TOOLS%"
if /i "%REPO%"=="WG-RL-13" goto :git
python tools\release_check.py %REPO% --level %LEVEL%
if errorlevel 1 goto :notready

:git
cd /d "%RDIR%"
if exist .git goto :update
git init -b main
git add -A
git commit -m "%REPO%: initial release"
if errorlevel 1 goto :fail
gh repo create %ORG%/%GH% --public --source . --push
if errorlevel 1 goto :fail
goto :tag
:update
set OURL=
for /f "delims=" %%U in ('git remote get-url origin') do set OURL=%%U
call set "NURL=%%OURL:%RNAME%=%GH%%%"
if not "%OURL%"=="%NURL%" git remote set-url origin "%NURL%"
if not "%OURL%"=="%NURL%" echo [info] origin %OURL% -^> %NURL%
git add -A
git commit -m "%REPO%: update"
git push
if errorlevel 1 goto :fail
:tag
if "%TAG%"=="" goto :done
git tag %TAG%
git push origin %TAG%
:done
echo [OK] %RNAME% published to https://github.com/%ORG%/%GH%
exit /b 0

:usage
echo usage: wg_publish.bat WG-RL-01 [v1.0]
exit /b 1
:norepo
echo [FAIL] folder %REPO%_* not found under %WS%
exit /b 1
:notready
echo [STOP] release check failed - nothing was uploaded
exit /b 1
:fail
echo [FAIL] git / gh step failed - see the messages above
exit /b 1
