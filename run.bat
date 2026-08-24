@echo off
setlocal enabledelayedexpansion
title hacky-recorder

:: Always operate from the repo root, so recordings\, models\ and logs\ land beside the
:: source rather than wherever the shell happened to be.
cd /d "%~dp0"

:: Define ESC character for ANSI colors
for /f %%a in ('echo prompt $E ^| cmd') do set "ESC=%%a"

:: The transcription build uses a short target directory, because CMake's compiler probe
:: otherwise exceeds the Windows path limit. A plain build lands in target\ as usual, so
:: both are checked.
set "APP_SHORT=%USERPROFILE%\.hb\release\hacky-recorder-app.exe"
set "APP_LOCAL=%~dp0target\release\hacky-recorder-app.exe"
set "CLI_SHORT=%USERPROFILE%\.hb\release\hacky-recorder.exe"

set "APP_EXE="
if exist "%APP_SHORT%" set "APP_EXE=%APP_SHORT%"
if exist "%APP_LOCAL%" set "APP_EXE=%APP_LOCAL%"

:: Prefer the built CLI over "cargo run". A cargo run rebuilds with the default features,
:: which have transcription off, so running it straight after building the transcription
:: CLI produced "this build has no transcription support" from the very binary that had
:: just been built. A cargo run is the fallback for a machine that has not built one.
set "CLI_EXE="
if exist "%CLI_SHORT%" set "CLI_EXE=%CLI_SHORT%"
set "CLI_LOCAL=%~dp0target\release\hacky-recorder.exe"
if not defined CLI_EXE if exist "%CLI_LOCAL%" set "CLI_EXE=%CLI_LOCAL%"

:: A shell opened before rustup was installed will not have cargo on PATH yet, which
:: otherwise fails with an unhelpful "not recognized" message.
where cargo >nul 2>&1
if errorlevel 1 (
    if exist "%USERPROFILE%\.cargo\bin\cargo.exe" (
        set "PATH=%USERPROFILE%\.cargo\bin;%PATH%"
    ) else (
        echo.
        echo  %ESC%[91m  cargo was not found on PATH.%ESC%[0m
        echo.
        echo  %ESC%[90m  Setup can install it for you, or get it from https://rustup.rs.%ESC%[0m
        echo  %ESC%[90m  If it is already installed, a shell opened before the install%ESC%[0m
        echo  %ESC%[90m  will not see it until it is restarted.%ESC%[0m
        echo.
        powershell -ExecutionPolicy Bypass -File ".\scripts\setup.ps1"
        if exist "%USERPROFILE%\.cargo\bin\cargo.exe" (
            set "PATH=%USERPROFILE%\.cargo\bin;%PATH%"
        ) else (
            echo.
            echo  %ESC%[91m  Still no cargo. Open a new terminal and try again.%ESC%[0m
            echo.
            pause
            goto end
        )
    )
)

:: No arguments launches the desktop app, which is the point of the project.
::   run.bat menu           the maintenance menu
::   run.bat devices        anything else is forwarded to the command line tool
::   run.bat setup          re-run first-time setup
if "%~1"=="" goto launch
if /i "%~1"=="menu" goto menu
if /i "%~1"=="app" goto launch
if /i "%~1"=="setup" goto setup
set "CLI_ARGS=%*"
call :run_cli
goto end

:launch
if not defined APP_EXE (
    echo.
    echo  %ESC%[93m  First run on this machine.%ESC%[0m
    echo  %ESC%[90m  Setup installs the frontend dependencies, downloads the transcription%ESC%[0m
    echo  %ESC%[90m  models, and builds the app. The first build compiles whisper.cpp, so%ESC%[0m
    echo  %ESC%[90m  expect it to take a while. Nothing here needs to be repeated later.%ESC%[0m
    echo.
    powershell -ExecutionPolicy Bypass -File ".\scripts\setup.ps1"
    if exist "%APP_SHORT%" set "APP_EXE=%APP_SHORT%"
    if exist "%APP_LOCAL%" set "APP_EXE=%APP_LOCAL%"
)

if not defined APP_EXE (
    echo.
    echo  %ESC%[91m  Could not find hacky-recorder-app.exe after setup.%ESC%[0m
    echo  %ESC%[90m  Read the setup output above for the step that failed, then run%ESC%[0m
    echo  %ESC%[90m      run.bat setup%ESC%[0m
    echo  %ESC%[90m  to try again.%ESC%[0m
    echo.
    pause
    goto end
)

echo.
echo  %ESC%[96m  Starting hacky-recorder...%ESC%[0m
echo.
start "" "%APP_EXE%"
goto end

:menu
cls
echo.
echo  %ESC%[96m========================================%ESC%[0m
echo  %ESC%[96m     hacky-recorder%ESC%[0m
echo  %ESC%[96m========================================%ESC%[0m
echo.
echo  %ESC%[37m  [1] Launch the desktop app%ESC%[0m
echo.
echo  %ESC%[37m  [2] List audio devices%ESC%[0m
echo      %ESC%[90mShows every input and output endpoint.%ESC%[0m
echo.
echo  %ESC%[37m  [3] Record from the command line%ESC%[0m
echo      %ESC%[90mPrompts for track names and endpoint filters.%ESC%[0m
echo.
echo  %ESC%[37m  [4] Recover an interrupted session%ESC%[0m
echo      %ESC%[90mRebuilds WAVs from a .session.json manifest.%ESC%[0m
echo.
echo  %ESC%[37m  [5] Rebuild everything%ESC%[0m
echo      %ESC%[90mCLI + desktop app. Compiles whisper.cpp.%ESC%[0m
echo.
echo  %ESC%[37m  [6] Manage transcription models%ESC%[0m
echo      %ESC%[90mDownload, check for updates, or verify.%ESC%[0m
echo.
echo  %ESC%[37m  [7] Run tests%ESC%[0m
echo.
echo  %ESC%[37m  [8] Re-run first-time setup%ESC%[0m
echo      %ESC%[90mChecks prerequisites, dependencies, models, then builds.%ESC%[0m
echo.
echo  %ESC%[90m  [9] Exit%ESC%[0m
echo.
echo  %ESC%[96m========================================%ESC%[0m
echo  %ESC%[93m  Wear headphones. On speakers, the playback%ESC%[0m
echo  %ESC%[93m  stream bleeds into the microphone track.%ESC%[0m
echo  %ESC%[96m========================================%ESC%[0m
echo.

set /p "choice=  Select an option (1-9): "

if "%choice%"=="1" goto launch
if "%choice%"=="2" goto devices
if "%choice%"=="3" goto record_custom
if "%choice%"=="4" goto recover
if "%choice%"=="5" goto build_all
if "%choice%"=="6" goto models
if "%choice%"=="7" goto test
if "%choice%"=="8" goto setup
if "%choice%"=="9" goto end
echo.
echo  %ESC%[91m  Invalid choice. Try again.%ESC%[0m
timeout /t 2 /nobreak >nul
goto menu

:devices
cls
echo.
set "CLI_ARGS=devices"
call :run_cli
if errorlevel 1 goto failed
echo.
pause
goto menu

:record_custom
cls
echo.
echo  %ESC%[96m  Track setup%ESC%[0m
echo  %ESC%[90m  Device filters are partial and case-insensitive.%ESC%[0m
echo  %ESC%[90m  Leave a field blank to use the system default.%ESC%[0m
echo.
set "MIC_NAME=Track 1"
set "LOOPBACK_NAME=Track 2"
set "MIC_DEVICE="
set "LOOPBACK_DEVICE="
set /p "MIC_NAME=  Microphone track name [Track 1]: "
set /p "MIC_DEVICE=  Microphone device filter []: "
set /p "LOOPBACK_NAME=  Playback track name [Track 2]: "
set /p "LOOPBACK_DEVICE=  Playback device filter []: "

set "ARGS=record --mic-name "%MIC_NAME%" --loopback-name "%LOOPBACK_NAME%""
if not "%MIC_DEVICE%"=="" set "ARGS=!ARGS! --mic-device "%MIC_DEVICE%""
if not "%LOOPBACK_DEVICE%"=="" set "ARGS=!ARGS! --loopback-device "%LOOPBACK_DEVICE%""

echo.
set "CLI_ARGS=!ARGS!"
call :run_cli
if errorlevel 1 goto failed
echo.
pause
goto menu

:recover
cls
echo.
echo  %ESC%[96m  Recover a session%ESC%[0m
echo.
if exist "recordings\*.session.json" (
    echo  %ESC%[90m  Manifests found in recordings\:%ESC%[0m
    for %%f in ("recordings\*.session.json") do echo      %%~nxf
) else (
    echo  %ESC%[90m  No manifests found in recordings\.%ESC%[0m
)
echo.
set "MANIFEST="
set /p "MANIFEST=  Path to .session.json: "
if "%MANIFEST%"=="" goto menu
set "CLI_ARGS=recover "%MANIFEST%""
call :run_cli
if errorlevel 1 goto failed
echo.
pause
goto menu

:build_all
cls
echo.
echo  %ESC%[90m  Building the command line tool...%ESC%[0m
echo.
powershell -ExecutionPolicy Bypass -File ".\scripts\build-transcribe.ps1"
if errorlevel 1 goto failed
echo.
echo  %ESC%[90m  Building the desktop app...%ESC%[0m
echo.
powershell -ExecutionPolicy Bypass -File ".\scripts\build-app.ps1"
if errorlevel 1 goto failed
if exist "%APP_SHORT%" set "APP_EXE=%APP_SHORT%"
if exist "%APP_LOCAL%" set "APP_EXE=%APP_LOCAL%"
if exist "%CLI_SHORT%" set "CLI_EXE=%CLI_SHORT%"
if not defined CLI_EXE if exist "%CLI_LOCAL%" set "CLI_EXE=%CLI_LOCAL%"
echo.
pause
goto menu

:models
cls
echo.
echo  %ESC%[96m  Transcription models%ESC%[0m
echo.
echo  %ESC%[90m    [1] Download anything missing%ESC%[0m
echo  %ESC%[90m    [2] Check for updates (downloads nothing)%ESC%[0m
echo  %ESC%[90m    [3] Update outdated models%ESC%[0m
echo  %ESC%[90m    [4] Verify what is on disk%ESC%[0m
echo  %ESC%[90m    [5] Force re-download%ESC%[0m
echo  %ESC%[90m    [6] Get a more accurate live model%ESC%[0m
echo.
echo  %ESC%[90m    large-v3 is the batch pass (~3 GB), base.en the live pass (~150 MB).%ESC%[0m
echo  %ESC%[90m    The live pass uses the largest .en model present, so [6] is how you%ESC%[0m
echo  %ESC%[90m    make the live transcript more accurate.%ESC%[0m
echo.
set "modelchoice="
set /p "modelchoice=  Select (1-6, blank to cancel): "
if "%modelchoice%"=="1" powershell -ExecutionPolicy Bypass -File ".\scripts\models.ps1"
if "%modelchoice%"=="2" powershell -ExecutionPolicy Bypass -File ".\scripts\models.ps1" -Check
if "%modelchoice%"=="3" powershell -ExecutionPolicy Bypass -File ".\scripts\models.ps1" -Update
if "%modelchoice%"=="4" powershell -ExecutionPolicy Bypass -File ".\scripts\models.ps1" -Verify
if "%modelchoice%"=="5" powershell -ExecutionPolicy Bypass -File ".\scripts\models.ps1" -Force
if "%modelchoice%"=="6" goto live_model
echo.
pause
goto menu

:live_model
cls
echo.
echo  %ESC%[96m  A more accurate live transcript%ESC%[0m
echo.
echo  %ESC%[90m  The live pass runs at roughly one percent of real time on a GPU, so the%ESC%[0m
echo  %ESC%[90m  model is what limits it, not the machine. Whichever of these is installed%ESC%[0m
echo  %ESC%[90m  and largest is the one it uses.%ESC%[0m
echo.
echo  %ESC%[90m    [1] small.en   ~470 MB   clearly better than base.en%ESC%[0m
echo  %ESC%[90m    [2] medium.en  ~1.5 GB   better again, but heavier. Check logs\ for a%ESC%[0m
echo  %ESC%[90m                             warning that the live pass is running close%ESC%[0m
echo  %ESC%[90m                             to real time.%ESC%[0m
echo.
set "livechoice="
set /p "livechoice=  Select (1-2, blank to cancel): "
if "%livechoice%"=="1" powershell -ExecutionPolicy Bypass -File ".\scripts\models.ps1" -Model small.en
if "%livechoice%"=="2" powershell -ExecutionPolicy Bypass -File ".\scripts\models.ps1" -Model medium.en
echo.
pause
goto menu

:test
cls
echo.
cargo test -p hacky-core -p hacky-cli
if errorlevel 1 goto failed
echo.
echo  %ESC%[92m  Tests passed.%ESC%[0m
echo.
pause
goto menu

:setup
cls
echo.
echo  %ESC%[96m  Setup%ESC%[0m
echo  %ESC%[90m  Everything here is checked before it is done, so running this again on a%ESC%[0m
echo  %ESC%[90m  machine that is already set up costs nothing.%ESC%[0m
echo.
powershell -ExecutionPolicy Bypass -File ".\scripts\setup.ps1"
if exist "%APP_SHORT%" set "APP_EXE=%APP_SHORT%"
if exist "%APP_LOCAL%" set "APP_EXE=%APP_LOCAL%"
if exist "%CLI_SHORT%" set "CLI_EXE=%CLI_SHORT%"
if not defined CLI_EXE if exist "%CLI_LOCAL%" set "CLI_EXE=%CLI_LOCAL%"
echo.
pause
if "%~1"=="" goto menu
goto end

:: Run the command line tool with CLI_ARGS. Called rather than jumped to, so every caller
:: keeps its own control flow and its own errorlevel check.
:run_cli
if defined CLI_EXE (
    "%CLI_EXE%" %CLI_ARGS%
) else (
    cargo run --release -p hacky-cli -- %CLI_ARGS%
)
exit /b !errorlevel!

:failed
echo.
echo  %ESC%[91m  Command failed. See the output above, or logs\ for detail.%ESC%[0m
echo.
pause
goto menu

:end
endlocal
