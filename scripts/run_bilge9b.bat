@echo off
setlocal enabledelayedexpansion

:: ============================================================================
:: TUBITAK BILGEM Bilge-9B-Talimat — TurboQuant+ Reference Engine (Windows)
:: ============================================================================
:: Usage:
::   scripts\run_bilge9b.bat [server|cli|bench] [dense|ultra|f16] [model_path] [port]
::
:: Examples:
::   scripts\run_bilge9b.bat
::   scripts\run_bilge9b.bat server dense C:\models\Bilge-9B-Talimat-compat-Q4_K_M.gguf 8080
::   scripts\run_bilge9b.bat server ultra
::   scripts\run_bilge9b.bat bench dense
:: ============================================================================

set "MODE=%~1"
if "%MODE%"=="" set "MODE=server"

set "KV_MODE=%~2"
if "%KV_MODE%"=="" set "KV_MODE=dense"

set "MODEL_PATH=%~3"
set "PORT=%~4"
if "%PORT%"=="" set "PORT=8080"

if /I "%KV_MODE%"=="ultra" (
    set "CACHE_K=turbo4"
    set "CACHE_V=turbo3"
    set "CTX_LEN=40960"
) else if /I "%KV_MODE%"=="f16" (
    set "CACHE_K=f16"
    set "CACHE_V=f16"
    set "CTX_LEN=16384"
) else (
    set "CACHE_K=f16"
    set "CACHE_V=turbo4"
    set "CTX_LEN=40960"
)

set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..") do set "ROOT_DIR=%%~fI"

if /I "%MODE%"=="cli" (
    set "BIN_NAME=llama-cli.exe"
) else if /I "%MODE%"=="bench" (
    set "BIN_NAME=llama-bench.exe"
) else (
    set "BIN_NAME=llama-server.exe"
)

set "BIN_PATH="
for %%P in (
    "%ROOT_DIR%\llama-cpp-turboquant\build\bin\Release\%BIN_NAME%"
    "%ROOT_DIR%\llama-cpp-turboquant\build\bin\%BIN_NAME%"
    "%ROOT_DIR%\%BIN_NAME%"
) do (
    if not defined BIN_PATH if exist %%~P set "BIN_PATH=%%~P"
)

if not defined BIN_PATH (
    echo [ERROR] %BIN_NAME% not found. Build llama-cpp-turboquant or place release binaries in repo root.
    exit /b 1
)

if "%MODEL_PATH%"=="" (
    for %%M in (
        "%ROOT_DIR%\models\Bilge-9B-Talimat-compat-Q4_K_M.gguf"
        "%USERPROFILE%\models\Bilge-9B-Talimat-compat-Q4_K_M\Bilge-9B-Talimat-compat-Q4_K_M.gguf"
    ) do (
        if "%MODEL_PATH%"=="" if exist %%~M set "MODEL_PATH=%%~M"
    )
)

if "%MODEL_PATH%"=="" (
    if not exist "%ROOT_DIR%\models" mkdir "%ROOT_DIR%\models"
    set "MODEL_PATH=%ROOT_DIR%\models\Bilge-9B-Talimat-compat-Q4_K_M.gguf"
    echo ^>>> Downloading Bilge-9B-Talimat-compat-Q4_K_M.gguf...
    curl.exe -fL --retry 3 --retry-delay 5 -C - -o "!MODEL_PATH!" "https://huggingface.co/DenizDius/Bilge-9B-Talimat-GGUF/resolve/main/Bilge-9B-Talimat-compat-Q4_K_M.gguf"
    if errorlevel 1 exit /b 1
)

echo ======================================================================
echo  TUBITAK Bilge-9B-Talimat — TurboQuant+ Reference Engine
echo  Mode     : %MODE%
echo  Model    : %MODEL_PATH%
echo  KV Cache : K=%CACHE_K% / V=%CACHE_V% (policy=%KV_MODE%)
echo  Context  : %CTX_LEN% tokens
echo ======================================================================

if /I "%MODE%"=="bench" (
    "%BIN_PATH%" -m "%MODEL_PATH%" -ngl 99 -fa 1 -p 4096,16384 -n 64 -r 2 -ctk f16,turbo4 -ctv f16,turbo4
    exit /b %ERRORLEVEL%
)

if /I "%MODE%"=="cli" (
    "%BIN_PATH%" -m "%MODEL_PATH%" -ngl 99 -c %CTX_LEN% -fa on --cache-type-k %CACHE_K% --cache-type-v %CACHE_V% --jinja --temp 0.6 --top-p 0.9 --repeat-penalty 1.0
    exit /b %ERRORLEVEL%
)

echo ^>>> OpenAI API: http://0.0.0.0:%PORT%/v1 (model alias: bilge-9b)
"%BIN_PATH%" -m "%MODEL_PATH%" --alias bilge-9b --host 0.0.0.0 --port %PORT% -ngl 99 -c %CTX_LEN% -np 1 -fa on --cache-type-k %CACHE_K% --cache-type-v %CACHE_V% --jinja --temp 0.6 --top-p 0.9 --repeat-penalty 1.0 --slot-prompt-similarity 0.5 --metrics
exit /b %ERRORLEVEL%
