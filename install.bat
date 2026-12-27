@echo off
REM crispz-sdxl : installation (lot 4). Idempotent : relance-le autant que tu veux.
REM 1. Python : python_embeded (paquet Fooocus) ou un venv .venv cree avec py -3.10 / 3.11
REM 2. torch (TORCH_COMMAND pour changer, ex. cu128 sur RTX 5090, voir readme custom-30)
REM 3. requirements_versions.txt (Fooocus) + requirements_crispz.txt (insightface)
REM 4. config.txt depuis config-sample.txt s'il n'existe pas, puis czp doctor.
setlocal
cd /d "%~dp0"
echo ====================================================
echo    crispz-sdxl - install
echo ====================================================

set "PYTHON="
if defined FOOOCUS_PYTHON set "PYTHON=%FOOOCUS_PYTHON%"
if not defined PYTHON if exist ".\python_embeded\python.exe" set "PYTHON=.\python_embeded\python.exe"
if not defined PYTHON if exist "..\python_embeded\python.exe" set "PYTHON=..\python_embeded\python.exe"
if not defined PYTHON if exist ".\venv\Scripts\python.exe" set "PYTHON=.\venv\Scripts\python.exe"
if not defined PYTHON if exist ".\.venv\Scripts\python.exe" set "PYTHON=.\.venv\Scripts\python.exe"
if not defined PYTHON (
    echo [install] no python_embeded and no venv: creating .venv
    where py >nul 2>&1 || (echo [install] ERROR: the Python launcher "py" is missing. Install Python 3.10 or 3.11 from python.org. & pause & exit /b 1)
    py -3.10 -m venv .venv 2>nul || py -3.11 -m venv .venv || (echo [install] ERROR: Python 3.10 or 3.11 is required ^(the pinned torch and gradio have no wheels past 3.12^). & pause & exit /b 1)
    set "PYTHON=.\.venv\Scripts\python.exe"
)
echo [install] python: %PYTHON%
%PYTHON% --version || (pause & exit /b 1)

echo [install] pip, wheel
%PYTHON% -m pip install --upgrade pip wheel --quiet

REM torch: the Fooocus default is 2.1.0 cu121 (sm_50 to sm_90). An RTX 50xx (Blackwell,
REM sm_120) needs a cu128 build: detected through nvidia-smi, and the doctor's --torch-check
REM replaces a torch that cannot run on the GPU (seen 2026-12-27: torch 2.1 installed fine on
REM a 5090 and would have crashed at the first generation). TORCH_COMMAND still wins.
REM No comma inside the for /f command: "csv,noheader" was split into two arguments by cmd
REM (third run, 2026-12-27), so the header line is skipped instead.
set "GPU_NAME="
for /f "skip=1 delims=" %%g in ('nvidia-smi --query-gpu=name --format=csv 2^>nul') do if not defined GPU_NAME set "GPU_NAME=%%g"
if defined GPU_NAME echo [install] GPU: %GPU_NAME%
REM The decision is one word from Python, printed here, never a chained && / || guess.
set "TORCH_STATE=no_torch"
for /f "delims=" %%s in ('%PYTHON% -s cz_doctor.py --torch-state 2^>nul') do set "TORCH_STATE=%%s"
echo [install] torch state: %TORCH_STATE%
set "NEED_TORCH="
if "%TORCH_STATE%"=="no_torch" set "NEED_TORCH=1"
if "%TORCH_STATE%"=="arch_mismatch" (
    REM torch still installed here: it knows the GPU capability, so it names the build to take
    if not defined TORCH_COMMAND for /f "delims=" %%c in ('%PYTHON% -s cz_doctor.py --torch-recommend 2^>nul') do set "TORCH_COMMAND=%%c"
    echo [install] the installed torch cannot run on this GPU: removing it
    %PYTHON% -m pip uninstall -y torch torchvision
    set "NEED_TORCH=1"
)
if not defined TORCH_COMMAND (
    echo %GPU_NAME% | findstr /i /c:"RTX 50" >nul && set "TORCH_COMMAND=pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128"
)
if not defined TORCH_COMMAND set "TORCH_COMMAND=pip install torch==2.1.0 torchvision==0.16.0 --extra-index-url https://download.pytorch.org/whl/cu121"
if defined NEED_TORCH (
    echo [install] %TORCH_COMMAND%
    %PYTHON% -m %TORCH_COMMAND% || (echo [install] ERROR: torch install failed & pause & exit /b 1)
) else (
    echo [install] torch kept ^(set TORCH_COMMAND and delete it to change^)
)

REM One pip call for both files: pip only honours the pins it sees together. Installed
REM alone, insightface dragged numpy 2 in and broke torch, gradio and onnxruntime (2026-12-27).
echo [install] requirements_versions.txt + requirements_crispz.txt ^(insightface for the faces op^)
%PYTHON% -m pip install -r requirements_versions.txt -r requirements_crispz.txt || (
    echo [install] WARNING: insightface did not install with the stack: retrying the Fooocus requirements alone, faces stay off
    %PYTHON% -m pip install -r requirements_versions.txt || (echo [install] ERROR: Fooocus requirements failed & pause & exit /b 1)
)
%PYTHON% -s cz_doctor.py --numpy-check || (
    echo [install] numpy 2 slipped in: pinning numpy 1.26.4 back
    %PYTHON% -m pip install "numpy==1.26.4" "onnx==1.16.2" || (echo [install] ERROR: numpy pin failed & pause & exit /b 1)
    %PYTHON% -m pip uninstall -y ml-dtypes >nul 2>&1
)

if not exist config.txt (
    copy config-sample.txt config.txt >nul
    echo [install] config.txt created from config-sample.txt ^(edit crispz.out_dir, ports...^)
)

echo.
echo [install] diagnosis:
%PYTHON% -s fooocus_protocol.py doctor
echo.
echo [install] done. run.bat = Fooocus UI, run_crispz.bat = crispz UI, czp.bat = CLI.
pause
