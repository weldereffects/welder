@echo off
rem Welder ML setup: the Python environments the ML worker runs in.
rem   venv        Python 3.12, PyTorch 2.8 (CUDA 12.8): LTX-2.5, Alpha Gen, MapAnything, NeRF
rem   venv-splat  Python 3.10, PyTorch 2.4 (CUDA 12.4) with gsplat's prebuilt kernels: Gaussian splats
rem   venv-corridorkey  Python 3.12, PyTorch 2.9.1 (CUDA 12.8): CorridorKey (it pins numpy < 2, transformers < 5)
rem   venv-geogen  NVIDIA only: Python 3.12, PyTorch 2.8 (CUDA 12.8) with TRELLIS.2's CUDA helpers: GeoGen
rem   venv-directml  AMD Radeon only: Python 3.12, PyTorch 2.4.1 + torch-directml: the AI masking nodes
rem The PyTorch builds follow the GPU: CUDA for NVIDIA, XPU for Intel Arc, DirectML for AMD Radeon (the main
rem environment then gets PyTorch's CPU build), the CPU build when there's no GPU PyTorch can use.
rem Usage: setup-ml.bat [ml home] [gpu]    (Welder's "Set up ML" button runs this for you)
rem   gpu: nvidia, intel, amd or cpu.
rem   The GPU is found by itself; the second argument, or WELDER_ML_GPU, picks one instead.
setlocal EnableExtensions
set "MLHOME=%~1"
if "%MLHOME%"=="" if not exist "%LOCALAPPDATA%\Welder\ml" if exist "%LOCALAPPDATA%\Strata\ml" set "MLHOME=%LOCALAPPDATA%\Strata\ml"
if "%MLHOME%"=="" set "MLHOME=%LOCALAPPDATA%\Welder\ml"
set "HERE=%~dp0"
set "UV_LINK_MODE=copy"

rem which GPU to install PyTorch for
set "GPUKIND=%~2"
if "%GPUKIND%"=="" set "GPUKIND=%WELDER_ML_GPU%"
set "GPUNAMES="
rem (the display adapters Windows lists, read with one PowerShell command: no script file, no policy change).
rem PowerShell by its full path, so a PATH without its folder doesn't quietly turn into a CPU install
set "PSEXE=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
if not exist "%PSEXE%" set "PSEXE=powershell"
for /f "usebackq delims=" %%A in (`%PSEXE% -NoProfile -NonInteractive -Command "(Get-CimInstance Win32_VideoController | ForEach-Object Name) -join '; '"`) do set "GPUNAMES=%%A"
rem NVIDIA first (CUDA runs everything), then a discrete Radeon, then Intel Arc, then any Radeon; older Intel
rem graphics are slower than the CPU
set "FOUNDKIND=cpu"
echo(%GPUNAMES%| findstr /i "Radeon" >nul && set "FOUNDKIND=amd"
echo(%GPUNAMES%| findstr /i /c:"Arc" >nul && set "FOUNDKIND=intel"
echo(%GPUNAMES%| findstr /i /r "Radeon.*R[X] Radeon.*Pro Radeon.*VII" >nul && set "FOUNDKIND=amd"
echo(%GPUNAMES%| findstr /i "NVIDIA" >nul && set "FOUNDKIND=nvidia"
rem Couldn't list the adapters at all: keep what the last setup chose (gpu.txt), else NVIDIA when its driver's
rem nvidia-smi is there, rather than swapping a working GPU install for the CPU build
if not "%GPUNAMES%"=="" goto :gotnames
set "GPUNAMES=(couldn't list the display adapters)"
if exist "%SystemRoot%\System32\nvidia-smi.exe" set "FOUNDKIND=nvidia"
if "%GPUKIND%"=="" if exist "%MLHOME%\gpu.txt" set /p GPUKIND=<"%MLHOME%\gpu.txt"
:gotnames
if "%GPUKIND%"=="" set "GPUKIND=%FOUNDKIND%"
if /i not "%GPUKIND%"=="nvidia" if /i not "%GPUKIND%"=="intel" if /i not "%GPUKIND%"=="amd" if /i not "%GPUKIND%"=="cpu" set "GPUKIND=nvidia"

echo.
echo  Welder ML setup
echo  ---------------
echo  Installs into: %MLHOME%
echo  GPU: %GPUNAMES%
if /i "%GPUKIND%"=="nvidia" echo  Setting up for NVIDIA (CUDA). Needs a current driver and about 20 GB of disk.
if /i "%GPUKIND%"=="intel" echo  Setting up for Intel Arc (XPU). Needs a current Intel graphics driver and about 15 GB of disk.
if /i "%GPUKIND%"=="amd" echo  Setting up for AMD Radeon (DirectML): the AI masking nodes (TrackMask, CorridorKey) run on the GPU,
if /i "%GPUKIND%"=="amd" echo  the other ML nodes on the CPU. Needs a current AMD driver and about 12 GB of disk.
if /i "%GPUKIND%"=="cpu" echo  No GPU PyTorch can use was found: setting up for the CPU (works, but slowly).
echo  Another GPU: run setup-ml.bat "%MLHOME%" nvidia^|intel^|amd^|cpu
echo  The models themselves are downloaded later, from each node's panel.
echo.
if not exist "%MLHOME%" mkdir "%MLHOME%"

rem Welder asks a running worker to stop first (its python.exe and DLLs would be in use): wait for it
set WAITS=0
:waitworker
if not exist "%MLHOME%\stop" goto :workerstopped
if %WAITS%==0 echo Waiting for the ML worker to stop ...
set /a WAITS+=1
if %WAITS% GEQ 30 goto :workerstopped
timeout /t 1 /nobreak >nul
goto :waitworker
:workerstopped
if exist "%MLHOME%\stop" del "%MLHOME%\stop"
rem give the worker process a moment to exit after it saw the request
if not %WAITS%==0 timeout /t 2 /nobreak >nul

rem uv, the package installer: one already on the PATH, else a pinned copy kept in the ML home (ml home\uv).
rem It comes as uv's own package from PyPI, checked against its SHA-256 and unpacked with Windows' tar; nothing
rem is run from the internet and no setting (the PATH) is changed outside this window (#175: antivirus).
set "UVVER=0.13.9"
set "UVSHA=6a44b2ed8111d2f60d2b92627c5dccda3f7ed7570b18ce115e569cd68c28246b"
set "UVURL=https://files.pythonhosted.org/packages/dd/ef/ceeabf3631117f7354787d9fb1ffe943899e59ed4b887a696ed547e47e76/uv-0.13.9-py3-none-win_amd64.whl"
call uv --version >nul 2>nul
if not errorlevel 1 goto :haveuv
if exist "%MLHOME%\uv\uv.exe" goto :uvpath
rem (no %PATH% inside a ( ) block: a PATH entry in quotes with a bracket in it, such as
rem "C:\Program Files (x86)\...", ends the block early - "...was unexpected at this time" - #210)
if not exist "%USERPROFILE%\.local\bin\uv.exe" goto :fetchuv
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
goto :haveuv
:fetchuv
echo Fetching uv %UVVER%, a fast Python package installer (https://astral.sh/uv) ...
if not exist "%MLHOME%\uv" mkdir "%MLHOME%\uv"
set "UVWHL=%MLHOME%\uv\uv-%UVVER%.whl"
curl.exe -fsSL --retry 3 -o "%UVWHL%" "%UVURL%"
if errorlevel 1 goto :uvfail
certutil -hashfile "%UVWHL%" SHA256 | findstr /i /x "%UVSHA%" >nul
if errorlevel 1 (
  echo The uv download didn't match its checksum.
  del "%UVWHL%" >nul 2>nul
  goto :uvfail
)
tar -xf "%UVWHL%" -C "%MLHOME%\uv" "uv-%UVVER%.data/scripts/uv.exe"
if errorlevel 1 goto :uvfail
move /y "%MLHOME%\uv\uv-%UVVER%.data\scripts\uv.exe" "%MLHOME%\uv\uv.exe" >nul
rmdir /s /q "%MLHOME%\uv\uv-%UVVER%.data" >nul 2>nul
del "%UVWHL%" >nul 2>nul
if not exist "%MLHOME%\uv\uv.exe" goto :uvfail
:uvpath
set "PATH=%MLHOME%\uv;%PATH%"
:haveuv
rem Python itself goes in the ML home too (python\), not in your user profile: then the whole ML home can be
rem copied to another machine, for example an offline one, and Welder points the environments at it there.
set "UV_PYTHON_INSTALL_DIR=%MLHOME%\python"
set "UV_PYTHON_PREFERENCE=only-managed"

echo.
echo [1/8] Python 3.12 environment
call :venv venv 3.12
if errorlevel 1 goto :fail
set "PY=%MLHOME%\venv\Scripts\python.exe"

rem (the builds are pinned with their +local tag, so a change of GPU swaps the build in place)
set "TORCHBUILD=cu128"
if /i "%GPUKIND%"=="intel" set "TORCHBUILD=xpu"
if /i "%GPUKIND%"=="amd" set "TORCHBUILD=cpu"
if /i "%GPUKIND%"=="cpu" set "TORCHBUILD=cpu"
echo %GPUKIND%> "%MLHOME%\gpu.txt"

echo.
echo [2/8] PyTorch 2.8 (%TORCHBUILD%, up to 3 GB)
call :torch "%PY%" "torch==2.8.0+%TORCHBUILD% torchvision==0.23.0+%TORCHBUILD% torchaudio==2.8.0+%TORCHBUILD% --index-url https://download.pytorch.org/whl/%TORCHBUILD%"
if errorlevel 1 goto :fail

echo.
echo [3/8] LTX-2.5 pipelines, MapAnything and the rest
call uv pip install --python "%PY%" --no-sources -r "%HERE%requirements.txt"
if errorlevel 1 goto :fail
rem what was installed: Welder compares it with a newer requirements.txt and offers "Update ML"
copy /y "%HERE%requirements.txt" "%MLHOME%\requirements-installed.txt" >nul

echo.
echo [4/8] Gaussian splat environment: Python 3.10 + PyTorch 2.4 (CUDA 12.4)
if /i not "%GPUKIND%"=="nvidia" (
  echo  skipped: gsplat's kernels are CUDA only. GaussianSplat trains with the slower PyTorch rasteriser.
  goto :corridorkey
)
call :venv venv-splat 3.10
if errorlevel 1 goto :splatfail
set "SPY=%MLHOME%\venv-splat\Scripts\python.exe"
rem 2.4.1: 2.4.0's fbgemm.dll needs libomp140.x86_64.dll, which Windows doesn't have
call uv pip install --python "%SPY%" torch==2.4.1 --index-url https://download.pytorch.org/whl/cu124
if errorlevel 1 goto :splatfail
call uv pip install --python "%SPY%" "numpy<2" opencv-python-headless pillow ninja jaxtyping rich packaging setuptools
if errorlevel 1 goto :splatfail

echo.
echo [5/8] gsplat (prebuilt CUDA kernels)
call uv pip install --python "%SPY%" --no-deps "gsplat==1.5.3+pt24cu124" --index-url https://docs.gsplat.studio/whl
if errorlevel 1 goto :splatfail

echo.
echo Checking the splat environment loads ...
"%SPY%" -c "import sys; sys.path.insert(0, r'%HERE%.'); from strata_ml.winfix import fix_torch_openmp; print(fix_torch_openmp() or 'ok'); import torch, gsplat; print('torch', torch.__version__, 'CUDA', torch.cuda.is_available(), 'gsplat', gsplat.__version__)"
if errorlevel 1 goto :splatfail
goto :corridorkey

:splatfail
echo.
echo  The Gaussian splat environment could not be set up. GaussianSplat will still train,
echo  with a much slower PyTorch rasteriser. Everything else is ready.

:corridorkey
echo.
if /i "%GPUKIND%"=="amd" (
  echo [6/8] CorridorKey environment: Python 3.12 + PyTorch 2.4.1 with DirectML
) else (
  echo [6/8] CorridorKey environment: Python 3.12 + PyTorch 2.9.1 ^(%TORCHBUILD%^)
)
call :venv venv-corridorkey 3.12
if errorlevel 1 goto :ckfail
set "CPY=%MLHOME%\venv-corridorkey\Scripts\python.exe"
if /i "%GPUKIND%"=="amd" goto :ckdml
call :torch "%CPY%" "torch==2.9.1+%TORCHBUILD% torchvision==0.24.1+%TORCHBUILD% --index-url https://download.pytorch.org/whl/%TORCHBUILD%"
if errorlevel 1 goto :ckfail
goto :ckreqs
:ckdml
call :torch "%CPY%" "torch==2.4.1 torchvision==0.19.1 torch-directml==0.2.5.dev240914"
if errorlevel 1 goto :ckfail
:ckreqs
call uv pip install --python "%CPY%" -r "%HERE%requirements-corridorkey.txt"
if errorlevel 1 goto :ckfail
goto :geogen

:ckfail
echo.
echo  The CorridorKey environment could not be set up: the CorridorKey node won't run.
echo  Everything else is ready. Run "Set up ML" again to retry.

:geogen
echo.
echo [7/8] GeoGen environment: Python 3.12 + PyTorch 2.8 (CUDA 12.8) + TRELLIS.2's CUDA helpers
if /i not "%GPUKIND%"=="nvidia" (
  echo  skipped: GeoGen ^(image to 3D^) needs an NVIDIA GPU
  goto :directml
)
call :venv venv-geogen 3.12
if errorlevel 1 goto :ggfail
set "GPY=%MLHOME%\venv-geogen\Scripts\python.exe"
call :torch "%GPY%" "torch==2.8.0+cu128 torchvision==0.23.0+cu128 --index-url https://download.pytorch.org/whl/cu128"
if errorlevel 1 goto :ggfail
call uv pip install --python "%GPY%" -r "%HERE%requirements-geogen.txt"
if errorlevel 1 goto :ggfail
rem (xformers pins torch==2.8.0: --no-deps keeps the CUDA build)
call uv pip install --python "%GPY%" --no-deps "xformers==0.0.32.post2"
if errorlevel 1 goto :ggfail
rem flex_gemm, cumesh and o_voxel, prebuilt by Welder's GitHub workflow, checked against their SHA-256
findstr /b /c:"flex_gemm" "%HERE%requirements-geogen-wheels-win.txt" >nul 2>nul
if errorlevel 1 (
  echo  TRELLIS.2's CUDA helpers aren't published for this Welder yet: GeoGen won't run.
  goto :directml
)
call uv pip install --python "%GPY%" --no-deps --require-hashes -r "%HERE%requirements-geogen-wheels-win.txt"
if errorlevel 1 goto :ggfail
echo Checking GeoGen's environment loads ...
"%GPY%" -c "import sys; sys.path.insert(0, r'%HERE%.'); from strata_ml.winfix import fix_torch_openmp; fix_torch_openmp(); from strata_ml.geogen_compat import stub_nvdiffrast; stub_nvdiffrast(); import torch, xformers, flex_gemm, cumesh, o_voxel; print('torch', torch.__version__, 'CUDA', torch.cuda.is_available())"
if errorlevel 1 goto :ggfail
goto :directml

:ggfail
echo.
echo  The GeoGen environment could not be set up: the GeoGen node won't run.
echo  Everything else is ready. Run "Set up ML" again to retry.

:directml
echo.
echo [8/8] DirectML environment (AMD Radeon): Python 3.12 + PyTorch 2.4.1 + torch-directml
if /i not "%GPUKIND%"=="amd" (
  echo  skipped: only needed for AMD GPUs
  goto :done
)
call :venv venv-directml 3.12
if errorlevel 1 goto :dmlfail
set "DPY=%MLHOME%\venv-directml\Scripts\python.exe"
call :torch "%DPY%" "torch==2.4.1 torchvision==0.19.1 torch-directml==0.2.5.dev240914"
if errorlevel 1 goto :dmlfail
call uv pip install --python "%DPY%" -r "%HERE%requirements-directml.txt"
if errorlevel 1 goto :dmlfail
echo Checking DirectML sees the GPU ...
"%DPY%" -c "import torch, torch_directml as d; n = d.device_count(); print('torch', torch.__version__, '- DirectML adapters:', ', '.join(d.device_name(i) for i in range(n)) or 'none')"
if errorlevel 1 goto :dmlfail
goto :done

:dmlfail
echo.
echo  The DirectML environment could not be set up: the AI masking nodes run on the CPU (slower).
echo  Everything else is ready. Run "Set up ML" again to retry.

:done
echo ok> "%MLHOME%\setup-ok.txt"
echo.
echo  Done. Welder starts the ML worker by itself when a node needs it.
echo  For gated models (LTX), accept the licence on Hugging Face and paste a Read token
echo  into the HF token field of a node's ML panel.
echo.
pause
exit /b 0

:torch
rem %1 = an environment's python, %2 = the PyTorch packages to install (and where from). An install or update
rem that was cut short (or a file Windows kept locked) can leave a torch folder without its __init__.py: PyTorch
rem then "has no attribute 'cuda'". uv counts it as installed, so check it loads, and reinstall it if not.
call uv pip install --python "%~1" %~2
if errorlevel 1 exit /b 1
"%~1" -c "import sys, torch; sys.exit(0 if getattr(torch, '__file__', None) and hasattr(torch, 'cuda') else 1)" >nul 2>nul
if not errorlevel 1 exit /b 0
echo PyTorch there is incomplete, an earlier install was cut short: reinstalling it ...
call uv pip install --python "%~1" --reinstall-package torch --reinstall-package torchvision %~2
if errorlevel 1 exit /b 1
"%~1" -c "import torch; print('torch', torch.__version__, 'loads')"
exit /b %errorlevel%

:venv
rem %1 = the environment's folder, %2 = its Python version. One that's there is kept (packages and all).
rem One from before Python lived in the ML home is moved onto the ML home's Python in place: its packages stay.
if not exist "%MLHOME%\%~1\Scripts\python.exe" goto :venvnew
if exist "%MLHOME%\%~1\.welder-portable" (
  echo already there: kept
  exit /b 0
)
echo already there: moving it onto the ML home's own Python, so the ML home can be copied
call uv venv --allow-existing --python %~2 "%MLHOME%\%~1"
if errorlevel 1 (
  echo couldn't move it: kept as it is
  exit /b 0
)
echo portable> "%MLHOME%\%~1\.welder-portable"
exit /b 0
:venvnew
call uv venv --python %~2 "%MLHOME%\%~1"
if errorlevel 1 exit /b 1
echo portable> "%MLHOME%\%~1\.welder-portable"
exit /b 0

:uvfail
echo Couldn't fetch uv. Check the internet connection (or a proxy) and run this again, or install uv yourself
echo (https://docs.astral.sh/uv) and run this again.
goto :fail
:fail
echo.
echo  Setup failed (see above). Fix the problem and run "Set up ML" again: finished steps are kept.
echo.
pause
exit /b 1
