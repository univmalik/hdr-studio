$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$pythonDir = python -c "import sys; print(sys.base_prefix)"
$includes = (python -m pybind11 --includes) -split ' ' | Where-Object { $_ }
$suffix = python -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))"
$ffmpeg = Join-Path $PSScriptRoot 'ffmpeg-9.1-full_build-shared'
if (!(Test-Path -LiteralPath "$ffmpeg/include/libavcodec/avcodec.h")) { throw 'FFmpeg 9.1 shared development files missing' }
& g++ -std=c++17 -O2 -shared -static @includes "-I$ffmpeg/include" gpu_decode.cpp "-L$pythonDir/libs" "-L$ffmpeg/lib" -lpython312 -lavformat -lavcodec -lavutil -ld3d11 -ldxgi -ld3dcompiler -o "gpu_decode$suffix"
if ($LASTEXITCODE -ne 0) { throw 'GPU decoder build failed' }
Write-Host "Built gpu_decode$suffix"
