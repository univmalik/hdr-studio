$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$pythonDir = python -c "import sys; print(sys.base_prefix)"
$includes = python -m pybind11 --includes
if ($LASTEXITCODE -ne 0) { throw 'Install pybind11 with python -m pip install --user pybind11' }
$suffix = python -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))"
$includeArgs = $includes -split ' ' | Where-Object { $_ }
& g++ -std=c++17 -O2 -shared -static @includeArgs native.cpp "-L$pythonDir/libs" -lpython312 -ld3d11 -ldxgi -ld3dcompiler -o "hdr_native$suffix"
if ($LASTEXITCODE -ne 0) { throw 'Native build failed' }
Write-Host "Built hdr_native$suffix"
