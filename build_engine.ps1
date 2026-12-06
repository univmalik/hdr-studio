$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$pythonDir = python -c "import sys; print(sys.base_prefix)"
$includes = (python -m pybind11 --includes) -split ' ' | Where-Object { $_ }
$suffix = python -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))"
$ffmpeg = Join-Path $PSScriptRoot 'ffmpeg-9.1-full_build-shared'
if (!(Test-Path -LiteralPath "$ffmpeg/include/libavcodec/avcodec.h")) { throw 'FFmpeg 9.1 shared development files missing' }
$nativeDir = Join-Path $PSScriptRoot '.native'
New-Item -ItemType Directory -Path $nativeDir -Force | Out-Null
$stamp = [DateTime]::UtcNow.ToString('yyyyMMddHHmmssfff')
$module = "hdr_engine_film-$stamp$suffix"
$destination = Join-Path $nativeDir $module
& g++ -std=c++17 -O2 -shared -static @includes "-I$ffmpeg/include" hdr_engine.cpp "-L$pythonDir/libs" "-L$ffmpeg/lib" -lpython312 -lavformat -lavcodec -lavutil -ld3d11 -ldxgi -ld3dcompiler -o $destination
if ($LASTEXITCODE -ne 0) { throw 'GPU decoder build failed' }
$manifest = Join-Path $PSScriptRoot 'native-engine.json'
$temporaryManifest = Join-Path $PSScriptRoot 'native-engine.json.tmp'
@{ module = ".native/$module" } | ConvertTo-Json | Set-Content -LiteralPath $temporaryManifest -Encoding UTF8
python -c "import os, sys; os.replace(sys.argv[1], sys.argv[2])" $temporaryManifest $manifest
if ($LASTEXITCODE -ne 0) { throw 'Could not select the new native engine build' }
Write-Host "Built $destination"
