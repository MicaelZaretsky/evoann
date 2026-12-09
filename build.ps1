$ErrorActionPreference = "Stop"
$gccCmd = Get-Command gcc -ErrorAction SilentlyContinue
if ($env:CC) {
    $gcc = $env:CC
} elseif ($gccCmd) {
    $gcc = $gccCmd.Source
} elseif (Test-Path "$HOME\w64devkit\bin\gcc.exe") {
    $gcc = "$HOME\w64devkit\bin\gcc.exe"
} else {
    throw "GCC not found in PATH or $HOME\w64devkit\bin\gcc.exe. Set `$env:CC or install w64devkit / MinGW-w64."
}

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$buildDir = Join-Path $root "build"
$pyDir = Join-Path $root "python\evoann"
New-Item -ItemType Directory -Force -Path $buildDir | Out-Null

$cflags = @("-O3", "-march=native", "-mavx2", "-mfma", "-mpopcnt", "-Wall", "-Wextra", "-std=c11", "-I$root\src")
$coreSrcs = @("$root\src\core_math.c", "$root\src\quantizers.c", "$root\src\rabitq4b_kernel.c")

Write-Host "[BUILD] evoann_verify.exe ..."
& $gcc @cflags @coreSrcs "$root\src\verify.c" -lm -o "$buildDir\evoann_verify.exe"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[BUILD] evoann_final_bench.exe ..."
& $gcc @cflags @coreSrcs "$root\src\final_bench.c" -lm -o "$buildDir\evoann_final_bench.exe"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[BUILD] evoann.dll ..."
& $gcc @cflags -shared @coreSrcs "$root\src\evoann_dll.c" -lm -o "$buildDir\evoann.dll"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Copy-Item -Force "$buildDir\evoann.dll" "$pyDir\evoann.dll"
$dllSize = (Get-Item "$buildDir\evoann.dll").Length / 1KB
Write-Host ("[OK] Built verify, final_bench, and evoann.dll ({0:N1} KB)" -f $dllSize)
