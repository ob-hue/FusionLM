param(
    [string]$Ndk = $env:ANDROID_NDK_HOME
)
$ErrorActionPreference = 'Stop'
if (-not $Ndk) { $Ndk = 'D:\dev\android\sdk\ndk\28.2.13676358' }
$root = Split-Path -Parent $PSScriptRoot
$cpp = Join-Path $root 'app\src\main\cpp'
$shaders = Join-Path $cpp 'shaders'
$clang = Join-Path $Ndk 'toolchains\llvm\prebuilt\windows-x86_64\bin\clang++.exe'
$glslc = Join-Path $Ndk 'shader-tools\windows-x86_64\glslc.exe'
$names = 'rmsnorm','matvec','add','silu_mul','rope','kv_write','attention','embed'
New-Item -ItemType Directory -Force -Path (Join-Path $shaders 'spv') | Out-Null
foreach ($n in $names) {
    & $glslc -O -mfmt=bin -o (Join-Path $shaders "spv\$n.spv") (Join-Path $shaders "$n.comp")
    if ($LASTEXITCODE -ne 0) { throw "glslc failed for $n" }
}
python (Join-Path $shaders 'gen_header.py') $shaders
$files = 'gguf.cpp','tokenizer.cpp','model.cpp','quant.cpp','cpu_backend.cpp','engine.cpp','npu_neuron.cpp','npu_nnapi.cpp','npu_factory.cpp','vulkan_backend.cpp','hybrid_jni.cpp' |
    ForEach-Object { Join-Path $cpp $_ }
foreach ($abi in 'arm64-v8a','x86_64') {
    $target = if ($abi -eq 'arm64-v8a') { 'aarch64-linux-android28' } else { 'x86_64-linux-android28' }
    $out = Join-Path $root "app\src\main\jniLibs\$abi"
    New-Item -ItemType Directory -Force -Path $out | Out-Null
    & $clang "--target=$target" -std=c++17 -O2 -fPIC -shared -static-libstdc++ -fvisibility=hidden -Wno-unused-function `
        "-I$cpp" "-I$shaders" -o (Join-Path $out 'libfusionlm.so') @files -landroid -llog -lvulkan -ldl
    if ($LASTEXITCODE -ne 0) { throw "native build failed for $abi" }
    Write-Host "built $abi -> $out\libfusionlm.so"
}
