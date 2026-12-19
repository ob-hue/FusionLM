#!/usr/bin/env bash
set -euo pipefail
: "${ANDROID_NDK_HOME:?set ANDROID_NDK_HOME to NDK r28}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CPP="$ROOT/app/src/main/cpp"
SHADERS="$CPP/shaders"
TOOLCHAIN="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin"
CLANG="$TOOLCHAIN/clang++"
GLSL="$ANDROID_NDK_HOME/shader-tools/linux-x86_64/glslc"
mkdir -p "$SHADERS/spv"
for n in rmsnorm matvec add silu_mul rope kv_write attention embed; do
  "$GLSL" -O -mfmt=bin -o "$SHADERS/spv/$n.spv" "$SHADERS/$n.comp"
done
python3 "$SHADERS/gen_header.py" "$SHADERS"
FILES=(gguf.cpp tokenizer.cpp model.cpp quant.cpp cpu_backend.cpp engine.cpp npu_neuron.cpp npu_nnapi.cpp npu_factory.cpp vulkan_backend.cpp hybrid_jni.cpp)
for abi in arm64-v8a x86_64; do
  if [ "$abi" = arm64-v8a ]; then TARGET=aarch64-linux-android28; else TARGET=x86_64-linux-android28; fi
  OUT="$ROOT/app/src/main/jniLibs/$abi"
  mkdir -p "$OUT"
  "$CLANG" "--target=$TARGET" -std=c++17 -O2 -fPIC -shared -static-libstdc++ -fvisibility=hidden -Wno-unused-function \
    -I"$CPP" -I"$SHADERS" -o "$OUT/libfusionlm.so" "${FILES[@]/#/$CPP/}" -landroid -llog -lvulkan -ldl
  echo "built $abi"
done
