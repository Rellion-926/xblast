#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
NDK_ROOT="${NDK_ROOT:-${ANDROID_NDK_ROOT:-}}"
: "${NDK_ROOT:?Set NDK_ROOT or ANDROID_NDK_ROOT to an Android NDK}"
: "${QAIRT_SDK_ROOT:?Set QAIRT_SDK_ROOT to a Qualcomm AI Runtime SDK}"
BUILD_DIR="${BUILD_DIR:-${ROOT}/build-android-arm64}"

cmake -S "${ROOT}" -B "${BUILD_DIR}" \
  -DCMAKE_TOOLCHAIN_FILE="${NDK_ROOT}/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-28 \
  -DANDROID_STL=c++_static \
  -DQAIRT_SDK_ROOT="${QAIRT_SDK_ROOT}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=OFF \
  -DXBLAST_FINE_GRAINED_KV_PROFILE=OFF

cmake --build "${BUILD_DIR}" --parallel "${JOBS:-4}"

printf 'Runtime binaries: %s\n' "${BUILD_DIR}"
