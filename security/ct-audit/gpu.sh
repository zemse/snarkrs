#!/bin/sh
# The device ladders (bls_sec_mul_g1, bls_sec_mul_g2, and BN254's cer_sec_mul_g1 and
# cer_sec_mul_g2 on Metal) as LLVM IR and PTX, and the taint pass over them:
# security/README.md, "Instruction-level audit of the constant-time paths".
#
#   gpu.sh OUT_DIR
#
# Needs a clang with the NVPTX target ($G16_CUDA_CLANG, Homebrew's llvm by default), which
# is not NVRTC, and compiles the Metal source as C++ through msl_shim.h, which is not
# Apple's Metal compiler: both are stand-ins for the compilers the devices use.
# gpu_source.rs runs as a temporary example of snarkrs-gpu-layout and is removed again.
set -e
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out=$1
clang=${G16_CUDA_CLANG:-/opt/homebrew/opt/llvm/bin/clang}
mkdir -p "$out" "$root/crates/gpu-layout/examples"
ex=$root/crates/gpu-layout/examples/ct_audit_gpu_source.rs
trap 'rm -f "$ex"; rmdir "$root/crates/gpu-layout/examples" 2>/dev/null || true' EXIT
cp "$here/gpu_source.rs" "$ex"
(cd "$root" && cargo run -q --release --locked -p snarkrs-gpu-layout --example ct_audit_gpu_source -- "$root" "$out")

# CUDA: the unit as bls12_381::source_secret builds it, through the shim of
# snarkrs-cuda's the_unit_compiles_to_ptx_with_clang.
(cat "$here/cuda_shim.h"
 sed -e 's/blockIdx\.x/blockIdx_x/g; s/blockDim\.x/blockDim_x/g; s/threadIdx\.x/threadIdx_x/g; s/gridDim\.x/gridDim_x/g' "$out/secret.cu") > "$out/secret_shim.cu"
cuda="-x cuda --cuda-device-only --cuda-gpu-arch=sm_75 -nocudainc -nocudalib -std=c++17 -O3 -S -Xclang -target-feature -Xclang +ptx70"
"$clang" $cuda -o "$out/secret.ptx" "$out/secret_shim.cu"
"$clang" $cuda -emit-llvm -o "$out/secret.ll" "$out/secret_shim.cu"
echo "CUDA, clang NVPTX, sm_75, -O3: conditional branches in the PTX"
awk '/^\.visible/ { fn = $0; sub(/\($/, "", fn); sub(/.* /, "", fn) }
     /@!?%p[0-9]+ bra/ { c[fn]++ } /brx\.idx/ { x[fn]++ }
     END { for (f in c) printf "  %s: %d conditional, %d indexed\n", f, c[f], x[f] + 0 }' "$out/secret.ptx" | sort
status=0
# The kernels: the scalars are argument 1. The point operations: both operands.
for f in bls_sec_mul_g1 bls_sec_mul_g2; do
    python3 "$here/ir_taint.py" "$out/secret.ll" $f %1 || status=1
done
for f in _Z8bsec_add9BlsG1ProjS_ _Z8bsec_add9BlsG2ProjS_; do
    python3 "$here/ir_taint.py" "$out/secret.ll" $f %0,%1 || status=1
done
for f in _Z8bsec_dbl9BlsG1Proj _Z8bsec_dbl9BlsG2Proj; do
    python3 "$here/ir_taint.py" "$out/secret.ll" $f %0 || status=1
done

# Metal: ceremony_secret.metal after its emitted prelude, as C++.
(cat "$here/msl_shim.h"
 grep -v '^#include <metal_stdlib>\|^using namespace metal;' "$out/secret.metal") > "$out/secret_msl.cpp"
"${clang}++" -std=c++17 -O2 -S -emit-llvm -Wno-unknown-attributes -Wno-unused -fno-exceptions \
    -target arm64-apple-macos -o "$out/secret_msl.ll" "$out/secret_msl.cpp"
echo "Metal source as C++, clang, -O2"
for f in $(grep '^define' "$out/secret_msl.ll" | sed -e 's/.*@\([A-Za-z0-9_]*\)(.*/\1/'); do
    case $f in
    # (points, scalars, out, tables, params, consts, gid): the scalars, and out, which
    # holds the accumulator a ladder's later dispatch reads back. The tables are the
    # points' multiples.
    *bsec_mulI*) a=%1,%2 ;;
    *bls_sec_mul_g*) a=%1,%2 ;;
    *bsec_load*) a=NONE ;;        # an input point: public
    *bsec_endo*) a=%1 ;;          # (result, point, part, consts): the part is public
    *bsec_psel*) a=%1,%2,%3 ;;    # (result, mask, a, b)
    *) a=%1,%2 ;;                 # (result, a, b) or (result, a)
    esac
    python3 "$here/ir_taint.py" "$out/secret_msl.ll" "$f" $a || status=1
done

# BN254 on Metal: shaders/ceremony_secret.metal after the Fr prelude and msm.metal down to
# its kernels, as C++. The library the engine compiles holds all of msm.metal; the kernels
# from MsmParams on use words the shim does not have, and the ladder calls none of them.
shaders=$root/crates/metal/src/shaders
(cat "$here/msl_shim.h"
 (cat "$shaders/bn254_fr.metal"
  sed '/^struct MsmParams/,$d' "$shaders/msm.metal"
  echo '#endif'
  cat "$shaders/ceremony_secret.metal") |
     grep -v '^#include <metal_stdlib>\|^using namespace metal;') > "$out/bn_secret_msl.cpp"
"${clang}++" -std=c++17 -O2 -S -emit-llvm -Wno-unknown-attributes -Wno-unused -fno-exceptions \
    -target arm64-apple-macos -o "$out/bn_secret_msl.ll" "$out/bn_secret_msl.cpp"
echo "BN254 Metal source as C++, clang, -O2"
for f in $(grep '^define' "$out/bn_secret_msl.ll" | sed -e 's/.*@\([A-Za-z0-9_]*\)(.*/\1/'); do
    case $f in
    # (points, scalars, out, params, consts, gid): the scalars, and out, which holds the
    # accumulator a ladder's later dispatch reads back.
    *sec_mulI*) a=%1,%2 ;;
    *cer_sec_mul_g*) a=%1,%2 ;;
    *sec_endo*) a=%1 ;;          # (result, point, part, consts): the part is public
    *sec_psel*) a=%1,%2,%3 ;;    # (result, mask, a, b)
    *) a=%1,%2 ;;                # (result, a, b) or (result, a)
    esac
    python3 "$here/ir_taint.py" "$out/bn_secret_msl.ll" "$f" $a || status=1
done
exit $status
