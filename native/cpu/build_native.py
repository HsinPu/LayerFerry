"""Verify pinned upstream files and build only the two quant kernels, never a model runtime."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def function(text: str, name: str) -> str:
    match = re.search(r"^(?:static inline |void )[^\n]*\b" + re.escape(name) + r"\([^\n]*\)\s*\{", text, re.M)
    if not match:
        raise RuntimeError(f"Pinned function not found: {name}")
    start, pos = match.start(), text.index("{", match.start())
    depth = 1
    pos += 1
    while depth:
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
        pos += 1
    return text[start:pos] + "\n"


def main() -> None:
    lock = json.loads((ROOT / "source.lock.json").read_text(encoding="utf-8-sig"))
    for record in lock["files"]:
        digest = hashlib.sha256((ROOT / "vendor" / record["path"]).read_bytes()).hexdigest()
        if digest != record["sha256"]:
            raise RuntimeError(f"Pinned source checksum mismatch: {record['path']}")
    zig = ROOT / "tools/ziglang/zig.exe"
    if not zig.is_file():
        raise RuntimeError("Portable compiler missing. Run scripts/build_cpu_backend.ps1.")
    if subprocess.check_output([str(zig), "version"], text=True).strip() != lock["toolchain"]["version"]:
        raise RuntimeError("Unexpected portable compiler version")
    out = ROOT / "build"
    out.mkdir(exist_ok=True)
    vendor = ROOT / "vendor/ggml"
    core = (vendor / "src/ggml-quants.c").read_text(encoding="utf-8")
    generic = (vendor / "src/ggml-cpu/quants.c").read_text(encoding="utf-8")
    x86 = (vendor / "src/ggml-cpu/arch/x86/quants.c").read_text(encoding="utf-8")
    prefix = '''/* Generated from checksum-verified MIT ggml sources. See source.lock.json. */
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"
#include "ggml-impl.h"
#include <math.h>
#include <string.h>
#include <assert.h>
#include <immintrin.h>
#define UNUSED GGML_UNUSED
#define GGML_CPU_FP16_TO_FP32(x) GGML_COMPUTE_FP16_TO_FP32(x)
#define MM256_SET_M128I(a,b) _mm256_insertf128_si256(_mm256_castsi128_si256(b),(a),1)
'''
    base = prefix + function(core, "nearest_int") + function(core, "quantize_row_q8_K_ref")
    for kind in ("q4_K", "q6_K"):
        name = f"ggml_vec_dot_{kind}_q8_K_generic"
        base += function(generic, name)
    # Use upstream helper bodies and the exact AVX2 branches without compiling other types.
    helpers = x86[x86.index("#if defined(__AVX__)"):x86.index("void quantize_row_")]
    shuffle = x86[x86.index("#if __AVX__ || __AVX2__ || __AVX512F__", x86.index("// Helper functions")):x86.index("void ggml_vec_dot_q1_0")]
    simd = prefix + helpers + shuffle
    for kind in ("q4_K", "q6_K"):
        name = f"ggml_vec_dot_{kind}_q8_K"
        simd += function(x86, name).replace(name + "(", "lf_avx2_" + kind + "(")
    (out / "quant_base.c").write_text(base, encoding="utf-8")
    (out / "quant_avx2.c").write_text(simd, encoding="utf-8")
    includes = ["-I" + str(vendor / "include"), "-I" + str(vendor / "src")]
    common = ["-target", "x86_64-windows-gnu", "-O3", "-DNDEBUG", "-fno-fast-math", *includes]
    commands = [
        [str(zig), "cc", *common, "-mcpu=x86_64", "-c", str(out / "quant_base.c"), "-o", str(out / "base.o")],
        [str(zig), "cc", *common, "-mavx2", "-mfma", "-mf16c", "-c", str(out / "quant_avx2.c"), "-o", str(out / "avx2.o")],
        [str(zig), "c++", *common, "-mcpu=x86_64", "-std=c++17", "-shared", "-static", str(ROOT / "quant_executor.cpp"), str(out / "base.o"), str(out / "avx2.o"), "-o", str(out / "layerferry_cpu.dll")],
    ]
    for command in commands:
        subprocess.run(command, check=True)
    compiler = subprocess.check_output([str(zig), "cc", "--version"], text=True).splitlines()[0]
    artifact = out / "layerferry_cpu.dll"
    (out / "build.json").write_text(json.dumps({
        "abi": 1, "ggml_revision": lock["revision"], "compiler": compiler,
        "toolchain": lock["toolchain"], "dll_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        "kernels": ["baseline", "avx2+fma+f16c"], "math_policy": "q8_k_activations_fp32_intermediate",
    }, indent=2), encoding="utf-8")
    print(artifact)


if __name__ == "__main__":
    main()
